# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inkling 2 text model in FP16 and FP32, served from a GGUF.

The other Inkling 2 class (``models/inkling2.py``) needs BF16 arithmetic and the
expert kernels of newer cards. This one keeps the residual stream, the depth
mixes, the loop controllers and the norms in FP32 and multiplies matrices in
FP16. Weight names and layouts come from ``model_loader/inkling2_gguf.py``.

Tensor parallel shards the attention by head and the experts by intermediate
size. The router, the depth mixes and the loop controllers are replicated.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.inkling2_attn import (
    compute_log_scaling_tau,
    gate_sink,
)
from sglang.kernels.ops.mamba.inkling2_sconv import short_convolution
from sglang.kernels.ops.mamba.inkling_sconv_triton import update_sconv_cache
from sglang.kernels.ops.moe.situ_moe_pascal import (
    F16,
    NVFP4,
    pack_nvfp4,
    packed_nvfp4_bytes,
    situ_moe,
)
from sglang.srt.configs.inkling2_gguf import Inkling2GGUFConfig
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.inkling2_gguf import LOOP_INPUTS
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.inkling_common.sconv import (
    SconvType,
)
from sglang.srt.models.inkling_common.sconv import (
    ShortConvolution as InklingShortConvolution,
)
from sglang.srt.models.nemochonk import RMSNorm32, route_score_space
from sglang.srt.pascal import inkling2_step, merged_steps
from sglang.srt.pascal.host_exchange import sum_over_cards
from sglang.srt.runtime_context import get_parallel

# A sharded expert row must stay a whole number of 64-column NVFP4 blocks.
_MAX_TP_SIZE = 2
# llama.cpp hard-codes the epsilon of the norms inside mixes and controllers.
_MIX_EPS = 1e-6


def _fp32(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=torch.float32), requires_grad=False)


def rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), x.shape[-1:], None, eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Scale each last-dim vector down to an L2 norm of at most ``threshold``."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / norm.clamp_min(threshold))


def depth_mix(states: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Attention over the depth. states [T, n, D] are normalized; queries [Q, D].
    Returns [T, Q, D]."""
    scores = torch.matmul(states, queries.t()) * states.shape[-1] ** -0.5
    return torch.matmul(scores.softmax(dim=1).transpose(1, 2), states)


def _linear(cls, prefix: str, name: str, quant_config, *size: int, **kwargs):
    return cls(
        *size,
        bias=False,
        quant_config=quant_config,
        prefix=add_prefix(name, prefix),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Short convolutions
# ---------------------------------------------------------------------------


class ShortConv(InklingShortConvolution):
    """A residual causal convolution. With ``dynamic``, the caller also passes
    taps per token and head, ``[tokens, heads, taps]``, newest first."""

    def __init__(self, size: int, taps: int, stream: SconvType, dynamic: bool = False):
        super().__init__(size, taps, stream)
        self.dynamic = dynamic
        if dynamic:
            self.weight = None
            self.static_w = _fp32(taps, size)
            set_weight_attrs(self.static_w, {"weight_loader": self.load_static})
        else:
            self.weight.data = self.weight.data.float()

    def load_static(self, param: torch.Tensor, weight: torch.Tensor) -> None:
        size = param.shape[1]
        param.data.copy_(weight.narrow(1, self.tp_rank * size, size))

    def forward(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        state_layer: int,
        taps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.layer_id = state_layer
        mode = forward_batch.forward_mode
        decode = mode.is_decode()
        if mode.is_target_verify() or not (decode or mode.is_extend()):
            raise NotImplementedError("Inkling 2 from a GGUF cannot verify drafts.")
        meta = self._conv_state(forward_batch)
        cache = self._sconv_cache()
        if not decode:
            self._prepare_extend_sconv_cache(
                forward_batch, cache, x, meta.track_conv_indices
            )
        out = short_convolution(
            x,
            self.static_w if self.dynamic else self._weight_2d(),
            cache,
            meta.precomputed,
            dynamic_weights=taps,
            decode=decode,
            track_mask=forward_batch.mamba_track_mask if decode else None,
            track_indices=meta.track_cache_indices if decode else None,
        )
        if not decode:
            update_sconv_cache(
                x=x,
                sconv_cache=cache,
                cache_indices=meta.cache_indices,
                has_initial_state=meta.has_initial_state,
                query_start_loc=meta.query_start_loc,
            )
        return out


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class Inkling2Attention(nn.Module):
    def __init__(
        self,
        config: Inkling2GGUFConfig,
        layer_id: int,
        cache_layers: list[int],
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.is_local = layer_id in config.local_layer_ids
        hidden, head_dim = config.hidden_size, config.head_dim
        heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
        taps = config.sconv_kernel_size
        tp_size = self.tp_size = get_parallel().attn_tp_size
        self.tp_rank = get_parallel().attn_tp_rank
        self.head_dim = head_dim
        self.d_rel = config.d_rel
        self.taps = taps
        self.num_heads = heads // tp_size
        self.num_kv_heads = kv_heads // tp_size
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_threshold = config.rel_l2_clip_threshold
        self.value_eps = config.rms_norm_eps

        def rows(name: str, size: int) -> ColumnParallelLinear:
            return _linear(
                ColumnParallelLinear,
                prefix,
                name,
                quant_config,
                hidden,
                size,
                parallel_group="attn_tp",
            )

        self.q_proj = rows("q_proj", heads * head_dim)
        self.k_proj = rows("k_proj", kv_heads * head_dim)
        self.v_proj = rows("v_proj", kv_heads * head_dim)
        self.gate_proj = rows("gate_proj", heads * head_dim)
        self.rel_proj = rows("rel_proj", heads * self.d_rel)
        self.sink_proj = rows("sink_proj", heads)
        self.o_proj = _linear(
            RowParallelLinear,
            prefix,
            "o_proj",
            quant_config,
            heads * head_dim,
            hidden,
            parallel_group="attn_tp",
        )
        self.q_clip = self._head_scale(self.num_heads, head_dim)
        self.rel_clip = self._head_scale(self.num_heads, self.d_rel)
        self.rel_bias = _fp32(config.rel_extent, self.d_rel)

        kv_size = self.num_kv_heads * head_dim
        dynamic = not self.is_local
        streams = (
            (SconvType.K_LOCAL, SconvType.V_LOCAL)
            if self.is_local
            else (SconvType.K_FULL, SconvType.V_FULL)
        )
        self.k_conv = ShortConv(kv_size, taps, streams[0], dynamic)
        self.v_conv = ShortConv(kv_size, taps, streams[1], dynamic)
        if dynamic:
            self.k_tap_proj = rows("k_tap_proj", kv_heads * taps)
            self.v_tap_proj = rows("v_tap_proj", kv_heads * taps)

        # One KV cache for each visit of a looped layer.
        self.attn = nn.ModuleList(
            RadixAttention(
                self.num_heads,
                head_dim,
                head_dim**-0.5,
                num_kv_heads=self.num_kv_heads,
                layer_id=cache_layer,
                # The backends count the query itself apart from its window.
                sliding_window_size=(
                    config.sliding_window_size - 1 if self.is_local else -1
                ),
                prefix=add_prefix("attn", prefix),
            )
            for cache_layer in cache_layers
        )

        query = (self.q_proj, self.gate_proj, self.rel_proj, self.sink_proj)
        key, value = (self.k_proj,), (self.v_proj,)
        if dynamic:
            key, value = (*key, self.k_tap_proj), (*value, self.v_tap_proj)
        self.groups = [
            (linears, merged_steps.LinearGroup(*linears))
            for linears in (query, key, value)
        ]

    def _head_scale(self, heads: int, size: int) -> nn.Parameter:
        param = _fp32(heads, size)

        def load(param: torch.Tensor, weight: torch.Tensor) -> None:
            param.data.copy_(weight.narrow(0, self.tp_rank * heads, heads))

        set_weight_attrs(param, {"weight_loader": load})
        return param

    @staticmethod
    def _project(group, x: torch.Tensor) -> list[torch.Tensor]:
        linears, merged_group = group
        merged = merged_group(x)
        if merged is None:
            return [linear(x)[0] for linear in linears]
        sizes = [linear.qweight.shape[0] for linear in linears]
        return [part.contiguous() for part in merged.split(sizes, dim=1)]

    def _key_value(self, group, conv, x, forward_batch, state_layer) -> torch.Tensor:
        projected, *taps = self._project(group, x)
        if taps:
            taps = [taps[0].view(-1, self.num_kv_heads, self.taps)]
        out = conv(projected, forward_batch, state_layer, *taps)
        return out.float().view(-1, self.num_kv_heads, self.head_dim)

    def forward(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        forward_batch: ForwardBatch,
        tau: torch.Tensor,
        pass_idx: int,
    ) -> torch.Tensor:
        attn = self.attn[pass_idx]
        q_in, k_in, v_in = inputs
        dtype = q_in.dtype
        q, gate, rel, sinks = self._project(self.groups[0], q_in)
        k = self._key_value(
            self.groups[1], self.k_conv, k_in, forward_batch, attn.layer_id
        )
        v = self._key_value(
            self.groups[2], self.v_conv, v_in, forward_batch, attn.layer_id
        )
        q = q.float().view(-1, self.num_heads, self.head_dim) * self.q_clip
        rel = rel.float().view(-1, self.num_heads, self.d_rel) * self.rel_clip
        q = l2_clip(q, self.qk_clip)
        rel = l2_clip(rel, self.rel_threshold)
        if not self.is_local:
            q, rel = q * tau, rel * tau
        k = l2_clip(k, self.qk_clip)
        v = rms_normalize(v, self.value_eps)
        qkv = [x.to(dtype).flatten(1) for x in (q, k, v)]
        bias = torch.matmul(rel, self.rel_bias.t())
        if forward_batch.forward_mode.is_decode():
            out = attn(*qkv, forward_batch, rel_bias=bias, gate_sink=(gate, sinks))
        else:
            # Only the backend's decode kernel applies the gate and the sink.
            out, lse = attn(*qkv, forward_batch, rel_bias=bias, return_lse=True)
            out = gate_sink(out.flatten(1), gate, lse, sinks, output_dtype=dtype)
        out = self.o_proj(out, skip_all_reduce=True)[0]
        if self.tp_size > 1:
            out = sum_over_cards(out, get_parallel().attn_tp_group)
        return out


# ---------------------------------------------------------------------------
# Experts
# ---------------------------------------------------------------------------


class Inkling2Experts(nn.Module):
    """Gated experts, each split by intermediate width. NVFP4 matrices stay
    packed, as pack_nvfp4 arranges them; the others are FP16."""

    def __init__(self, config: Inkling2GGUFConfig):
        super().__init__()
        parallel = get_parallel()
        self.num_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.inter_size = config.intermediate_size // parallel.tp_size
        self.rank = parallel.tp_rank
        self.gate_limit = config.mlp_gate_softcap
        self.up_limit = config.mlp_up_softcap
        # Gate rows, then up rows; allocated when the file names their type.
        self.gate_up: Optional[nn.Parameter] = None
        self.down: Optional[nn.Parameter] = None
        # FP16 matrices have no scales of their own.
        self.gate_up_scale = _fp32(self.num_experts)
        self.down_scale = _fp32(self.num_experts)
        self.gate_up_scale.data.fill_(1.0)
        self.down_scale.data.fill_(1.0)

    def allocate(self, name: str, qtype: int) -> None:
        rows, columns = {
            "gate_up": (2 * self.inter_size, self.hidden_size),
            "down": (self.hidden_size, self.inter_size),
        }[name]
        if qtype == NVFP4:
            if columns % 64:
                raise ValueError(f"NVFP4 expert rows of {columns} columns.")
            shape, dtype = (rows, packed_nvfp4_bytes(columns)), torch.uint8
        elif qtype == F16:
            shape, dtype = (rows, columns), torch.float16
        else:
            raise ValueError(f"Inkling 2 experts of GGUF type {qtype}.")
        weight = torch.empty(
            self.num_experts, *shape, dtype=dtype, device=self.down_scale.device
        )
        setattr(self, name, nn.Parameter(weight, requires_grad=False))

    def load(self, name: str, weight: torch.Tensor, expert: int) -> None:
        """``weight``: one expert's whole matrix, packed or BF16/FP16."""
        param = getattr(self, name)[expert]
        packed = param.dtype == torch.uint8
        if name == "gate_up":
            rows = self.inter_size
            weight = weight.view(2, -1, weight.shape[-1])
            weight = weight.narrow(1, self.rank * rows, rows).flatten(0, 1)
        else:
            columns = self.inter_size // 64 * 36 if packed else self.inter_size
            weight = weight.narrow(1, self.rank * columns, columns)
        if packed:
            weight = pack_nvfp4(weight.to(param.device))
        if weight.shape != param.shape:
            raise ValueError(
                f"An expert's {name} matrix is {tuple(weight.shape)}, "
                f"not {tuple(param.shape)}."
            )
        param.data.copy_(weight)
        if param.dtype.is_floating_point and not param.isfinite().all():
            raise ValueError(f"An expert's {name} matrix does not fit FP16.")

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        return situ_moe(
            x,
            self.gate_up,
            self.gate_up_scale,
            self.down,
            self.down_scale,
            weights,
            ids,
            self.gate_limit,
            self.up_limit,
        )


class Inkling2MoE(nn.Module):
    def __init__(self, config: Inkling2GGUFConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.gate = _fp32(config.n_routed_experts, config.hidden_size)
        self.score_bias = _fp32(config.n_routed_experts)
        self.register_buffer(
            "route_scale",
            torch.tensor([config.route_scale], dtype=torch.float32),
            persistent=False,
        )
        self.experts = Inkling2Experts(config)
        self.tp_size = get_parallel().tp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = merged_steps.router_logits(x, self.gate)
        if logits is None:
            logits = torch.matmul(x.float(), self.gate.t())
        return self.experts_of(x, logits)

    def experts_of(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        weights, ids = route_score_space(
            hidden_states=x,
            gating_output=logits,
            topk=self.top_k,
            renormalize=True,
            bias=self.score_bias,
            scale=self.route_scale,
        )
        out = self.experts(x, weights, ids)
        if self.tp_size > 1:
            out = sum_over_cards(out, get_parallel().tp_group)
        return out


# ---------------------------------------------------------------------------
# Loop controllers
# ---------------------------------------------------------------------------


class LoopController(nn.Module):
    """Lets the previous pass's message overwrite part of a layer input."""

    def __init__(self, config: Inkling2GGUFConfig, quant_config, prefix: str):
        super().__init__()
        hidden, rank = config.hidden_size, config.loop_config["gate_rank"]
        linear = (ReplicatedLinear, prefix)
        self.down = _linear(*linear, "down", quant_config, 2 * hidden, rank)
        self.gain = _linear(*linear, "gain", quant_config, rank, hidden)
        self.forget = _linear(*linear, "forget", quant_config, rank, hidden)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        dtype = self.down.qweight.dtype
        both = torch.stack([x, message], dim=1)
        both = rms_normalize(both, _MIX_EPS).flatten(1).to(dtype)
        hidden = self.down(both)[0]
        gain = self.gain(hidden)[0].float().tanh()
        forget = self.forget(hidden)[0].float().tanh()
        return x - forget * x + gain * message


class LayerLoop(nn.Module):
    def __init__(self, config: Inkling2GGUFConfig, quant_config, prefix: str):
        super().__init__()
        self.message_query = _fp32(len(LOOP_INPUTS), config.hidden_size)
        for name in LOOP_INPUTS:
            controller = LoopController(config, quant_config, add_prefix(name, prefix))
            setattr(self, name, controller)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Inkling2Layer(nn.Module):
    def __init__(
        self,
        config: Inkling2GGUFConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        in_loop = layer_id in config.loop_core_layers
        passes = config.loop_config["num_passes"] if in_loop else 1
        self.cache_layers = [
            config.cache_layer_id(layer_id, pass_idx) for pass_idx in range(passes)
        ]
        self.is_local = layer_id in config.local_layer_ids
        self.starts_block = layer_id % config.n_layers_per_attn_res_block == 0

        self.attn_res_query = None
        if layer_id > 0:
            self.attn_res_query = _fp32(*([] if self.is_local else [3]), hidden)
        if self.is_local:
            self.attn_norm = RMSNorm32(hidden, eps)
        else:
            self.attn_q_norm = RMSNorm32(hidden, eps)
            self.attn_k_norm = RMSNorm32(hidden, eps)
            self.attn_v_norm = RMSNorm32(hidden, eps)
        self.attn = Inkling2Attention(
            config,
            layer_id,
            self.cache_layers,
            quant_config,
            prefix=add_prefix("attn", prefix),
        )
        taps = config.sconv_kernel_size
        self.attn_conv = ShortConv(hidden, taps, SconvType.ATTN)
        self.mlp_res_query = _fp32(hidden)
        self.mlp_norm = RMSNorm32(hidden, eps)
        self.mlp = Inkling2MoE(config)
        self.mlp_conv = ShortConv(hidden, taps, SconvType.MLP)
        self.loop = None
        if in_loop:
            self.loop = LayerLoop(config, quant_config, add_prefix("loop", prefix))
        # Made by srt/pascal/inkling2_step.py
        self.merged_tables = None

    def _attention_inputs(self, x, states, messages):
        """The normalized inputs of the query, key and value projections."""
        inputs = [x]
        if self.attn_res_query is not None:
            queries = self.attn_res_query.view(-1, x.shape[-1])
            inputs = depth_mix(states, queries).unbind(1)
        if self.is_local and messages is None:
            return (self.attn_norm(inputs[0]),) * 3
        if len(inputs) == 1:
            inputs = [inputs[0]] * 3
        if messages is not None:
            inputs = [
                getattr(self.loop, name)(value, messages[:, i])
                for i, (name, value) in enumerate(zip(LOOP_INPUTS, inputs))
            ]
        if self.is_local:
            norms = (self.attn_norm,) * 3
        else:
            norms = (self.attn_q_norm, self.attn_k_norm, self.attn_v_norm)
        return tuple(norm(value) for norm, value in zip(norms, inputs))

    def forward(
        self,
        x: torch.Tensor,
        blocks: list[torch.Tensor],
        forward_batch: ForwardBatch,
        tau: torch.Tensor,
        pass_idx: int = 0,
        bank: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """x [T, D] FP32. blocks: the normalized outputs of the finished residual
        blocks. bank [T, n, D]: the same of the previous pass of the loop."""
        state_layer = self.cache_layers[pass_idx]
        x_norm = rms_normalize(x, _MIX_EPS)
        messages = None
        if bank is not None:
            messages = depth_mix(bank, self.loop.message_query)
        states = torch.stack([*blocks, x_norm], dim=1)
        inputs = self._attention_inputs(x, states, messages)
        out = self.attn(inputs, forward_batch, tau, pass_idx)
        out = self.attn_conv(out, forward_batch, state_layer).float()
        if self.starts_block:
            blocks = [*blocks, x_norm]
            x = out
        else:
            x = x + out

        states = torch.stack([*blocks, rms_normalize(x, _MIX_EPS)], dim=1)
        mlp_in = depth_mix(states, self.mlp_res_query[None])[:, 0]
        if messages is not None:
            mlp_in = self.loop.ffn(mlp_in, messages[:, 3])
        out = self.mlp(self.mlp_norm(mlp_in))
        out = self.mlp_conv(out, forward_batch, state_layer)
        return x + out, blocks


class Inkling2GGUFModel(nn.Module):
    def __init__(
        self,
        config: Inkling2GGUFConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        # The GGUF table is plain FP16 here, not a quantized embedding.
        self.embed_tokens = VocabParallelEmbedding(
            config.padded_vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.embed_norm = RMSNorm32(config.hidden_size, config.rms_norm_eps)
        self.embed_norm.out_dtype = torch.float32
        self.layers = nn.ModuleList(
            Inkling2Layer(
                config, i, quant_config, prefix=add_prefix(f"layers.{i}", prefix)
            )
            for i in range(config.num_hidden_layers)
        )
        self.res_query = _fp32(config.hidden_size)
        self.norm = RMSNorm32(config.hidden_size, config.rms_norm_eps)
        # Whether srt/pascal/inkling2_step.py takes this model; None: not checked yet
        self.merges_steps: Optional[bool] = None

    def _tau(self, positions: torch.Tensor) -> torch.Tensor:
        """The full-attention layers' growing scale of queries, [T, 1, 1]."""
        config = self.config
        tau = compute_log_scaling_tau(
            positions, config.log_scaling_n_floor, config.log_scaling_alpha
        )
        return tau.view(-1, 1, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            x = self.embed_norm(self.embed_tokens(input_ids))
        else:
            x = input_embeds.float()
        tau = self._tau(positions)
        if inkling2_step.applies(self, x, forward_batch):
            return inkling2_step.run(self, x, tau.view(-1), forward_batch)
        core = self.config.loop_core_layers
        blocks: list[torch.Tensor] = []

        def run(layers, x, blocks, *loop_args):
            for i in layers:
                x, blocks = self.layers[i](x, blocks, forward_batch, tau, *loop_args)
            return x, blocks

        if core:
            x, blocks = run(range(core.start), x, blocks)
            prelude, bank = (x, blocks), None
            for pass_idx in range(self.config.loop_config["num_passes"]):
                if pass_idx > 0:
                    # What the last pass added after its first block, and its output.
                    added = blocks[len(prelude[1]) + 1 :]
                    bank = torch.stack([*added, rms_normalize(x, _MIX_EPS)], dim=1)
                x, blocks = run(core, *prelude, pass_idx, bank)
        x, blocks = run(range(core.stop if core else 0, len(self.layers)), x, blocks)
        states = torch.stack([*blocks, rms_normalize(x, _MIX_EPS)], dim=1)
        return self.norm(depth_mix(states, self.res_query[None])[:, 0])


def _check_parallel_layout() -> None:
    parallel = get_parallel()
    if (
        parallel.tp_size > _MAX_TP_SIZE
        or parallel.attn_tp_size != parallel.tp_size
        or parallel.moe_ep_size != 1
        or parallel.pp_size != 1
    ):
        raise NotImplementedError(
            f"Inkling 2 from a GGUF runs with --tp 1 to {_MAX_TP_SIZE} and no data, "
            "expert, pipeline or context parallelism."
        )


class _PaddedVocabLogits(LogitsProcessor):
    """The LM head has more columns than the vocabulary."""

    def __init__(self, config: Inkling2GGUFConfig):
        super().__init__(config)
        self.vocab_size = config.padded_vocab_size
        if config.vocab_size < config.padded_vocab_size:
            self.valid_vocab_size = config.vocab_size

    def _compute_lm_head(
        self, hidden_states, lm_head, embedding_bias=None, *, out=None
    ):
        if embedding_bias is None and not self.use_fp32_lm_head:
            logits = inkling2_step.logits(hidden_states, lm_head.qweight)
            if logits is not None:
                return logits
        return super()._compute_lm_head(hidden_states, lm_head, embedding_bias, out=out)


_EXPERTS = re.compile(
    r"(?P<path>.*\.mlp\.experts)\.(?:(?P<id>\d+)\.down_proj|gate_up)\."
    r"(?P<kind>qweight|qweight_type)"
)


class Inkling2GGUFForCausalLM(nn.Module):
    def __init__(
        self,
        config: Inkling2GGUFConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        if quant_config is None or quant_config.get_name() != "gguf":
            raise ValueError(
                "Inkling2GGUFForCausalLM is served from a GGUF (--quantization gguf)."
            )
        _check_parallel_layout()
        self.config = config
        self.quant_config = quant_config
        self.model = Inkling2GGUFModel(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.padded_vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = _PaddedVocabLogits(config)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        experts = {
            name: module
            for name, module in self.named_modules()
            if isinstance(module, Inkling2Experts)
        }
        # Every expert matrix, and the scales that only NVFP4 ones have
        expected = set(params) - {
            f"{path}.{name}_scale" for path in experts for name in ("gate_up", "down")
        }
        for path, module in experts.items():
            expected.add(f"{path}.gate_up")
            expected |= {f"{path}.down.{e}" for e in range(module.num_experts)}
        loaded = set()
        for name, weight in weights:
            match = _EXPERTS.fullmatch(name)
            if match is None:
                param = params[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, weight)
                loaded.add(name)
                continue
            path, expert = match["path"], match["id"]
            matrix = "gate_up" if expert is None else "down"
            if match["kind"] == "qweight_type":
                if expert in (None, "0"):
                    experts[path].allocate(matrix, int(weight))
                    if int(weight) == NVFP4:
                        expected.add(f"{path}.{matrix}_scale")
            elif expert is None:
                for e, one in enumerate(weight):
                    experts[path].load(matrix, one, e)
                loaded.add(f"{path}.gate_up")
            else:
                experts[path].load(matrix, weight, int(expert))
                loaded.add(f"{path}.down.{expert}")
        missing = sorted(expected - loaded)
        if missing:
            raise ValueError(f"The GGUF has no weight for {missing}.")


EntryClass = Inkling2GGUFForCausalLM
