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
"""NemoChonk (Mistral 5 Nano) text model, served from a GGUF.

A GDP / sparse-MQA hybrid with a wide residual and a latent shortcut MoE; see
``configs/nemochonk.py`` for how it differs from Nemotron Shortcut. Weight names
and layouts come from ``model_loader/nemochonk_gguf.py``.

Tensor parallel shards GDP and attention by head and the experts by intermediate
size. The indexer, the router and the latent projections are replicated.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.nemotron_shortcut import clamped_relu2, shard_gdp_rows
from sglang.srt.pascal import merged_steps
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# The narrowest sharded input, GDP's output projection, has 1536 columns: only
# two shards are whole 256-value GGUF blocks.
_MAX_TP_SIZE = 2


def _fp32(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=torch.float32), requires_grad=False)


class RMSNorm32(nn.Module):
    """RMSNorm in FP32 for FP16 consumers: the squares of an FP16 activation and
    the residual streams both exceed FP16's range."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = _fp32(size)
        self.eps = eps
        self.out_dtype = torch.get_default_dtype()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.rms_norm(x.float(), self.weight.shape, self.weight, self.eps)
        return x.to(self.out_dtype)


class LayerNorm32(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = _fp32(size)
        self.bias = _fp32(size)
        self.eps = eps
        self.out_dtype = torch.get_default_dtype()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.out_dtype == torch.float16:
            merged = merged_steps.layer_norm(x, self.weight, self.bias, self.eps)
            if merged is not None:
                return merged
        x = F.layer_norm(x.float(), self.weight.shape, self.weight, self.bias, self.eps)
        return x.to(self.out_dtype)


# ---------------------------------------------------------------------------
# Wide residual: FP32 streams [tokens, num_streams, hidden]
# ---------------------------------------------------------------------------


class StreamRead(RMSNorm32):
    """The normalized weighted sum of the streams."""

    def __init__(self, config: PretrainedConfig):
        super().__init__(config.hidden_size, config.rms_norm_eps)
        self.read_weight = _fp32(config.wide_residual_num_streams)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        return super().forward(torch.matmul(self.read_weight, streams))


class StreamResidual(StreamRead):
    """A branch's read of the streams and its write back to them."""

    def __init__(self, config: PretrainedConfig):
        super().__init__(config)
        self.write_weight = _fp32(config.wide_residual_num_streams)
        self.retention = _fp32(config.wide_residual_num_streams)

    def write(
        self, streams: torch.Tensor, updates: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        # In FP32, like the streams: the sum can leave FP16's range.
        update = updates[0].float()
        for other in updates[1:]:
            update = update + other
        return torch.addcmul(
            streams * self.retention.view(1, -1, 1),
            update.unsqueeze(1),
            self.write_weight.view(1, -1, 1),
        )


# A branch and its outputs, whose sum is still to be written to the streams.
PendingWrite = tuple[StreamResidual, tuple[torch.Tensor, ...]]


def write_and_read(
    streams: torch.Tensor, pending: Optional[PendingWrite], *reads: StreamRead
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """The streams after ``pending``, and what each branch in ``reads`` reads from
    them. May update ``streams`` in place."""
    outs = _merged_write_and_read(streams, pending, reads)
    if outs is not None:
        return streams, outs
    if pending is not None:
        residual, updates = pending
        streams = residual.write(streams, updates)
    return streams, [read(streams) for read in reads]


def _merged_write_and_read(
    streams: torch.Tensor,
    pending: Optional[PendingWrite],
    reads: tuple[StreamRead, ...],
) -> Optional[list[torch.Tensor]]:
    if not merged_steps.enabled(streams):
        return None
    from sglang.kernels.ops.layernorm import stream_residual as kernel

    residual, updates = pending if pending is not None else (None, ())
    fp16 = all(u.dtype == torch.float16 and u.is_contiguous() for u in updates)
    if (
        not fp16
        or not kernel.supports(streams.shape[-1])
        or any(read.out_dtype != torch.float16 for read in reads)
    ):
        return None
    return kernel.stream_residual(
        streams,
        [(read.read_weight, read.weight) for read in reads],
        reads[0].eps,
        updates,
        retention=residual.retention if residual is not None else None,
        write=residual.write_weight if residual is not None else None,
    )


# ---------------------------------------------------------------------------
# Mixers
# ---------------------------------------------------------------------------


class _Conv1dWeight(nn.Module):
    def __init__(self, conv_dim: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(conv_dim, 1, kernel))


class NemoChonkGDPMixer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        n = config.gdp_num_householder
        heads = config.gdp_num_heads
        key_dim = heads * config.gdp_key_head_dim
        value_dim = heads * config.gdp_head_dim
        tp_size = get_parallel().attn_tp_size
        self.num_heads = heads // tp_size
        self.value_dim = value_dim // tp_size

        # Full-size rows of each tensor as shard_gdp_rows blocks. Rows are
        # ordered (householder slot, head, dim), so each slot is sharded alone.
        projections = {
            "q_proj": (key_dim, 1),
            "k_proj": (n * key_dim, n),
            "v_proj": (n * value_dim, n),
            "gate_proj": (value_dim, 1),
            "a_proj": (heads, 1),
            "b_proj": (n * heads, n),
        }
        for name, (rows, _) in projections.items():
            linear = ColumnParallelLinear(
                config.hidden_size,
                rows,
                bias=False,
                quant_config=quant_config,
                parallel_group="attn_tp",
                prefix=add_prefix(name, prefix),
            )
            setattr(self, name, linear)
        self.row_blocks = {
            f"{name}.qweight": [block] for name, block in projections.items()
        }
        self.row_blocks |= {
            "conv1d.weight": [
                projections["v_proj"],
                projections["k_proj"],
                projections["q_proj"],
            ],
            "A_log": [(heads, 1)],
            "dt_bias": [(heads, 1)],
            "norm.weight": [(value_dim, 1)],
        }

        conv_dim = (n * value_dim + (n + 1) * key_dim) // tp_size
        self.conv1d = _Conv1dWeight(conv_dim, config.gdp_conv_kernel)
        self.A_log = _fp32(self.num_heads)
        self.dt_bias = _fp32(self.num_heads)
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.rms_norm_eps,
            group_size=config.gdp_head_dim,
            norm_before_gate=False,
            activation="swish",
        )
        self.o_proj = RowParallelLinear(
            value_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("o_proj", prefix),
        )
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.num_heads,
            num_k_heads=self.num_heads,
            num_v_heads=self.num_heads,
            head_q_dim=config.gdp_key_head_dim,
            head_k_dim=config.gdp_key_head_dim,
            head_v_dim=config.gdp_head_dim,
            conv_weights=self.conv1d.weight.view(conv_dim, -1),
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        self.projections = merged_steps.LinearGroup(
            self.v_proj,
            self.k_proj,
            self.q_proj,
            self.gate_proj,
            self.a_proj,
            self.b_proj,
        )
        self.projection_sizes = [
            conv_dim,
            self.value_dim,
            self.num_heads,
            n * self.num_heads,
        ]

    def forward(self, x: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
        merged = self.projections(x)
        if merged is not None:
            out = merged_steps.gdp_step(self, merged, forward_batch)
            if out is not None:
                return self.o_proj(out)[0]
            mixed, gate, a, b = (
                part.contiguous() for part in merged.split(self.projection_sizes, dim=1)
            )
        else:
            vkq = (self.v_proj, self.k_proj, self.q_proj)
            mixed = torch.cat([p(x)[0] for p in vkq], 1)
            gate, a, b = (p(x)[0] for p in (self.gate_proj, self.a_proj, self.b_proj))
        out = self.attn(forward_batch, mixed_qkv=mixed, a=a, b=b)
        out = self.norm(out.reshape(-1, self.value_dim), gate)
        return self.o_proj(out)[0]


class NemoChonkIndexer(nn.Module):
    """Queries, head weights and keys that pick each token's attention keys."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.num_heads = config.index_num_heads
        self.head_dim = config.index_head_dim
        self.q_norm = LayerNorm32(config.hidden_size, config.layer_norm_eps)
        self.k_norm = LayerNorm32(self.head_dim, config.layer_norm_eps)
        self.head_weight = _fp32(self.num_heads, config.hidden_size)
        linear = functools.partial(
            ReplicatedLinear, config.hidden_size, bias=False, quant_config=quant_config
        )
        self.q_proj = linear(
            self.num_heads * self.head_dim, prefix=add_prefix("q_proj", prefix)
        )
        self.k_proj = linear(self.head_dim, prefix=add_prefix("k_proj", prefix))
        self.merged_q = merged_steps.LinearGroup(self.q_proj)

    def forward(
        self, x: torch.Tensor, k: Optional[torch.Tensor] = None
    ) -> dict[str, torch.Tensor]:
        """``k``: ``k_proj(x)`` if the caller has it."""
        q_in = self.q_norm(x)
        q = self.merged_q(q_in)
        if q is None:
            q = self.q_proj(q_in)[0]
        # The reference also divides by sqrt(num_heads * head_dim). The weights only rank keys,
        # so that is left out.
        w = merged_steps.router_logits(x, self.head_weight)
        if w is None:
            w = torch.matmul(x.float(), self.head_weight.t())
        return dict(
            sdsa_index_q=q.view(-1, self.num_heads, self.head_dim),
            sdsa_index_w=w,
            sdsa_index_k=self.k_norm(self.k_proj(x)[0] if k is None else k),
        )


class NemoChonkAttention(nn.Module):
    """MQA without position embeddings, over the keys the indexer picks if ``sparse``."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        sparse: bool = True,
    ):
        super().__init__()
        head_dim = config.head_dim
        q_size = config.num_attention_heads * head_dim
        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            q_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("q_proj", prefix),
        )
        # The one key/value head serves every rank's queries.
        self.k_proj = ReplicatedLinear(
            config.hidden_size,
            head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("k_proj", prefix),
        )
        self.v_proj = ReplicatedLinear(
            config.hidden_size,
            head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("v_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            q_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("o_proj", prefix),
        )
        self.indexer = None
        if sparse:
            self.indexer = NemoChonkIndexer(
                config, quant_config, prefix=add_prefix("indexer", prefix)
            )
        self.attn = RadixAttention(
            config.num_attention_heads // get_parallel().attn_tp_size,
            head_dim,
            head_dim**-0.5,
            num_kv_heads=1,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )
        keys, self.key_sizes = [self.k_proj, self.v_proj], [head_dim, head_dim]
        if sparse:
            keys.append(self.indexer.k_proj)
            self.key_sizes.append(self.indexer.head_dim)
        self.keys = merged_steps.LinearGroup(*keys)

    def forward(self, x: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
        q = self.q_proj(x)[0]
        merged = self.keys(x)
        if merged is not None:
            k, v, *index_k = (
                part.contiguous() for part in merged.split(self.key_sizes, dim=1)
            )
        else:
            k, v, index_k = self.k_proj(x)[0], self.v_proj(x)[0], []
        index = self.indexer(x, *index_k) if self.indexer is not None else {}
        out = self.attn(q, k, v, forward_batch, **index)
        return self.o_proj(out)[0]


# ---------------------------------------------------------------------------
# Feed-forward
# ---------------------------------------------------------------------------


class NemoChonkMLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        reduce_results: bool = True,
    ):
        super().__init__()
        self.clamp_value = config.activation_clamp_value
        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.activated_up = merged_steps.LinearGroup(
            self.up_proj, relu2_clamp=self.clamp_value
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self.activated_up(x)
        if up is None:
            up = clamped_relu2(self.up_proj(x)[0], self.clamp_value)
        return self.down_proj(up)[0]


# llama.cpp's floor on the sum of the selected scores
_ROUTE_SUM_FLOOR = 2.0**-14


def route_score_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select topk(sigmoid(logits) + bias), weight by the unbiased scores."""
    if renormalize and merged_steps.merges_routing(gating_output):
        from sglang.kernels.ops.moe.sigmoid_gate_topk_renorm import (
            sigmoid_gate_topk_renorm,
        )

        weights, topk_ids, _, _ = sigmoid_gate_topk_renorm(
            gating_output,
            topk,
            0,
            1.0,
            scale,
            bias,
            prob_sum_floor=_ROUTE_SUM_FLOOR,
        )
        return weights, topk_ids
    scores = gating_output.float().sigmoid()
    topk_ids = torch.topk(scores + bias, k=topk, dim=-1, sorted=False).indices
    weights = scores.gather(1, topk_ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
            _ROUTE_SUM_FLOOR
        )
    return weights * scale, topk_ids.to(torch.int32)


class NemoChonkMoE(nn.Module):
    """Experts in a latent space, routed from the block's input, plus a shared
    expert that reads the streams after the mixer."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        if not get_moe_runner_backend().is_triton():
            raise ValueError(
                "NemoChonk's experts use a soft-clamped squared ReLU; launch with "
                "--moe-runner-backend triton."
            )
        self.gate = _fp32(config.n_routed_experts, config.hidden_size)
        self.score_bias = _fp32(config.n_routed_experts)
        self.route_scale = torch.tensor(
            [config.routed_scaling_factor], dtype=torch.float32
        )
        self.one = torch.ones(1, dtype=torch.float32)
        self.experts = FusedMoE(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            gemm1_clamp_limit=config.activation_clamp_value,
            is_gated=False,
        )
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.norm_topk_prob,
            scoring_func="sigmoid",
            custom_routing_function=functools.partial(
                route_score_space,
                bias=self.score_bias,
                scale=self.route_scale,
            ),
        )
        self.topk.bind_runner_backend(self.experts.runner_backend)
        self.latent_down = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("latent_down", prefix),
        )
        self.routed_norm = RMSNorm32(config.moe_latent_size, config.rms_norm_eps)
        self.latent_up = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("latent_up", prefix),
        )
        self.shared_expert = NemoChonkMLP(
            config,
            config.moe_shared_expert_intermediate_size,
            quant_config,
            prefix=add_prefix("shared_expert", prefix),
            reduce_results=False,
        )
        self.tp_size = get_parallel().tp_size

    def forward(
        self, x: torch.Tensor, routed_input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The shared and the routed output; their sum is the block's."""
        router_logits = merged_steps.router_logits(routed_input, self.gate)
        if router_logits is None:
            router_logits = torch.matmul(routed_input.float(), self.gate.t())
        topk_output = self.topk(routed_input, router_logits)
        routed = self.experts(self.latent_down(routed_input)[0], topk_output)
        shared = self.shared_expert(x)
        if self.tp_size > 1:
            # One all-reduce sums both partial outputs.
            both = torch.cat([routed, shared], dim=-1)
            both = tensor_model_parallel_all_reduce(both)
            routed, shared = both.split([routed.shape[-1], shared.shape[-1]], dim=-1)
        return shared.contiguous(), self.latent_up(self._norm_routed(routed))[0]

    def _norm_routed(self, routed: torch.Tensor) -> torch.Tensor:
        norm = self.routed_norm
        if merged_steps.enabled(routed) and norm.out_dtype == torch.float16:
            from sglang.kernels.ops.layernorm import stream_residual as kernel

            if routed.dtype == torch.float16 and kernel.supports(routed.shape[-1]):
                return kernel.rms_norm_fp16(
                    routed.contiguous(), norm.weight, self.one, norm.eps
                )
        return norm(routed)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class NemoChonkLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        is_gdp = config.layer_types[layer_id] == "linear_attention"
        self.ffn_type = config.ffn_types[layer_id]
        self.mixer_residual = StreamResidual(config)
        self.mixer = (NemoChonkGDPMixer if is_gdp else NemoChonkAttention)(
            config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
        )
        if self.ffn_type == "none":
            return
        self.ffn_residual = StreamResidual(config)
        mlp_prefix = add_prefix("mlp", prefix)
        if self.ffn_type == "moe":
            self.routed_read = StreamRead(config)
            self.mlp = NemoChonkMoE(config, layer_id, quant_config, prefix=mlp_prefix)
        else:
            self.mlp = NemoChonkMLP(
                config, config.intermediate_size, quant_config, prefix=mlp_prefix
            )

    def forward(
        self,
        streams: torch.Tensor,
        pending: Optional[PendingWrite],
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor, PendingWrite]:
        """Takes and returns the streams with the last branch still to be written."""
        # The experts read the streams as they were before the mixer.
        routed_read = [self.routed_read] if self.ffn_type == "moe" else []
        streams, (x, *routed) = write_and_read(
            streams, pending, self.mixer_residual, *routed_read
        )
        pending = self.mixer_residual, (self.mixer(x, forward_batch),)
        if self.ffn_type != "none":
            streams, (x,) = write_and_read(streams, pending, self.ffn_residual)
            out = self.mlp(x, *routed)
            pending = self.ffn_residual, out if isinstance(out, tuple) else (out,)
        return streams, pending


class NemoChonkModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        # The GGUF table is plain FP16 here, not a quantized embedding.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = nn.ModuleList(
            NemoChonkLayer(
                config, i, quant_config, prefix=add_prefix(f"layers.{i}", prefix)
            )
            for i in range(config.num_hidden_layers)
        )
        self.norm = StreamRead(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        streams = input_embeds.float().unsqueeze(1).repeat(1, self.num_streams, 1)
        pending = None
        for layer in self.layers:
            streams, pending = layer(streams, pending, forward_batch)
        _, (hidden_states,) = write_and_read(streams, pending, self.norm)
        return hidden_states


def _check_parallel_layout() -> None:
    parallel = get_parallel()
    if (
        parallel.tp_size > _MAX_TP_SIZE
        or parallel.attn_tp_size != parallel.tp_size
        or parallel.moe_ep_size != 1
        or parallel.pp_size != 1
    ):
        raise NotImplementedError(
            f"NemoChonk runs with --tp 1 to {_MAX_TP_SIZE} and no data, expert, "
            "pipeline or context parallelism."
        )


_EXPERT_WEIGHT = re.compile(
    r"(?P<experts>.*\.mlp\.experts)\.(?P<id>\d+)\.(?P<proj>up|down)_proj\.(?P<kind>\w+)"
)
# FusedMoE's names: ungated experts have the up projection alone in w13.
_EXPERT_PARAMS = {"up": ("w13", "w1"), "down": ("w2", "w2")}


def load_nemochonk_weights(
    model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> None:
    """Every parameter of ``model`` must be among ``weights``, by its name."""
    params = dict(model.named_parameters())
    row_blocks = {
        f"{prefix}.{name}": blocks
        for prefix, module in model.named_modules()
        if isinstance(module, NemoChonkGDPMixer)
        for name, blocks in module.row_blocks.items()
    }
    loaded = set()
    for name, weight in weights:
        expert = _EXPERT_WEIGHT.fullmatch(name)
        if expert:
            param_name, shard_id = _EXPERT_PARAMS[expert["proj"]]
            name = f"{expert['experts']}.{param_name}_{expert['kind']}"
            params[name].weight_loader(
                params[name],
                weight,
                name,
                shard_id=shard_id,
                expert_id=int(expert["id"]),
            )
        else:
            param = params[name]
            if name in row_blocks:
                weight = _shard_head_rows(name, weight, row_blocks[name])
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
        loaded.add(name)
    missing = sorted(set(params) - loaded)
    if missing:
        raise ValueError(
            f"The GGUF lacks {len(missing)} NemoChonk weights, e.g. {missing[:8]}"
        )


def check_serving_layout(quant_config: Optional[QuantizationConfig]) -> None:
    if quant_config is None or quant_config.get_name() != "gguf":
        raise ValueError("NemoChonk is served from a GGUF (--quantization gguf).")
    _check_parallel_layout()


class NemoChonkForCausalLM(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        check_serving_layout(quant_config)
        self.config = config
        self.quant_config = quant_config
        self.model = NemoChonkModel(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_embed_and_head(self) -> tuple[None, None]:
        # An MTP draft takes both modules: the head is quantized, the table may be in RAM.
        return None, None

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
        load_nemochonk_weights(self, weights)
        self._host_token_embedding()

    def _host_token_embedding(self) -> None:
        """Keep the token table in pinned RAM on Pascal: a step reads one row per
        token, and the table would take 0.8 GB of each of two cards."""
        weight = self.model.embed_tokens.weight
        if not weight.is_cuda:
            return
        from sglang.srt.pascal import is_pascal
        from sglang.srt.pascal.host_experts import to_host_mapped

        if is_pascal():
            weight.data = to_host_mapped(weight.data, layer_id="token embedding")
            torch.cuda.empty_cache()


def _shard_head_rows(
    name: str, weight: torch.Tensor, blocks: list[tuple[int, int]]
) -> torch.Tensor:
    """This rank's heads of a per-head tensor. A projection keeps every rank's
    rows, regrouped by rank, since ColumnParallelLinear takes its own share."""
    parallel = get_parallel()
    size = parallel.attn_tp_size
    if size == 1:
        return weight
    if not name.endswith(".qweight"):
        return shard_gdp_rows(weight, blocks, parallel.attn_tp_rank, size)
    return torch.cat([shard_gdp_rows(weight, blocks, r, size) for r in range(size)])


EntryClass = NemoChonkForCausalLM
