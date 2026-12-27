"""Inference-only Qwen4-Exp MTP speculative decoding."""

import copy
import logging
import os
from contextlib import ExitStack
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpModel, pascal_pack_mixes
from sglang.srt.pascal import is_pascal
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    draft_extend_hidden_only = False
    # Prompt rows a request needs before the K/V-only pass pays for its extra forward.
    # Arbitrary: a 2,048-token chunk saves 45 ms on a P100, the extra pass takes about 5.
    split_prefill_draft_extend_above = 512

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        quant_config = self.own_quant_config(config, quant_config)

        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deepcopy so MTP-only mutations below don't leak into the main model.
        config = copy.deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []

        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        # A fused shared expert is loaded into routed slot `num_experts`.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        # The draft passes the fused HC stream in the inputs_embeds position.
        # Register the replay slot at HC width, not the token embedding width.
        self.input_embeds_hidden_size = self.hidden_size * self.hc_count
        self._mtp_input_fusion = self._init_mtp_input_fusion(config)

        self.model = Qwen4ExpModel(
            config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            is_nextn=True,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)

    def set_embed_module_from_target(self, embed_tokens: nn.Module) -> None:
        if getattr(embed_tokens, "weight", None) is None:
            self.model.embed_tokens = embed_tokens

    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        hidden_norm_size = (
            self.hc_count * config.hidden_size
            if self.hc_count > 1
            else config.hidden_size
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            hidden_norm_size, eps=config.rms_norm_eps
        )
        # llama.cpp (GGUF) normalizes each hc stream on its own: hnorm is {n_embd, hc}.
        # SGLANG_QWEN4_MTP_HNORM=joint|stream overrides.
        mode = os.environ.get("SGLANG_QWEN4_MTP_HNORM")
        if mode is None:
            mode = "stream" if getattr(self.quant_config, "get_name", lambda: "")() == "gguf" else "joint"
        self._hnorm_per_stream = self.hc_count > 1 and mode == "stream"

    def _init_linear_projections(self, config: PretrainedConfig) -> None:
        self.fc_embedding = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _init_standard_fusion(self, config: PretrainedConfig):
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self._init_pre_fc_norms(config)
        return self._fuse_standard

    def _init_mtp_input_fusion(self, config: PretrainedConfig):
        if self.hc_count <= 1:
            return self._init_standard_fusion(config)

        self._init_linear_projections(config)
        self._init_pre_fc_norms(config)
        return self._fuse_residual_linear_shared

    def _fuse_residual_linear_shared(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.pre_fc_norm_embedding(input_embeds)
        orig_shape = hidden_states.shape
        if self._hnorm_per_stream:
            norm = self.pre_fc_norm_hidden
            if hidden_states.is_cuda and hidden_states.dtype == torch.float16 and is_pascal():
                return self._pascal_fuse(input_embeds, hidden_states)
            h = hidden_states.view(*orig_shape[:-1], self.hc_count, self.hidden_size).float()
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
            w = 1.0 + norm.weight.float().view(self.hc_count, self.hidden_size)
            decoder_view = (h * w).to(hidden_states.dtype)
        else:
            hidden_states = self.pre_fc_norm_hidden(hidden_states)
            decoder_view = hidden_states.view(
                *hidden_states.shape[:-1], self.hc_count, self.hidden_size
            )
        input_embeds = self.fc_embedding(input_embeds)
        encoder_inputs = self.fc_hidden(decoder_view)
        return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)

    def _pascal_fuse(self, input_embeds: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
        from sglang.srt.pascal.sgl_kernel_shim import _pascal_small

        def mul(x, lin):  # up to 16 rows: ~20 us for 8 against cuBLAS's ~60
            n = _pascal_small.HMV_ROWS
            if x.shape[0] <= 2 * n:
                y = [_pascal_small.hmv(x[i : i + n], lin.weight) for i in range(0, x.shape[0], n)]
                if y and all(t is not None for t in y):
                    return y[0] if len(y) == 1 else torch.cat(y)
            return lin(x)

        norm, hs = self.pre_fc_norm_hidden, self.hidden_size
        h = grouped_gemma_rmsnorm(hidden_states.contiguous(), norm.weight, hs, norm.variance_epsilon)
        y = mul(h.view(-1, hs), self.fc_hidden).view(-1, self.hc_count, hs)
        e = mul(input_embeds.contiguous().view(-1, hs), self.fc_embedding)
        return (e.unsqueeze(-2) + y).view(hidden_states.shape)

    def load_weights(self, weights, is_mtp: bool = False):
        loaded = super().load_weights(weights, is_mtp)
        pascal_pack_mixes(self)
        return loaded

    def _fuse_standard(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.pre_fc_norm_embedding(input_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        return self.fc(torch.cat((input_embeds, hidden_states), dim=-1))

    def _npu_quant_context(self):
        exit_stack = ExitStack()
        if (
            is_npu()
            and self.quant_config is None
            and target_model_quantization() is not None
        ):
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )
        return exit_stack

    def _prepare_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert input_embeds is None
        input_embeds = forward_batch.mm_input_embeds
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            assert input_embeds is not None
            last_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeds[last_indices] = self.model.embed_tokens(
                input_ids[last_indices]
            )
        if input_embeds is None:
            input_embeds = self.model.embed_tokens(input_ids)
        return input_embeds

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # The EAGLE v2 future map holds one hidden state per request;
        # reduce a token-shaped draft-extend HC tensor to its last token per request.
        if forward_batch.forward_mode.is_draft_extend_v2():
            # Mirror LogitsProcessor: the graph path selects rows via
            # spec_info.select_index and the worker no longer re-indexes them.
            select_index = forward_batch.spec_info.select_index
            if select_index is not None:
                hc_hidden_states = hc_hidden_states[select_index]
        elif (
            forward_batch.extend_seq_lens is not None
            and hc_hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            hc_hidden_states = hc_hidden_states[last_index]

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    def supports_forward_kv_only(self, *, kv_cache_dtype: torch.dtype) -> bool:
        # Validated on Pascal only: the last-row pass reads its prefix back from the cache.
        return is_pascal() and self.pp_group.world_size == 1 and self.model.layers[0].is_qsa

    @torch.no_grad()
    def forward_kv_only(
        self,
        input_ids: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        """Write the draft KV cache of these tokens; no logits or hidden states."""
        input_embeds = forward_batch.mm_input_embeds
        if input_embeds is None:
            input_embeds = self.model.embed_tokens(input_ids)
        streams = self._mtp_input_fusion(
            input_embeds, forward_batch.spec_info.hidden_states
        )
        residual_batch.start(forward_batch)
        try:
            self.model.layers[0].forward_kv_only(
                positions=positions, hidden_states=streams, forward_batch=forward_batch
            )
        finally:
            residual_batch.clear(forward_batch)
        return LogitsProcessorOutput(next_token_logits=None)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        spec_info = forward_batch.spec_info
        if isinstance(spec_info, EagleDraftExtendInput) and spec_info.kv_only:
            return self.forward_kv_only(
                input_ids, positions=positions, forward_batch=forward_batch
            )
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            with get_global_expert_distribution_recorder().disable_this_region():
                hidden_states, hc_hidden_states, _ = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                )

        if (
            self.draft_extend_hidden_only
            and hc_hidden_states is not None
            and forward_batch.forward_mode.is_draft_extend_v2()
        ):
            logits_output = LogitsProcessorOutput(next_token_logits=None)
        else:
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output


EntryClass = [Qwen4ExpForCausalLMMTP]
