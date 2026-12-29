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
"""NemoChonk's (Mistral 5 Nano) multi-token-prediction head as an EAGLE v2 draft.

One block with a plain residual: attention, then the latent MoE, whose routed experts
read the block's input. The token embedding and the output head are the target's.

The attention looks at every key, where llama.cpp's looks at the indexer's best 2,048:
the same up to 2,048 tokens of context. Drafts past that can differ, answers cannot.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.nemochonk import (
    NemoChonkAttention,
    NemoChonkMoE,
    RMSNorm32,
    check_serving_layout,
    load_nemochonk_weights,
)
from sglang.srt.runtime_context import get_parallel, get_spec


class NemoChonkMTPBlock(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        size, eps = config.hidden_size, config.rms_norm_eps
        self.embed_norm = RMSNorm32(size, eps)
        self.hidden_norm = RMSNorm32(size, eps)
        self.eh_proj = ReplicatedLinear(
            2 * size,
            size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("eh_proj", prefix),
        )
        self.mixer_norm = RMSNorm32(size, eps)
        # Layer 0 of the draft's own KV pool
        self.mixer = NemoChonkAttention(
            config, 0, quant_config, prefix=add_prefix("mixer", prefix), sparse=False
        )
        self.ffn_norm = RMSNorm32(size, eps)
        self.routed_input_norm = RMSNorm32(size, eps)
        # The GGUF's block number, by which SGLANG_PASCAL_HOST_EXPERTS can name its experts
        self.mlp = NemoChonkMoE(
            config,
            config.num_hidden_layers,
            quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.final_norm = RMSNorm32(size, eps)

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        both = (self.embed_norm(input_embeds), self.hidden_norm(hidden_states))
        x = self.eh_proj(torch.cat(both, dim=-1))[0]
        # The residual is summed in FP32, like the target's streams.
        residual = x.float() + self.mixer(self.mixer_norm(x), forward_batch)
        shared, routed = self.mlp(self.ffn_norm(residual), self.routed_input_norm(x))
        return self.final_norm(residual + shared + routed)


class NemoChonkForCausalLMMTP(nn.Module):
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
        self.block = NemoChonkMTPBlock(
            config, quant_config, prefix=add_prefix("block", prefix)
        )
        # The target's modules (set_embed_module_from_target, set_lm_head_from_target)
        self.embed_tokens: Optional[nn.Module] = None
        self.lm_head: Optional[nn.Module] = None
        self.logits_processor = LogitsProcessor(config)

    def get_embed_and_head(self) -> tuple[None, None]:
        return None, None

    def set_embed_and_head(self, embed, head) -> None:
        if embed is not None or head is not None:
            raise ValueError(
                "NemoChonk's draft shares the target's modules, not weights."
            )

    def set_embed_module_from_target(self, embed_tokens: nn.Module) -> None:
        self.embed_tokens = embed_tokens

    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:
        from sglang.srt.pascal.draft_head import draft_head

        tp_group, spec = get_parallel().tp_group, get_spec()
        cut = draft_head(
            target_lm_head,
            tp_group=tp_group,
            greedy=spec.speculative_eagle_topk in (None, 1)
            and not spec.speculative_use_rejection_sampling,
        )
        self.lm_head = target_lm_head if cut is None else cut
        if cut is not None and tp_group.world_size > 1:
            self.logits_processor = LogitsProcessor(self.config, skip_all_gather=True)

    def _input_embeds(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        mode = forward_batch.forward_mode
        if (
            mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not mode.is_draft_extend_v2()
        ):
            # The target's embeddings of a prompt with pictures, moved on by one token;
            # the worker leaves each request's last row to the draft.
            embeds = forward_batch.mm_input_embeds
            last = forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            embeds[last.long()] = self.embed_tokens(input_ids[last.long()])
            return embeds
        return self.embed_tokens(input_ids)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self.embed_tokens is None or self.lm_head is None:
            raise RuntimeError(
                "NemoChonk's draft needs the target's embedding and head."
            )
        if input_embeds is None:
            input_embeds = self._input_embeds(input_ids, forward_batch)
        hidden_states = self.block(
            input_embeds, forward_batch.spec_info.hidden_states, forward_batch
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        load_nemochonk_weights(self, weights)


EntryClass = NemoChonkForCausalLMMTP
