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
"""Inkling 2 (and its looped variant) read from a llama.cpp GGUF.

``configs/inkling2.py`` describes the architecture. This config serves the
FP16/FP32 model class in ``models/inkling2_gguf.py``, text only.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from sglang.srt.configs.inkling import InklingConvCacheParams
from sglang.srt.configs.inkling2 import Inkling2ModelConfig

MODEL_TYPE = "inkling2_gguf"
ARCH = "Inkling2GGUFForCausalLM"
GGUF_ARCHS = ("inkling2", "inkling2_loop")


class Inkling2GGUFConfig(Inkling2ModelConfig):
    model_type = MODEL_TYPE

    # transformers generates __init__ for config subclasses that define none.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    @property
    def mamba2_cache_params(self) -> InklingConvCacheParams:
        """The conv windows hold raw FP16 projections, which BF16 would round."""
        params = super().mamba2_cache_params
        return replace(params, dtype=replace(params.dtype, conv=torch.float16))

    @classmethod
    def from_gguf(cls, gguf_path: str) -> Inkling2GGUFConfig:
        from sglang.srt.utils.gguf_reader import FastGGUFReader

        fields = FastGGUFReader(gguf_path).fields
        meta = {
            key: field.contents()
            for key, field in fields.items()
            if not key.startswith("tokenizer.") or key.endswith("_token_id")
        }
        return cls(**config_kwargs_from_metadata(meta))


def config_kwargs_from_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    arch = meta["general.architecture"]

    def key(name: str, *default):
        full = f"{arch}.{name}"
        return meta.get(full, *default) if default else meta[full]

    num_layers = key("block_count")

    def uniform(name: str) -> int:
        """A per-layer setting that this model class needs equal in all layers."""
        value = key(name)
        values = set(value) if isinstance(value, list) else {value}
        if len(values) != 1:
            raise ValueError(f"Unsupported Inkling 2 GGUF: {name} varies by layer.")
        return int(values.pop())

    head_dim = key("attention.key_length")
    if key("attention.key_length_swa", head_dim) != head_dim:
        raise ValueError("Unsupported Inkling 2 GGUF: two attention head sizes.")
    pattern = key("attention.sliding_window_pattern")
    if len(pattern) != num_layers:
        raise ValueError("Unsupported Inkling 2 GGUF: incomplete layer pattern.")

    loop_config = None
    if arch == "inkling2_loop":
        loop_config = dict(
            core_start=int(key("loop.start")),
            core_end=int(key("loop.end")),
            num_passes=int(key("loop.count")),
            gate_rank=int(key("loop.gate_rank")),
            is_varloop=bool(key("loop.varying", False)),
        )
    return dict(
        architectures=[ARCH],
        dtype="float16",
        vocab_size=key("vocab_size"),
        unpadded_vocab_size=key("vocab_size_unpadded"),
        hidden_size=key("embedding_length"),
        num_hidden_layers=num_layers,
        num_attention_heads=uniform("attention.head_count"),
        num_key_value_heads=uniform("attention.head_count_kv"),
        head_dim=head_dim,
        d_rel=key("attention.relative_length"),
        rel_extent=key("attention.relative_extent"),
        local_layer_ids=[i for i, local in enumerate(pattern) if local],
        sliding_window_size=key("attention.sliding_window"),
        rms_norm_eps=key("attention.layer_norm_rms_epsilon"),
        sconv_kernel_size=key("shortconv.l_cache"),
        intermediate_size=uniform("expert_feed_forward_length"),
        n_routed_experts=key("expert_count"),
        num_experts_per_tok=uniform("expert_used_count"),
        route_scale=key("expert_weights_scale"),
        qk_l2_clip_threshold=key("attention.qk_clip"),
        rel_l2_clip_threshold=key("attention.relative_clip"),
        n_layers_per_attn_res_block=key("attn_res.block_size"),
        mlp_gate_softcap=key("activation.situ_beta"),
        mlp_up_softcap=key("activation.situ_linear_beta"),
        log_scaling_n_floor=key("attention.log_scale_floor"),
        log_scaling_alpha=key("attention.log_scale_alpha"),
        final_logit_softcapping=key("final_logit_softcapping", None),
        model_max_length=key("context_length"),
        loop_config=loop_config,
        bos_token_id=None,
        eos_token_id=meta.get("tokenizer.ggml.eos_token_id"),
        pad_token_id=meta.get("tokenizer.ggml.padding_token_id"),
    )
