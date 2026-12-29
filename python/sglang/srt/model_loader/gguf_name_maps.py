# Copyright 2023-2026 SGLang Team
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
# ==============================================================================
"""Per-architecture GGUF -> HF tensor name maps.

``GGUFModelLoader`` normally derives this map from ``gguf.get_tensor_name_map``,
which only covers architectures upstream gguf-py knows, and from a meta-device
``AutoModelForCausalLM.from_config`` to enumerate the HF parameter names. Neither
works for an architecture that lives outside transformers, so those are supplied
here instead.

A builder returns the complete ``{gguf_tensor_name: hf_param_name}`` map. Any
GGUF tensor left out of the map is skipped by ``gguf_quant_weights_iterator``,
which is how dummy tensors are dropped.
"""

from typing import Callable, Dict, Iterable, Iterator, Tuple

import torch
from transformers import PretrainedConfig

from sglang.srt.model_loader.gemma4_gguf import (
    build_gemma4_mm_name_map,
    build_gemma4_name_map,
    gemma4_gguf_weights,
    gemma4_mm_gguf_weights,
)
from sglang.srt.model_loader.inkling2_gguf import (
    build_inkling2_name_map,
    inkling2_gguf_weights,
)
from sglang.srt.model_loader.legacy_gguf import (
    LEGACY_NAME_MAP_BUILDERS,
    LEGACY_WEIGHT_TRANSFORMS,
)
from sglang.srt.model_loader.nemochonk_gguf import (
    build_nemochonk_name_map,
    nemochonk_gguf_weights,
)
from sglang.srt.model_loader.qwen4exp_gguf import (
    build_qwen4exp_name_map,
    qwen4exp_gguf_weights,
)
from sglang.srt.model_loader.qwen35_gguf import (
    build_qwen35_name_map,
    qwen35_gguf_weights,
)

# Sandwich naming: ffn_norm is the pre-FFN norm.
_MUSE_GLIMMER_LAYER_TENSORS = {
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attn_norm",
    "ffn_norm": "post_attention_layernorm",
    "post_ffw_norm": "post_ffn_norm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_gate": "self_attn.output_gate_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}

_MUSE_GLIMMER_GLOBAL_TENSORS = {
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output": "lm_head",
}

# attn_q_norm/attn_k_norm omitted: Muse Glimmer's QK-norm is non-parametric.


def build_muse_glimmer_name_map(config: PretrainedConfig) -> Dict[str, str]:
    name_map = {
        f"{gguf}.weight": f"{hf}.weight"
        for gguf, hf in _MUSE_GLIMMER_GLOBAL_TENSORS.items()
    }
    for layer in range(config.num_hidden_layers):
        for gguf, hf in _MUSE_GLIMMER_LAYER_TENSORS.items():
            name_map[f"blk.{layer}.{gguf}.weight"] = f"model.layers.{layer}.{hf}.weight"
    return name_map


# Keyed by HF ``config.model_type`` (loader.py looks it up with that), which is
# not the GGUF ``general.architecture`` that GGUF_NATIVE_CONFIG_BUILDERS uses:
# llama.cpp spells the arch "muse-glimmer" while the HF config says "muse_glimmer".
GGUF_HF_NAME_MAP_BUILDERS: Dict[str, Callable[[PretrainedConfig], Dict[str, str]]] = {
    "gemma4": build_gemma4_mm_name_map,
    "gemma4_text": build_gemma4_name_map,
    "inkling2_gguf": build_inkling2_name_map,
    "muse_glimmer": build_muse_glimmer_name_map,
    "nemochonk": build_nemochonk_name_map,
    "qwen3_5_moe_text": build_qwen35_name_map,
    "qwen3_5_text": build_qwen35_name_map,
    "qwen4_exp": build_qwen4exp_name_map,
    **LEGACY_NAME_MAP_BUILDERS,
}

# Per-model_type rewrite of the (hf_name, tensor) stream, for converters that
# changed tensor values or layout (see qwen35_gguf).
GGUF_WEIGHT_TRANSFORMS: Dict[
    str,
    Callable[
        [PretrainedConfig, Iterable[Tuple[str, torch.Tensor]]],
        Iterator[Tuple[str, torch.Tensor]],
    ],
] = {
    "gemma4": gemma4_mm_gguf_weights,
    "gemma4_text": gemma4_gguf_weights,
    "inkling2_gguf": inkling2_gguf_weights,
    "nemochonk": nemochonk_gguf_weights,
    "qwen3_5_moe_text": qwen35_gguf_weights,
    "qwen3_5_text": qwen35_gguf_weights,
    "qwen4_exp": qwen4exp_gguf_weights,
    **LEGACY_WEIGHT_TRANSFORMS,
}
