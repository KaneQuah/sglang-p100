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
"""NemoChonk (Mistral 5 Nano), read from a llama.cpp GGUF.

The architecture is Nemotron Shortcut's (GDP mixers, sparse MQA, a wide
residual and a latent shortcut MoE) with these differences:

* a mixer is followed by nothing, a dense MLP or the MoE (``ffn_types``);
* the router bias is added to the sigmoid scores, not to the logits;
* the sparse-attention indexer has several weighted, rectified query heads and
  LayerNorms on both of its inputs;
* the GDP log decay is not clamped.

llama.cpp's converter stores the wide-residual factors after their sigmoids, so
they are plain weights here.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, List, Optional

import torch
from transformers import PixtralVisionConfig
from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.linear_attn_model_registry import (
    LinearAttnModelSpec,
    register_linear_attn_model,
)
from sglang.srt.configs.mamba_utils import Mamba2CacheParams
from sglang.srt.configs.nemotron_shortcut import NemotronShortcutLayout
from sglang.srt.environ import envs

MODEL_TYPE = "nemochonk"
ARCH = "NemoChonkForCausalLM"
VISION_ARCH = "NemoChonkForConditionalGeneration"
MTP_ARCH = "NemoChonkForCausalLMMTP"
_IMAGE_TOKEN = "[IMG]"
_GGUF_ARCH = "nemochonk"

# Constants of the architecture that the GGUF does not carry; llama.cpp
# hard-codes the same values.
_NUM_HOUSEHOLDER = 3
_ACTIVATION_CLAMP = 16.0


class NemoChonkConfig(PretrainedConfig):
    model_type = MODEL_TYPE

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 3072,
        layer_types: Optional[List[str]] = None,
        ffn_types: Optional[List[str]] = None,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        index_num_heads: int = 4,
        index_head_dim: int = 128,
        index_topk: int = 2048,
        gdp_num_heads: int = 24,
        gdp_head_dim: int = 64,
        gdp_key_head_dim: int = 128,
        gdp_num_householder: int = _NUM_HOUSEHOLDER,
        gdp_conv_kernel: int = 4,
        intermediate_size: int = 12288,
        n_routed_experts: int = 512,
        num_experts_per_tok: int = 10,
        moe_intermediate_size: int = 4096,
        moe_shared_expert_intermediate_size: int = 4096,
        moe_latent_size: int = 768,
        routed_scaling_factor: float = 3.16,
        norm_topk_prob: bool = True,
        wide_residual_num_streams: int = 3,
        activation_clamp_value: float = _ACTIVATION_CLAMP,
        rms_norm_eps: float = 1e-5,
        layer_norm_eps: float = 1e-6,
        max_position_embeddings: int = 1048576,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.layer_types = list(layer_types or [])
        self.ffn_types = list(ffn_types or [])
        self.num_hidden_layers = len(self.layer_types)
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.index_num_heads = index_num_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.gdp_num_heads = gdp_num_heads
        self.gdp_num_groups = gdp_num_heads
        self.gdp_head_dim = gdp_head_dim
        self.gdp_key_head_dim = gdp_key_head_dim
        self.gdp_num_householder = gdp_num_householder
        self.gdp_conv_kernel = gdp_conv_kernel
        self.intermediate_size = intermediate_size
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob
        self.wide_residual_num_streams = wide_residual_num_streams
        self.activation_clamp_value = activation_clamp_value
        self.rms_norm_eps = rms_norm_eps
        self.layer_norm_eps = layer_norm_eps
        self.max_position_embeddings = max_position_embeddings
        kwargs.pop("num_hidden_layers", None)
        kwargs.pop("gdp_num_groups", None)
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        if len(self.ffn_types) != len(self.layer_types):
            raise ValueError(
                f"NemoChonk has {len(self.layer_types)} mixers but "
                f"{len(self.ffn_types)} FFN entries."
            )

    @classmethod
    def from_gguf(cls, gguf_path: str) -> NemoChonkConfig:
        import gguf

        reader = gguf.GGUFReader(gguf_path)
        config = cls(**config_kwargs_from_metadata(_metadata(reader)))
        config.add_vision(gguf_path, reader)
        return config

    def add_vision(self, gguf_path: str, reader: Any) -> None:
        """Describe the vision tower in the mmproj file next to the model, if any."""
        from sglang.srt.model_loader.mmproj_gguf import (
            PIXTRAL,
            find_mmproj,
            mmproj_vision_config,
        )

        mmproj = find_mmproj(gguf_path)
        if mmproj is None:
            return
        vision = PixtralVisionConfig(**mmproj_vision_config(mmproj, PIXTRAL))
        if vision.projection_dim != self.hidden_size:
            raise ValueError(
                f"{mmproj} projects images to {vision.projection_dim} features, "
                f"but the model takes {self.hidden_size}."
            )
        self.vision_config = vision
        self.architectures = [VISION_ARCH]
        tokens = reader.fields["tokenizer.ggml.tokens"]
        self.image_token_index = tokens.contents().index(_IMAGE_TOKEN)


def _metadata(reader: Any) -> dict[str, Any]:
    """The reader's fields, with the vocabulary reduced to its size."""
    tokens = "tokenizer.ggml.tokens"
    meta = {
        key: field.contents()
        for key, field in reader.fields.items()
        if not key.startswith("tokenizer.") or key.endswith("_token_id")
    }
    meta["vocab_size"] = len(reader.fields[tokens].data)
    return meta


def config_kwargs_from_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    def key(name: str, *default):
        full = f"{_GGUF_ARCH}.{name}"
        if full not in meta and default:
            return default[0]
        return meta[full]

    num_layers = key("block_count") - key("nextn_predict_layers", 0)

    def per_layer(name: str) -> list[int]:
        value = key(name, 0)
        values = value if isinstance(value, list) else [value] * num_layers
        return [int(v) for v in values[:num_layers]]

    kv_heads = per_layer("attention.head_count_kv")
    dense = per_layer("feed_forward_length")
    expert = per_layer("expert_feed_forward_length")
    heads = key("ssm.time_step_rank")

    unsupported = {}
    if key("router_bias_space") != "score":
        unsupported["router_bias_space"] = key("router_bias_space")
    if key("ssm.group_count") != heads:
        unsupported["ssm.group_count"] = key("ssm.group_count")
    if key("expert_shared_count") != 1:
        unsupported["expert_shared_count"] = key("expert_shared_count")
    if key("ssm.decay_min", None) is not None:
        unsupported["ssm.decay_min"] = key("ssm.decay_min")
    if set(kv_heads) - {0, 1}:
        unsupported["attention.head_count_kv"] = kv_heads
    if any(d and e for d, e in zip(dense, expert)):
        unsupported["feed_forward_length"] = dense
    if len(set(expert) - {0}) > 1 or len(set(dense) - {0}) > 1:
        unsupported["expert_feed_forward_length"] = expert
    if unsupported:
        raise ValueError(f"Unsupported NemoChonk GGUF settings: {unsupported}")

    head_count = per_layer("attention.head_count")
    expert_size = max(expert)
    return dict(
        architectures=[ARCH],
        dtype="float16",
        vocab_size=meta["vocab_size"],
        hidden_size=key("embedding_length"),
        layer_types=["full_attention" if n else "linear_attention" for n in kv_heads],
        ffn_types=[
            "moe" if e else "mlp" if d else "none" for d, e in zip(dense, expert)
        ],
        num_attention_heads=max(head_count),
        num_key_value_heads=1,
        head_dim=key("attention.key_length"),
        index_num_heads=key("attention.indexer.head_count"),
        index_head_dim=key("attention.indexer.key_length"),
        index_topk=key("attention.indexer.top_k"),
        gdp_num_heads=heads,
        gdp_head_dim=key("ssm.inner_size") // heads,
        gdp_key_head_dim=key("ssm.state_size"),
        gdp_conv_kernel=key("ssm.conv_kernel"),
        intermediate_size=max(dense),
        n_routed_experts=key("expert_count"),
        num_experts_per_tok=max(per_layer("expert_used_count")),
        moe_intermediate_size=expert_size,
        moe_shared_expert_intermediate_size=expert_size,
        moe_latent_size=key("moe_latent_size"),
        routed_scaling_factor=key("expert_weights_scale"),
        norm_topk_prob=key("expert_weights_norm"),
        wide_residual_num_streams=key("hyper_connection.count"),
        rms_norm_eps=key("attention.layer_norm_rms_epsilon"),
        layer_norm_eps=key("attention.layer_norm_epsilon"),
        max_position_embeddings=key("context_length"),
        bos_token_id=meta.get("tokenizer.ggml.bos_token_id"),
        eos_token_id=meta.get("tokenizer.ggml.eos_token_id"),
        pad_token_id=meta.get("tokenizer.ggml.padding_token_id"),
    )


def mtp_draft_config(config: NemoChonkConfig) -> NemoChonkConfig:
    """The config of the draft built from the block after the trunk's layers. A copy: the
    target may share ``config``."""
    config = copy.deepcopy(config)
    config.architectures = [MTP_ARCH]
    config.num_nextn_predict_layers = 1
    return config


class NemoChonkLayout(NemotronShortcutLayout):
    """Nemotron Shortcut's state shapes over NemoChonk's layer types."""

    def __init__(self, config: NemoChonkConfig):
        self.text_config = config
        self.linear_layer_ids = [
            i for i, t in enumerate(config.layer_types) if t == "linear_attention"
        ]
        self.full_attention_layer_ids = [
            i for i, t in enumerate(config.layer_types) if t == "full_attention"
        ]

    @property
    def mamba2_cache_params(self) -> Mamba2CacheParams:
        """The conv windows hold raw projections. Pascal runs in FP16 only: BF16 windows would round them,
        and the merged decode step (srt/pascal/merged_steps.py) reads FP16."""
        from sglang.srt.pascal import is_pascal

        params = super().mamba2_cache_params
        if not is_pascal() or envs.SGLANG_MAMBA_CONV_DTYPE.is_set():
            return params
        return replace(params, dtype=replace(params.dtype, conv=torch.float16))


register_linear_attn_model(
    LinearAttnModelSpec(
        config_class=NemoChonkConfig,
        config_view=NemoChonkLayout,
        backend_class_name=(
            "sglang.srt.layers.attention.linear.gdp_triton_backend.TritonGDPAttnBackend"
        ),
        arch_names=[ARCH, VISION_ARCH, MTP_ARCH],
        uses_mamba_radix_cache=True,
        support_mamba_cache=True,
        support_mamba_cache_extra_buffer=True,
        full_attn_backend_factory_name=(
            "sglang.srt.layers.attention.sdsa_triton_backend.create_triton_sdsa_backend"
        ),
    )
)
