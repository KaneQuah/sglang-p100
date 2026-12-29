"""Gemma 4 GGUF -> SGLang config fields and weights (text model, every size).

What llama.cpp's converter does differently from the original checkpoint:

* The gate and up rows of all experts are packed as ``ffn_gate_up_exps``
  (gate rows first); SGLang loads one tensor per expert and projection.
* ``router.scale`` and ``router.per_expert_scale`` become the ``.scale`` tensors
  of ``ffn_gate_inp`` and ``ffn_down_exps``.
* Layers that reuse another layer's KV cache may come without K/V projections.
  SGLang builds them, never reads their output, and gets zeros here.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Iterator, Tuple

import torch
from gguf import GGMLQuantizationType
from transformers import PretrainedConfig

Weights = Iterable[Tuple[str, torch.Tensor]]

_GLOBAL_TENSORS = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
    "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
    "per_layer_model_proj.weight": "model.per_layer_model_projection.weight",
    "per_layer_proj_norm.weight": "model.per_layer_projection_norm.weight",
}

_LAYER_TENSORS = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "layer_output_scale.weight": "layer_scalar",
    # per-layer embeddings (E2B, E4B)
    "inp_gate.weight": "per_layer_input_gate.weight",
    "proj.weight": "per_layer_projection.weight",
    "post_norm.weight": "post_per_layer_input_norm.weight",
    # experts (26B A4B)
    "ffn_gate_inp.weight": "router.proj.weight",
    "ffn_gate_inp.scale": "router.scale",
    "ffn_down_exps.scale": "router.per_expert_scale",
    "ffn_gate_up_exps.weight": "moe.experts.gate_up_proj.weight",
    "pre_ffw_norm_2.weight": "pre_feedforward_layernorm_2.weight",
    "post_ffw_norm_1.weight": "post_feedforward_layernorm_1.weight",
    "post_ffw_norm_2.weight": "post_feedforward_layernorm_2.weight",
}

_KV_PROJ = re.compile(r"model\.layers\.(\d+)\.self_attn\.([qkv])_proj\.(\w+)$")


def build_gemma4_name_map(config: PretrainedConfig) -> Dict[str, str]:
    name_map = dict(_GLOBAL_TENSORS)
    for layer in range(config.num_hidden_layers):
        for gguf, hf in _LAYER_TENSORS.items():
            name_map[f"blk.{layer}.{gguf}"] = f"model.layers.{layer}.{hf}"
    return name_map


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    # The converter drops the rows past the tokenizer's last token.
    if t.shape[0] >= rows:
        return t
    return torch.cat([t, t.new_zeros(rows - t.shape[0], *t.shape[1:])])


def gemma4_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    first_shared = config.num_hidden_layers - config.num_kv_shared_layers
    shared_kv = {}  # layer -> {projection: (qtype or None, bytes or values a row)}
    qtypes = {}
    for name, t in weights:
        if ".mlp.experts." in name:
            yield name.replace(".mlp.experts.", ".moe.experts."), t
            continue
        if name.endswith(".weight") and t.dim() == 2:
            # The converter keeps the router in F32, which the iterator names like
            # an unquantized checkpoint; the quantized linears hold a qweight.
            name = name[: -len("weight")] + "qweight"
            qtype = torch.tensor(GGMLQuantizationType.F32)
            if match := _KV_PROJ.match(name):
                qtypes[int(match[1]), match[2]] = qtype
            yield f"{name}_type", qtype
        prefix, packed, suffix = name.partition(".experts.gate_up_proj.")
        if packed:
            if suffix == "qweight_type":
                for expert in range(config.num_experts):
                    for proj in ("gate_proj", "up_proj"):
                        yield f"{prefix}.experts.{expert}.{proj}.{suffix}", t
                continue
            for expert, rows in enumerate(t):
                gate, up = rows.chunk(2)
                yield f"{prefix}.experts.{expert}.gate_proj.{suffix}", gate
                yield f"{prefix}.experts.{expert}.up_proj.{suffix}", up
            continue
        match = _KV_PROJ.match(name)
        if match and int(match[1]) >= first_shared:
            layer, proj, suffix = int(match[1]), match[2], match[3]
            if suffix == "qweight_type":
                qtypes[layer, proj] = t
            else:
                shared_kv.setdefault(layer, {})[proj] = (suffix, t[:0])
        elif name.startswith("model.embed_tokens.") and t.dim() == 2:
            t = _pad_rows(t, config.vocab_size)
        elif name.startswith("model.embed_tokens_per_layer.") and t.dim() == 2:
            t = _pad_rows(t, config.vocab_size_per_layer_input)
        yield name, t

    for layer, projections in shared_kv.items():
        if "q" not in projections:
            continue
        suffix, like = projections["q"]
        full = config.layer_types[layer] == "full_attention"
        # get_config() keeps the full-attention shape on the base attributes.
        heads = getattr(
            config, "num_key_value_heads" if full else "swa_num_key_value_heads"
        )
        head_dim = getattr(config, "head_dim" if full else "swa_head_dim")
        for proj in {"k", "v"} - projections.keys():
            module = f"model.layers.{layer}.self_attn.{proj}_proj"
            if (layer, "q") in qtypes:
                yield f"{module}.qweight_type", qtypes[layer, "q"]
            yield f"{module}.{suffix}", like.new_zeros(heads * head_dim, like.shape[1])


def build_gemma4_mm_name_map(config: PretrainedConfig) -> Dict[str, str]:
    """For the model with its vision tower. The names are the text model's until
    ``gemma4_mm_gguf_weights`` has read them."""
    return build_gemma4_name_map(config.text_config)


def gemma4_mm_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    for name, t in gemma4_gguf_weights(config.text_config, weights):
        yield re.sub(r"^model\.", "model.language_model.", name), t


def gemma4_gguf_config_kwargs(gguf_path: str) -> Dict[str, Any]:
    """The Gemma4TextConfig fields a GGUF states and transformers' reader drops.

    That reader keeps the defaults of an E4B for the layer pattern, the per-layer
    embeddings, the sliding-window head shape and the experts.
    """
    from sglang.srt.utils.gguf_reader import FastGGUFReader

    from sglang.srt.model_loader.weight_utils import _gguf_split_files

    fields = {}
    tensors = {}
    for path in _gguf_split_files(gguf_path):
        reader = FastGGUFReader(path)
        fields = {**reader.fields, **fields}
        tensors.update((t.name, t) for t in reader.tensors)

    def value(key):
        field = fields.get(f"gemma4.{key}")
        return None if field is None else field.contents()

    out = {
        "num_kv_shared_layers": value("attention.shared_kv_layers"),
        "final_logit_softcapping": value("final_logit_softcapping"),
        "hidden_size_per_layer_input": value("embedding_length_per_layer_input"),
        "global_head_dim": value("attention.key_length"),
        "head_dim": value("attention.key_length_swa"),
    }
    for key, name in (
        ("vocab_size", "token_embd.weight"),
        ("vocab_size_per_layer_input", "per_layer_token_embd.weight"),
    ):
        if name in tensors:
            out[key] = int(tensors[name].shape[1])

    layer_types = None
    pattern = value("attention.sliding_window_pattern")
    if isinstance(pattern, list):
        layer_types = [
            "sliding_attention" if sliding else "full_attention" for sliding in pattern
        ]
        out["layer_types"] = layer_types
        full = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
        # Full-attention layers without V projections reuse K for V.
        out["attention_k_eq_v"] = any(
            f"blk.{i}.attn_k.weight" in tensors for i in full
        ) and not any(f"blk.{i}.attn_v.weight" in tensors for i in full)

    kv_heads = value("attention.head_count_kv")
    if isinstance(kv_heads, list) and layer_types is not None:
        for kind, key in (
            ("sliding_attention", "num_key_value_heads"),
            ("full_attention", "num_global_key_value_heads"),
        ):
            counts = {n for n, k in zip(kv_heads, layer_types) if k == kind}
            if len(counts) > 1:
                raise ValueError(f"Gemma 4 GGUF: {kind} layers differ in KV heads")
            if counts:
                out[key] = counts.pop()

    ffn = value("feed_forward_length")
    if isinstance(ffn, list):  # KV-sharing layers have a double-wide MLP (E2B)
        out["intermediate_size"] = ffn[0]
        out["use_double_wide_mlp"] = ffn[-1] != ffn[0]

    theta = {
        "full_attention": value("rope.freq_base"),
        "sliding_attention": value("rope.freq_base_swa"),
    }
    if None not in theta.values():
        out["rope_parameters"] = {
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": theta["sliding_attention"],
            },
            # The converter refuses any other scaling here, and its rope_freqs
            # tensor leaves a quarter of the head rotated.
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": theta["full_attention"],
            },
        }

    if value("expert_count"):
        out.update(
            enable_moe_block=True,
            num_experts=value("expert_count"),
            top_k_experts=value("expert_used_count"),
            moe_intermediate_size=value("expert_feed_forward_length"),
        )
    return {key: v for key, v in out.items() if v is not None}
