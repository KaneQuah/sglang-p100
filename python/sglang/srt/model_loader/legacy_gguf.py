"""Llama, Mistral, Mixtral, Qwen2-MoE, Gemma 1-3 and GPT-OSS GGUF -> SGLang weights.

llama.cpp's converters change some tensors, so loading a GGUF undoes each change:

* Llama family: the rows of ``q_proj`` / ``k_proj`` are regrouped from two rotary
  halves per head to interleaved pairs (``LlamaModel.permute``). A quantized
  tensor is a list of packed output rows, so moving rows back is lossless.
* Gemma: every RMSNorm weight is stored as ``w + 1``.
* GPT-OSS: MXFP4 experts are re-blocked. No GGUF kernel here reads MXFP4, so they
  become Q8_0, which holds the same values exactly (see ``mxfp4_to_q8_0``).

Models that build an unquantized embedding or LM head get those tables dequantized.
"""

from __future__ import annotations

from typing import Callable, Dict, FrozenSet, Iterable, Iterator, Tuple

import torch
from transformers import PretrainedConfig

from sglang.srt.model_loader.qwen35_gguf import _dequantize_dense

Weights = Iterable[Tuple[str, torch.Tensor]]

_EMBED = "model.embed_tokens"
_HEAD = "lm_head"
_ROUTERS = (".gate", ".router", ".shared_expert_gate")
_MXFP4 = 39
_Q8_0 = 8

_GLOBAL_TENSORS = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

_ATTENTION = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
}

_MIXTRAL_LAYER_TENSORS = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    **{f"{gguf}.weight": f"{hf}.weight" for gguf, hf in _ATTENTION.items()},
    "ffn_gate_inp.weight": "block_sparse_moe.gate.weight",
}
# Mixtral names its expert matrices w1 (gate), w2 (down) and w3 (up).
_MIXTRAL_EXPERT = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}

_GPT_OSS_LAYER_TENSORS = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    **{
        f"{gguf}.{kind}": f"{hf}.{kind}"
        for gguf, hf in _ATTENTION.items()
        for kind in ("weight", "bias")
    },
    "attn_sinks.weight": "self_attn.sinks",
    "ffn_gate_inp.weight": "mlp.router.weight",
    "ffn_gate_inp.bias": "mlp.router.bias",
    "ffn_gate_exps.bias": "mlp.experts.gate_proj_bias",
    "ffn_up_exps.bias": "mlp.experts.up_proj_bias",
    "ffn_down_exps.bias": "mlp.experts.down_proj_bias",
}


def _build_name_map(
    config: PretrainedConfig, layer_tensors: Dict[str, str]
) -> Dict[str, str]:
    name_map = dict(_GLOBAL_TENSORS)
    for layer in range(config.num_hidden_layers):
        for gguf, hf in layer_tensors.items():
            name_map[f"blk.{layer}.{gguf}"] = f"model.layers.{layer}.{hf}"
    return name_map


def build_mixtral_name_map(config: PretrainedConfig) -> Dict[str, str]:
    name_map = _build_name_map(config, _MIXTRAL_LAYER_TENSORS)
    # Files older than llama.cpp's packed ``ffn_*_exps`` hold one tensor per expert.
    for layer in range(config.num_hidden_layers):
        for expert in range(config.num_local_experts):
            for proj, hf in _MIXTRAL_EXPERT.items():
                gguf = f"blk.{layer}.ffn_{proj.removesuffix('_proj')}.{expert}.weight"
                name_map[gguf] = (
                    f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{hf}.weight"
                )
    return name_map


def build_gpt_oss_name_map(config: PretrainedConfig) -> Dict[str, str]:
    return _build_name_map(config, _GPT_OSS_LAYER_TENSORS)


def _dense(
    weights: Weights, modules: FrozenSet[str]
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Dequantize the given modules and the MoE routers, which SGLang builds
    without a quant method."""
    qtypes: Dict[str, int] = {}
    for name, t in weights:
        module, _, suffix = name.rpartition(".")
        if module not in modules and not module.endswith(_ROUTERS):
            yield name, t
        elif suffix == "qweight_type":
            qtypes[module] = int(t)
        elif suffix == "qweight":
            if not t.is_floating_point():  # F16 / BF16 rows are already plain values
                t = _dequantize_dense(t, qtypes[module])
            yield f"{module}.weight", t
        else:
            yield name, t


def _unpermute(t: torch.Tensor, n_head: int) -> torch.Tensor:
    """Inverse of llama.cpp's ``permute`` on the output rows of a weight or bias."""
    rows = t.shape[0]
    return t.reshape(n_head, rows // n_head // 2, 2, -1).swapaxes(1, 2).reshape(t.shape)


def _llama_rows(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    n_head = config.num_attention_heads
    heads = {
        "q_proj": n_head,
        "k_proj": getattr(config, "num_key_value_heads", None) or n_head,
    }
    for name, t in weights:
        module, _, suffix = name.rpartition(".")
        n = heads.get(module.rpartition(".")[2])
        if n is not None and suffix != "qweight_type":
            t = _unpermute(t, n)
        yield name, t


def llama_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    return _llama_rows(config, weights)


def llama_dense_embed_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Llama rows for models whose ``embed_tokens`` takes no quant config."""
    return _llama_rows(config, _dense(weights, frozenset({_EMBED})))


def mixtral_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    for name, t in _llama_rows(config, _dense(weights, frozenset({_EMBED, _HEAD}))):
        if ".mlp.experts." in name:
            prefix, expert, proj, suffix = name.rsplit(".", 3)
            prefix = prefix.replace(".mlp.experts", ".block_sparse_moe.experts")
            name = f"{prefix}.{expert}.{_MIXTRAL_EXPERT[proj]}.{suffix}"
        yield name, t


def qwen2_moe_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    return _dense(weights, frozenset())


def gemma_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    for name, t in _dense(weights, frozenset({_EMBED})):
        if name.endswith("norm.weight"):
            t = t.float() - 1.0
        elif name == f"{_EMBED}.weight" and t.shape[0] < config.vocab_size:
            # The converter drops rows past the tokenizer's last token (Gemma 3 has 64).
            t = torch.cat([t, t.new_zeros(config.vocab_size - t.shape[0], t.shape[1])])
        yield name, t


def mxfp4_to_q8_0(packed: torch.Tensor) -> torch.Tensor:
    """MXFP4 blocks (exponent byte, 16 nibble bytes) -> Q8_0 blocks (fp16 scale, 32 int8).

    An E2M1 value is an integer in [-12, 12] times 2^(exponent - 128), so int8 codes
    and a power-of-two scale hold it exactly wherever fp16 reaches the scale: block
    exponents 104 to 143. Smaller blocks (all values under 7.2e-7) round to that grid.
    """
    rows = packed.shape[0]
    blocks = packed.reshape(rows, -1, 17)
    exponent = blocks[..., 0].to(torch.int32) - 128
    if exponent.numel() and int(exponent.max()) > 15:
        raise ValueError("MXFP4 block scale is too large for a Q8_0 fp16 scale")
    nibbles = torch.cat([blocks[..., 1:] & 0x0F, blocks[..., 1:] >> 4], dim=-1)
    values = torch.tensor(
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
        dtype=torch.int8,
        device=packed.device,
    )
    codes = values[nibbles.to(torch.int32)]
    if exponent.numel() and int(exponent.min()) < -24:
        shift = (-24 - exponent).clamp_min(0).unsqueeze(-1)
        codes = torch.round(torch.ldexp(codes.float(), -shift)).to(torch.int8)
        exponent = exponent.clamp_min(-24)
    scale = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)
    scale = scale.to(torch.float16).unsqueeze(-1).contiguous().view(torch.uint8)
    return torch.cat([scale, codes.view(torch.uint8)], dim=-1).reshape(rows, -1)


def gpt_oss_gguf_weights(
    config: PretrainedConfig, weights: Weights
) -> Iterator[Tuple[str, torch.Tensor]]:
    mxfp4 = set()
    for name, t in _dense(weights, frozenset({_EMBED, _HEAD})):
        module, _, suffix = name.rpartition(".")
        if suffix == "qweight_type" and int(t) == _MXFP4:
            mxfp4.add(module)
            t = torch.tensor(_Q8_0)
        elif suffix == "qweight" and module in mxfp4:
            t = mxfp4_to_q8_0(t)
        yield name, t


LEGACY_NAME_MAP_BUILDERS: Dict[str, Callable[[PretrainedConfig], Dict[str, str]]] = {
    "mixtral": build_mixtral_name_map,
    "gpt_oss": build_gpt_oss_name_map,
}

LEGACY_WEIGHT_TRANSFORMS: Dict[
    str, Callable[[PretrainedConfig, Weights], Iterator[Tuple[str, torch.Tensor]]]
] = {
    "llama": llama_gguf_weights,
    "mistral": llama_gguf_weights,
    "granite": llama_dense_embed_gguf_weights,
    "mixtral": mixtral_gguf_weights,
    "qwen2_moe": qwen2_moe_gguf_weights,
    "gemma": gemma_gguf_weights,
    "gemma2": gemma_gguf_weights,
    "gemma3_text": gemma_gguf_weights,
    "gpt_oss": gpt_oss_gguf_weights,
}
