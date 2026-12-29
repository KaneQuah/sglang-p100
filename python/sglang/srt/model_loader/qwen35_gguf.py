"""Qwen3.5 / Qwen3.6 / Qwen3.8 (llama.cpp arch ``qwen35``) GGUF -> SGLang weights.

llama.cpp's converter (``conversion/qwen.py``: Qwen3NextModel,
_LinearAttentionVReorderBase, Qwen3_5TextModel) changes these tensors, so
loading a GGUF undoes each change:

* ``A_log`` is stored as ``ssm_a = -exp(A_log)``.
* Gemma-style RMSNorm weights (every ``*norm.weight`` except the gated GDN
  ``linear_attn.norm``) are stored as ``w + 1``.
* ``conv1d`` is squeezed to [channels, kernel].
* When ``num_v_heads != num_k_heads`` the GDN value heads are moved from grouped
  order (by K head) to tiled order, in the V rows of in_proj_qkv, the rows of
  in_proj_z / in_proj_a / in_proj_b, A_log, dt_bias, the V channels of conv1d and
  the input columns of out_proj.
* Newer files merge in_proj_qkv + in_proj_z (``attn_qkv_gate``) and
  in_proj_b + in_proj_a (``ssm_beta_alpha``) along the output rows.

Quantized tensors arrive as packed uint8 rows ([out_rows, bytes]); row
permutations work on them directly, column permutations move whole quant blocks.
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, Tuple

import torch
from transformers import PretrainedConfig

_LAYER_TENSORS_COMMON = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

_LAYER_TENSORS_ATTN = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
}

# Merged GGUF tensors map to pseudo names that _split_merged() splits.
_QKV_GATE = "linear_attn.in_proj_qkv_z__gguf.weight"
_BETA_ALPHA = "linear_attn.in_proj_b_a__gguf.weight"

_LAYER_TENSORS_GDN = {
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "attn_qkv_gate.weight": _QKV_GATE,
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta_alpha.weight": _BETA_ALPHA,
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
}

_GLOBAL_TENSORS = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}


def _layer_types(config: PretrainedConfig) -> list:
    lt = getattr(config, "layer_types", None)
    if lt:
        return list(lt)
    interval = getattr(config, "full_attention_interval", 4)
    return [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(config.num_hidden_layers)
    ]


def build_qwen35_name_map(config: PretrainedConfig) -> Dict[str, str]:
    name_map = dict(_GLOBAL_TENSORS)
    for i, kind in enumerate(_layer_types(config)):
        per_layer = dict(_LAYER_TENSORS_COMMON)
        per_layer.update(_LAYER_TENSORS_ATTN if kind == "full_attention" else _LAYER_TENSORS_GDN)
        for g, h in per_layer.items():
            name_map[f"blk.{i}.{g}"] = f"model.layers.{i}.{h}"
    # MTP (blk.{num_hidden_layers}.nextn.*) is not mapped: skipped.
    return name_map


# --------------------------------------------------------------- transforms


def _untile(t: torch.Tensor, dim: int, num_k: int, v_per_k: int, head_dim: int) -> torch.Tensor:
    """Inverse of llama.cpp _reorder_v_heads: tiled [R, K, D] -> grouped [K, R, D]."""
    shape = list(t.shape)
    dim = dim % len(shape)
    new_shape = shape[:dim] + [v_per_k, num_k, head_dim] + shape[dim + 1 :]
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.reshape(new_shape).permute(*perm).contiguous().reshape(shape)


def _untile_quant_cols(
    q: torch.Tensor, qtype: int, num_k: int, v_per_k: int, head_dim: int
) -> torch.Tensor:
    """Column (input-dim) un-reorder of packed GGUF rows, moving whole blocks."""
    import gguf

    block, type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qtype)]
    if head_dim % block != 0:
        raise ValueError(
            f"cannot un-reorder {gguf.GGMLQuantizationType(qtype).name} columns: "
            f"head dim {head_dim} is not a multiple of its block size {block}"
        )
    head_bytes = head_dim // block * type_size
    rows = q.shape[0]
    assert q.shape[1] == num_k * v_per_k * head_bytes, (q.shape, num_k, v_per_k, head_bytes)
    return _untile(q, 1, num_k, v_per_k, head_bytes).reshape(rows, -1)


def _dequantize_dense(packed: torch.Tensor, qtype: int) -> torch.Tensor:
    """Packed GGUF rows -> fp16 [rows, cols] (on the current GPU when there is one)."""
    import gguf

    qt = gguf.GGMLQuantizationType(qtype)
    block, type_size = gguf.GGML_QUANT_SIZES[qt]
    rows = packed.shape[0]
    cols = packed.shape[1] // type_size * block
    if torch.cuda.is_available():
        from sgl_kernel.quantization import ggml_dequantize

        out = torch.empty((rows, cols), dtype=torch.float16, device="cuda")
        step = 16384
        for r in range(0, rows, step):
            chunk = packed[r : r + step].cuda()
            out[r : r + step] = ggml_dequantize(chunk, qtype, chunk.shape[0], cols, torch.float16)
        return out
    return torch.from_numpy(gguf.quants.dequantize(packed.numpy(), qt)).to(torch.float16)


def _is_gemma_norm(name: str) -> bool:
    return name.endswith(
        (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "q_norm.weight",
            "k_norm.weight",
        )
    ) or name == "model.norm.weight"


def qwen35_gguf_weights(
    config: PretrainedConfig, weights: Iterable[Tuple[str, torch.Tensor]]
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Apply the inverse llama.cpp transforms to (hf_name, tensor) pairs.

    ``gguf_quant_weights_iterator`` first yields every ``*.qweight_type`` (a
    scalar), then the tensors; quantized tensors are named ``*.qweight``.
    """
    num_k = getattr(config, "linear_num_key_heads", 0)
    num_v = getattr(config, "linear_num_value_heads", 0)
    dk = getattr(config, "linear_key_head_dim", 0)
    dv = getattr(config, "linear_value_head_dim", 0)
    reorder = num_k > 0 and num_v > 0 and num_k != num_v
    r = num_v // num_k if reorder else 1
    qkv_rows = 2 * num_k * dk + num_v * dv
    qtypes: Dict[str, int] = {}

    for name, t in weights:
        if name == "model.embed_tokens.qweight_type":
            qtypes["model.embed_tokens"] = int(t)
            continue  # Qwen3.5 builds embed_tokens unquantized: dequantize below
        if name == "model.embed_tokens.qweight":
            yield "model.embed_tokens.weight", _dequantize_dense(t, qtypes["model.embed_tokens"])
            continue
        if name.endswith(".qweight_type"):
            base = name[: -len(".qweight_type")]
            qtypes[base] = int(t)
            if base.endswith(_QKV_GATE[: -len(".weight")]):
                stem = base[: -len("in_proj_qkv_z__gguf")]
                yield stem + "in_proj_qkv.qweight_type", t
                yield stem + "in_proj_z.qweight_type", t
            elif base.endswith(_BETA_ALPHA[: -len(".weight")]):
                stem = base[: -len("in_proj_b_a__gguf")]
                yield stem + "in_proj_b.qweight_type", t
                yield stem + "in_proj_a.qweight_type", t
            else:
                yield name, t
            continue

        quantized = name.endswith(".qweight")
        base = name[: -len(".qweight")] if quantized else name[: -len(".weight")] if name.endswith(".weight") else name
        suffix = name[len(base) :]

        # merged rows -> two tensors
        if base.endswith("in_proj_qkv_z__gguf"):
            stem = base[: -len("in_proj_qkv_z__gguf")]
            pieces = [("in_proj_qkv", t[:qkv_rows]), ("in_proj_z", t[qkv_rows:])]
        elif base.endswith("in_proj_b_a__gguf"):
            stem = base[: -len("in_proj_b_a__gguf")]
            pieces = [("in_proj_b", t[:num_v]), ("in_proj_a", t[num_v:])]
        else:
            stem, pieces = None, [(None, t)]

        for sub, x in pieces:
            n = f"{stem}{sub}{suffix}" if stem is not None else name
            if not quantized and x.dtype.is_floating_point:
                x = x.float() if x.dtype != torch.float32 else x
            if reorder and ".linear_attn." in n:
                if ".in_proj_qkv." in n:
                    qk = 2 * num_k * dk
                    x = torch.cat([x[:qk], _untile(x[qk:], 0, num_k, r, dv)], dim=0)
                elif ".in_proj_z." in n:
                    x = _untile(x, 0, num_k, r, dv)
                elif ".in_proj_a." in n or ".in_proj_b." in n:
                    x = _untile(x, 0, num_k, r, 1)
                elif n.endswith(".A_log") or n.endswith(".dt_bias"):
                    x = _untile(x.reshape(-1, 1), 0, num_k, r, 1).reshape(-1)
                elif ".conv1d." in n:
                    x = x.reshape(x.shape[0], -1)
                    qk = 2 * num_k * dk
                    x = torch.cat([x[:qk], _untile(x[qk:], 0, num_k, r, dv)], dim=0)
                elif ".out_proj." in n:
                    if quantized:
                        x = _untile_quant_cols(x, qtypes[base], num_k, r, dv)
                    else:
                        x = _untile(x, 1, num_k, r, dv)
            if n.endswith(".A_log"):
                x = torch.log(-x)
            elif n.endswith(".conv1d.weight"):
                x = x.reshape(x.shape[0], 1, -1)
            elif not quantized and _is_gemma_norm(n):
                x = x - 1.0
            yield n, x


# ------------------------------------------------------------------- config


def build_qwen35_text_config(gguf_path: str) -> dict:
    """HF ``qwen3_5_text`` config dict from GGUF metadata (for a sidecar config.json)."""
    from sglang.srt.utils.gguf_reader import FastGGUFReader

    r = FastGGUFReader(gguf_path)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    if arch != "qwen35":
        raise ValueError(f"{gguf_path}: arch {arch!r}, expected 'qwen35'")

    def f(key, default=None):
        fld = r.fields.get(f"{arch}.{key}") or r.fields.get(key)
        if fld is None:
            return default
        vals = [fld.parts[i].tolist() for i in fld.data]
        vals = [v[0] if isinstance(v, list) and len(v) == 1 else v for v in vals]
        return vals[0] if len(vals) == 1 else vals

    n_layers = f("block_count") - (f("nextn_predict_layers", 0) or 0)
    head_dim = f("attention.key_length")
    rope_dim = f("rope.dimension_count")
    sections = [s for s in (f("rope.dimension_sections") or [11, 11, 10, 0]) if s][:3]
    interval = f("full_attention_interval", 4)
    vocab = len(r.fields["tokenizer.ggml.tokens"].data)
    eos = f("tokenizer.ggml.eos_token_id")
    tensor_names = {t.name for t in r.tensors}
    cfg = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "dtype": "float16",
        "attention_bias": False,
        "attn_output_gate": True,
        "hidden_act": "silu",
        "hidden_size": f("embedding_length"),
        "intermediate_size": f("feed_forward_length"),
        "num_hidden_layers": n_layers,
        "num_attention_heads": f("attention.head_count"),
        "num_key_value_heads": f("attention.head_count_kv"),
        "head_dim": head_dim,
        "rms_norm_eps": f("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": f("context_length"),
        "full_attention_interval": interval,
        "layer_types": [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(n_layers)
        ],
        "linear_conv_kernel_dim": f("ssm.conv_kernel"),
        "linear_num_key_heads": f("ssm.group_count"),
        "linear_num_value_heads": f("ssm.time_step_rank"),
        "linear_key_head_dim": f("ssm.state_size"),
        "linear_value_head_dim": f("ssm.inner_size") // f("ssm.time_step_rank"),
        "mamba_ssm_dtype": "float32",
        "mtp_num_hidden_layers": 0,
        "partial_rotary_factor": rope_dim / head_dim,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": f("rope.freq_base"),
            "partial_rotary_factor": rope_dim / head_dim,
            "mrope_interleaved": True,
            "mrope_section": sections,
        },
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "vocab_size": vocab,
        "bos_token_id": f("tokenizer.ggml.bos_token_id"),
        "eos_token_id": eos,
        "pad_token_id": f("tokenizer.ggml.padding_token_id"),
        "use_cache": True,
    }
    return cfg


