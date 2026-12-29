"""Qwen3.5 / Qwen3.6 / Qwen3.8 (llama.cpp archs ``qwen35``, ``qwen35moe``) GGUF -> SGLang weights.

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

import os
from typing import Dict, Iterable, Iterator, Tuple

import torch
from transformers import PretrainedConfig

_LAYER_TENSORS_COMMON = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
}

_LAYER_TENSORS_MLP = {
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

# The routed experts (``ffn_*_exps``) are split per expert by the GGUF iterator.
_LAYER_TENSORS_MOE = {
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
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
    # not num_experts: the dense config class inherits a default for it
    moe = config.model_type == "qwen3_5_moe_text"
    for i, kind in enumerate(_layer_types(config)):
        per_layer = dict(_LAYER_TENSORS_COMMON)
        per_layer.update(_LAYER_TENSORS_MOE if moe else _LAYER_TENSORS_MLP)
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


def _block_size(qtype: int) -> int:
    import gguf

    return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qtype)][0]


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


_F16, _BF16 = 1, 30

# Layer ids whose linear-attention out_proj stays packed in "shard-tiled" column order: a
# quant block (256) spans value heads (dv 128), so the columns cannot be un-tiled per head;
# whole runs of num_k / tp heads (block aligned) are moved instead, so each linear-attention
# TP rank holds its own heads, tiled [r, num_k / tp, dv] within the rank. The GDN layer
# transposes its out_proj input to match (Qwen3_5GatedDeltaNet._out_proj_input).
SHARD_TILED_OUT_PROJ: set = set()


def _shard_tile_quant_cols(q: torch.Tensor, qtype: int, num_k: int, v_per_k: int, head_dim: int, tp: int):
    """Packed rows, tiled columns [r, num_k, dv] -> [tp, r, num_k / tp, dv] (whole blocks moved)."""
    import gguf

    block, type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qtype)]
    unit = num_k // tp * head_dim // block * type_size
    rows = q.shape[0]
    assert q.shape[1] == v_per_k * tp * unit, (q.shape, num_k, v_per_k, head_dim, tp)
    return q.reshape(rows, v_per_k, tp, unit).permute(0, 2, 1, 3).contiguous().reshape(rows, -1)


def _shard_tile_ok(qtype: int, num_k: int, head_dim: int) -> int:
    """Linear-attention TP width when out_proj can load shard-tiled, else 0."""
    if os.environ.get("SGLANG_QWEN4_GGUF_SHARD_TILE", "1") == "0":
        return 0
    import gguf

    from sglang.srt.runtime_context import linear_attn_tp_size

    tp = linear_attn_tp_size()
    block = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qtype)][0]
    return tp if num_k % tp == 0 and (num_k // tp * head_dim) % block == 0 else 0


def _to_fp16(t: torch.Tensor, qtype: int) -> torch.Tensor:
    """Any GGUF tensor (raw f16 / bf16 bytes, or block-quantized rows) -> fp16."""
    if qtype == _F16:
        return t if t.dtype == torch.float16 else t.contiguous().view(torch.float16)
    if qtype == _BF16:
        if t.dtype == torch.bfloat16:
            return t.half()
        return t.contiguous().view(torch.bfloat16).half()
    return _dequantize_dense(t, qtype).cpu()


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
    num_layers = config.num_hidden_layers
    qtypes: Dict[str, int] = {}
    # out_proj whose quant blocks span value heads (see SHARD_TILED_OUT_PROJ)
    out_f16: set = set()
    shard_tiled: Dict[str, int] = {}

    for name, t in weights:
        # the iterator also splits the experts of the MTP block, which is not loaded
        if ".mlp.experts." in name and int(name.split(".")[2]) >= num_layers:
            continue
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
            elif (
                reorder
                and base.endswith(".linear_attn.out_proj")
                and int(t) not in (_F16, _BF16)
                and _block_size(int(t)) > dv
            ):
                tp = _shard_tile_ok(int(t), num_k, dv)
                if tp:
                    shard_tiled[base] = tp
                    SHARD_TILED_OUT_PROJ.add(int(base.split(".")[2]))
                    yield name, t
                else:
                    out_f16.add(base)
                    yield name, torch.tensor(_F16)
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
                    if base in shard_tiled:
                        x = _shard_tile_quant_cols(
                            x, qtypes[base], num_k, r, dv, shard_tiled[base]
                        )
                    elif base in out_f16:
                        x = _untile(_to_fp16(x, qtypes[base]), 1, num_k, r, dv)
                    elif quantized:
                        x = _untile_quant_cols(x, qtypes[base], num_k, r, dv)
                    else:
                        x = _untile(x, 1, num_k, r, dv)
            if n.endswith(".A_log"):
                x = torch.log(-x)
            elif n.endswith(".conv1d.weight"):
                x = x.reshape(x.shape[0], 1, -1)
            elif n.endswith(".shared_expert_gate.weight"):
                x = x.reshape(1, -1)
            elif not quantized and _is_gemma_norm(n):
                x = x - 1.0
            yield n, x


# ------------------------------------------------------------------- config


def build_qwen35_text_config(gguf_path: str) -> dict:
    """HF ``qwen3_5_text`` / ``qwen3_5_moe_text`` config dict from GGUF metadata (for a sidecar config.json)."""
    from sglang.srt.utils.gguf_reader import FastGGUFReader

    r = FastGGUFReader(gguf_path)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    if arch not in ("qwen35", "qwen35moe"):
        raise ValueError(f"{gguf_path}: arch {arch!r}, expected 'qwen35' or 'qwen35moe'")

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
    if arch == "qwen35moe":
        cfg.update(
            architectures=["Qwen3_5MoeForCausalLM"],
            model_type="qwen3_5_moe_text",
            num_experts=f("expert_count"),
            num_experts_per_tok=f("expert_used_count"),
            moe_intermediate_size=f("expert_feed_forward_length"),
            shared_expert_intermediate_size=f("expert_shared_feed_forward_length"),
            norm_topk_prob=True,
            decoder_sparse_step=1,
            mlp_only_layers=[],
        )
    return cfg


