"""Qwen4 / Qwen3.8-Flash-Next (llama.cpp arch ``qwen4exp``) GGUF -> SGLang weights.

llama.cpp's converter (``conversion/qwen4exp.py`` on top of the Qwen3.5 one)
changes these tensors; loading undoes each change:

* Everything the Qwen3.5 converter does to the gated delta net (see
  ``qwen35_gguf``): ``ssm_a = -exp(A_log)``, squeezed conv1d, V-head reorder,
  merged ``attn_qkv_gate`` / ``ssm_beta_alpha``.
* Gemma zero-centred RMSNorm gammas are stored as ``w + 1``: hyper-connection
  norms, attention q/k norms, the PLE norms and the indexer norms.
* The indexer's single ``index_qk_proj`` is split into ``indexer.q_proj`` and
  ``indexer.k_proj``.
* Each hyper-connection's ``input_mix_weight_down`` and ``block_inject_weight``
  read the same input and are merged by rows (``hc_*_down_inject``).
* The PLE n-gram table (``per_layer_token_embd``) is one tensor, not the
  checkpoint's ``shard_N`` pieces; the hash constants are GGUF metadata.

The routed experts (``ffn_*_exps``) are split per expert by SGLang's GGUF
iterator itself.
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, Tuple

import os

import torch
from transformers import PretrainedConfig

from sglang.srt.model_loader.qwen35_gguf import (
    _dequantize_dense,
    _untile,
    _untile_quant_cols,
)

_HC = {
    "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
    "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
    "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
    "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
    "hc_attn_down_inject.weight": "attn_hyper_connection.down_inject__gguf.weight",
    "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
    "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
    "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
    "hc_ffn_down_inject.weight": "mlp_hyper_connection.down_inject__gguf.weight",
}

_MOE = {
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
}

_ATTN = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "indexer.q_proj.weight": "self_attn.indexer.index_q__gguf.weight",
    "indexer.k_proj.weight": "self_attn.indexer.index_k__gguf.weight",
    "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
}

_QKV_GATE = "linear_attn.in_proj_qkv_z__gguf.weight"
_BETA_ALPHA = "linear_attn.in_proj_b_a__gguf.weight"

_GDN = {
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

_PLE = {
    "ple_key.weight": "ple.key_proj.weight",
    "ple_value.weight": "ple.value_proj.weight",
    "ple_norm_key.weight": "ple.norm_key.weight",
    "ple_norm_query.weight": "ple.norm_query.weight",
    "ple_norm_conv.weight": "ple.norm_conv.weight",
    "ple_conv1d.weight": "ple.conv1d.weight",
}

_GLOBAL = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
    "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
    "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
}

# norms llama.cpp stores as w + 1 (Gemma zero-centred gammas)
_PLUS_ONE = (
    ".hc_norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".ple.norm_key.weight",
    ".ple.norm_query.weight",
    ".ple.norm_conv.weight",
    ".pre_fc_norm_embedding.weight",
    ".pre_fc_norm_hidden.weight",
)


# tensors SGLang builds as plain (unquantized) modules: always load them dense fp16
_DENSE = (
    "_hyper_connection.",
    "hyper_connection_mixer.",
    ".ple.conv1d.",
    "eh_proj__gguf.",
    # F32 in the 35B's GGUFs, BF16 in Qwen3.8-Flash-Next's
    ".mlp.gate.",
    ".mlp.shared_expert_gate.",
)

# MTP block blk.{num_hidden_layers}: one full-attention layer plus the nextn tensors
_NEXTN = {
    "nextn.eh_proj.weight": "mtp.eh_proj__gguf.weight",  # [fc_embedding | fc_hidden] columns
    "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
    "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "nextn.hc_head_norm.weight": "mtp.hyper_connection_mixer.hc_norm.weight",
    "nextn.hc_head_down.weight": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "nextn.hc_head_up.weight": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
}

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


def _text(config: PretrainedConfig) -> PretrainedConfig:
    return getattr(config, "text_config", config)


def build_qwen4exp_name_map(config: PretrainedConfig) -> Dict[str, str]:
    tc = _text(config)
    name_map = dict(_GLOBAL)
    ple_layers = {i - 1 for i in (getattr(tc, "ple_layer_ids", None) or [])}
    for i, kind in enumerate(tc.layer_types):
        per_layer = dict(_HC)
        per_layer.update(_MOE)
        per_layer.update(_ATTN if kind == "full_attention" else _GDN)
        if i in ple_layers:
            per_layer.update(_PLE)
            per_layer["per_layer_token_embd.weight"] = None  # global tensor, below
        for g, h in per_layer.items():
            if h is not None:
                name_map[f"blk.{i}.{g}"] = f"model.layers.{i}.{h}"
    if ple_layers:
        (pl,) = ple_layers
        name_map["per_layer_token_embd.weight"] = (
            f"model.layers.{pl}.ple.ple_embedding.ngram_embedding.weight"
        )
    mtp = getattr(tc, "mtp_source_layer", tc.num_hidden_layers)
    per_layer = dict(_HC)
    per_layer.update(_MOE)
    per_layer.update(_ATTN)
    for g, h in per_layer.items():
        name_map[f"blk.{mtp}.{g}"] = f"mtp.layers.0.{h}"
    for g, h in _NEXTN.items():
        name_map[f"blk.{mtp}.{g}"] = h
    return name_map


def qwen4exp_gguf_weights(
    config: PretrainedConfig, weights: Iterable[Tuple[str, torch.Tensor]]
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Apply the inverse llama.cpp transforms to (hf_name, tensor) pairs."""
    tc = _text(config)
    num_k = tc.linear_num_key_heads
    num_v = tc.linear_num_value_heads
    dk = tc.linear_key_head_dim
    dv = tc.linear_value_head_dim
    reorder = num_k != num_v
    r = num_v // num_k if reorder else 1
    qkv_rows = 2 * num_k * dk
    qkv_rows += num_v * dv
    lowrank = tc.hc_lowrank
    idx_q_rows = tc.indexer_n_heads * tc.indexer_head_dim
    hidden = tc.hidden_size
    # the GGUF iterator names split experts model.layers.{blk}.mlp.experts.*
    mtp_experts = f"model.layers.{getattr(tc, 'mtp_source_layer', tc.num_hidden_layers)}.mlp.experts."
    qtypes: Dict[str, int] = {}
    # linear-attention out_proj whose quant blocks span value heads (IQ4_XS etc., block 256 >
    # head dim 128): columns cannot be un-reordered packed, so these load as fp16
    out_f16: set = set()
    shard_tiled: Dict[str, int] = {}
    pending_idx: Dict[str, Dict[str, torch.Tensor]] = {}

    splits = {
        "in_proj_qkv_z__gguf": lambda t: [("in_proj_qkv", t[:qkv_rows]), ("in_proj_z", t[qkv_rows:])],
        "in_proj_b_a__gguf": lambda t: [("in_proj_b", t[:num_v]), ("in_proj_a", t[num_v:])],
        "down_inject__gguf": lambda t: [
            ("input_mix_weight_down", t[:lowrank]),
            ("block_inject_weight", t[lowrank:]),
        ],
        "eh_proj__gguf": lambda t: [("fc_embedding", t[:, :hidden]), ("fc_hidden", t[:, hidden:])],
    }

    host_embed = os.environ.get("SGLANG_QWEN4_GGUF_HOST_EMBED", "0") == "1"
    for name, t in weights:
        if host_embed and name.startswith("model.embed_tokens.qweight"):
            yield name, t  # raw blocks for Qwen4ExpGGUFHostEmbedding
            continue
        if name.startswith(mtp_experts):
            name = "mtp.layers.0.mlp.experts." + name[len(mtp_experts):]
        if name == "model.embed_tokens.qweight_type":
            qtypes["model.embed_tokens"] = int(t)
            continue  # built unquantized: dequantize below
        if name == "model.embed_tokens.qweight":
            yield "model.embed_tokens.weight", _dequantize_dense(t, qtypes["model.embed_tokens"])
            continue
        if name.endswith(".qweight_type"):
            base = name[: -len(".qweight_type")]
            qtypes[base] = int(t)
            for tag, fn in splits.items():
                if base.endswith(tag):
                    stem = base[: -len(tag)]
                    if not any(d in base + "." for d in _DENSE):
                        for sub, _ in fn(torch.empty(0)):
                            yield f"{stem}{sub}.qweight_type", t
                    break
            else:
                if base.endswith(("index_q__gguf", "index_k__gguf")):
                    continue
                if any(d in base + "." for d in _DENSE):
                    continue
                if reorder and ".linear_attn.out_proj" in base and int(t) not in (_F16, _BF16):
                    import gguf as _gg

                    if dv % _gg.GGML_QUANT_SIZES[_gg.GGMLQuantizationType(int(t))][0]:
                        tp = _shard_tile_ok(int(t), num_k, dv)
                        if tp:
                            shard_tiled[base] = tp
                            SHARD_TILED_OUT_PROJ.add(int(base.split(".layers.")[1].split(".")[0]))
                        else:
                            out_f16.add(base)
                            yield name, torch.tensor(_F16)
                            continue
                # the n-gram table stays BF16 (memory-mapped, rows decoded per lookup)
                keep = ".ngram_embedding" in base
                yield name, (torch.tensor(_F16) if int(t) == _BF16 and not keep else t)
            continue

        quantized = name.endswith(".qweight")
        if quantized:
            base = name[: -len(".qweight")]
        elif name.endswith(".weight"):
            base = name[: -len(".weight")]
        else:
            base = name
        suffix = name[len(base) :]

        # indexer q / k -> one index_qk_proj (rows [q | k])
        if base.endswith(("index_q__gguf", "index_k__gguf")):
            stem = base[: -len("index_q__gguf")]
            t = _to_fp16(t, qtypes[base]) if quantized else t.half()
            pend = pending_idx.setdefault(stem, {})
            pend["q" if base.endswith("index_q__gguf") else "k"] = t
            if len(pend) == 2:
                del pending_idx[stem]
                yield f"{stem}index_qk_proj.qweight_type", torch.tensor(_F16)
                yield f"{stem}index_qk_proj.qweight", torch.cat([pend["q"], pend["k"]], dim=0)
            continue

        # plain-module targets: dense fp16 .weight
        if quantized and any(d in base + "." for d in _DENSE):
            t = _to_fp16(t, qtypes[base])
            quantized = False
            suffix = ".weight"
            name = base + suffix
        elif quantized and qtypes.get(base) == _BF16 and ".ngram_embedding" not in base:
            t = _to_fp16(t, _BF16)
        elif quantized and base in out_f16:
            t = _to_fp16(t, qtypes[base])

        pieces = [(None, t)]
        stem = None
        for tag, fn in splits.items():
            if base.endswith(tag):
                stem = base[: -len(tag)]
                pieces = fn(t)
                break

        for sub, x in pieces:
            n = f"{stem}{sub}{suffix}" if stem is not None else name
            if not quantized and x.dtype.is_floating_point and x.dtype != torch.float32:
                x = x.float()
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
                    if quantized and base in shard_tiled:
                        x = _shard_tile_quant_cols(x, qtypes[base], num_k, r, dv, shard_tiled[base])
                    elif quantized and base not in out_f16 and qtypes[base] != _BF16:
                        x = _untile_quant_cols(x, qtypes[base], num_k, r, dv)
                    else:
                        x = _untile(x, 1, num_k, r, dv)
            if n.endswith(".A_log"):
                x = torch.log(-x)
            elif n.endswith(".linear_attn.conv1d.weight") or n.endswith(".ple.conv1d.weight"):
                x = x.reshape(x.shape[0], 1, -1)
            elif n.endswith(".shared_expert_gate.weight") and not quantized:
                x = x.reshape(1, -1)
            elif not quantized and n.endswith(_PLUS_ONE):
                x = x - 1.0
            yield n, x
    if pending_idx:
        raise ValueError(f"indexer q/k projection missing its other half: {sorted(pending_idx)}")


def _ple_pad(head_vocab_sizes, rows) -> int:
    """make_ngram_vocab_size_divisible_by that pads sum(head sizes) to the table's rows."""
    if not head_vocab_sizes or rows is None:
        return 128
    total = sum(head_vocab_sizes)
    for d in (128, 256, 512, 1024, 2048, 4096):
        if (total + d - 1) // d * d == rows:
            return d
    raise ValueError(f"PLE table rows {rows} are not sum(head sizes) {total} padded to a power of 2")


def build_qwen4exp_config(gguf_path: str) -> dict:
    """HF ``qwen4_exp`` config dict from GGUF metadata (for a sidecar config.json)."""
    import gguf

    import sglang.srt.pascal.gguf_q2_0  # noqa: F401 - makes Q2_0 a valid type

    r = gguf.GGUFReader(gguf_path)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    if arch != "qwen4exp":
        raise ValueError(f"{gguf_path}: arch {arch!r}, expected 'qwen4exp'")

    def f(key, default=None):
        fld = r.fields.get(f"{arch}.{key}") or r.fields.get(key)
        if fld is None:
            return default
        vals = [fld.parts[i].tolist() for i in fld.data]
        vals = [v[0] if isinstance(v, list) and len(v) == 1 else v for v in vals]
        return vals[0] if len(vals) == 1 else vals

    def as_list(v):
        return v if isinstance(v, list) else [v]

    n_layers = f("block_count") - (f("nextn_predict_layers", 0) or 0)
    head_dim = f("attention.key_length")
    rope_dim = f("rope.dimension_count")
    sections = [s for s in (f("rope.dimension_sections") or [11, 11, 10, 0]) if s][:3]
    compress = as_list(f("attention.compress_ratios"))
    # files without recurrent_layers (Qwen3.8-Flash-Next): only full attention compresses its keys
    recurrent = f("attention.recurrent_layers")
    recurrent = [not c for c in compress] if recurrent is None else as_list(recurrent)
    layer_types = ["linear_attention" if x else "full_attention" for x in recurrent[:n_layers]]
    ratios = [x for x in compress if x]
    vocab = len(r.fields["tokenizer.ggml.tokens"].data)
    from sglang.srt.model_loader.weight_utils import _gguf_tensors

    all_tensors = _gguf_tensors(gguf_path)
    tensor_names = {t.name for t in all_tensors}
    ple_rows = next(
        (int(t.shape[-1]) for t in all_tensors if t.name == "per_layer_token_embd.weight"), None
    )
    ple_layers = [x + 1 for x in as_list(f("ple.layers") or [])]
    hc = f("hyper_connection.count")
    hidden = f("embedding_length")
    n_heads_per_ngram = f("ple.heads_per_ngram")
    ngram = f("ple.ngram_size")
    vocab_sizes = as_list(f("ple.head_vocab_sizes") or [])
    text = {
        "model_type": "qwen4_exp_text",
        "dtype": "float16",
        "attention_bias": False,
        "attn_output_gate": True,
        "output_gate_type": "sigmoid",
        "hidden_act": "silu",
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "num_attention_heads": f("attention.head_count"),
        "num_key_value_heads": f("attention.head_count_kv"),
        "head_dim": head_dim,
        "rms_norm_eps": f("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": min(int(f("context_length")), 262144),
        "full_attention_interval": f("full_attention_interval", 4),
        "layer_types": layer_types,
        "linear_conv_kernel_dim": f("ssm.conv_kernel"),
        "linear_num_key_heads": f("ssm.group_count"),
        "linear_num_value_heads": f("ssm.time_step_rank"),
        "linear_key_head_dim": f("ssm.state_size"),
        "linear_value_head_dim": f("ssm.inner_size") // f("ssm.time_step_rank"),
        "mamba_ssm_dtype": "float32",
        "num_experts": f("expert_count"),
        "num_experts_per_tok": f("expert_used_count"),
        "moe_intermediate_size": f("expert_feed_forward_length"),
        "shared_expert_intermediate_size": f("expert_shared_feed_forward_length"),
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "intermediate_size": f("expert_feed_forward_length"),
        "mtp_num_hidden_layers": 0,
        "partial_rotary_factor": rope_dim / head_dim,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": f("rope.freq_base"),
            "partial_rotary_factor": rope_dim / head_dim,
            "mrope_interleaved": True,
            "mrope_section": sections,
        },
        "hc_count": hc,
        "hc_lowrank": f("hyper_connection.low_rank"),
        "hc_per_branch_norm": True,
        "indexer_n_heads": f("attention.indexer.head_count"),
        "indexer_kv_heads": 1,
        "indexer_head_dim": f("attention.indexer.key_length"),
        "indexer_budget": f("attention.indexer.top_k"),
        "indexer_compress_ratio": ratios[0] if ratios else 4,
        "ple_layer_ids": ple_layers,
        "ple_embed_dim": f("embedding_length_per_layer_input") * (ngram - 1) * n_heads_per_ngram
        if ple_layers
        else None,
        "ple_conv_kernel_size": f("ple.conv_kernel", 4),
        "ngram_size": ngram,
        "heads_per_ngram": n_heads_per_ngram,
        # head sizes are the primes after this base (see Qwen4ExpNGramEmbedding)
        "ngram_vocab_size_base": (vocab_sizes[0] // 10**6) * 10**6 if vocab_sizes else 20000000,
        "make_ngram_vocab_size_divisible_by": _ple_pad(vocab_sizes, ple_rows),
        "seed": 1234,
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "vocab_size": vocab,
        "bos_token_id": f("tokenizer.ggml.bos_token_id"),
        "eos_token_id": f("ple.eos_token_id") or f("tokenizer.ggml.eos_token_id"),
        "pad_token_id": f("tokenizer.ggml.padding_token_id"),
    }
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "dtype": "float16",
        "tie_word_embeddings": text["tie_word_embeddings"],
        "image_token_id": f("ple.image_token_id") or 248056,
        "text_config": text,
    }
