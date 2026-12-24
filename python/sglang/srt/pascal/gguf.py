"""Load-time GGUF weight preparation on Pascal.

Q8_0 weights are repacked per row into the Q8_0R layout ([int8 values | fp16
scales], same bytes) so the Triton kernels read contiguous int8 runs; see
``sgl_kernel_shim._gguf_kernels``. Called from GGUFLinearMethod after loading.
"""

from __future__ import annotations

import os

import torch

from sglang.srt.pascal import neo
from sglang.srt.pascal.moe_gguf import Q6R_DENSE_ROW, repack_q6k_dense
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _k


def _repack_wide(w: torch.Tensor, qt: int):
    """(w, type) in the layout of kernels/ops/gemm/gguf_wide_mv.py (tensor-core cards), or None."""
    if not _k.wide_mv_enabled() or w.dim() != 2 or w.dtype != torch.uint8:
        return None
    from sglang.kernels.ops.gemm.gguf_wide_mv import repack

    return repack(w, qt)


def _is_embedding(layer: torch.nn.Module) -> bool:
    """Looked up by row (apply_gguf_embedding wants the GGUF layout), unlike an LM head."""
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    return isinstance(layer, VocabParallelEmbedding) and not isinstance(layer, ParallelLMHead)


def repack_linear_weights(layer: torch.nn.Module) -> None:
    if _is_embedding(layer):
        return  # token lookups read whole rows with ggml_dequantize, which knows only the file's layouts
    qweight = layer.qweight
    qtype = layer.qweight_type
    offsets = getattr(qweight, "shard_offset_map", None)
    if getattr(qweight, "shard_id", None) and offsets:
        for idx, (start, end, size) in offsets.items():
            new = neo.take_dense(qweight.data[start:end, :size], qtype.shard_weight_type.get(idx) or 0)
            if new is not None:
                qtype.shard_weight_type[idx] = new[1]
                continue
            if qtype.shard_weight_type.get(idx) == _k.Q8_0:
                region = qweight.data[start:end, :size]
                region.copy_(_k.repack_q8_0(region))
                qtype.shard_weight_type[idx] = _k.Q8_0R
        return
    new = neo.take_dense(qweight.data, qtype.weight_type)
    if new is not None:
        qtype.weight_type = new[1]
        return
    if qtype.weight_type == _k.Q8_0 and qweight.dim() == 2:
        qweight.data.copy_(_k.repack_q8_0(qweight.data))
        qtype.weight_type = _k.Q8_0R
    elif (
        qtype.weight_type == _k.Q6_K
        and qweight.dim() == 2
        and qweight.shape[1] == Q6R_DENSE_ROW
        and os.environ.get("SGLANG_PASCAL_Q6R_MV", "1") != "0"
    ):
        # K = 2048 Q6_K (the Qwen4 LM head): 16-byte-load layout, in place by chunks
        for s in range(0, qweight.shape[0], 16384):
            chunk = qweight.data[s : s + 16384]
            chunk.copy_(repack_q6k_dense(chunk))
        qtype.weight_type = _k.Q6R_DENSE
    else:
        new = _repack_wide(qweight.data, qtype.weight_type)
        if new is not None:
            qweight.data, qtype.weight_type = new


def unpad_shards(layer: torch.nn.Module) -> None:
    """Merged shards of different types share one tensor padded to the widest row, and every call
    copied each narrower shard out of it (Flash-Next on two T10s: ~2.5 ms of a decode step). Store
    them unpadded instead; apply() multiplies the pieces as they are."""
    qweight = layer.qweight
    offsets = getattr(qweight, "shard_offset_map", None)
    if not getattr(qweight, "shard_id", None) or not offsets:
        return
    if all(size == qweight.shape[1] for _, _, size in offsets.values()) and not (
        _k.wide_mv_enabled() and set(layer.qweight_type.shard_weight_type.values()) & {_k.Q6_K, _k.IQ4_NL, _k.IQ4_XS}
    ):
        return
    groups = []  # adjacent shards of one type and width run as one matmul, as in apply()
    for idx, (start, end, size) in sorted(offsets.items(), key=lambda t: t[1][0]):
        qt = layer.qweight_type.shard_weight_type[idx]
        if groups and groups[-1][1] == start and groups[-1][2:] == [size, qt]:
            groups[-1][1] = end
        else:
            groups.append([start, end, size, qt])
    split = []
    for s, e, w, qt in groups:
        part = qweight.data[s:e, :w].clone(memory_format=torch.contiguous_format)
        split.append(_repack_wide(part, qt) or (part, qt))
    layer._gguf_split = split
    empty = torch.nn.Parameter(torch.empty(0, dtype=qweight.dtype, device=qweight.device), requires_grad=False)
    for k, v in vars(qweight).items():
        setattr(empty, k, v)
    layer.register_parameter("qweight", empty)


def repack_matrix(w: torch.Tensor, qt: int):
    """(w, type) of one packed GGUF matrix in the Pascal layouts: Q8_0 -> Q8_0R, Q6_K rows of
    K = 2048 -> Q6R; other types unchanged."""
    new = neo.take_dense(w, qt)
    if new is not None:
        return new
    if qt == _k.Q8_0 and w.dim() == 2:
        w.copy_(_k.repack_q8_0(w))
        return w, _k.Q8_0R
    if (
        qt == _k.Q6_K and w.dim() == 2 and w.shape[1] == Q6R_DENSE_ROW
        and os.environ.get("SGLANG_PASCAL_Q6R_MV", "1") != "0"
    ):
        for s in range(0, w.shape[0], 16384):
            chunk = w[s : s + 16384]
            chunk.copy_(repack_q6k_dense(chunk))
        return w, _k.Q6R_DENSE
    return _repack_wide(w, qt) or (w, qt)


_GROUPED = os.environ.get("SGLANG_PASCAL_GROUPED_PROJ", "1") != "0"


def _q8r_segment(layer: torch.nn.Module):
    """(weight rows view, rows) when a GGUF linear is one Q8_0R matrix without bias, else None (cached)."""
    seg = getattr(layer, "_pascal_q8r_seg", False)
    if seg is not False:
        return seg
    seg = None
    qweight = getattr(layer, "qweight", None)
    qtype = getattr(layer, "qweight_type", None)
    if qweight is not None and qtype is not None and getattr(layer, "bias", None) is None:
        offsets = getattr(qweight, "shard_offset_map", None)
        if getattr(qweight, "shard_id", None) and offsets:
            spans = sorted(offsets.items(), key=lambda kv: kv[1][0])
            types = {qtype.shard_weight_type.get(idx) for idx, _ in spans}
            widths = {size for _, (_, _, size) in spans}
            contiguous = all(a[1][1] == b[1][0] for a, b in zip(spans, spans[1:]))
            if types == {_k.Q8_0R} and len(widths) == 1 and contiguous and spans[0][1][0] == 0:
                seg = (qweight.data, spans[-1][1][1])
        elif qtype.weight_type == _k.Q8_0R and qweight.dim() == 2:
            seg = (qweight.data, qweight.shape[0])
    layer._pascal_q8r_seg = seg
    return seg


def grouped_q8r_linears(x: torch.Tensor, layers):
    """Outputs of several Q8_0R GGUF linears of the same input in one mat-vec launch (M <= 2), or None."""
    if not _GROUPED or x.dim() != 2 or x.shape[0] > 2 or x.shape[0] == 0:
        return None
    segs = [_q8r_segment(layer) for layer in layers]
    if any(s is None for s in segs):
        return None
    from sglang.srt.pascal.sgl_kernel_shim import _q8r_cuda

    return _q8r_cuda.gemv_multi(x, [w for w, _ in segs], [r for _, r in segs])
