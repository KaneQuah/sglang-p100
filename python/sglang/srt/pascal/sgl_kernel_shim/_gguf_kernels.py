"""Triton GGUF kernels for Pascal (sm_60): dequantize and fused dequant-matmul.

Weights stay packed as llama.cpp blocks (uint8 [rows, bytes_per_row], blocks
along the input dim). Every element is decoded with integer index arithmetic
from its byte offsets (formats as in ggml-common.h / gguf-py quants.py), in
fp32. The fused kernel feeds decoded tiles to ``tl.dot`` (FMA path on sm_60, no
tensor cores) with fp32 accumulation; large batches dequantize to fp16 and use
cuBLAS instead.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL = 8, 12, 13, 14, 20
# Internal: Q8_0 repacked per row as [N int8 values | N/32 fp16 scales] (same
# bytes per row as Q8_0, so row slicing still works). Contiguous int8 runs load
# coalesced; see repack_q8_0.
Q8_0R = 1008
# Internal: Q6_K rows of K = 2048 with the scales and d moved to the row tail
# ([ql|qh x 8][scales x 8][d x 8], same 1680 bytes) for 16-byte loads; see
# sglang.srt.pascal.moe_gguf.repack_q6k_dense. Read by q6r_mv (M <= 16).
Q6R_DENSE = 1014

# (block_size, type_size)
QUANT_SIZES = {
    Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210), IQ4_NL: (32, 18),
    Q8_0R: (32, 34), Q6R_DENSE: (256, 210),
}
SUPPORTED = frozenset(QUANT_SIZES)

_IQ4NL_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
_lut_cache: dict = {}


def _iq4nl_lut(device) -> torch.Tensor:
    t = _lut_cache.get(device)
    if t is None:
        t = torch.tensor(_IQ4NL_VALUES, dtype=torch.float32, device=device)
        _lut_cache[device] = t
    return t


@triton.jit
def _u8(p, mask):
    return tl.load(p, mask=mask, other=0).to(tl.int32)


@triton.jit
def _f16(p, mask):
    lo = tl.load(p, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(p + 1, mask=mask, other=0).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _i8(p, mask):
    return tl.load(p, mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)


@triton.jit
def _dequant_tile(w_ptr, row_base, k, mask, lut_ptr, QTYPE: tl.constexpr, NCOLS=0):
    """fp32 values at (rows, k); row_base: int64 byte offset per row, broadcastable."""
    if QTYPE == 1008:  # Q8_0R: q int8[N] | d f16[N/32]   (row_base points at q)
        val = _i8(w_ptr + row_base + k, mask) * _f16(w_ptr + row_base + NCOLS + 2 * (k // 32), mask)
    elif QTYPE == 8:  # Q8_0: d f16 | q int8[32]
        blk = row_base + (k // 32) * 34
        val = _f16(w_ptr + blk, mask) * _i8(w_ptr + blk + 2 + (k % 32), mask)
    elif QTYPE == 20:  # IQ4_NL: d f16 | qs[16] nibbles -> LUT
        blk = row_base + (k // 32) * 18
        i = k % 32
        byte = _u8(w_ptr + blk + 2 + (i % 16), mask)
        nib = tl.where(i < 16, byte & 15, byte >> 4)
        val = _f16(w_ptr + blk, mask) * tl.load(lut_ptr + nib, mask=mask, other=0.0)
    elif QTYPE == 14:  # Q6_K: ql[128] | qh[64] | scales int8[16] | d f16
        blk = row_base + (k // 256) * 210
        i = k % 256
        h = i // 128
        r = i % 128
        quarter = r // 32
        l = r % 32
        ql = _u8(w_ptr + blk + 64 * h + l + 32 * (quarter % 2), mask)
        low = tl.where(quarter < 2, ql & 15, ql >> 4)
        qh = _u8(w_ptr + blk + 128 + 32 * h + l, mask)
        q = (low | (((qh >> (2 * quarter)) & 3) << 4)) - 32
        sc = _i8(w_ptr + blk + 192 + 8 * h + l // 16 + 2 * quarter, mask)
        val = _f16(w_ptr + blk + 208, mask) * sc * q.to(tl.float32)
    else:  # Q4_K / Q5_K: d f16 | dmin f16 | scales[12] | (Q5_K: qh[32]) | qs[128]
        if QTYPE == 12:
            TS: tl.constexpr = 144
            QS: tl.constexpr = 16
        else:
            TS: tl.constexpr = 176
            QS: tl.constexpr = 48
        blk = row_base + (k // 256) * TS
        i = k % 256
        j = i // 32
        c = i // 64
        l = i % 32
        hi = (i % 64) // 32
        byte = _u8(w_ptr + blk + QS + 32 * c + l, mask)
        q = tl.where(hi == 1, byte >> 4, byte & 15)
        if QTYPE == 13:
            qh = _u8(w_ptr + blk + 16 + l, mask)
            q += ((qh >> (2 * c + hi)) & 1) << 4
        sa = _u8(w_ptr + blk + 4 + j, mask)
        sb = _u8(w_ptr + blk + 8 + j, mask)  # scales[j + 4]
        scc = _u8(w_ptr + blk + 4 + (j % 4), mask)  # scales[j - 4] when j >= 4
        sc = tl.where(j < 4, sa & 63, (sb & 15) | ((scc >> 6) << 4))
        mn = tl.where(j < 4, sb & 63, (sb >> 4) | ((sa >> 6) << 4))
        d = _f16(w_ptr + blk, mask)
        dmin = _f16(w_ptr + blk + 2, mask)
        val = d * sc.to(tl.float32) * q.to(tl.float32) - dmin * mn.to(tl.float32)
    return val


@triton.jit
def _dequant_kernel(
    w_ptr, out_ptr, lut_ptr, M, N, row_bytes, stride_out,
    QTYPE: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (rows[:, None] < M) & (k[None, :] < N)
    row_base = rows[:, None].to(tl.int64) * row_bytes
    val = _dequant_tile(w_ptr, row_base, k[None, :], mask, lut_ptr, QTYPE, N)
    tl.store(
        out_ptr + rows[:, None].to(tl.int64) * stride_out + k[None, :],
        val.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _matmul_kernel(
    x_ptr, w_ptr, y_ptr, lut_ptr, M, ROWS, N, row_bytes, stride_x, stride_y,
    QTYPE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """y[m, n] = sum_k x[m, k] * W[n, k]; one program per (BN rows of W, BM rows of x)."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    row_base = rn[:, None].to(tl.int64) * row_bytes
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, N, BK):
        k = k0 + tl.arange(0, BK)
        kmask = k < N
        wmask = (rn[:, None] < ROWS) & kmask[None, :]
        if QTYPE == 1008:
            q = _i8(w_ptr + row_base + k[None, :], wmask)
            kb = k0 // 32 + tl.arange(0, BK // 32)
            smask = (rn[:, None] < ROWS) & (kb[None, :] < N // 32)
            sc = _f16(w_ptr + row_base + N + 2 * kb[None, :], smask)  # [BN, BK/32]
            w = tl.reshape(tl.reshape(q, (BN, BK // 32, 32)) * sc[:, :, None], (BN, BK))
        else:
            w = _dequant_tile(w_ptr, row_base, k[None, :], wmask, lut_ptr, QTYPE, N)  # [BN, BK]
        # tl.dot lowers to slow FMA code on sm_60; reduce per activation row,
        # reusing the decoded weight tile for all BM rows.
        m0 = tl.program_id(1) * BM
        for i in tl.static_range(BM):
            x = tl.load(
                x_ptr + (m0 + i).to(tl.int64) * stride_x + k,
                mask=kmask & (m0 + i < M),
                other=0.0,
            ).to(tl.float32)  # [BK]
            part = tl.sum(w * x[None, :], axis=1)  # [BN]
            acc += tl.where(tl.arange(0, BM)[:, None] == i, part[None, :], 0.0)
    tl.store(
        y_ptr + rm[:, None].to(tl.int64) * stride_y + rn[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=(rm[:, None] < M) & (rn[None, :] < ROWS),
    )


@triton.jit
def _matmul_q8r_kernel(
    x_ptr, w_ptr, y_ptr, M, ROWS, N, row_bytes, stride_x, stride_y,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Q8_0R: y = x @ W.T with a [BM, BN, 32] FMA accumulator, one Q8_0 block per step."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.program_id(1) * BM + tl.arange(0, BM)
    nmask = rn < ROWS
    mmask = rm < M
    row_base = rn.to(tl.int64) * row_bytes
    kk = tl.arange(0, 32)
    acc = tl.zeros((BM, BN, 32), dtype=tl.float32)
    for b in range(0, N // 32):
        q = _i8(w_ptr + row_base[:, None] + b * 32 + kk[None, :], nmask[:, None])  # [BN, 32]
        d = _f16(w_ptr + row_base + N + 2 * b, nmask)  # [BN]
        x = tl.load(
            x_ptr + rm[:, None].to(tl.int64) * stride_x + b * 32 + kk[None, :],
            mask=mmask[:, None], other=0.0,
        ).to(tl.float32)  # [BM, 32]
        acc += x[:, None, :] * (q * d[:, None])[None, :, :]
    y = tl.sum(acc, axis=2)
    tl.store(
        y_ptr + rm[:, None].to(tl.int64) * stride_y + rn[None, :],
        y.to(y_ptr.dtype.element_ty),
        mask=mmask[:, None] & nmask[None, :],
    )


def _check(weight: torch.Tensor, quant_type: int, n_cols: int):
    if quant_type not in SUPPORTED:
        raise NotImplementedError(f"GGUF quant type {quant_type} has no Pascal kernel")
    block, type_size = QUANT_SIZES[quant_type]
    if weight.dtype != torch.uint8 or weight.dim() != 2:
        raise ValueError(f"expected packed uint8 [rows, bytes], got {weight.dtype} {tuple(weight.shape)}")
    if n_cols % block or weight.shape[1] < n_cols // block * type_size:
        raise ValueError(f"{n_cols} columns do not fit {weight.shape[1]} bytes of type {quant_type}")
    if weight.stride(1) != 1:
        raise ValueError("packed weight rows must be contiguous")


def dequantize(weight: torch.Tensor, quant_type: int, M: int, N: int, dtype: torch.dtype) -> torch.Tensor:
    _check(weight, quant_type, N)
    if quant_type == Q6R_DENSE:
        from sglang.srt.pascal.moe_gguf import unpack_q6r_dense

        weight, quant_type = unpack_q6r_dense(weight[:M]), Q6_K
    out = torch.empty((M, N), dtype=dtype, device=weight.device)
    if M == 0 or N == 0:
        return out
    BR, BK = 16, 256
    grid = (triton.cdiv(M, BR), triton.cdiv(N, BK))
    _dequant_kernel[grid](
        weight, out, _iq4nl_lut(weight.device), M, N, weight.stride(0), out.stride(0),
        QTYPE=quant_type, BR=BR, BK=BK, num_warps=4,
    )
    return out


# Above this many activation rows, dequantize once and use cuBLAS hgemm.
# (P100: fused Q8_0R beats dequant+cuBLAS up to ~24 rows; other types: ~16)
FUSED_MAX_M = 24
# Q4_K, Q5_K, Q6_K, IQ4_NL: dense M<=16 mat-vec through the CUDA vecdot kernel.
_VEC_CUDA_TYPES = {12, 13, 14, 20}


def matmul(weight: torch.Tensor, x: torch.Tensor, quant_type: int, rows: int) -> torch.Tensor:
    """x [M, N] @ dequant(weight)[:rows].T -> [M, rows] in x.dtype."""
    M, N = x.shape
    _check(weight, quant_type, N)
    if x.stride(-1) != 1:
        x = x.contiguous()
    if quant_type == Q6R_DENSE and 0 < M <= 16 and x.dtype == torch.float16:
        from sglang.srt.pascal.moe_gguf import q6r_mv

        return q6r_mv(x, weight, rows)
    if M > FUSED_MAX_M or quant_type == Q6R_DENSE:
        w = dequantize(weight, quant_type, rows, N, x.dtype)
        return x @ w.T
    y = torch.empty((M, rows), dtype=x.dtype, device=x.device)
    if M == 0:
        return y
    if quant_type == Q8_0R and M <= 8:
        # CUDA batched GEMV: ~1.2-2.6x the Triton kernels at M<=8 on P100; slower above
        from . import _q8r_cuda

        out = _q8r_cuda.gemv(weight, x, rows)
        if out is not None:
            return out
    if quant_type == Q8_0R and M > 2:
        # measured on P100 (8704x5120 shard): (8,32) best at M<=4, (16,16) above
        BM, BN = (8, 32) if M <= 4 else (16, 16)
        grid = (triton.cdiv(rows, BN), triton.cdiv(M, BM))
        _matmul_q8r_kernel[grid](
            x, weight, y, M, rows, N, weight.stride(0), x.stride(0), y.stride(0),
            BM=BM, BN=BN, num_warps=4,
        )
        return y
    if (
        quant_type in _VEC_CUDA_TYPES
        and M <= 16
        and x.dtype == torch.float16
        and weight.shape[1] == N // QUANT_SIZES[quant_type][0] * QUANT_SIZES[quant_type][1]
        and weight.is_contiguous()
    ):
        # llama.cpp mmvq (q8_1 activations, dp4a fallback on sm_60), several tokens
        # per weight pass: Q6_K 124160x2048 LM head 1.05 ms at M=1 and 6.9 ms at
        # M=8, vs 13.3 / 20.8 ms for the Triton dequant kernel below.
        try:
            if M >= 2 and N % 256 == 0:
                # fp32 dequant + FMA reuses each decoded weight for all M rows:
                # Q6_K LM head 2.1 / 4.3 ms at M=4 / 8 vs 3.6 / 6.6 for mmvq.
                from sglang.kernels.ops.gemm.gguf_fma_mv import gguf_fma_dense

                return gguf_fma_dense(x, weight, quant_type, rows)
            from sglang.kernels.ops.gemm.gguf_mmvq import gguf_mmvq_a8

            return gguf_mmvq_a8(x, weight[:rows], quant_type, rows)
        except Exception as e:  # JIT unavailable: keep the Triton path
            _VEC_CUDA_TYPES.clear()
            import logging

            logging.getLogger(__name__).warning("GGUF CUDA vec path disabled: %s", e)
    BM = min(triton.next_power_of_2(M), 8)
    BN = 32
    BK = 256 if QUANT_SIZES[quant_type][0] == 256 else 128
    grid = (triton.cdiv(rows, BN), triton.cdiv(M, BM))
    _matmul_kernel[grid](
        x, weight, y, _iq4nl_lut(weight.device), M, rows, N, weight.stride(0),
        x.stride(0), y.stride(0),
        QTYPE=quant_type, BM=BM, BN=BN, BK=BK, num_warps=4,
    )
    return y


def repack_q8_0(packed: torch.Tensor) -> torch.Tensor:
    """Q8_0 rows [rows, nblk*34] -> Q8_0R rows [rows, nblk*34] (= [q int8 | d fp16])."""
    rows, nbytes = packed.shape
    assert nbytes % 34 == 0, nbytes
    blk = packed.reshape(rows, nbytes // 34, 34)
    return torch.cat([blk[:, :, 2:].reshape(rows, -1), blk[:, :, :2].reshape(rows, -1)], dim=1).contiguous()
