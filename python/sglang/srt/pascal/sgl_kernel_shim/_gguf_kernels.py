"""Triton GGUF kernels for Pascal (sm_60): dequantize and fused dequant-matmul.

Weights stay packed as llama.cpp blocks (uint8 [rows, bytes_per_row], blocks
along the input dim). Every element is decoded with integer index arithmetic
from its byte offsets (formats as in ggml-common.h / gguf-py quants.py), in
fp32. The fused kernel feeds decoded tiles to ``tl.dot`` (FMA path on sm_60, no
tensor cores) with fp32 accumulation; large batches dequantize to fp16 and use
cuBLAS instead.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL = 8, 12, 13, 14, 20
Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K = 2, 3, 6, 7, 10, 11
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M = 16, 17, 18, 19, 21, 22, 23, 29
# Internal: Q8_0 repacked per row as [N int8 values | N/32 fp16 scales] (same
# bytes per row as Q8_0, so row slicing still works). Contiguous int8 runs load
# coalesced; see repack_q8_0.
Q8_0R = 1008
# Internal: Q6_K rows of K = 2048 with the scales and d moved to the row tail
# ([ql|qh x 8][scales x 8][d x 8], same 1680 bytes) for 16-byte loads; see
# sglang.srt.pascal.moe_gguf.repack_q6k_dense. Read by q6r_mv (M <= 16).
Q6R_DENSE = 1014
# Internal: Q6_K, IQ4_NL and IQ4_XS rows rearranged for the tensor-core mat-vec (sm_75);
# see sglang.kernels.ops.gemm.gguf_wide_mv
Q6RW, IQ4NLR, IQ4XSR = 1214, 1220, 1223
Q2_0H = 142  # Q2_0 in blocks of 32 (pascal/gguf_q2_0.py)

# (block_size, type_size)
QUANT_SIZES = {
    Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210), IQ4_NL: (32, 18),
    Q8_0R: (32, 34), Q6R_DENSE: (256, 210),
    Q6RW: (256, 210), IQ4NLR: (32, 18), IQ4XSR: (256, 136),
    # decoded element by element in _dequant_tile (correct, not tuned)
    Q4_0: (32, 18), Q4_1: (32, 20), Q5_0: (32, 22), Q5_1: (32, 24), Q2_K: (256, 84), Q3_K: (256, 110),
    IQ2_XXS: (256, 66), IQ2_XS: (256, 74), IQ3_XXS: (256, 98), IQ1_S: (256, 50), IQ3_S: (256, 110),
    IQ2_S: (256, 82), IQ4_XS: (256, 136), IQ1_M: (256, 56), Q2_0H: (32, 10),
}
SUPPORTED = frozenset(QUANT_SIZES)

_IQ4NL_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
_lut_cache: dict = {}


# One fp32 lookup table for every format: IQ4_NL values at 0, then the IQ grids
# (llama.cpp's iq2xxs/iq2xs/iq2s/iq3xxs/iq3s/iq1s grids, decoded by gguf-py).
OFF_IQ2XXS, OFF_IQ2XS, OFF_IQ2S = 16, 16 + 2048, 16 + 2048 + 4096
OFF_IQ3XXS = OFF_IQ2S + 8192
OFF_IQ3S = OFF_IQ3XXS + 1024
OFF_IQ1S = OFF_IQ3S + 2048
LUT_SIZE = OFF_IQ1S + 16384
_K_IQ2XXS, _K_IQ2XS, _K_IQ2S = tl.constexpr(OFF_IQ2XXS), tl.constexpr(OFF_IQ2XS), tl.constexpr(OFF_IQ2S)
_K_IQ3XXS, _K_IQ3S, _K_IQ1S = tl.constexpr(OFF_IQ3XXS), tl.constexpr(OFF_IQ3S), tl.constexpr(OFF_IQ1S)


def _lut_values() -> torch.Tensor:
    import numpy as np
    from gguf import quants as gq

    parts = [np.asarray(_IQ4NL_VALUES, dtype=np.float32)]
    for cls in (gq.IQ2_XXS, gq.IQ2_XS, gq.IQ2_S, gq.IQ3_XXS, gq.IQ3_S, gq.IQ1_S):
        cls.init_grid()
        parts.append(np.asarray(cls.grid, dtype=np.float32).reshape(-1))
    t = torch.from_numpy(np.concatenate(parts))
    assert t.numel() == LUT_SIZE, t.numel()
    return t


def _iq4nl_lut(device) -> torch.Tensor:
    t = _lut_cache.get(device)
    if t is None:
        t = _lut_values().to(device)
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
def _u16(p, mask):
    return _u8(p, mask) | (_u8(p + 1, mask) << 8)


@triton.jit
def _u32(p, mask):
    return (_u16(p, mask) | (_u16(p + 2, mask) << 16)).to(tl.uint32)


@triton.jit
def _sign7(s7, j):
    """llama.cpp ksigns_iq2xs: bit j of the 7-bit sign index, bit 7 = parity of the 7 bits."""
    par = s7 ^ (s7 >> 4)
    par = par ^ (par >> 2)
    par = (par ^ (par >> 1)) & 1
    neg = tl.where(j < 7, (s7 >> j) & 1, par)
    return tl.where(neg == 1, -1.0, 1.0)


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
    elif QTYPE == 142:  # Q2_0H: d f16 | qs[8], 2 bits each, value code - 1
        blk = row_base + (k // 32) * 10
        i = k % 32
        val = _f16(w_ptr + blk, mask) * (((_u8(w_ptr + blk + 2 + i // 4, mask) >> (2 * (i % 4))) & 3) - 1).to(tl.float32)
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
    elif QTYPE == 2 or QTYPE == 3 or QTYPE == 6 or QTYPE == 7:
        # Q4_0 d|qs[16]; Q4_1 d|m|qs; Q5_0 d|qh u32|qs; Q5_1 d|m|qh|qs (blocks of 32)
        if QTYPE == 2:
            TS: tl.constexpr = 18
        elif QTYPE == 3:
            TS: tl.constexpr = 20
        elif QTYPE == 6:
            TS: tl.constexpr = 22
        else:
            TS: tl.constexpr = 24
        blk = row_base + (k // 32) * TS
        i = k % 32
        byte = _u8(w_ptr + blk + TS - 16 + (i % 16), mask)
        q = tl.where(i < 16, byte & 15, byte >> 4)
        d = _f16(w_ptr + blk, mask)
        if QTYPE == 6 or QTYPE == 7:
            qh = _u32(w_ptr + blk + TS - 20, mask)
            q = q | (((qh >> i.to(tl.uint32)) & 1).to(tl.int32) << 4)
        if QTYPE == 2:
            val = d * (q - 8).to(tl.float32)
        elif QTYPE == 6:
            val = d * (q - 16).to(tl.float32)
        else:
            val = d * q.to(tl.float32) + _f16(w_ptr + blk + 2, mask)
    elif QTYPE == 10:  # Q2_K: scales[16] | qs[64] | d | dmin
        blk = row_base + (k // 256) * 84
        i = k % 256
        n = i // 128
        j = (i % 128) // 32
        l = i % 32
        q = (_u8(w_ptr + blk + 16 + 32 * n + l, mask) >> (2 * j)) & 3
        sc = _u8(w_ptr + blk + 8 * n + 2 * j + l // 16, mask)
        val = _f16(w_ptr + blk + 80, mask) * (sc & 15).to(tl.float32) * q.to(tl.float32) - _f16(
            w_ptr + blk + 82, mask) * (sc >> 4).to(tl.float32)
    elif QTYPE == 11:  # Q3_K: hmask[32] | qs[64] | scales[12] (6-bit, packed) | d
        blk = row_base + (k // 256) * 110
        i = k % 256
        n = i // 128
        j = (i % 128) // 32
        l = i % 32
        q = (_u8(w_ptr + blk + 32 + 32 * n + l, mask) >> (2 * j)) & 3
        hb = (_u8(w_ptr + blk + l, mask) >> (4 * n + j)) & 1
        q = q - tl.where(hb == 1, 0, 4)
        s = 8 * n + 2 * j + l // 16
        lo = _u8(w_ptr + blk + 96 + (s % 8), mask)
        lo = tl.where(s < 8, lo & 15, lo >> 4)
        hi = (_u8(w_ptr + blk + 104 + (s % 4), mask) >> (2 * (s // 4))) & 3
        val = _f16(w_ptr + blk + 108, mask) * ((lo | (hi << 4)) - 32).to(tl.float32) * q.to(tl.float32)
    elif QTYPE == 23:  # IQ4_XS: d | scales_h u16 | scales_l[4] | qs[128] -> IQ4_NL values
        blk = row_base + (k // 256) * 136
        i = k % 256
        ib = i // 32
        j = i % 32
        ls = (_u8(w_ptr + blk + 4 + ib // 2, mask) >> (4 * (ib % 2))) & 15
        ls = ls | (((_u16(w_ptr + blk + 2, mask) >> (2 * ib)) & 3) << 4)
        byte = _u8(w_ptr + blk + 8 + 16 * ib + (j % 16), mask)
        nib = tl.where(j < 16, byte & 15, byte >> 4)
        val = _f16(w_ptr + blk, mask) * (ls - 32).to(tl.float32) * tl.load(lut_ptr + nib, mask=mask, other=0.0)
    elif QTYPE == 16 or QTYPE == 17 or QTYPE == 22:  # IQ2_XXS / IQ2_XS / IQ2_S: 8-value grid rows
        i = k % 256
        ib = i // 32
        l = (i % 32) // 8
        j = i % 8
        if QTYPE == 16:  # d | per 32: 4 grid bytes, u32 (4 x 7 sign bits | 4-bit scale)
            blk = row_base + (k // 256) * 66
            idx = _u8(w_ptr + blk + 2 + 8 * ib + l, mask)
            aux = _u32(w_ptr + blk + 2 + 8 * ib + 4, mask)
            db = _f16(w_ptr + blk, mask) * (0.5 + (aux >> 28).to(tl.float32)) * 0.25
            sg = _sign7(((aux >> (7 * l).to(tl.uint32)) & 127).to(tl.int32), j)
            g = tl.load(lut_ptr + _K_IQ2XXS + idx * 8 + j, mask=mask, other=0.0)
        elif QTYPE == 17:  # d | qs u16[32] (9-bit grid, 7 sign bits) | scales[8]
            blk = row_base + (k // 256) * 74
            q16 = _u16(w_ptr + blk + 2 + 2 * (4 * ib + l), mask)
            sc = (_u8(w_ptr + blk + 66 + ib, mask) >> (4 * (l // 2))) & 15
            db = _f16(w_ptr + blk, mask) * (0.5 + sc.to(tl.float32)) * 0.25
            sg = _sign7(q16 >> 9, j)
            g = tl.load(lut_ptr + _K_IQ2XS + (q16 & 511) * 8 + j, mask=mask, other=0.0)
        else:  # IQ2_S: d | qs[32] grid low | signs[32] | qh[8] | scales[8]
            blk = row_base + (k // 256) * 82
            idx = _u8(w_ptr + blk + 2 + 4 * ib + l, mask) | ((_u8(w_ptr + blk + 66 + ib, mask) << (8 - 2 * l)) & 0x300)
            sc = (_u8(w_ptr + blk + 74 + ib, mask) >> (4 * (l // 2))) & 15
            db = _f16(w_ptr + blk, mask) * (0.5 + sc.to(tl.float32)) * 0.25
            sg = tl.where(((_u8(w_ptr + blk + 34 + 4 * ib + l, mask) >> j) & 1) == 1, -1.0, 1.0)
            g = tl.load(lut_ptr + _K_IQ2S + idx * 8 + j, mask=mask, other=0.0)
        val = db * g * sg
    elif QTYPE == 18 or QTYPE == 21:  # IQ3_XXS / IQ3_S: 4-value grid rows, two per 8 values
        i = k % 256
        ib = i // 32
        l = (i % 32) // 8
        j = i % 8
        h = j // 4
        if QTYPE == 18:  # d | qs[64] grid bytes | u32[8] (4 x 7 sign bits | 4-bit scale)
            blk = row_base + (k // 256) * 98
            idx = _u8(w_ptr + blk + 2 + 8 * ib + 2 * l + h, mask)
            aux = _u32(w_ptr + blk + 66 + 4 * ib, mask)
            db = _f16(w_ptr + blk, mask) * (0.5 + (aux >> 28).to(tl.float32)) * 0.5
            sg = _sign7(((aux >> (7 * l).to(tl.uint32)) & 127).to(tl.int32), j)
            g = tl.load(lut_ptr + _K_IQ3XXS + idx * 4 + j % 4, mask=mask, other=0.0)
        else:  # IQ3_S: d | qs[64] | qh[8] | signs[32] | scales[4]
            blk = row_base + (k // 256) * 110
            idx = _u8(w_ptr + blk + 2 + 8 * ib + 2 * l + h, mask) | (
                (_u8(w_ptr + blk + 66 + ib, mask) << (8 - 2 * l - h)) & 256)
            sc = (_u8(w_ptr + blk + 106 + ib // 2, mask) >> (4 * (ib % 2))) & 15
            db = _f16(w_ptr + blk, mask) * (1 + 2 * sc).to(tl.float32)
            sg = tl.where(((_u8(w_ptr + blk + 74 + 4 * ib + l, mask) >> j) & 1) == 1, -1.0, 1.0)
            g = tl.load(lut_ptr + _K_IQ3S + idx * 4 + j % 4, mask=mask, other=0.0)
        val = db * g * sg
    elif QTYPE == 19 or QTYPE == 29:  # IQ1_S / IQ1_M: ternary 8-value grid rows + delta
        i = k % 256
        j = i % 8
        if QTYPE == 19:  # d | qs[32] | qh u16[8] (3-bit scale, delta sign, 4 x 3 grid bits)
            blk = row_base + (k // 256) * 50
            ib = i // 32
            l = (i % 32) // 8
            qh = _u16(w_ptr + blk + 34 + 2 * ib, mask)
            idx = _u8(w_ptr + blk + 2 + 4 * ib + l, mask) | (((qh >> (3 * l)) & 7) << 8)
            dl = _f16(w_ptr + blk, mask) * (2 * ((qh >> 12) & 7) + 1).to(tl.float32)
            delta = tl.where((qh & 0x8000) != 0, -0.125, 0.125)
        else:  # IQ1_M: qs[32] | qh[16] (nibble: 3 grid bits, delta sign) | scales u16[4] (+ d in top nibbles)
            blk = row_base + (k // 256) * 56
            g8 = i // 8
            nib = (_u8(w_ptr + blk + 32 + g8 // 2, mask) >> (4 * (g8 % 2))) & 15
            idx = _u8(w_ptr + blk + g8, mask) | ((nib & 7) << 8)
            delta = tl.where((nib & 8) != 0, -0.125, 0.125)
            s0 = _u16(w_ptr + blk + 48, mask)
            s1 = _u16(w_ptr + blk + 50, mask)
            s2 = _u16(w_ptr + blk + 52, mask)
            s3 = _u16(w_ptr + blk + 54, mask)
            dbits = ((s0 >> 12) & 15) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000)
            d = dbits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            s = i // 16
            sc = _u16(w_ptr + blk + 48 + 2 * (s // 4), mask)
            dl = d * (2 * ((sc >> (3 * (s % 4))) & 7) + 1).to(tl.float32)
        g = tl.load(lut_ptr + _K_IQ1S + idx * 8 + j, mask=mask, other=0.0)
        val = dl * (g + delta)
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
    elif quant_type in _WIDE_ONLY:
        from sglang.kernels.ops.gemm.gguf_wide_mv import unpack

        weight, quant_type = unpack(weight[:M], quant_type, N)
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
_DEQUANT_MAX_ROWS = 16384  # up to here a weight is expanded to fp16 at once (64 MB at 2,048 columns)
_HEAD_PART = 4096  # rows of a larger one (LM head) expanded at a time
# Q4_K, Q5_K, Q6_K, IQ4_NL: dense M<=16 mat-vec through the CUDA vecdot kernel.
_VEC_CUDA_TYPES = {12, 13, 14, 20}
_L8_CUDA_TYPES = frozenset((16, 17, 18, 19, 21, 22, 23, 29))


_KQ_MAX_M = int(os.environ.get("SGLANG_PASCAL_KQ_MV_MAX_M", "8"))


_WIDE_ONLY = frozenset((Q6RW, IQ4NLR, IQ4XSR))  # rows only the wide mat-vec and dequantize() read


def wide_mv_enabled() -> bool:
    """Q6_K / Q5_K / Q4_K / IQ4 mat-vecs of any width at the T10's memory speed. SGLANG_PASCAL_WIDE_MV=0: the
    kernels before it."""
    from sglang.srt.pascal import has_tensor_cores

    return os.environ.get("SGLANG_PASCAL_WIDE_MV", "1") != "0" and has_tensor_cores()


def _wide_mv(weight: torch.Tensor, x: torch.Tensor, quant_type: int):
    """matmul() through gguf_wide_mv, 8 rows of x at a time, or None where another kernel is meant to run."""
    M, N = x.shape
    only = quant_type in _WIDE_ONLY
    if not 0 < M <= (FUSED_MAX_M if only else 16) or x.dtype != torch.float16:
        return None
    if not only and (quant_type not in (Q4_K, Q5_K, Q6R_DENSE) or not wide_mv_enabled()):
        return None
    if not only and N == 2048 and M <= 2:  # kq_mv / q6r_mv are as fast there
        return None
    from sglang.kernels.ops.gemm.gguf_wide_mv import gguf_wide_mv, supported

    if not supported(x[:8], weight, quant_type):  # unaligned slice: a copy costs less than the int8 kernel's error
        x = x.clone(memory_format=torch.contiguous_format)
    parts = [x[i : i + 8] for i in range(0, M, 8)]
    if not all(supported(p, weight, quant_type) for p in parts):
        return None
    ys = [gguf_wide_mv(p, weight, quant_type) for p in parts]
    return ys[0] if len(ys) == 1 else torch.cat(ys)


def matmul(weight: torch.Tensor, x: torch.Tensor, quant_type: int, rows: int) -> torch.Tensor:
    """x [M, N] @ dequant(weight)[:rows].T -> [M, rows] in x.dtype."""
    M, N = x.shape
    _check(weight, quant_type, N)
    if x.stride(-1) != 1:
        x = x.contiguous()
    y = _wide_mv(weight[:rows], x, quant_type)
    if y is not None:
        return y
    if quant_type == Q6R_DENSE and 0 < M <= 16 and x.dtype == torch.float16:
        from sglang.srt.pascal.moe_gguf import q6r_mv

        return q6r_mv(x, weight, rows)
    if quant_type in (Q4_K, Q5_K) and 0 < M <= _KQ_MAX_M and N == 2048 and x.dtype == torch.float16:
        from sglang.srt.pascal.moe_gguf import kq_mv, kq_mv_supported

        if M <= 4 and kq_mv_supported(x, weight, quant_type):
            return kq_mv(x, weight, quant_type, rows)
        # 5-8 rows (MTP verify of 4 chats): 4-row kq_mv passes beat the fp32 dequant FMA kernel
        # (2048 x 2048 Q5_K at M = 8: 2 x 26 vs 99 us; fp16 cuBLAS 67 us)
        if M > 4 and all(kq_mv_supported(x[i : i + 4], weight, quant_type) for i in range(0, M, 4)):
            return torch.cat([kq_mv(x[i : i + 4], weight, quant_type, rows) for i in range(0, M, 4)], dim=0)
    if quant_type in _L8_CUDA_TYPES and 0 < M <= 16 and x.dtype == torch.float16:
        # IQ formats: CUDA mat-vec decoding each group of 8 once for all rows (gguf_iq_lane.cuh)
        from sglang.srt.pascal.moe_gguf import l8_mv, l8_mv_supported

        if l8_mv_supported(x, quant_type):
            return l8_mv(x, weight, quant_type, rows)
    if M > FUSED_MAX_M or quant_type == Q6R_DENSE or quant_type in _WIDE_ONLY:
        if rows <= _DEQUANT_MAX_ROWS:
            w = dequantize(weight, quant_type, rows, N, x.dtype)
            return x @ w.T
        # LM head over many rows (prompt logprobs): 970 MB of fp16 at once does not fit
        y = torch.empty((M, rows), dtype=x.dtype, device=x.device)
        for r in range(0, rows, _HEAD_PART):
            part = weight[r : min(rows, r + _HEAD_PART)]
            y[:, r : r + part.shape[0]] = x @ dequantize(part, quant_type, part.shape[0], N, x.dtype).T
        return y
    y = torch.empty((M, rows), dtype=x.dtype, device=x.device)
    if M == 0:
        return y
    if quant_type == Q8_0R and M <= 8:
        # CUDA batched GEMV: ~1.2-2.6x the Triton kernels at M<=8 on P100; slower above
        from . import _q8r_cuda

        out = _q8r_cuda.gemv(weight, x, rows)
        if out is not None:
            return out
    if quant_type == Q8_0R and 8 < M <= 16 and x.dtype == torch.float16:
        from sglang.srt.pascal import has_tensor_cores

        if has_tensor_cores():
            from . import _q8r_cuda

            if (out := _q8r_cuda._gemv_tc(x, [weight], [rows])) is not None:  # one read of the weight
                return out[0]
            # two passes of up to 8 rows
            return torch.cat([matmul(weight, x[i : i + 8], quant_type, rows) for i in range(0, M, 8)])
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
