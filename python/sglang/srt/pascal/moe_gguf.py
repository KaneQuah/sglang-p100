"""Routed GGUF experts for decode on Pascal: two CUDA kernels (fp32 dequant + FMA).

gate_up + SiLU*mul in one kernel, down + routing weights + sum over the
token's experts in the other; replaces q8_1 quantize, two moe_vec_q, the
activation, the weight multiply and the sum (6 launches). Q4_K / Q5_K / Q6_K.
See ``kernels/jit/csrc/moe/gguf_moe_pascal.cuh``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = int(os.environ.get("SGLANG_PASCAL_MOE_MAX_TOKENS", "64"))
_TYPES = {2: 144, 142: 80, 12: 144, 13: 176, 14: 210, 8: 272, 20: 144, 16: 66, 17: 74, 18: 98, 19: 50, 21: 110, 121: 112, 22: 82, 23: 136, 29: 56}
Q6R = 114  # Q6_K down rows repacked for 16-byte loads (repack_q6k_down)
Q6R_ROW = 432  # 2 super-blocks a row (expert I = 512 on this rank)
Q6R_ROW1 = 224  # 1 super-block a row (experts split across 2 ranks: I = 256)
Q6R_ROWS = {2: Q6R_ROW, 1: Q6R_ROW1}


def q6r_row_bytes(nsb: int) -> int:
    """Q6R row bytes for nsb super-blocks: 210 nsb rounded up to 16 (16-byte loads)."""
    return (210 * nsb + 15) // 16 * 16


def enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_MOE", "1") != "0"


IQ3SR = 121  # IQ3_S expert rows repacked for 16-byte loads (repack_iq3s)
# new byte i of a 112-byte super-block <- old byte _IQ3S_PERM[i] (110 = a zero pad byte)
_IQ3S_PERM = (
    [2 + 8 * k + 2 * g + b for g in range(4) for k in range(8) for b in range(2)]  # grid index pairs by lane
    + [74 + 4 * k + g for g in range(4) for k in range(8)]  # signs by lane
    + list(range(66, 74)) + list(range(106, 110)) + [0, 1, 110, 110]  # qh, scales, d, pad
)


def repack_iq3s(w: torch.Tensor) -> torch.Tensor:
    """IQ3_S expert rows [E, N, 110 nsb] -> [E, N, 112 nsb] (type 121): each lane of the lane-8
    decode reads its 8 grid index pairs, its 8 sign bytes and the shared qh / scales / d with three
    16 / 8 / 16-byte loads instead of ~40 two-byte ones."""
    E, N, B = w.shape
    assert B % 110 == 0, B
    nsb = B // 110
    v = torch.cat([w.view(E, N, nsb, 110), w.new_zeros(E, N, nsb, 1)], dim=-1)
    idx = torch.tensor(_IQ3S_PERM, device=w.device)
    return v.index_select(-1, idx).reshape(E, N, 112 * nsb).contiguous()


def repack_q6k_down(w: torch.Tensor) -> torch.Tensor:
    """Q6_K expert rows of nsb (1 or 2) super-blocks [E, N, 210 nsb] -> Q6R [E, N, q6r_row_bytes(nsb)]:
    [ql|qh sb0 (192)][ql|qh sb1][scales sb0 (16)][scales sb1][d sb0][d sb1][pad] (432 / 224 B)."""
    E, N, B = w.shape
    assert B in (210, 420), B
    nsb = B // 210
    v = w.view(E, N, nsb, 210)
    pad = q6r_row_bytes(nsb) - 210 * nsb
    return torch.cat(
        [
            v[..., :192].reshape(E, N, 192 * nsb),
            v[..., 192:208].reshape(E, N, 16 * nsb),
            v[..., 208:210].reshape(E, N, 2 * nsb),
            torch.zeros(E, N, pad, dtype=w.dtype, device=w.device),
        ],
        dim=-1,
    ).contiguous()


def unpack_q6r(w: torch.Tensor) -> torch.Tensor:
    """Q6R rows [..., 432 / 224] -> Q6_K rows [..., 420 / 210] (for the fallback paths)."""
    lead, rb = w.shape[:-1], w.shape[-1]
    nsb = 2 if rb == Q6R_ROW else 1
    w = w.reshape(-1, rb)
    qlqh = w[:, : 192 * nsb].reshape(-1, nsb, 192)
    sc = w[:, 192 * nsb : 208 * nsb].reshape(-1, nsb, 16)
    d = w[:, 208 * nsb : 210 * nsb].reshape(-1, nsb, 2)
    return torch.cat([qlqh, sc, d], dim=-1).reshape(*lead, 210 * nsb)


# experts split across 4 ranks with a width that is no whole super-block (Qwen3.8-Flash-Next: 640 / 4 = 160):
# down rows in formats with blocks of 32 (IQ4_NL, Q2_0H, Q4_0)
_FLAT_I = 160
_FLAT_ROWS = (160, 640)  # 640 / 4 ranks, or whole experts (--ep-size = ranks)
_FLAT_T1 = frozenset((2, 8, 18, 20, 21, 22, 23))
_FLAT_T2 = frozenset((2, 20, 142))


def _flat_ok(w1, w2, K: int, qtype1: int, qtype2: int) -> bool:
    return (
        w1.shape[1] // 2 in _FLAT_ROWS and qtype1 in _FLAT_T1 and qtype2 in _FLAT_T2 and K % 256 == 0
        and w1.is_contiguous() and w2.is_contiguous() and w1.shape[0] == w2.shape[0]
        and w1.shape[2] == K // 256 * _TYPES[qtype1] and w2.shape[1] == K
        and w2.shape[2] == w1.shape[1] // 2 * _TYPES[qtype2] // 256
    )


def is_q6r(w2, qtype2: int) -> bool:
    return qtype2 == 14 and w2.shape[-1] in (Q6R_ROW, Q6R_ROW1)


def _type2(w2, qtype2: int) -> int:
    return Q6R if is_q6r(w2, qtype2) else qtype2


@cache_once
def _module() -> Module:
    return load_jit(
        "gguf_moe_pascal",
        cuda_files=["moe/gguf_moe_pascal.cuh"],
        cuda_wrappers=[("run", "gguf_moe_pascal_run")],
    )


def moe_supported(x, w1, w2, qtype1: int, qtype2: int) -> bool:
    if not enabled():
        return False
    if is_q6r(w2, qtype2):
        # experts whole on this rank (I = 512) or split across 2 ranks (I = 256)
        I = w1.shape[1] // 2
        return (
            qtype1 in _TYPES
            and x.dtype == torch.float16
            and x.dim() == 2
            and 0 < x.shape[0] <= MAX_TOKENS
            and x.is_contiguous()
            and x.shape[1] == 2048
            and I in (256, 512)
            and w2.shape[2] == q6r_row_bytes(I // 256)
            and w1.shape[2] == 8 * _TYPES[qtype1]
            and w2.shape[1] == 2048
        )
    if qtype1 not in _TYPES or qtype2 not in _TYPES:
        return False
    if x.dtype != torch.float16 or x.dim() != 2 or not (0 < x.shape[0] <= MAX_TOKENS):
        return False
    K = x.shape[1]
    if w1.dim() == 3 and _flat_ok(w1, w2, K, qtype1, qtype2):
        return x.is_contiguous() and K in (512, 1024, 2048, 2560)
    I2 = w1.shape[1]
    I = I2 // 2
    return (
        x.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and K // 256 in (2, 4, 8)
        and K % 256 == 0
        and I in (256, 512)
        and (qtype2 != 14 or I == 512)
        and 0 < x.shape[0] and w1.dim() == 3
        and w1.shape[2] == K // 256 * _TYPES[qtype1]
        and w2.shape[1] == K
        and w2.shape[2] == I // 256 * _TYPES[qtype2]
    )


def moe_gguf(x, w1, w2, topk_weights, topk_ids, qtype1: int, qtype2: int, out=None):
    T, K = x.shape
    topk = topk_ids.shape[1]
    I = w1.shape[1] // 2
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    wts = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    h = torch.empty((T * topk, I), dtype=torch.float32, device=x.device)
    if out is None:
        out = torch.empty_like(x)
    _module().run(x, w1, w2, ids.contiguous(), wts.contiguous(), h, out, qtype1, _type2(w2, qtype2))
    return out


# ---- dense Q6_K mat-vec (LM head) over Q6R rows, K = 2048 ----
Q6R_DENSE_ROW = 1680  # 8 super-blocks; same bytes as the Q6_K row


@cache_once
def _module_mv() -> Module:
    return load_jit(
        "gguf_q6r_mv",
        cuda_files=["moe/gguf_moe_pascal.cuh"],
        cuda_wrappers=[("run", "gguf_q6r_mv_run"), ("l8", "gguf_l8_mv_run"), ("kq", "gguf_kq_mv_run")],
    )


def repack_q6k_dense(w: torch.Tensor) -> torch.Tensor:
    """Q6_K rows [N, 1680] (8 x 210) -> Q6R [N, 1680]:
    [ql|qh sb 0..7 (8 x 192)][scales (8 x 16)][d (8 x 2)]."""
    n = w.shape[0]
    v = w.view(n, 8, 210)
    return torch.cat(
        [v[..., :192].reshape(n, -1), v[..., 192:208].reshape(n, -1), v[..., 208:210].reshape(n, -1)],
        dim=-1,
    ).contiguous()


def unpack_q6r_dense(w: torch.Tensor) -> torch.Tensor:
    n = w.shape[0]
    return torch.cat(
        [w[:, :1536].reshape(n, 8, 192), w[:, 1536:1664].reshape(n, 8, 16), w[:, 1664:].reshape(n, 8, 2)],
        dim=-1,
    ).reshape(n, Q6R_DENSE_ROW)


_SM_BLOCKS: dict = {}


L8_TYPES = frozenset((8, 16, 17, 18, 19, 20, 21, 121, 22, 23, 29))


def l8_mv_supported(x: torch.Tensor, quant_type: int) -> bool:
    M, K = x.shape
    return (
        quant_type in L8_TYPES and x.dtype == torch.float16 and 0 < M <= 16 and K % 256 == 0 and enabled()
    )


def kq_mv_supported(x: torch.Tensor, w: torch.Tensor, quant_type: int) -> bool:
    return (
        quant_type in (12, 13) and x.dtype == torch.float16 and 0 < x.shape[0] <= 4 and x.shape[1] == 2048
        and w.stride(-1) == 1 and w.stride(0) % 16 == 0 and w.data_ptr() % 16 == 0
        and os.environ.get("SGLANG_PASCAL_KQ_MV", "1") != "0"
    )


def kq_mv(x: torch.Tensor, w: torch.Tensor, quant_type: int, rows: int) -> torch.Tensor:
    """x [M <= 4, 2048] fp16 @ dequant(w[:rows]).T for Q4_K / Q5_K rows (16-byte loads)."""
    dev = x.device
    blocks = _SM_BLOCKS.get(dev)
    if blocks is None:
        mult = int(os.environ.get("SGLANG_PASCAL_Q6R_MV_BLOCKS_PER_SM", "2"))
        blocks = _SM_BLOCKS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count * mult
    if x.stride(-1) != 1:
        x = x.contiguous()
    y = torch.empty((x.shape[0], rows), dtype=x.dtype, device=dev)
    _module_mv().kq(x, w, y, quant_type, blocks)
    return y


def l8_mv(x: torch.Tensor, w: torch.Tensor, quant_type: int, rows: int) -> torch.Tensor:
    """x [M, K] fp16 @ dequant(w[:rows]).T for IQ / Q8_0 / IQ4_NL rows; 4 columns per pass."""
    dev = x.device
    blocks = _SM_BLOCKS.get(dev)
    if blocks is None:
        mult = int(os.environ.get("SGLANG_PASCAL_Q6R_MV_BLOCKS_PER_SM", "2"))
        blocks = _SM_BLOCKS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count * mult
    if x.stride(-1) != 1:
        x = x.contiguous()
    m, k = x.shape
    # the kernel stages its 1 / 2 / 4 columns in shared memory (48 KB, 4.5 bytes a value); a wider x
    # (GDN o_proj on one card: 6144) runs as pieces of K whose partial sums are added in fp32
    cols = 1 if m == 1 else 2 if m == 2 else 4
    kmax = 48 * 1024 * 2 // 9 // cols // 256 * 256
    if k > kmax:
        piece = -(-k // 256 // -(-k // kmax)) * 256
        sb = w.shape[1] // (k // 256)
        acc = None
        for o in range(0, k, piece):
            e = min(k, o + piece)
            part = l8_mv(x[:, o:e], w[:, o // 256 * sb : e // 256 * sb], quant_type, rows).float()
            acc = part if acc is None else acc.add_(part)
        return acc.to(x.dtype)
    y = torch.empty((m, rows), dtype=x.dtype, device=dev)
    for s in range(0, m, 4):
        _module_mv().l8(x[s : s + 4], w, y[s : s + 4], quant_type, blocks)
    return y


@cache_once
def _module_mv_tc() -> Module:
    return load_jit("mv_tc", cuda_files=["moe/mv_tc_turing.cuh"], cuda_wrappers=[("run", "mv_tc_run")])


MV_TC_MIN = int(os.environ.get("SGLANG_PASCAL_MV_TC_MIN", "3"))  # rows of x; 9 = never


def mv_tc_ok(m: int, x: torch.Tensor) -> bool:
    """Tensor-core mat-vec (kernels/jit/csrc/moe/mv_tc_turing.cuh): 3-8 rows of x."""
    from sglang.srt.pascal import has_tensor_cores

    return (
        MV_TC_MIN <= m <= 8 and x.dtype == torch.float16 and x.stride(-1) == 1 and x.stride(0) % 8 == 0
        and x.shape[1] % 256 == 0 and x.data_ptr() % 16 == 0 and has_tensor_cores()
    )


def q6r_mv(x: torch.Tensor, w: torch.Tensor, rows: int) -> torch.Tensor:
    """x [M, 2048] fp16 @ dequant(w[:rows]).T -> [M, rows]; 4 columns per pass."""
    dev = x.device
    blocks = _SM_BLOCKS.get(dev)
    if blocks is None:
        mult = int(os.environ.get("SGLANG_PASCAL_Q6R_MV_BLOCKS_PER_SM", "2"))
        blocks = _SM_BLOCKS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count * mult
    if x.stride(-1) != 1:
        x = x.contiguous()
    m = x.shape[0]
    y = torch.empty((m, rows), dtype=x.dtype, device=dev)
    wr = w[:rows]
    s = 0
    while s < m:
        n = min(8, m - s)
        if mv_tc_ok(n, x[s : s + n]):  # one read of the weight for 8 rows
            _module_mv_tc().run(x[s : s + n], wr, y[s : s + n], 114)
        else:
            n = min(4, n)
            _module_mv().run(x[s : s + n], wr, y[s : s + n], blocks)
        s += n
    return y


# ---- prefill: experts grouped by expert, weights decoded once per token tile ----
# 1: fp16 tiles + HFMA2 with fp16 sums over 16 columns (folded to fp32); 0: fp32 FMA;
# 2: tensor cores, fp16 tiles with fp32 sums (sm_75, the default there)
def _pf_mode() -> int:
    from sglang.srt.pascal import has_tensor_cores

    return int(os.environ.get("SGLANG_PASCAL_MOE_PF_F16", "2" if has_tensor_cores() else "1"))


_PF_F16 = _pf_mode()
# tokens a launch: bounds the scratch, S x (I + N) x 4 bytes (2 bytes with tensor cores, whose
# scratch is fp16; more tokens a launch fill the 128-token tiles better)
PF_MAX_CHUNK = int(os.environ.get("SGLANG_PASCAL_MOE_PF_CHUNK", "4096" if _PF_F16 == 2 else "2048"))


def pf_enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_MOE_PF", "1") != "0"


@cache_once
def _module_pf() -> Module:
    return load_jit(
        "gguf_moe_pf_pascal",
        cuda_files=["moe/gguf_moe_pf_pascal.cuh"],
        cuda_wrappers=[("run", "gguf_moe_pf_run")],
    )


# int8 tensor cores for the prefill experts, the default on sm_75. SGLANG_PASCAL_MOE_PF_I8="256,64":
# columns one int8 scale covers in gate / up and in down (64, 128 or 256); "off" = fp16 tensor cores
def _pf_i8() -> tuple:
    v = os.environ.get("SGLANG_PASCAL_MOE_PF_I8", "256,64" if _PF_F16 == 2 else "off")
    return () if v in ("", "off") else tuple(int(g) for g in v.split(","))


_PF_I8 = _pf_i8()
_I8_T1 = frozenset((2, 12, 13, 16, 17, 18, 19, 21, 22, 23, 29, 121))
_I8_T2 = frozenset((2, 12, 13, 16, 17, 18, 20, 21, 22, 23, 114, 121, 142))
# pairs that need a gate / up scale every 128 columns to keep the relative error under 2e-2 (one or two layers a file)
_I8_FINE = frozenset(((12, 12), (13, 13), (21, 22), (121, 22)))


@cache_once
def _module_i8() -> Module:
    return load_jit(
        "gguf_moe_pf_i8",
        cuda_files=["moe/gguf_moe_pf_i8.cuh"],
        cuda_wrappers=[("run", "gguf_moe_i8_run")],
    )


def moe_gguf_prefill_i8(x, w1, w2, topk_weights, topk_ids, qtype1: int, qtype2: int, g1: int = 256, g2: int = 64, out=None):
    """moe_gguf_prefill with int8 weights and activations on the int8 tensor cores."""
    T, K = x.shape
    topk, E, I, N = topk_ids.shape[1], w1.shape[0], w1.shape[1] // 2, w2.shape[1]
    if out is None:
        out = torch.empty((T, N), dtype=x.dtype, device=x.device)
    if (qtype1, qtype2) in _I8_FINE:
        g1 = min(g1, 128)
    x, ids, wts = x.contiguous(), topk_ids.to(torch.int32), topk_weights.float()
    new = lambda *s, dt=torch.float16: torch.empty(s, dtype=dt, device=x.device)
    for s in range(0, T, PF_MAX_CHUNK):
        n = min(T, s + PF_MAX_CHUNK) - s
        S, i32 = n * topk, torch.int32
        _module_i8().run(
            x[s : s + n], w1, w2, ids[s : s + n].contiguous(), wts[s : s + n].contiguous(),
            new(S, dt=i32), new(S, dt=i32), new((S + 127) // 128 + E, 4, dt=i32), new(1, dt=i32),
            new(S, I), new(S, N), new(n, K, dt=torch.int8), new(n, K // g1, dt=torch.float32),
            new(S, I, dt=torch.int8), new(S, I // g2, dt=torch.float32),
            out[s : s + n], qtype1, _type2(w2, qtype2), g1, g2,
        )
    return out


def moe_pf_supported(x, w1, w2, qtype1: int, qtype2: int) -> bool:
    if not pf_enabled() or x.dtype != torch.float16 or x.dim() != 2 or w1.dim() != 3:
        return False
    if qtype1 not in _TYPES:
        return False
    t2 = _type2(w2, qtype2)
    if t2 not in _TYPES and t2 != Q6R or t2 == 14:
        return False
    K, I2, N = x.shape[1], w1.shape[1], w2.shape[1]
    I = I2 // 2
    if I in _FLAT_ROWS:
        return _flat_ok(w1, w2, K, qtype1, qtype2)
    return (
        K % 256 == 0
        and I % 256 == 0
        and N == K
        and N % 256 == 0
        and (t2 != Q6R or I in (256, 512))
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1.shape[2] == K // 256 * _TYPES[qtype1]
        and w2.shape[2] == (q6r_row_bytes(I // 256) if t2 == Q6R else I // 256 * _TYPES[t2])
        and w1.shape[0] == w2.shape[0]
    )


def moe_gguf_prefill(x, w1, w2, topk_weights, topk_ids, qtype1: int, qtype2: int, out=None):
    """Routed experts for many tokens: x [T, K] fp16 -> out [T, K] fp16 (EP: ids < 0 skipped)."""
    if _PF_I8 and _PF_F16 == 2 and qtype1 in _I8_T1 and _type2(w2, qtype2) in _I8_T2:
        return moe_gguf_prefill_i8(x, w1, w2, topk_weights, topk_ids, qtype1, qtype2, *_PF_I8, out=out)
    T, K = x.shape
    topk = topk_ids.shape[1]
    E, I = w1.shape[0], w1.shape[1] // 2
    N = w2.shape[1]
    if out is None:
        out = torch.empty((T, N), dtype=x.dtype, device=x.device)
    if x.stride(-1) != 1 or not x.is_contiguous():
        x = x.contiguous()
    ids = topk_ids.to(torch.int32) if topk_ids.dtype != torch.int32 else topk_ids
    wts = topk_weights.float() if topk_weights.dtype != torch.float32 else topk_weights
    t2 = _type2(w2, qtype2)
    for s in range(0, T, PF_MAX_CHUNK):
        e_ = min(T, s + PF_MAX_CHUNK)
        n = e_ - s
        S = n * topk
        bt = 64 if S >= int(os.environ.get("SGLANG_PASCAL_MOE_PF_BT64", "128")) * E and I != _FLAT_I else 32
        if _PF_F16 == 2:
            bt = 128
        dev = x.device
        list_ = torch.empty(S, dtype=torch.int32, device=dev)
        pos = torch.empty(S, dtype=torch.int32, device=dev)
        tiles = torch.empty(((S + bt - 1) // bt + E, 4), dtype=torch.int32, device=dev)
        nt = torch.empty(1, dtype=torch.int32, device=dev)
        sdt = torch.float16 if _PF_F16 == 2 else torch.float32
        h = torch.empty((S, I), dtype=sdt, device=dev)
        y = torch.empty((S, N), dtype=sdt, device=dev)
        _module_pf().run(
            x[s:e_], w1, w2, ids[s:e_].contiguous(), wts[s:e_].contiguous(),
            list_, pos, tiles, nt, h, y, out[s:e_], qtype1, t2, bt, _PF_F16,
        )
    return out
