"""GGUF weights through Project Neo's kernels (MIT, (c) 2026 JahadTK): routed IQ2 / IQ3 experts on
one card, and dense Q4_K / Q5_K / Q6_K / IQ4_XS matrices whose input is a multiple of 2,048 wide.

Against ``moe_gguf`` on a P100 (IQ3_S, 8 of 256 experts): 115 -> 59 us for one row, 717 -> 344 us for
8, 24.6 -> 8.5 ms for a 1,024-token prompt chunk. Writing is fp32 (error 3e-7 against 2e-4).

Weights are rearranged in place at load (same size): all gates, then all ups, [2, E, I, K], in Neo's
lane-sliced layouts, so no other kernel can read them (their type becomes ``TYPE0 + Neo's type``).

Dense, 1 / 2 / 8 rows and 1,024 tokens: IQ4_XS 8192 x 2048 85 / 84 / 353 us and 4.6 ms -> 47 / 44 / 77 us
and 3.8 ms; Q4_K 12288 x 2048 34 / 55 / 173 us and 6.8 ms -> 43 / 57 / 102 us and 5.5 ms.

SGLANG_PASCAL_NEO_LIB: the built library; unset = off.
"""

from __future__ import annotations

import ctypes as C
import logging
import os

import torch

logger = logging.getLogger(__name__)

TYPE0 = 1000
E, NU, K, I = 256, 8, 2048, 512
MAX_T = int(os.environ.get("SGLANG_PASCAL_NEO_MAX_T", "1024"))  # tokens a launch when reading (Neo's fp16 activation scratch: 18 KB each)
STEP_T = 16  # up to this many rows: the writing kernels
_TYPES = {16: 66, 17: 74, 18: 98, 21: 110, 22: 82}  # bytes per 256 values
_P, _L, _I = C.c_void_p, C.c_long, C.c_int
_lib = None


def enabled() -> bool:
    return bool(os.environ.get("SGLANG_PASCAL_NEO_LIB"))


def lib():
    global _lib
    if _lib is None:
        n = C.CDLL(os.environ["SGLANG_PASCAL_NEO_LIB"])
        n.neo_repack.argtypes = [_I, _P, _L, _L, _P]
        n.neo_h2f.argtypes = [_P] * 6 + [_I] * 3 + [_P]
        n.neo_f2h.argtypes = [_P, _P, _I, _I, _P]
        w = [_I, _P, _L, _I, _P, _L, _I, _I]
        n.neo_moe_step.argtypes = w + [_P] * 12 + [_I] * 3 + [_P]
        n.neo_moe.argtypes = w + [_P] * 12 + [_I] * 3 + [_P]
        n.neo_dense.argtypes = [_I, _P, _L, _L, _L, _P, _P, _P, _P, _I, _P]
        if n.neo_init() or n.neo_gemm_init(MAX_T):
            raise RuntimeError("Neo kernels: no VRAM for their scratch")
        _lib = n
    return _lib


def _p(t: torch.Tensor):
    return t.data_ptr()


def _st(dev):
    return torch.cuda.current_stream(dev).cuda_stream


def take_weights(w1: torch.Tensor, w2: torch.Tensor, t1: int, t2: int):
    """(w1, w2, type1, type2) rearranged for Neo's kernels, or None if they do not apply."""
    if not (t1 in _TYPES and t2 in _TYPES and w1.dim() == 3 and w2.dim() == 3):
        return None
    if tuple(w1.shape) != (E, 2 * I, K // 256 * _TYPES[t1]) or tuple(w2.shape) != (E, K, I // 256 * _TYPES[t2]):
        return None
    n, st = lib(), _st(w1.device)
    w1 = w1.view(E, 2, I, -1).transpose(0, 1).reshape(2 * E, I, -1).contiguous()
    w2 = w2.contiguous()
    a1 = n.neo_repack(t1, _p(w1), K, 2 * E * I, st)
    a2 = n.neo_repack(t2, _p(w2), I, E * K, st)
    if a1 <= 0 or a2 <= 0:
        raise RuntimeError(f"Neo kernels: types {t1} / {t2} could not be rearranged")
    return w1, w2, TYPE0 + a1, TYPE0 + a2


_DENSE = {12: 144, 13: 176, 14: 210, 23: 136}  # bytes per 256 values
_DENSE_MAX_ROWS = 100_000  # the LM head stays on its own kernel: as fast up to 2 rows


def dense_type(quant_type) -> bool:
    return 1100 < int(quant_type) < 1200


def take_dense(w: torch.Tensor, quant_type: int):
    """(w, type) rearranged row by row in place, or None."""
    quant_type = int(quant_type)
    if not enabled() or quant_type not in _DENSE or w.dim() != 2 or not w.is_cuda or not w.is_contiguous():
        return None
    k = w.shape[1] // _DENSE[quant_type] * 256
    if w.shape[1] % _DENSE[quant_type] or k % 2048 or not 0 < w.shape[0] <= _DENSE_MAX_ROWS:
        return None
    a = lib().neo_repack(quant_type, _p(w), k, w.shape[0], _st(w.device))
    if a <= 0:
        raise RuntimeError(f"Neo kernels: dense type {quant_type} could not be rearranged")
    return w, TYPE0 + a


_DENSE_BYTES = {1112: 144, 1113: 176, 1114: 210, 1123: 136}


def dense(x: torch.Tensor, w: torch.Tensor, quant_type: int) -> torch.Tensor:
    """x [T, K] fp16 @ w.T -> [T, rows] fp16"""
    n, dev, qt = lib(), x.device, int(quant_type)
    rows, k = w.shape[0], w.shape[1] // _DENSE_BYTES[qt] * 256
    x = x.contiguous()
    y = torch.empty((x.shape[0], rows), dtype=x.dtype, device=dev)
    for s in range(0, x.shape[0], MAX_T):
        xs = x[s : s + MAX_T]
        T = xs.shape[0]
        xf = torch.empty((T, k), dtype=torch.float32, device=dev)
        yf = torch.empty((T, rows), dtype=torch.float32, device=dev)
        if n.neo_dense(qt - TYPE0, _p(w), w.shape[1], k, rows, _p(xs), _p(xf), _p(yf), _p(y[s:]), T, _st(dev)):
            raise RuntimeError("Neo dense kernels failed (see stderr)")
    return y


def moe(x, w1, w2, topk_weights, topk_ids, type1: int, type2: int, out):
    """Routed experts, x [T, 2048] fp16 -> out [T, 2048] fp16; ids < 0 are skipped."""
    n, dev = lib(), x.device
    x = x.contiguous()
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    wts = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    st = _st(dev)
    weights = (type1 - TYPE0, _p(w1), w1.shape[2], type2 - TYPE0, _p(w2), w2.shape[2], K, I)
    f32 = lambda *s: torch.empty(s, dtype=torch.float32, device=dev)  # noqa: E731
    i32 = lambda *s: torch.empty(s, dtype=torch.int32, device=dev)  # noqa: E731
    for s in range(0, x.shape[0], MAX_T):
        xs, os_ = x[s : s + MAX_T], out[s : s + MAX_T]
        T = xs.shape[0]
        S = T * NU
        xf, id_, wt, y = f32(T, K), i32(S), f32(S), f32(T, K)
        rc = n.neo_h2f(_p(xs), _p(xf), _p(ids[s:]), _p(wts[s:]), _p(id_), _p(wt), T, K, NU, st)
        step = T <= STEP_T
        eg = f32(S, I)
        if step:
            rc |= n.neo_moe_step(*weights, _p(id_), _p(wt), _p(xf), None, None, None, None, None, None, _p(eg), None, _p(y), T, NU, 0, st)
        else:
            # the ups share memory with the down products: read before those are written
            yp, pairs, toks, tiles, nt = f32(S, K), i32(S), i32(S), i32(2 * (S // 16 + 2 * E), 3), i32(4)
            rc |= n.neo_moe(
                *weights, _p(id_), _p(wt), _p(xf), _p(pairs), _p(toks), _p(tiles), _p(nt), _p(eg), _p(yp), _p(eg), _p(yp), _p(y), T, NU, 1, st,
            )
        rc |= n.neo_f2h(_p(y), _p(os_), T, K, st)
        if rc:
            raise RuntimeError("Neo expert kernels failed (see stderr)")
    return out
