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

import contextlib
import ctypes as C
import logging
import os

import torch

logger = logging.getLogger(__name__)

TYPE0 = 1000
E, NU, K, I = 256, 8, 2048, 512
MAX_T = int(os.environ.get("SGLANG_PASCAL_NEO_MAX_T", "1024"))  # tokens a launch when reading (Neo's fp16 activation scratch: 18 KB each)
BLOCK_T = int(os.environ.get("SGLANG_PASCAL_NEO_BLOCK_T", "8"))  # rows the fused MoE block takes; 0 = off
PARTS = os.environ.get("SGLANG_PASCAL_NEO_PARTS", "1") != "0"  # projections leave their split sums to the combine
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
        n.neo_dense_parts.argtypes = [_I, _P, _L, _L, _L, _P, _P, _P, _I, _P]
        n.neo_block_in.argtypes = [_P, _L] + [_P] * 7 + [_I, _P]
        n.neo_block_out.argtypes = [_P, _L] + [_P] * 4 + [_I, _P]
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


_f32_out = 0  # rows up to which dense() answers in fp32


@contextlib.contextmanager
def f32_out(on: bool = True, prompt: bool = False):
    """Inside, ``dense`` returns a writing step's output in fp32: no conversion, for a reader that takes both.
    Up to 8 rows of a split matrix (K > 2048) come back as [parts, T, rows], for the reader to add up over parts:
    a launch less. The hyper-connection's combine does; ``whole`` for others. ``prompt``: a prompt's output too."""
    global _f32_out
    old, _f32_out = _f32_out, (MAX_T if prompt else STEP_T) if on and enabled() else 0
    try:
        yield
    finally:
        _f32_out = old


def whole(y: torch.Tensor) -> torch.Tensor:
    return y.sum(0) if y.dim() == 3 else y


def dense(x: torch.Tensor, w: torch.Tensor, quant_type: int) -> torch.Tensor:
    """x [T, K] fp16 (with ``_f32``: its fp32 values) or fp32 @ w.T -> [T, rows] fp16, or fp32 under ``f32_out``"""
    n, dev, qt = lib(), x.device, int(quant_type)
    rows, k = w.shape[0], w.shape[1] // _DENSE_BYTES[qt] * 256
    f32 = lambda *s: torch.empty(s, dtype=torch.float32, device=dev)  # noqa: E731
    x, x32 = x.contiguous(), x if x.dtype == torch.float32 else getattr(x, "_f32", None)
    if x.shape[0] > MAX_T:
        x, x32 = x.half(), None
    keep = x.shape[0] <= _f32_out
    if keep and PARTS and 0 < x.shape[0] <= 8 and k > 2048:
        T = x.shape[0]
        xf, y = f32(T, k) if x32 is None else x32, f32(k // 2048, T, rows)
        if n.neo_dense_parts(
            qt - TYPE0, _p(w), w.shape[1], k, rows, None if x32 is not None else _p(x), _p(xf), _p(y), T, _st(dev),
        ):
            raise RuntimeError("Neo dense kernels failed (see stderr)")
        return y
    y = None if keep else torch.empty((x.shape[0], rows), dtype=torch.float16, device=dev)
    for s in range(0, x.shape[0], MAX_T):
        T = min(MAX_T, x.shape[0] - s)
        xf, yf = f32(T, k) if x32 is None else x32, f32(T, rows)
        if n.neo_dense(
            qt - TYPE0, _p(w), w.shape[1], k, rows, None if x32 is not None else _p(x[s:]), _p(xf), _p(yf),
            None if keep else _p(y[s:]), T, _st(dev),
        ):
            raise RuntimeError("Neo dense kernels failed (see stderr)")
    return yf if keep else y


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


def _block_plan(block):
    """Weights of a Qwen MoE block for ``block_forward``, or None (cached on the block)."""
    plan = getattr(block, "_neo_block_plan", False)
    if plan is not False:
        return plan
    from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _k

    plan, ex, se, cfg = None, block.experts, block.shared_expert, block.topk.topk_config
    if se is not None and block.shared_expert_gate is not None and not block.enable_shared_expert_fusion:
        gu, dn = getattr(se.gate_up_proj, "qweight", None), getattr(se.down_proj, "qweight", None)
        rw, sg = block.gate.weight, block.shared_expert_gate.weight
        w1, w2 = getattr(ex, "w13_qweight", None), getattr(ex, "w2_qweight", None)
        if gu is not None and dn is not None and w1 is not None and w2 is not None:
            t1, t2 = int(ex.w13_qweight_type.weight_type), int(ex.w2_qweight_type.weight_type)
            shards = sorted((getattr(gu, "shard_offset_map", None) or {}).items(), key=lambda kv: kv[1][0])
            if (
                dense_type(t1) and dense_type(t2)
                and [tuple(v) for _, v in shards] == [(0, I, 2176), (I, 2 * I, 2176)] and shards[0][0] in (0, "0", "gate")
                and set(se.gate_up_proj.qweight_type.shard_weight_type.values()) == {_k.Q8_0R}
                and se.down_proj.qweight_type.weight_type == _k.Q8_0R
                and tuple(dn.shape) == (K, 544)
                and rw.dtype == sg.dtype == torch.float16 and tuple(rw.shape) == (E, K) and rw.is_contiguous() and sg.numel() == K
                and cfg.top_k == NU and cfg.renormalize and (cfg.routed_scaling_factor or 1.0) == 1.0
                and getattr(cfg, "correction_bias", None) is None
            ):
                plan = (gu, dn, rw, sg.reshape(-1).contiguous(), w1, w2, t1, t2)
    if plan is None:
        logger.info("Neo MoE block: layer %s stays on the per-op path", getattr(block, "layer_id", "?"))
    block._neo_block_plan = plan
    return plan


def block_forward(block, x: torch.Tensor):
    """The whole MoE block (router, 8 routed experts, gated shared expert) of a writing step in
    five launches, x [T <= BLOCK_T, 2048] fp16 -> fp16, or None."""
    T, dev = x.shape[0], x.device
    if not enabled() or not 0 < T <= BLOCK_T or x.dtype != torch.float16 or x.shape[1] != K:
        return None
    plan = _block_plan(block)
    if plan is None:
        return None
    from sglang.srt.pascal.sgl_kernel_shim import _pascal_small

    gu, dn, rw, sgw, w1, w2, t1, t2 = plan
    n, st, x = lib(), _st(dev), x.contiguous()
    f32 = lambda *s: torch.empty(s, dtype=torch.float32, device=dev)  # noqa: E731
    xf, h, sg, logits, eg, y = f32(T, K), f32(T, I), f32(T), f32(T, E), f32(T * NU, I), f32(T, K)
    rc = n.neo_block_in(_p(gu), gu.shape[1], _p(sgw), _p(rw), _p(x), _p(xf), _p(h), _p(sg), _p(logits), T, st)
    wt, ids = _pascal_small.route_softmax_topk(logits, NU, True, 1.0)
    rc |= n.neo_moe_step(
        t1 - TYPE0, _p(w1), w1.shape[2], t2 - TYPE0, _p(w2), w2.shape[2], K, I, _p(ids), _p(wt), _p(xf),
        None, None, None, None, None, None, _p(eg), None, _p(y), T, NU, 0, st,
    )
    out = torch.empty_like(x)
    rc |= n.neo_block_out(_p(dn), dn.shape[1], _p(h), _p(sg), _p(y), _p(out), T, st)
    if rc:
        raise RuntimeError("Neo MoE block kernels failed (see stderr)")
    return out
