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
_TYPES = {12: 144, 13: 176, 14: 210}
Q6R = 114  # Q6_K down rows repacked for 16-byte loads (repack_q6k_down)
Q6R_ROW = 432


def enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_MOE", "1") != "0"


def repack_q6k_down(w: torch.Tensor) -> torch.Tensor:
    """Q6_K expert rows of 2 super-blocks [E, N, 420] -> Q6R [E, N, 432]:
    [ql|qh sb0 (192)][ql|qh sb1][scales sb0 (16)][scales sb1][d sb0][d sb1][pad 12]."""
    E, N, B = w.shape
    assert B == 420, B
    v = w.view(E, N, 2, 210)
    return torch.cat(
        [
            v[..., :192].reshape(E, N, 384),
            v[..., 192:208].reshape(E, N, 32),
            v[..., 208:210].reshape(E, N, 4),
            torch.zeros(E, N, 12, dtype=w.dtype, device=w.device),
        ],
        dim=-1,
    ).contiguous()


def unpack_q6r(w: torch.Tensor) -> torch.Tensor:
    """Q6R rows [..., 432] -> Q6_K rows [..., 420] (for the prefill path)."""
    lead = w.shape[:-1]
    w = w.reshape(-1, Q6R_ROW)
    qlqh = w[:, :384].reshape(-1, 2, 192)
    sc = w[:, 384:416].reshape(-1, 2, 16)
    d = w[:, 416:420].reshape(-1, 2, 2)
    return torch.cat([qlqh, sc, d], dim=-1).reshape(*lead, 420)


def is_q6r(w2, qtype2: int) -> bool:
    return qtype2 == 14 and w2.shape[-1] == Q6R_ROW


def _type2(w2, qtype2: int) -> int:
    return Q6R if qtype2 == 14 and w2.shape[2] == Q6R_ROW else qtype2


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
    if qtype2 == 14 and w2.shape[2] == Q6R_ROW:
        return (
            qtype1 in (12, 13)
            and x.dtype == torch.float16
            and x.dim() == 2
            and 0 < x.shape[0] <= MAX_TOKENS
            and x.is_contiguous()
            and x.shape[1] == 2048
            and w1.shape[1] == 1024
            and w1.shape[2] == 8 * _TYPES[qtype1]
            and w2.shape[1] == 2048
        )
    if qtype1 not in _TYPES or qtype2 not in _TYPES:
        return False
    if x.dtype != torch.float16 or x.dim() != 2 or not (0 < x.shape[0] <= MAX_TOKENS):
        return False
    K = x.shape[1]
    I2 = w1.shape[1]
    I = I2 // 2
    return (
        x.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and K // 256 in (2, 4, 8)
        and K % 256 == 0
        and I == 512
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
