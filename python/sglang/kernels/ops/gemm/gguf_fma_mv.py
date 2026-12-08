"""GGUF mat-vec with fp32 dequant + FMA (GPUs without int8 dot, e.g. Pascal sm_60).

Dense: ``gguf_fma_dense(x [T, K], w [rows, packed])`` -> ``[T, rows]``.
MoE:   ``gguf_fma_moe(x, w [E, rows, packed], ids [pairs])`` -> ``[pairs, rows]``,
same contract as ``gguf_moe_a8_vec`` (negative ids give zero rows).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_TYPES = (1, 8, 12, 13, 14, 20, 1008)  # F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, Q8_0R


@cache_once
def _module(dtype: torch.dtype, quant_type: int) -> Module:
    args = make_cpp_args(dtype, quant_type)
    return load_jit(
        "gguf_fma_mv",
        *args,
        cuda_files=["gemm/gguf_fma_mv.cuh"],
        cuda_wrappers=[("run", f"gguf_fma_mv<{args}>")],
    )


def _cols(n: int) -> int:
    for c in (1, 2, 4, 8):
        if n <= c:
            return c
    return 16


_EMPTY = {}


def _empty(device) -> torch.Tensor:
    t = _EMPTY.get(device)
    if t is None:
        t = _EMPTY[device] = torch.empty(0, dtype=torch.int32, device=device)
    return t


def supported(quant_type: int, k: int, dtype: torch.dtype) -> bool:
    return quant_type in SUPPORTED_TYPES and k % 256 == 0 and dtype == torch.float16


def gguf_fma_dense(
    x: torch.Tensor, weight: torch.Tensor, quant_type: int, rows: int
) -> torch.Tensor:
    """F16 weights (quant_type 1) are passed as their [rows, K] fp16 tensor."""
    if weight.dtype != torch.uint8:
        weight = weight.view(torch.uint8)
    tokens = x.shape[0]
    out = torch.empty((tokens, rows), dtype=x.dtype, device=x.device)
    e = _empty(x.device)
    _module(x.dtype, int(quant_type)).run(
        x, weight[:rows].unsqueeze(0), out, e, e, _cols(tokens), 1
    )
    return out


def gguf_fma_moe(
    x: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    top_k: int,
    quant_type: int,
    rows: int,
    items: Optional[torch.Tensor] = None,
    cols: int = 1,
) -> torch.Tensor:
    """x [tokens, K]; ids [tokens, top_k] int32 -> [tokens * top_k, rows].

    Pair p uses input row p // top_k. ``items`` ([n, cols] pair lists, -1 padded,
    one expert per list) lets several pairs share a weight pass.
    """
    flat = ids.reshape(-1)
    pairs = flat.numel()
    out = torch.empty((pairs, rows), dtype=x.dtype, device=x.device)
    if items is None:
        items, cols = _empty(x.device), 1
    _module(x.dtype, int(quant_type)).run(
        x, weight, out, flat, items, cols, top_k
    )
    return out
