"""Dense 8-bit block-scaled matrices times prompt chunks in fp16 pairs, a CUDA JIT kernel for Pascal.

Replaces dequantize + cuBLAS hgemm on cards without a faster fp16 path; from Scream-P100 (MIT, see
the .cuh). Weights are int8 with one fp16 or fp32 scale per 32 columns; activations and outputs fp16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_TILE = 128 * 64  # kTok * kRows in the .cuh
# Under this many tiles the columns are split in 4: 56 SMs, 4 blocks each.
_MIN_TILES = 224


@cache_once
def _module() -> Module:
    return load_jit(
        "q8_gemm_half",
        cuda_files=["gemm/q8_gemm_half.cuh"],
        cuda_wrappers=[("run", "q8_gemm_half_run")],
    )


def supports(x: torch.Tensor, rows: int) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.dim() == 2
        and x.shape[0] > 0
        and x.shape[1] % 32 == 0
        and rows % 64 == 0
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
    )


def q8_gemm_half(
    x: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, rows: int
) -> torch.Tensor:
    """x [M, K] @ (q * scales)[:rows].T; q int8 [>=rows, K], scales [>=rows, K / 32]."""
    out = torch.empty((x.shape[0], rows), dtype=x.dtype, device=x.device)
    row_scales = torch.empty((x.shape[0], 2), dtype=torch.float32, device=x.device)
    split = x.shape[0] * rows < _MIN_TILES * _TILE and x.shape[1] % 1024 == 0
    parts = torch.empty(
        x.shape[0] * rows * 4 if split else 0, dtype=torch.float32, device=x.device
    )
    _module().run(
        x,
        q,
        scales,
        row_scales,
        parts,
        out,
        rows,
        q.stride(0) * q.element_size(),
        scales.stride(0) * scales.element_size(),
        int(scales.dtype == torch.float32),
    )
    return out
