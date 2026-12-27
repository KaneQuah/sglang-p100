"""FP32 rows times an FP16 input for a few tokens (router logits): a CUDA JIT kernel.

cuBLAS takes 58 us for 512 x 3072 on a P100, about 110 GB/s.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(cols: int) -> Module:
    return load_jit(
        "fp32_mv",
        str(cols),
        cuda_files=["gemm/fp32_mv.cuh"],
        cuda_wrappers=[("run", f"fp32_mv_run<{cols}>")],
    )


def supports(cols: int) -> bool:
    return cols in (1024, 2048, 3072, 4096)


def fp32_mv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [T, K] fp16 @ w [N, K].T fp32 -> [T, N] fp32."""
    y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    _module(x.shape[1]).run(w, x, y)
    return y
