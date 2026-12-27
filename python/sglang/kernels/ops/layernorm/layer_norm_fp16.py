"""LayerNorm of FP16 rows with FP32 arithmetic in one launch: a CUDA JIT kernel, a block a row.

torch takes three launches for it (to FP32, the norm, to FP16): 33 us for a row of 3,072 on a P100.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(dim: int) -> Module:
    return load_jit(
        "layer_norm_fp16",
        str(dim),
        cuda_files=["elementwise/layer_norm_fp16.cuh"],
        cuda_wrappers=[("run", f"layer_norm_fp16_run<{dim}>")],
    )


def supports(dim: int) -> bool:
    return dim % 1024 == 0 if dim >= 1024 else dim > 0 and dim % 128 == 0


def layer_norm_fp16(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    """LayerNorm of x [T, D] fp16 with weight and bias [D] fp32 -> [T, D] fp16."""
    x = x.contiguous()
    y = torch.empty_like(x)
    _module(x.shape[1]).run(x, weight, bias, y, eps)
    return y
