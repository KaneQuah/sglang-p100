"""FP4 round trip of a step's fp16 keys and values, one CUDA JIT kernel for both.

Same bits as ``fake_quant_compressed_kv``, for cards below sm_89, which the fused
Triton kernel needs. Covers contiguous-able fp16 ``[n, D]`` pairs of one shape, D a
multiple of 16; ``supports`` rejects the rest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        "kv_fp4_fp16",
        cuda_files=["attention/kv_fp4_fp16.cuh"],
        cuda_wrappers=[("run", "kv_fp4_fp16_run")],
    )


def supports(k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        k.is_cuda
        and k.dtype == v.dtype == torch.float16
        and k.dim() == 2
        and k.shape == v.shape
        and k.shape[1] % 16 == 0
    )


def fake_quant_compressed_kv_pair(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    k, v = k.contiguous(), v.contiguous()
    k_out, v_out = torch.empty_like(k), torch.empty_like(v)
    _module().run(k, v, k_out, v_out)
    return k_out, v_out
