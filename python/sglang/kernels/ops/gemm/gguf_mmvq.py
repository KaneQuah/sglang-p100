"""Dense GGUF mat-vec for up to 16 tokens (llama.cpp mmvq, ncols_y > 1)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_TYPES = (8, 12, 13, 14, 20)  # Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL


@cache_once
def _jit_gguf_mmvq_module(dtype: torch.dtype, quant_type: int) -> Module:
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Unsupported GGUF mmvq input dtype: {dtype}")
    if quant_type not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported GGUF mmvq quantization type: {quant_type}")
    args = make_cpp_args(dtype, quant_type)
    return load_jit(
        "gguf_mmvq_multi",
        *args,
        cuda_files=["gemm/gguf_mmvq_multi.cuh"],
        cuda_wrappers=[("project", f"gguf_mmvq_a8<{args}>")],
    )


def gguf_mmvq_a8(
    input: torch.Tensor, weight: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    """``input [T, K] @ dequant(weight[row, packed]).T -> [T, row]`` (T <= 65535)."""
    tokens = input.shape[0]
    output = torch.empty((tokens, row), dtype=input.dtype, device=input.device)
    padded = (input.shape[1] + 511) // 512 * 512
    quantized_input = torch.empty(
        (tokens, padded // 32 * 9), dtype=torch.int32, device=input.device
    )
    _jit_gguf_mmvq_module(input.dtype, int(quant_type)).project(
        input, weight, output, quantized_input, row, tokens
    )
    return output
