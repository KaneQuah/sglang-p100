"""GGUF (llama.cpp) weight kernels for Pascal: ``sgl_kernel.quantization`` stand-in.

The sgl_kernel versions use dp4a / int8 MMQ (sm_61+, and tensor cores where
available). Pascal sm_60 has neither, so these keep the weights packed in the
GGUF block format and dequantize inside Triton kernels with fp16 activations
and fp32 accumulation ("a8" in the names is kept for API compatibility only;
activations are not quantized).

Supported quant types: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL (tuned paths); Q4_0, Q4_1, Q5_0, Q5_1,
Q2_K, Q3_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M (element-wise
decode in _dequant_tile: correct, not tuned).
"""

from __future__ import annotations

import torch

from sglang.srt.pascal.sgl_kernel_shim import _Unavailable
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _k

__all__ = ["ggml_dequantize", "ggml_mul_mat_vec_a8", "ggml_mul_mat_a8", "ggml_moe_a8"]


def ggml_dequantize(weight: torch.Tensor, quant_type: int, M: int, N: int, dtype: torch.dtype) -> torch.Tensor:
    """Packed GGUF rows ``weight`` (uint8 [M, bytes_per_row]) -> dense [M, N] of ``dtype``."""
    qt = int(quant_type)
    rows = weight.shape[0]
    if qt in _k.QUANT_SIZES and rows != M:
        # Callers differ on (m, n): sgl_kernel only uses m * n and returns [m, n].
        # apply_gguf_embedding passes (hidden, tokens) for [tokens, bytes] rows.
        bs, ts = _k.QUANT_SIZES[qt]
        cols = weight.shape[1] // ts * bs
        if rows * cols == M * N:
            return _k.dequantize(weight, qt, rows, cols, dtype).view(M, N)
    return _k.dequantize(weight, qt, M, N, dtype)


def ggml_mul_mat_vec_a8(weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int) -> torch.Tensor:
    """``x @ dequant(weight).T``: x [M, N] fp16 -> [M, row] in x.dtype."""
    return _k.matmul(weight, x, int(quant_type), row)


def ggml_mul_mat_a8(weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int) -> torch.Tensor:
    """Same contract as :func:`ggml_mul_mat_vec_a8` (any M)."""
    return _k.matmul(weight, x, int(quant_type), row)


# GGUF MoE kernel: not ported yet.
ggml_moe_a8 = _Unavailable("quantization.ggml_moe_a8")
