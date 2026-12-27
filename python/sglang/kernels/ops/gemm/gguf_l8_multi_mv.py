"""Mat-vecs of several GGUF matrices with one input, in one launch: a CUDA JIT kernel for Pascal.

Serves F16, Q4_K and the IQ types for 1 or 2 input rows. Decode reads weights that are not in any
cache, so each warp has its next row on the way while it multiplies one. Products are bit for bit
those of the one-matrix kernel (l8_mv_kernel in kernels/jit/csrc/moe/gguf_moe_pascal.cuh).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# ggml type -> bytes of 256 columns
ROW_BYTES = {
    1: 512,
    12: 144,
    16: 66,
    17: 74,
    18: 98,
    19: 50,
    20: 144,
    21: 110,
    22: 82,
    23: 136,
    29: 56,
}
MAX_TOKENS = 2
MAX_MATRICES = 8
_SMEM = 48 * 1024
_MAX_STAGED = 2048  # bytes of one row in shared memory (kRowLoads in the .cuh)


@cache_once
def _module() -> Module:
    return load_jit(
        "gguf_l8_multi_mv",
        cuda_files=["moe/gguf_l8_mv.cuh"],
        cuda_wrappers=[("run", "gguf_l8_multi_mv_run")],
    )


@cache_once
def _blocks(device: torch.device) -> int:
    return 2 * torch.cuda.get_device_properties(device).multi_processor_count


def supports(tokens: int, cols: int, types: tuple[int, ...]) -> bool:
    if not (0 < tokens <= MAX_TOKENS and cols > 0 and cols % 256 == 0):
        return False
    if len(types) > MAX_MATRICES or any(t not in ROW_BYTES for t in types):
        return False
    staged = max(
        ((cols // 256 * ROW_BYTES[t] + 15) // 16 * 16 + 16 for t in types if t != 1),
        default=0,
    )
    x_bytes = tokens * (cols + cols // 8) * 4
    return staged <= _MAX_STAGED and 8 * staged + x_bytes <= _SMEM


def matrix_table(
    matrices: list[tuple[torch.Tensor, int, int]], cols: int
) -> torch.Tensor:
    """The kernel's list of (weight, ggml type, rows). It holds addresses: keep the weights alive."""
    table, start = [], 0
    for weight, qtype, rows in matrices:
        row_bytes = weight.stride(0) * weight.element_size()
        width = weight.shape[1] * weight.element_size()
        if (
            not weight.is_cuda
            or weight.dim() != 2
            or weight.stride(1) != 1
            or weight.shape[0] < rows
            or width < cols // 256 * ROW_BYTES[qtype]
            or (qtype == 1 and (weight.data_ptr() % 16 or row_bytes % 16))
        ):
            raise ValueError(
                f"unexpected layout of a type {qtype} matrix: {weight.shape}"
            )
        table.append((weight.data_ptr(), row_bytes, start, qtype))
        start += rows
    return torch.tensor(table, dtype=torch.int64)


def gguf_l8_multi_mv(
    x: torch.Tensor, table: torch.Tensor, rows: int, relu2_clamp: float = 0.0
) -> torch.Tensor:
    """x [M, K] fp16 @ [W_0; W_1; ..].T -> [M, rows] fp16, rows counted over all matrices.

    ``relu2_clamp`` > 0 returns relu(c * tanh(y / c))^2 instead, rounded to fp16 after each step
    like ``clamped_relu2`` in srt/models/nemotron_shortcut.py.
    """
    if x.stride(-1) != 1:
        x = x.contiguous()
    y = torch.empty((x.shape[0], rows), dtype=x.dtype, device=x.device)
    _module().run(x, table, y, relu2_clamp, _blocks(x.device))
    return y
