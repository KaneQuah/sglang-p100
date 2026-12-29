"""Dense GGUF mat-vec for Q4_K, Q5_K and Q6_K matrices of more than 2,048 columns: a CUDA JIT kernel for Pascal.

Takes fp16 inputs, two rows a pass. Q6_K rows (210 bytes per 256 columns) come rearranged by ``q6r_rows`` so that
every load is 16 bytes. Narrower matrices have ``gguf_moe_pascal.cuh``'s kernels for 2,048 columns; other cards and
fp32 inputs have ``gguf_mmvq`` and ``gguf_fma_mv``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

Q4_K, Q5_K, Q6R = 12, 13, 114
SB_BYTES = {Q4_K: 144, Q5_K: 176, Q6R: 210}  # bytes of 256 columns
MIN_COLS = 2048  # exclusive
_SMEM = 48 * 1024


@cache_once
def _module() -> Module:
    return load_jit(
        "gguf_kq_wide_mv",
        cuda_files=["gemm/gguf_kq_wide_mv.cuh"],
        cuda_wrappers=[("run", "gguf_kq_wide_mv_run")],
    )


@cache_once
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def q6r_row_bytes(cols: int) -> int:
    """Bytes of a Q6R row, padded for 16-byte loads."""
    return (cols // 256 * SB_BYTES[Q6R] + 15) // 16 * 16


def q6r_rows(w: torch.Tensor) -> torch.Tensor:
    """Q6_K rows [N, 210 S] -> Q6R rows [N, q6r_row_bytes]: per super-block the 6-bit values (192 bytes), then all
    scales (16 bytes each), then all d (2 bytes each)."""
    n, width = w.shape
    sb = width // 210
    v = w.view(n, sb, 210)
    out = w.new_zeros(n, q6r_row_bytes(256 * sb))
    out[:, : 192 * sb] = v[..., :192].reshape(n, -1)
    out[:, 192 * sb : 208 * sb] = v[..., 192:208].reshape(n, -1)
    out[:, 208 * sb : 210 * sb] = v[..., 208:].reshape(n, -1)
    return out


def supports(x: torch.Tensor, weight: torch.Tensor, quant_type: int) -> bool:
    cols = x.shape[1]
    return (
        x.dtype == torch.float16
        and quant_type in SB_BYTES
        and cols > MIN_COLS
        and cols % 256 == 0
        and weight.stride(-1) == 1
        and weight.stride(0) % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


def gguf_kq_wide_mv(
    x: torch.Tensor, weight: torch.Tensor, quant_type: int, rows: int
) -> torch.Tensor:
    """``x [M, K] fp16 @ dequant(weight[:rows]).T -> [M, rows]`` fp16; sums in fp32."""
    if x.stride(-1) != 1 or (x.shape[0] > 1 and x.stride(0) % 4) or x.data_ptr() % 8:
        x = x.clone(memory_format=torch.contiguous_format)
    tokens, cols = x.shape
    y = torch.empty((tokens, rows), dtype=x.dtype, device=x.device)
    for s in range(0, tokens, 2):
        xs = x[s : s + 2]
        m = xs.shape[0]
        # x and its sums over 16 columns do not fit shared memory: partial sums
        pieces = m * (cols + cols // 16) * 4 > _SMEM
        part = torch.empty(m * rows if pieces else 0, device=x.device)
        _module().run(
            xs, weight, y[s : s + 2], part, quant_type, _sms(x.device)
        )
    return y
