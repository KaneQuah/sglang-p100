"""One launch for a step of a wide (multi-stream) residual: write a branch, read the next ones.

A CUDA JIT kernel, one block a token; see kernels/jit/csrc/elementwise/stream_residual.cuh.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(
    dtype: torch.dtype, streams: int, dim: int, updates: int, reads: int
) -> Module:
    cpp = {torch.float32: "fp32_t", torch.float16: "fp16_t"}[dtype]
    args = (cpp, *map(str, (streams, dim, updates, reads)))
    return load_jit(
        "stream_residual",
        *args,
        cuda_files=["elementwise/stream_residual.cuh"],
        cuda_wrappers=[("run", f"stream_residual_run<{', '.join(args)}>")],
    )


def supports(dim: int) -> bool:
    return dim % 1024 == 0 if dim >= 1024 else dim > 0 and dim % 128 == 0


def stream_residual(
    streams: torch.Tensor,
    reads: list[tuple[torch.Tensor, torch.Tensor]],
    eps: float,
    updates: tuple[torch.Tensor, ...] = (),
    retention: torch.Tensor | None = None,
    write: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """``streams`` [T, S, D] = retention * streams + write * sum(updates), in place; then for each of
    1 or 2 ``reads`` (weight [S], norm [D]) the RMS-normalized weighted sum, [T, D] fp16.

    ``updates``: up to two [T, D] fp16 tensors; without any, the streams (fp32 or fp16) are only read.
    """
    tokens, num_streams, dim = streams.shape
    outs = [
        torch.empty((tokens, dim), dtype=torch.float16, device=streams.device)
        for _ in reads
    ]
    # The .cuh ignores what stands in for an absent tensor.
    (w0, n0), (w1, n1) = reads[0], reads[-1]
    u0, u1 = (updates[0], updates[-1]) if updates else (w0, w0)
    module = _module(streams.dtype, num_streams, dim, len(updates), len(reads))
    module.run(
        streams,
        w0 if retention is None else retention,
        w0 if write is None else write,
        u0, u1, w0, n0, outs[0], w1, n1, outs[-1], eps,
    )  # fmt: skip
    return outs


def rms_norm_fp16(
    x: torch.Tensor, norm: torch.Tensor, one: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMSNorm of x [T, D] fp16 with FP32 arithmetic; ``one``: a [1] fp32 tensor holding 1."""
    return stream_residual(x.unsqueeze(1), [(one, norm)], eps)[0]
