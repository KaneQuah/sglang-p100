"""Hyper-connection mix for small batches on Pascal (CUDA JIT, two kernels).

Same math as ``GatedResidual._mix_compute``:

    d[m, r]     = silu(dot(normed[m], down[r]) / hc)                r < 256
    g[m, c*H+j] = sigmoid(dot(d[m], up[c*H+j]))
    out[m, j]   = mean_c(g[m, c*H+j] * normed[m, c*H+j])

On sm_60 the eager chain is two cuBLAS gemvs at ~100 GB/s plus five
elementwise kernels (~63 us at M=1, ~105 us at M>=2 for Qwen4's 8 MB of mix
weights) and runs 80 times per decode step. See
``kernels/jit/csrc/gemm/hc_mix_pascal.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 8  # ties the eager chain at 16 rows
_LOWRANK = 256


@cache_once
def _module() -> Module:
    return load_jit(
        "hc_mix_pascal",
        cuda_files=["gemm/hc_mix_pascal.cuh"],
        cuda_wrappers=[("run", "hc_mix_pascal_run")],
    )


def hc_mix_supported(
    normed: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, hs: int
) -> bool:
    k = hc * hs
    return (
        normed.is_cuda
        and normed.dtype == torch.float16
        and down.dtype == torch.float16
        and up.dtype == torch.float16
        and normed.dim() == 2
        and 0 < normed.shape[0] <= MAX_ROWS
        and normed.is_contiguous()
        and down.is_contiguous()
        and up.is_contiguous()
        and down.shape == (_LOWRANK, k)
        and up.shape == (k, _LOWRANK)
        and hc <= 4
        and k % 1024 == 0
        and hs % 32 == 0
    )


_TICKETS: dict = {}


def _tickets(device: torch.device) -> torch.Tensor:
    # Split-K arrival counters; the kernel leaves them zeroed after each call.
    t = _TICKETS.get(device)
    if t is None:
        t = _TICKETS[device] = torch.zeros(16, dtype=torch.int32, device=device)
    return t


def hc_mix(
    normed: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    m, k = normed.shape
    cols = 1 << (m - 1).bit_length()
    dev = normed.device
    slice_k = 1024 if cols <= 8 else 512
    part = torch.empty((k // slice_k, m, _LOWRANK), dtype=torch.float32, device=dev)
    d = torch.empty((cols, _LOWRANK), dtype=torch.float32, device=dev)
    out = torch.empty((m, hs), dtype=normed.dtype, device=dev)
    _module().run(normed, down, up, part, d, _tickets(dev), out, hc)
    return out
