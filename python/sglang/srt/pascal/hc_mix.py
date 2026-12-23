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

import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.pascal import has_tensor_cores

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 8  # ties the eager chain at 16 rows
_Q8_SLICE = 512  # kQ8Slice in hc_mix_pascal.cuh
_LOWRANK = 256
# Rank 320 (Qwen3.8-Flash-Next) ships BF16 mix weights: Q8_0 copies halve the reads but round them.
_Q8_LOSSY = os.environ.get("SGLANG_PASCAL_HC_Q8_LOSSY", "0") != "0"


@cache_once
def _module(lowrank: int = _LOWRANK) -> Module:
    return load_jit(
        "hc_mix_pascal" if lowrank == _LOWRANK else f"hc_mix_pascal_r{lowrank}",
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-DHC_LOWRANK={lowrank}"] if lowrank != _LOWRANK else None,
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
        and down.shape[0] in (_LOWRANK, 320)
        and down.shape[1] == k
        and up.shape == (k, down.shape[0])
        and hc <= 4
        and k % 1024 == 0
        and k <= 32 * down.shape[0]
        and hs % 32 == 0
    )


_TICKETS: dict = {}


def _tickets(device: torch.device) -> torch.Tensor:
    # Split-K arrival counters; the kernel leaves them zeroed after each call.
    t = _TICKETS.get(device)
    if t is None:
        t = _TICKETS[device] = torch.zeros(64, dtype=torch.int32, device=device)
    return t


def hc_mix(
    normed: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    m, k = normed.shape
    lr = down.shape[0]
    cols = 1 << (m - 1).bit_length()
    dev = normed.device
    slice_k = 1024 if cols <= 8 else 512
    part = torch.empty((k // slice_k, m, lr), dtype=torch.float32, device=dev)
    d = torch.empty((cols, lr), dtype=torch.float32, device=dev)
    out = torch.empty((m, hs), dtype=normed.dtype, device=dev)
    _module(lr).run(normed, down, up, part, d, _tickets(dev), out, hc)
    return out


@cache_once
def _module_q8(lowrank: int = _LOWRANK) -> Module:
    return load_jit(
        "hc_mix_pascal_q8" if lowrank == _LOWRANK else f"hc_mix_pascal_q8_r{lowrank}",
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-DHC_LOWRANK={lowrank}"] if lowrank != _LOWRANK else None,
        cuda_files=["gemm/hc_mix_pascal.cuh"],
        cuda_wrappers=[("run", "hc_mix_pascal_q8_run")],
    )


def quantize_q8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[rows, K] -> int8 [rows, K] and fp32 scale per 32 values [rows, K/32].

    The Qwen4 GGUF stores these weights as Q8_0, so requantizing the fp16
    dequant reproduces the original int8 values."""
    rows, k = w.shape
    blk = w.float().view(rows, k // 32, 32)
    d = blk.abs().amax(-1) / 127.0
    q = torch.round(blk / d.clamp_min(1e-30).unsqueeze(-1)).clamp_(-127, 127)
    return q.to(torch.int8).view(rows, k).contiguous(), d.contiguous()


def dequantize_q8(q: torch.Tensor, d: torch.Tensor, dtype=torch.float16) -> torch.Tensor:
    rows, k = q.shape
    return (q.view(rows, k // 32, 32).float() * d.unsqueeze(-1)).view(rows, k).to(dtype)


def q8_weights_ok(down: torch.Tensor, up: torch.Tensor, hc: int, hs: int) -> bool:
    k = hc * hs
    return (
        down.is_cuda
        and down.dtype == torch.float16
        and up.dtype == torch.float16
        and (down.shape[0] == _LOWRANK or (down.shape[0] == 320 and _Q8_LOSSY))
        and down.shape[1] == k
        and up.shape == (k, down.shape[0])
        and hc <= 4
        and k % _Q8_SLICE == 0
        and k <= 32 * down.shape[0]
        and hs % 32 == 0
    )


def hc_mix_q8_supported(normed: torch.Tensor, hc: int, hs: int) -> bool:
    k = hc * hs
    return (
        normed.is_cuda
        and normed.dtype == torch.float16
        and normed.dim() == 2
        and 0 < normed.shape[0] <= MAX_ROWS_Q8
        and normed.is_contiguous()
        and normed.shape[1] == k
        and hc <= 4
        and k % _Q8_SLICE == 0
        and hs % 32 == 0
    )


MAX_ROWS_Q8 = 8  # 9-16 rows: two calls (one 16-column call is slower)


def hc_mix_q8(
    normed: torch.Tensor,
    down_q: torch.Tensor,
    down_d: torch.Tensor,
    up_q: torch.Tensor,
    up_d: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    m, k = normed.shape
    cols = 1 << (m - 1).bit_length()
    dev = normed.device
    lr = down_q.shape[0]
    part = torch.empty((k // _Q8_SLICE, m, lr), dtype=torch.float32, device=dev)
    d = torch.empty((cols, lr), dtype=torch.float32, device=dev)
    out = torch.empty((m, hs), dtype=normed.dtype, device=dev)
    # the down kernel prefetches the up weights into L2
    _module_q8(lr).run(normed, down_q, down_d, up_q, up_d, part, d, _tickets(dev), out, hc, 1)
    return out


# ---- one-launch fused mix: norm + down + inject logits + up + mix (cooperative grid) ----

@cache_once
def _module_fused() -> Module:
    return load_jit(
        "hc_fused_pascal_q8",
        cuda_files=["gemm/hc_mix_pascal.cuh"],
        cuda_wrappers=[
            ("run", "hc_fused_pascal_q8_run"),
            ("combine", "hc_combine_inj_pascal_run"),
        ],
    )


@cache_once
def _module_tc() -> Module:
    return load_jit("hc_fused_tc_q8", cuda_files=["gemm/hc_tc_turing.cuh"], cuda_wrappers=[("run", "hc_fused_tc_run")])


FUSED_H = 2048  # kFH in hc_mix_pascal.cuh
MAX_ROWS_FUSED = 16
TC_MIN_ROWS = int(os.environ.get("SGLANG_PASCAL_HC_TC_MIN", "3"))  # 9 = never
TC_PASS_ROWS = int(os.environ.get("SGLANG_PASCAL_HC_TC_PASS", "16"))  # rows a pass; 8 = two passes for 9-16
_BARS: dict = {}
_GRID: dict = {}


def _bar(device: torch.device) -> torch.Tensor:
    # grid barrier state (arrival count, generation); the kernel leaves the count at 0
    t = _BARS.get(device)
    if t is None:
        t = _BARS[device] = torch.zeros(2, dtype=torch.int32, device=device)
    return t


def fused_grid(device: torch.device, hc: int) -> int:
    """2 CTAs per SM (128 regs, ~25 KB smem each), a multiple of hc."""
    g = _GRID.get((device, hc))
    if g is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        g = _GRID[(device, hc)] = (2 * sms) // hc * hc
    return g


def fused_ok(hc: int, hs: int, device: torch.device) -> bool:
    if hs != FUSED_H or not 1 <= hc <= 4:
        return False
    g = fused_grid(device, hc)
    rows_per_cta = -(-(256 + hc) // (g // hc))
    return rows_per_cta <= 10 and hc * -(-hs // g) <= 80


def pack_fused(down, up, inject, norm_weight):
    """Q8_0 [down; inject] rows, Q8_0 up, fp32 (1 + norm weight)."""
    dq, dd = quantize_q8(torch.cat([down, inject.to(down.dtype)], 0))
    uq, ud = quantize_q8(up)
    nw = (1.0 + norm_weight.float()).contiguous()
    return dq, dd, uq, ud, nw


def hc_mix_fused(x: torch.Tensor, pack, hc: int, hs: int, eps: float):
    """x: raw residual [M, hc*hs] fp16 (M <= 16). Returns (mixed [M, hs] fp16,
    inject logits [M, hc] fp32 = normed(x) . inject^T). The mixed rows carry their
    fp32 values as ``_f32`` for kernels that compute in fp32 (pascal/neo.py)."""
    dq, dd, uq, ud, nw = pack
    m = x.shape[0]
    dev = x.device
    part = torch.empty(hc * m * (256 + hc), dtype=torch.float32, device=dev)
    rs = torch.empty(hc * m, dtype=torch.float32, device=dev)
    out = torch.empty((m, hs), dtype=x.dtype, device=dev)
    out._f32 = torch.empty((m, hs), dtype=torch.float32, device=dev)
    inj = torch.empty((m, hc), dtype=torch.float32, device=dev)
    # tensor cores from 3 rows (T10: 4 rows 36 vs 48 us, 8 rows 40 vs 76 us; 1-2 rows tie or lose)
    # 9-16 rows (8 chats with MTP): one pass as well, two groups of 8 rows a decoded weight
    tc = TC_MIN_ROWS <= min(m, 8) and has_tensor_cores()
    mod, step = (_module_tc(), TC_PASS_ROWS) if tc else (_module_fused(), MAX_ROWS_FUSED)
    for i in range(0, m, step):
        s = slice(i, i + step)
        n = hc * (min(m, i + step) - i)
        mod.run(
            x[s], nw, dq, dd, uq, ud, part[: n * (256 + hc)], rs[:n], _bar(dev), out[s], out._f32[s], inj[s], hc, eps,
            fused_grid(dev, hc),
        )
    return out, inj


def hc_combine_inj(y: torch.Tensor, res: torch.Tensor, inj: torch.Tensor, hc: int) -> torch.Tensor:
    out = torch.empty_like(res)
    _module_fused().combine(y, res, inj, out, hc)
    return out


# ---- prefill epilogue: out[m, j] = mean_c sigmoid(z[m, cH + j]) * xn[m, cH + j] ----
# One pass over z and xn (fp16, [T, hc * H]) instead of sigmoid, multiply and mean as three
# torch kernels with two [T, hc * H] intermediates (4096 tokens: ~0.9 ms -> ~0.3 ms a call).
import triton
import triton.language as tl


@triton.jit
def _gate_mean_kernel(z_ptr, x_ptr, o_ptr, z_row, x_row, o_row, H, HC: tl.constexpr, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = j < H
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in tl.static_range(HC):
        z = tl.load(z_ptr + m * z_row + c * H + j, mask=ok, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + m * x_row + c * H + j, mask=ok, other=0.0).to(tl.float32)
        acc += x / (1.0 + tl.exp(-z))
    tl.store(o_ptr + m * o_row + j, (acc / HC).to(o_ptr.dtype.element_ty), mask=ok)


def hc_gate_mean(z: torch.Tensor, xn: torch.Tensor, hc: int, hs: int, out_dtype: torch.dtype) -> torch.Tensor:
    """mean over the hc branches of sigmoid(z) * xn; z, xn [T, hc * hs] (row stride 1 inside)."""
    T = z.shape[0]
    out = torch.empty((T, hs), dtype=out_dtype, device=z.device)
    if T == 0:
        return out
    BLOCK = 1024
    _gate_mean_kernel[(T, triton.cdiv(hs, BLOCK))](
        z, xn, out, z.stride(0), xn.stride(0), out.stride(0), hs, HC=hc, BLOCK=BLOCK, num_warps=4,
    )
    return out
