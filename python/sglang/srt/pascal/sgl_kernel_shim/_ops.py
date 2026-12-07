"""Pascal implementations of the ``sgl_kernel`` ops on the serving hot path.

Signatures and in-place semantics follow ``sgl_kernel`` (see
``sglang/kernels/aot/python/sgl_kernel/elementwise.py``). Reductions run in
fp32; results are cast back to the input dtype. Pascal has no bf16 arithmetic,
so models should be served in fp16, but bf16 tensors work (fp32 math).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

__all__ = [
    "rmsnorm",
    "fused_add_rmsnorm",
    "gemma_rmsnorm",
    "gemma_fused_add_rmsnorm",
    "silu_and_mul",
    "gelu_and_mul",
    "gelu_tanh_and_mul",
    "moe_sum",
    "moe_sum_reduce",
    "weak_ref_tensor",
]


# --------------------------------------------------------------------- norms


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    stride_x,
    stride_res,
    stride_out,
    n_cols,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    GEMMA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(res_ptr + row * stride_res + cols, x.to(res_ptr.dtype.element_ty), mask=mask)
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if GEMMA:
        w = w + 1.0
    y = x * rstd * w
    tl.store(out_ptr + row * stride_out + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_rmsnorm(x, residual, weight, out, eps, gemma):
    n_cols = x.shape[-1]
    x2 = x.reshape(-1, n_cols)
    out2 = out.reshape(-1, n_cols)
    res2 = residual.reshape(-1, n_cols) if residual is not None else x2
    if x2.stride(-1) != 1 or out2.stride(-1) != 1 or res2.stride(-1) != 1:
        raise ValueError("rmsnorm: last dimension must be contiguous")
    n_rows = x2.shape[0]
    if n_rows == 0:
        return
    block = triton.next_power_of_2(n_cols)
    num_warps = min(max(block // 256, 1), 16)
    _rmsnorm_kernel[(n_rows,)](
        x2,
        res2,
        weight,
        out2,
        x2.stride(0),
        res2.stride(0),
        out2.stride(0),
        n_cols,
        eps,
        HAS_RESIDUAL=residual is not None,
        GEMMA=gemma,
        BLOCK=block,
        num_warps=num_warps,
    )


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(input)
    _launch_rmsnorm(input, None, weight, out, eps, gemma=False)
    return out


def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    enable_pdl: Optional[bool] = None,
) -> None:
    _launch_rmsnorm(input, residual, weight, input, eps, gemma=False)


def gemma_rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(input)
    _launch_rmsnorm(input, None, weight, out, eps, gemma=True)
    return out


def gemma_fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    enable_pdl: Optional[bool] = None,
) -> None:
    _launch_rmsnorm(input, residual, weight, input, eps, gemma=True)


# --------------------------------------------------------- gated activations

_ACT_SILU, _ACT_GELU, _ACT_GELU_TANH = 0, 1, 2


@triton.jit
def _act_and_mul_kernel(
    x_ptr, out_ptr, stride_x, stride_out, d, ACT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < d
    a = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * stride_x + d + cols, mask=mask, other=0.0).to(tl.float32)
    if ACT == 0:
        g = a / (1.0 + tl.exp(-a))
    elif ACT == 1:
        g = 0.5 * a * (1.0 + tl.erf(a * 0.7071067811865476))
    else:
        # 0.5 * a * (1 + tanh(sqrt(2/pi) * (a + 0.044715 a^3))), tanh via exp
        inner = 0.7978845608028654 * (a + 0.044715 * a * a * a)
        t = 2.0 / (1.0 + tl.exp(-2.0 * inner)) - 1.0
        g = 0.5 * a * (1.0 + t)
    tl.store(out_ptr + row * stride_out + cols, (g * b).to(out_ptr.dtype.element_ty), mask=mask)


def _act_and_mul(input: torch.Tensor, out: Optional[torch.Tensor], act: int) -> torch.Tensor:
    d = input.shape[-1] // 2
    if out is None:
        out = torch.empty(input.shape[:-1] + (d,), device=input.device, dtype=input.dtype)
    x2 = input.reshape(-1, 2 * d)
    o2 = out.reshape(-1, d)
    if x2.stride(-1) != 1 or o2.stride(-1) != 1:
        raise ValueError("act_and_mul: last dimension must be contiguous")
    n_rows = x2.shape[0]
    if n_rows == 0:
        return out
    block = min(triton.next_power_of_2(d), 1024)
    grid = (n_rows, triton.cdiv(d, block))
    _act_and_mul_kernel[grid](
        x2, o2, x2.stride(0), o2.stride(0), d, ACT=act, BLOCK=block, num_warps=4
    )
    return out


def silu_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    return _act_and_mul(input, out, _ACT_SILU)


def gelu_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    return _act_and_mul(input, out, _ACT_GELU)


def gelu_tanh_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    return _act_and_mul(input, out, _ACT_GELU_TANH)


# ------------------------------------------------------------------- MoE sums


def moe_sum(input_tensor: torch.Tensor, output_tensor: torch.Tensor) -> None:
    torch.sum(input_tensor, dim=1, out=output_tensor)


def moe_sum_reduce(input_tensor, output_tensor, routed_scaling_factor=0) -> None:
    # Same as the CUDA kernel: output = sum_k(input) * routed_scaling_factor.
    acc = input_tensor.float().sum(dim=1)
    acc.mul_(float(routed_scaling_factor))
    output_tensor.copy_(acc)


# ------------------------------------------------------------ CUDA graph util


def weak_ref_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Non-owning view of ``tensor``'s memory (same as sgl_kernel's from_blob).

    The caller must keep the allocation alive; CUDA-graph runners use this so
    captured outputs do not pin the graph pool.
    """
    if tensor.layout != torch.strided:
        raise ValueError(f"weak_ref_tensor expects a strided tensor, got {tensor.layout}")
    storage = tensor.untyped_storage()
    weak_storage = torch._C._construct_storage_from_data_pointer(
        storage.data_ptr(), tensor.device, storage.nbytes()
    )
    out = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
    out.set_(weak_storage, tensor.storage_offset(), tensor.shape, tensor.stride())
    return out
