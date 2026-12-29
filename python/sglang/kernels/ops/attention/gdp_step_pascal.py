"""A decode or draft-verify step of a Gated DeltaProduct layer (NemoChonk) on a P100: one CUDA JIT launch.

Conv, decay, three Householder updates, read and gated RMSNorm. The other implementation of this contract is the
chain of separate steps (causal_conv1d_update, fused_sigmoid_gating_delta_rule_update on three virtual tokens, the
gated RMSNorm of fla/layernorm_gated.py), for any shape: eight launches, about 60 us a layer on a P100.
FlashInfer's GDP kernels need SM90.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Shape the .cuh is written for: key width, value width, Householder updates a token.
HEAD = (128, 64, 3)


@cache_once
def _module() -> Module:
    return load_jit(
        "gdp_step_pascal",
        cuda_files=["attention/gdp_step_pascal.cuh"],
        cuda_wrappers=[
            ("run", "gdp_step_pascal_run"),
            ("verify", "gdp_verify_pascal_run"),
        ],
    )


def supports(
    x: torch.Tensor, conv: torch.Tensor, state: torch.Tensor, householder: int
) -> bool:
    heads, value_dim, key_dim = state.shape[1:]
    return (
        (key_dim, value_dim, householder) == HEAD
        and x.dtype == conv.dtype == torch.float16
        and state.dtype == torch.float32
        and conv.stride()[1:] == (3, 1)
        and state.stride()[1:] == (value_dim * key_dim, key_dim, 1)
    )


def gdp_step(
    x: torch.Tensor,
    conv: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """[N, H * 64] fp16 for one token of N rows; ``conv`` and ``state`` of ``slots[n]`` advance in place.

    ``x`` [N, 772 * H] fp16 holds the projections v (three slots), k (three), q, gate, a, b (three); ``conv``
    [slots, 704 * H, 3] fp16, ``state`` [slots, H, 64, 128] fp32, ``slots`` int32, negative for padded rows (zeros).
    The weights are fp32: ``conv_weight`` [704 * H, 4], ``a_log`` and ``dt_bias`` [H], ``norm_weight`` [H * 64].
    """
    out = x.new_empty(x.shape[0], norm_weight.shape[0])
    _module().run(
        x, conv, conv_weight, a_log, dt_bias, state, slots, norm_weight, out, eps
    )
    return out


def supports_verify(scratch: torch.Tensor, windows: torch.Tensor) -> bool:
    """Whether the kernel can write these scratch buffers, for inputs that ``supports`` takes."""
    return (
        scratch.dtype == torch.float32
        and scratch.is_contiguous()
        and windows.dtype == torch.float16
        and windows.dim() == 4
        and windows.stride(1) == windows.stride(3)
    )


def gdp_verify(
    x: torch.Tensor,
    conv: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    scratch: torch.Tensor,
    windows: torch.Tensor,
    scratch_rows: torch.Tensor,
) -> torch.Tensor:
    """As ``gdp_step`` for T chained tokens of N slots, ``x`` [N * T, 772 * H], but the slots' states stay as they are.

    The state after token t goes to ``scratch`` [rows, T, H, 64, 128] fp32 and the conv window to ``windows``
    [rows, T, 704 * H, 3] fp16, both at ``[scratch_rows[n], t]``. The windows of a row overlap by all but one column.
    """
    out = x.new_empty(x.shape[0], norm_weight.shape[0])
    _module().verify(
        x, conv, conv_weight, a_log, dt_bias, state, slots, norm_weight, out,
        scratch, windows, scratch_rows, eps,
    )  # fmt: skip
    return out
