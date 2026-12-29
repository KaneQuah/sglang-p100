"""Qwen4's hyper-connection step for 1-4 rows on a P100 in one launch: the combine of a half
layer's output, the mix, and the first products of the next half layer
(``kernels/jit/csrc/gemm/hc_step_pascal.cuh``, 404 Engine's joined mixer, MIT).

The parts belong to different modules, so two things are handed on here:

* ``defer_combine`` leaves the combine undone: its result is a tensor without values until the
  mix that reads it runs. ``GatedResidual.combine_and_normalize`` may do so only when it is told
  that nothing else touches the residual before that mix.
* ``mix`` keeps the products it made for its ``Consumer``; the consumer asks for them with
  ``take_products`` / ``take_moe`` and computes them itself when there are none.

``SGLANG_PASCAL_HC_STEP_ROWS`` is the most rows (up to 4, 0 off). Other row counts, and cards
without exactly 56 SMs, use the separate kernels (hc_mix.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Sequence

import torch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.pascal import moe_block, moe_window
from sglang.srt.pascal.hc_mix import hc_combine_inj

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_ROWS, _SMS, _HC, _H = 4, 56, 4, 2048
_MIN_PRODUCT_ROWS = 2 * _SMS


class Consumer(NamedTuple):
    """What reads the mixed rows first: linears without bias, or a MoE block."""

    linears: Sequence[torch.nn.Module] = ()
    moe: Optional[torch.nn.Module] = None
    forward_batch: Any = None


class _Combine(NamedTuple):
    out: torch.Tensor
    block_output: torch.Tensor
    residual: torch.Tensor
    inject: torch.Tensor


class _Products(NamedTuple):
    mixed: torch.Tensor  # held, so that its address stays its own
    key: tuple
    values: Any


_combine: Optional[_Combine] = None
_products: Optional[_Products] = None
_STATE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@cache_once
def _module() -> Module:
    return load_jit(
        "hc_step_pascal",
        cuda_files=["gemm/hc_step_pascal.cuh"],
        cuda_wrappers=[
            ("dense", "hc_step_pascal_dense"),
            ("moe", "hc_step_pascal_moe"),
            ("state", "hc_step_pascal_state"),
            ("ones", "hc_step_pascal_ones"),
        ],
    )


def _state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What the kernel keeps between launches (one stream of launches a card may use it), and
    the block output and inject logits of a mix without a combine: zeros."""
    if device not in _STATE:
        words = torch.zeros(int(_module().state()), dtype=torch.int32, device=device)
        words[: int(_module().ones())] = -1
        _STATE[device] = (
            words,
            torch.zeros((_MAX_ROWS, _H), dtype=torch.float16, device=device),
            torch.zeros((_MAX_ROWS, _HC), dtype=torch.float32, device=device),
        )
    return _STATE[device]


def takes(x: torch.Tensor, hc: int, hidden_size: int) -> bool:
    """Whether the kernel covers a mix (or the combine before one) of the residual ``x``."""
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= min(envs.SGLANG_PASCAL_HC_STEP_ROWS.get(), _MAX_ROWS)
        and (hc, hidden_size) == (_HC, _H)
        and x.dtype == torch.float16
        and x.is_contiguous()
        and torch.cuda.get_device_properties(x.device).multi_processor_count == _SMS
    )


def defer_combine(
    block_output: torch.Tensor, residual: torch.Tensor, inject: torch.Tensor
) -> Optional[torch.Tensor]:
    """The combine's result, to be filled in by the next ``mix``; None if it must run now."""
    global _combine
    flush()
    if (
        not takes(residual, _HC, _H)
        or block_output.dtype != torch.float16
        or block_output.shape != (residual.shape[0], _H)
    ):
        return None
    out = torch.empty_like(residual)
    _combine = _Combine(out, block_output.contiguous(), residual, inject.contiguous())
    return out


def flush(before: Optional[torch.Tensor] = None) -> None:
    """Run a combine that is still owed, unless ``mix`` can take it along with ``before``."""
    global _combine
    owed = _combine
    if owed is not None and (owed.out is not before or not takes(before, _HC, _H)):
        _combine = None
        owed.out.copy_(
            hc_combine_inj(owed.block_output, owed.residual, owed.inject, _HC)
        )


def mix(
    x: torch.Tensor, pack: tuple, eps: float, consumer: Optional[Consumer]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hc_mix.hc_mix_fused`` for an ``x`` that ``takes`` accepts, with the combine owed for
    ``x`` before it and the consumer's first products behind it."""
    global _combine, _products
    rows, device = x.shape[0], x.device
    state, no_output, no_inject = _state(device)
    owed, _combine = _combine, None
    if owed is not None:  # mix() of hyperconnection.py has flushed any other
        inputs = (owed.block_output, owed.residual, owed.inject)
    else:
        inputs = (no_output[:rows], x, no_inject[:rows])
    mixed = torch.empty((rows, _H), dtype=torch.float16, device=device)
    inject = torch.empty((rows, _HC), dtype=torch.float32, device=device)
    dq, dd, uq, ud, nw = pack
    args = (*inputs, nw, dq, dd, uq, ud, state, x, mixed, inject)
    _products = None
    plan = _moe_plan(consumer, mixed)
    if plan is not None:
        ntok = moe_block._ntok(consumer.forward_batch)
        start = moe_window.stream_start(rows, device)
        _module().moe(
            *args,
            plan["rw"],
            plan["sgw"],
            plan["sgu"][:, : _H + _H // 16],
            start.sg[:1].view(torch.int32) if ntok is None else ntok,
            *start,
            eps,
            int(ntok is not None),
        )
        _products = _Products(mixed, (id(plan),), ntok)
        return mixed, inject
    segments = _segments(consumer.linears if consumer is not None else ())
    outs = [
        torch.empty((rows, n), dtype=torch.float16, device=device) for _, n in segments
    ]
    empty = mixed[:, :0]
    weights = [w for w, _ in segments] + [empty] * (2 - len(segments))
    _module().dense(*args, *weights, *outs, *[empty] * (2 - len(outs)), eps)
    if outs:
        _products = _Products(mixed, tuple(id(w) for w, _ in segments), outs)
    return mixed, inject


def _moe_plan(consumer: Optional[Consumer], mixed: torch.Tensor) -> Optional[dict]:
    if consumer is None or consumer.moe is None:
        return None
    return moe_window.stream_plan(consumer.moe, mixed)


def _segments(linears: Sequence[torch.nn.Module]) -> list[tuple[torch.Tensor, int]]:
    """(weight, rows) of the linears if the kernel can multiply them, else none of them."""
    from sglang.srt.pascal.gguf import _q8r_segment

    segments = [_q8r_segment(layer) for layer in linears]
    if (
        not 1 <= len(segments) <= 2
        or any(
            s is None or s[1] % 2 or s[0].shape[1] != _H + _H // 16 for s in segments
        )
        or sum(rows for _, rows in segments) < _MIN_PRODUCT_ROWS
    ):
        return []
    return segments


def _take(x: torch.Tensor, key: tuple) -> Optional[_Products]:
    global _products
    made = _products
    if (
        made is None
        or made.key != key
        or made.mixed.data_ptr() != x.data_ptr()
        or made.mixed.shape != x.shape
    ):
        return None
    _products = None
    return made


def take_products(
    x: torch.Tensor, linears: Sequence[torch.nn.Module]
) -> Optional[list[torch.Tensor]]:
    """The linears' outputs for ``x`` if the mix that made ``x`` has computed them."""
    if _products is None:
        return None
    from sglang.srt.pascal.gguf import _q8r_segment

    segments = [_q8r_segment(layer) for layer in linears]
    if any(s is None for s in segments):
        return None
    made = _take(x, tuple(id(w) for w, _ in segments))
    return None if made is None else made.values


def take_moe(x: torch.Tensor, plan: dict) -> bool:
    """Whether the mix that made ``x`` has left the MoE block's picks and shared gate|up
    products in the streamed kernel's scratch (``moe_window.stream_start``)."""
    return _products is not None and _take(x, (id(plan),)) is not None
