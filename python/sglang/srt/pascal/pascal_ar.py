"""Pascal: a layer's output all-reduce fused with the gated hyper-connection
combine that writes it back (custom all-reduce v2's 1shot_push kernel with a
combine epilogue, `AllReduceKernel::run_combine` in custom_all_reduce.cuh).

A boundary that owes an all-reduce and then writes the output back with the
Pascal gated combine arms `deferred_sum()` around both. The all-reduce inside
returns the partial unchanged and leaves it pending (only when the custom
all-reduce would run it as a 1shot_push); the combine takes it (`take_pending`)
and runs the fused kernel. Exactly one all-reduce may be deferred and it must be
taken before the context closes; anything else raises.

SGLANG_PASCAL_AR_COMBINE=0 turns it off.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

_ARMED = False
_PENDING = None  # (custom all-reduce, partial)


def enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_AR_COMBINE", "1") != "0"


def armed() -> bool:
    return _ARMED


def try_defer(ca_comm, x: torch.Tensor) -> Optional[torch.Tensor]:
    """Called by GroupCoordinator.all_reduce while armed: the partial itself if
    the sum is left to the combine, else None (reduce as usual)."""
    global _ARMED, _PENDING
    _ARMED = False
    if _PENDING is not None:
        raise RuntimeError("an all-reduce ran while a deferred sum was pending")
    if (
        not getattr(ca_comm, "pascal_combine", False)
        or ca_comm.disabled
        or x.dtype != torch.float16
        or not x.is_contiguous()
        or not ca_comm.should_custom_ar(x)
        or not ca_comm.uses_one_shot_push(x.numel() * x.element_size())
    ):
        return None
    _PENDING = (ca_comm, x)
    return x


def pending() -> bool:
    return _PENDING is not None


def take_pending(t: torch.Tensor):
    """The custom all-reduce owed for `t`'s sum if `t` is the deferred partial."""
    global _PENDING
    if _PENDING is None:
        return None
    ca, x = _PENDING
    if not (t.data_ptr() == x.data_ptr() and t.shape == x.shape and t.dtype == x.dtype):
        raise RuntimeError("the gated combine got another tensor than the deferred sum")
    _PENDING = None
    return ca


class deferred_sum:
    def __enter__(self):
        global _ARMED
        if _ARMED or _PENDING is not None:
            raise RuntimeError("nested deferred sums")
        _ARMED = True
        return self

    def __exit__(self, exc_type, exc, tb):
        global _ARMED, _PENDING
        _ARMED = False
        pending, _PENDING = _PENDING, None
        if pending is not None and exc_type is None:
            raise RuntimeError("a deferred all-reduce was never completed")
        return False


def can_defer(update) -> bool:
    """Whether `update` (a residual write-back) is a gated HC combine that takes
    a deferred sum: the Pascal fused mix ran, on this rank's own rows."""
    fn = getattr(update, "pascal_defers_sum", None)
    if fn is None or not enabled() or torch.compiler.is_compiling():
        return False
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    return p.attn_dp_size == 1 and p.attn_cp_size == 1 and fn()
