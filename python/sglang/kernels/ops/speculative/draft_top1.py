"""The best token of each draft row and its probability, from logits split over cards by columns."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_COLUMNS = 2048  # a block's; 56 SMs take a row of 49,152 columns in one go
MAX_ROWS = 1024  # merge runs one thread a row


@cache_once
def _module() -> Module:
    return load_jit(
        "draft_top1",
        cuda_files=["speculative/draft_top1.cuh"],
        cuda_wrappers=[
            ("local", "draft_top1_local_run"),
            ("merge", "draft_top1_merge_run"),
        ],
    )


def draft_top1_local(logits: torch.Tensor, *, first_token: int) -> torch.Tensor:
    """fp16 [rows, columns] of one card -> int64 [rows, parts, 2] for draft_top1_merge."""
    rows, columns = logits.shape
    out = torch.empty(
        (rows, -(-columns // _COLUMNS), 2), dtype=torch.int64, device=logits.device
    )
    _module().local(logits, out, first_token)
    return out


def draft_top1_merge(gathered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """int64 [cards, rows, parts, 2] -> tokens int64 [rows], probabilities fp32 [rows].
    Ties go to the lowest id, as in torch.argmax."""
    rows = gathered.shape[1]
    tokens = torch.empty(rows, dtype=torch.int64, device=gathered.device)
    probs = torch.empty(rows, dtype=torch.float32, device=gathered.device)
    _module().merge(gathered, tokens, probs)
    return tokens, probs
