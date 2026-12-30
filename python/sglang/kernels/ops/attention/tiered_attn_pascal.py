"""Attention over all earlier tokens on a P100, with 8-bit keys and values split between VRAM and system RAM.

CUDA JIT kernels for models whose layers read their whole history (srt/pascal/kv_tiers.py): Qwen3.5 types and Muse
Glimmer. hot_attn_pascal.cuh and sdsa_host_pascal.py are for sparse attention, which reads a fixed number of tokens.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

DIMS = (128, 256)  # widths of a head
_HEADS_A_BLOCK = (8, 6)
_BLOCKS = 112  # attention blocks a P100 runs at once

# Key and value rows in VRAM, then in RAM: uint8 [slots, KV heads, row_bytes].
Tiers = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def row_bytes(dim: int) -> int:
    """One head's key or value: int8, an fp16 scale per 32 values, zeros up to a multiple of 16 bytes."""
    return dim + -(-(dim // 16) // 16) * 16


def heads_a_block(heads_a_kv_head: int) -> int:
    """Query heads that share the reads of a block, or 0 if the kernels do not fit."""
    return next((n for n in _HEADS_A_BLOCK if heads_a_kv_head % n == 0), 0)


@cache_once
def _module() -> Module:
    names = ("put", "fetch", "attend", "finish")
    return load_jit(
        "tiered_attn_pascal",
        cuda_files=["attention/tiered_attn_pascal.cuh"],
        cuda_wrappers=[(name, f"tiered_attn_{name}") for name in names],
    )


def put(locs: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tiers: Tiers) -> None:
    """Store tokens' k, v fp16 [n, G, D] in the slots ``locs`` int64 [n]."""
    _module().put(locs, k, v, *tiers)


def fetch(slots: torch.Tensor, tiers: Tiers) -> torch.Tensor:
    """uint8 [2, n, G, row_bytes] in VRAM, keys then values, with the rows of ``slots`` that are in RAM."""
    out = torch.empty(
        (2, slots.numel(), *tiers[0].shape[1:]), dtype=torch.uint8, device=slots.device
    )
    _module().fetch(slots, *tiers, out)
    return out


def attend(
    q: torch.Tensor,
    scale: float,
    tiers: Tiers,
    req_to_token: torch.Tensor,
    requests: torch.Tensor,
    seq_lens: torch.Tensor,
    width: int,
    run: Optional[int] = None,
) -> torch.Tensor:
    """q fp16 [R, heads, D]; row r sees the first seq_lens[r] <= width tokens of requests[r], both int64 [R].

    ``run``: None for writing steps, which read rows in RAM in place. For a prompt, whose rows must all be of one
    request, the tokens whose rows are copied to VRAM at a time.
    """
    rows, heads, dim = q.shape
    a_block = heads_a_block(heads // tiers[0].shape[1])
    blocks = 1 if run else max(1, min(64, _BLOCKS * a_block // (rows * heads)))
    top = torch.empty((rows, heads, blocks, 2), dtype=torch.float32, device=q.device)
    sums = torch.empty((rows, heads, blocks, dim), dtype=torch.float32, device=q.device)
    nothing = torch.empty(0, dtype=torch.uint8, device=q.device)
    for first in range(0, width, run or width):
        last = min(first + (run or width), width)
        fetched = nothing
        if run and tiers[2].shape[0]:
            fetched = fetch(req_to_token[int(requests[0]), first:last], tiers)
        _module().attend(
            q,
            *tiers,
            req_to_token,
            requests,
            seq_lens,
            first,
            last,
            fetched,
            a_block,
            top,
            sums,
            float(scale),
        )
    out = torch.empty_like(q)
    _module().finish(top, sums, a_block, out)
    return out
