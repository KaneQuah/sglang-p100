"""Block choice of a QSA prompt chunk: a matrix product and one CUDA JIT kernel for the top-k.

The selection of ``deterministic_qsa_topk`` (ascending, ties to the lowest index) for the scores
of ``torch_qsa_mqa_prefill``. Serves 4 query heads, one key head and up to 65,536 blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEADS = 4
_MAX_BLOCKS = 65536
# Scores of one tile; 16 GB cards have ~300 MB free while reading.
_TILE_BYTES = 48 << 20
# Rows that fill 56 SMs with the three CTAs that fit one at up to 4,096 blocks.
_ROW_STEP = 168


@cache_once
def _module() -> Module:
    return load_jit(
        "qsa_select_blocks",
        cuda_files=["attention/qsa_select_blocks.cuh"],
        cuda_wrappers=[("select", "qsa_select_blocks_run")],
    )


def can_select_blocks(q: torch.Tensor, keys: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.shape[0] > 0
        and q.shape[1] == _HEADS
        and 0 < keys.shape[0] <= _MAX_BLOCKS
    )


def _tile_rows(*, rows: int, blocks: int) -> int:
    fit = max(1, _TILE_BYTES // (blocks * _HEADS * torch.float32.itemsize))
    return min(rows, fit // _ROW_STEP * _ROW_STEP or fit)


def qsa_select_blocks(
    q: torch.Tensor,
    keys: torch.Tensor,
    *,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """int32 [rows, topk]: for each row of ``q`` [rows, 4, dim] the best of the blocks
    ``keys`` [blocks, 1, dim] in [row_start, row_end), relative to row_start, then -1."""
    (rows, heads, dim), blocks = q.shape, keys.shape[0]
    q32, keys32 = q.reshape(rows * heads, dim).float(), keys[:, 0].float().t()
    starts, ends = (
        t.to(device=q.device, dtype=torch.int32).contiguous()
        for t in (row_starts, row_ends)
    )
    out = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
    tile = _tile_rows(rows=rows, blocks=blocks)
    scores = torch.empty(
        (tile * heads, blocks), dtype=torch.float32, device=q.device
    )
    for a in range(0, rows, tile):
        b = min(a + tile, rows)
        part = scores[: (b - a) * heads]
        torch.mm(q32[a * heads : b * heads], keys32, out=part)
        _module().select(part, starts[a:b], ends[a:b], out[a:b], heads, blocks)
    return out
