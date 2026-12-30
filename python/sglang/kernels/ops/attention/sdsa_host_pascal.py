"""Token-sparse MQA on a P100 (NemoChonk) with keys and values in system RAM and 8-bit index keys in VRAM.

CUDA JIT kernels. sdsa_decode_pascal.py has the writing step for a cache that is in VRAM as fp16, and
srt/layers/attention/sdsa_triton_backend.py the torch version of both; neither reads these formats. The
attention itself is not written again: writing steps run attend_kernel of hot_attn_pascal.cuh, prompts
srt/pascal/sparse_prefill.py, both over the rows that ``fetch`` leaves in VRAM.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Shapes the .cuh is written for: query heads x width, index heads x width.
QUERY = (8, 256)
INDEX = (4, 128)
MAX_TOPK = 40 * 64  # kFewKeys * kMaxSplits of hot_attn_pascal.cuh
FETCHED_BYTES = 2 * (256 + 16)  # a key and a value row in VRAM, q8_0
SCORE_ROWS = 8  # rows of a prompt that read the index keys together
_KEYS_A_BLOCK = 40
_SCORES_A_BLOCK = 16384
_BINS = 2048


def row_bytes(bits: int) -> int:
    """A key or value row in system RAM: 256 values and an fp16 scale per 32 of them."""
    if bits not in (4, 8):
        raise ValueError(f"Keys and values in system RAM take 4 or 8 bits, not {bits}.")
    return QUERY[1] * bits // 8 + 16


@cache_once
def _module() -> Module:
    names = ("put", "select", "fetch", "mark", "renumber", "attend")
    return load_jit(
        "sdsa_host_pascal",
        cuda_files=["attention/sdsa_host_pascal.cuh"],
        cuda_wrappers=[(name, f"sdsa_host_{name}") for name in names],
    )


def put(
    locs: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_k: torch.Tensor,
    rows: tuple[torch.Tensor, torch.Tensor],
    index: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Store tokens' k, v [n, 256] and index_k [n, 128], fp16, in the slots ``locs``.

    ``rows``: uint8 [slots, 1, row_bytes], keys and values. ``index``: int8 [slots, 128] and its fp16 scales [slots].
    """
    _module().put(locs, k, v, index_k, *rows, *index)


def select(
    index_q: torch.Tensor,
    index_w: torch.Tensor,
    index: tuple[torch.Tensor, torch.Tensor],
    req_to_token: torch.Tensor,
    requests: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int,
    width: int,
    one_request: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's ``topk`` best positions among its first min(seq_len, width), -1 behind the last, and their number.

    ``one_request``: the rows are a prompt's, with seq_lens that do not fall; they then share the reads of the index.
    """
    rows, device = index_q.shape[0], index_q.device

    def scratch(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.int32, device=device)

    picks, counts = scratch(rows, topk), scratch(rows)
    _module().select(
        index_q,
        index_w,
        *index,
        req_to_token,
        requests,
        seq_lens,
        scratch(rows, (width + 3) // 4 * 4),
        torch.zeros((rows, _BINS), dtype=torch.int32, device=device),
        scratch(rows, 2),
        scratch(rows, -(-width // _SCORES_A_BLOCK), 2),
        picks,
        counts,
        width,
        one_request,
    )
    return picks, counts


def fetch(
    rows: tuple[torch.Tensor, torch.Tensor],
    req_to_token: torch.Tensor,
    requests: torch.Tensor,
    picks: torch.Tensor,
) -> torch.Tensor:
    """The key and value rows of ``picks`` [R, n], positions of ``requests`` [R], in VRAM as q8_0:
    all keys, all values, the keys' scales, the values' scales."""
    out = torch.empty(
        picks.numel() * FETCHED_BYTES, dtype=torch.uint8, device=picks.device
    )
    _module().fetch(*rows, req_to_token, requests, picks, out)
    return out


def union(picks: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The distinct positions (< width) in ``picks``, ascending, int32, and the ranks that ``renumber`` takes."""
    marks = torch.zeros(width, dtype=torch.uint8, device=picks.device)
    _module().mark(picks, marks)
    return marks.nonzero()[:, 0].int(), marks.cumsum(0, dtype=torch.int32)


def renumber(picks: torch.Tensor, ranks: torch.Tensor) -> None:
    """Turn ``picks``, in place, into indices into their ``union``."""
    _module().renumber(ranks, picks)


def attend(
    q: torch.Tensor,
    scale: float,
    fetched: torch.Tensor,
    counts: torch.Tensor,
    topk: int,
    tickets: torch.Tensor,
) -> torch.Tensor:
    """q [R, 8, 256] over the first counts[r] of the ``topk`` rows that ``fetch`` got for each of them.

    ``tickets``: int32, at least R, zero before the first call; every call leaves it zero.
    """
    rows, device = q.shape[0], q.device
    splits = -(-topk // _KEYS_A_BLOCK)
    out = torch.empty_like(q)
    _module().attend(
        q,
        fetched,
        torch.arange(rows * topk, dtype=torch.int32, device=device).view(rows, topk),
        counts,
        torch.empty(rows * splits * 2048, device=device),
        torch.empty(rows * splits * 16, device=device),
        tickets,
        out,
        scale,
    )
    return out
