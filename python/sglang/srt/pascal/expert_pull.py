"""Decode with experts in host RAM: copy the routed ones to VRAM first (gguf_expert_pull.cuh).

For a small batch on a SGLANG_PASCAL_HOST_EXPERTS layer, ``pull`` fills a VRAM scratch with one
slot a (token, choice) and returns (w1, w2, ids) for the unchanged MoE kernels. The scratch is
shared by all host layers (they run one after the other) and sized for
SGLANG_PASCAL_HX_PULL_ROUTES routes; batches of up to MAX_SPLIT_ROWS tokens take several pulls, larger ones read in place. It is allocated while
loading, so the KV cache is sized without it. SGLANG_PASCAL_HX_PULL=0 turns this off.

SGLANG_PASCAL_HX_CACHE=1: the prefill staging slots, idle while writing, keep each host layer's most recently
used experts (least recently used out), so only the others cross PCIe. Flash-Next: 40 of 512 experts a layer
catch ~60% of the routes; a fixed choice of experts catches no more than its share. More slots
(SGLANG_PASCAL_HX_STAGE_BUFS) make it larger. A staged prefill overwrites the slots and empties the cache.

SGLANG_PASCAL_HX_POOL=1 (two cards, --ep-size 2): both cards map every host expert (one copy in RAM), and each miss
goes to the card with less work in that layer, so neither waits long at the all-reduce. See pool_plan_kernel.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)
_buf: torch.Tensor | None = None
MAX_SPLIT_ROWS = 16  # batches up to here go through the pull a few rows at a time


def enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_HX_PULL", "1") != "0"


def max_routes() -> int:
    return int(os.environ.get("SGLANG_PASCAL_HX_PULL_ROUTES", "20"))


@cache_once
def _module():
    return load_jit(
        "gguf_expert_pull",
        cuda_files=["moe/gguf_expert_pull.cuh"],
        cuda_wrappers=[("run", "gguf_expert_pull_run"), ("cached", "gguf_expert_cache_run"), ("pooled", "gguf_expert_pool_run")],
    )


def _bytes(w: torch.Tensor) -> int:
    return w.shape[1] * w.shape[2]


def reserve(w1: torch.Tensor, w2: torch.Tensor) -> None:
    """Grow the scratch to max_routes() experts of this layer (called once a host layer, at load)."""
    global _buf
    if not enabled():
        return
    need = max_routes() * (_bytes(w1) + _bytes(w2))
    if _buf is None or _buf.numel() < need:
        _buf = None
        _buf = torch.empty(need, dtype=torch.uint8, device=torch.device("cuda", torch.cuda.current_device()))
        logger.info("Pascal host experts: %.0f MB VRAM scratch for routed experts (%d routes)", need / 2**20, max_routes())


def pool_enabled() -> bool:
    return enabled() and cache_enabled() and os.environ.get("SGLANG_PASCAL_HX_POOL", "0") == "1"


def cache_enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_HX_CACHE", "0") == "1"


class ExpertCache:
    """``ways`` experts of every host layer inside the staging buffers ``bufs``; None from ``build`` if they do not fit."""

    def __init__(self, ways: int, place: dict, state: torch.Tensor):
        self.ways, self.place, self.state = ways, place, state  # layer -> (row of state, buffer, offset)

    @classmethod
    def build(cls, sizes: dict, bufs: list, min_ways: int):
        """sizes: layer -> bytes of one expert (w13 + w2)."""
        for ways in range(128, min_ways - 1, -1):
            place, b, off = {}, 0, 0
            for i, (lid, eb) in enumerate(sorted(sizes.items())):
                need = (ways * eb + 255) // 256 * 256
                if b < len(bufs) and off + need > bufs[b].numel():
                    b, off = b + 1, 0
                if b >= len(bufs) or need > bufs[b].numel():
                    break
                place[lid] = (i, bufs[b], off)
                off += need
            else:
                n = 4 * ways + 69 if pool_enabled() else 2 * ways + 1
                state = torch.full((len(sizes), n), -1, dtype=torch.int32, device=bufs[0].device)
                return cls(ways, place, state)
        return None

    def clear(self) -> None:
        self.state.fill_(-1)

    def pull(self, layer_id: int, w1: torch.Tensor, w2: torch.Tensor, topk_ids: torch.Tensor, pool=None, first=True):
        """pool: (host_experts.Pool, global expert ids shaped like topk_ids) with SGLANG_PASCAL_HX_POOL; first: the
        layer's first pass of this step."""
        if pool is not None:
            pool, topk_ids = pool
        row, buf, off = self.place[layer_id]
        e1, e2, w, ids = _bytes(w1), _bytes(w2), self.ways, topk_ids.reshape(-1).to(torch.int32).contiguous()
        d1 = buf[off : off + w * e1].view(w, w1.shape[1], w1.shape[2])
        d2 = buf[off + w * e1 : off + w * (e1 + e2)].view(w, w2.shape[1], w2.shape[2])
        slot, fetch = torch.empty_like(ids), torch.empty_like(ids)
        if pool is not None:
            _module().pooled(*pool.halves, ids, d1, d2, self.state[row], pool.hash, slot, fetch, pool.rank, int(first))
        else:
            _module().cached(w1, w2, ids, d1, d2, self.state[row], slot, fetch)
        return d1, d2, slot.view(topk_ids.shape)


def pull(w1: torch.Tensor, w2: torch.Tensor, topk_ids: torch.Tensor, layer_id=None, pool=None, first=True):
    R = topk_ids.numel()
    e1, e2 = _bytes(w1), _bytes(w2)
    if layer_id is not None and 0 < R <= max_routes() and e1 % 16 == 0 and e2 % 16 == 0 and cache_enabled():
        from sglang.srt.pascal.host_experts import expert_cache

        if (c := expert_cache()) is not None:
            return c.pull(int(layer_id), w1, w2, topk_ids, pool, first)
    if _buf is None or R == 0 or R > max_routes() or e1 % 16 or e2 % 16 or R * (e1 + e2) > _buf.numel():
        return None
    ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
    d1 = _buf[: R * e1].view(R, w1.shape[1], w1.shape[2])
    d2 = _buf[R * e1 : R * (e1 + e2)].view(R, w2.shape[1], w2.shape[2])
    _module().run(w1, w2, ids, d1, d2)
    slot = torch.arange(R, dtype=torch.int32, device=ids.device)
    return d1, d2, torch.where(ids < 0, ids, slot).view(topk_ids.shape)
