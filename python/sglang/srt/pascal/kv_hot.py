"""VRAM hot cache for full-attention K/V kept in host RAM (SGLANG_PASCAL_KV_HOST=1).

QSA decode reads ~2048 selected tokens per layer per step; with the pool in host
RAM every read crosses PCIe. Selections repeat from step to step: a 32k-token
CLOCK cache hit 99.8 / 95.0 / 92.1% at 32k / 128k / 512k context (Qwen4 IQ3_S,
512-step summaries), within 0.3 points of true LRU.

One cache per full-attention layer, shared by all requests, 8-way set associative,
keyed by the pool slot (``set = slot % nsets``). Each decode step:

  1. ``invalidate``: slots written this step (out_cache_loc) are dropped, so a slot
     that the allocator hands to a new token never serves stale K/V.
  2. ``gather``: the selected rows are packed into the decode scratch, from the
     cache on a hit and from host RAM on a miss; misses are recorded by row.
  3. ``pick`` / ``admit``: each missed row picks a line with a per-set CLOCK hand and
     bids for it; the one winner a line is copied from the scratch (already in VRAM).

Lines are written only by ``admit`` and read only by ``gather`` of a later kernel,
so stream order is the only synchronisation needed, and every step is a fixed
set of launches on fixed tensors (CUDA-graph capturable).

Env: SGLANG_PASCAL_KV_HOT=0 disables it; SGLANG_PASCAL_KV_HOT_TOKENS lines per
running request per layer (default 32768). Memory is fitted when the cache is
allocated (``plan``), from the VRAM free then: first the prefill chunk is halved
(down to 2048) until its activations (~190 KB a token) plus decode graphs fit 70% of
free VRAM; then the cache takes what is left after 1.25 GiB for the QSA prefill pack,
and never less than half of what is left (SGLANG_PASCAL_KV_HOT_PACK_GB sets that 1.25; 0 = all of it).
The pack is carved from a host-expert staging slot when it fits one (the shared prefill
arena, see host_experts), so the reserve is reduced by one slot's size.
A cache smaller than asked for logs a warning; SGLANG_PASCAL_KV_HOT_STRICT=1 makes it an error.
"""

import logging
import os
from typing import Dict, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

WAYS = 8


def enabled() -> bool:
    from sglang.srt.pascal import kv_host

    return kv_host.enabled() and os.environ.get("SGLANG_PASCAL_KV_HOT", "1") == "1"


def tokens_per_request() -> int:
    return int(os.environ.get("SGLANG_PASCAL_KV_HOT_TOKENS", "32768"))


def free_vram_bytes(device=None) -> int:
    """Driver-free VRAM plus what the caching allocator holds unused."""
    if not torch.cuda.is_available():
        return 1 << 62  # CPU tests: no VRAM limit
    free, _ = torch.cuda.mem_get_info(device)
    return int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


GRAPHS_BYTES = int(0.35 * (1 << 30))  # decode CUDA graphs and their scratch
ACT_BYTES_PER_TOKEN = 190 << 10  # prefill activations a chunk token (measured 184 KiB, IQ3_S)
# QSA prefill pack (SGLANG_QSA_PACK_MAX_GB 1) + margin. SGLANG_PASCAL_KV_HOT_PACK_GB=0 gives the
# cache all of what is left instead (the pack then reads selected K/V in place when VRAM is short):
# for a VRAM-tight single card whose freed bytes should go to weights, not to pack room.
PACK_BYTES = int(float(os.environ.get("SGLANG_PASCAL_KV_HOT_PACK_GB", "1.25")) * (1 << 30))


def plan(free: int, chunk: int, wanted_lines: int, layers: int, bytes_per_line: int, arena: int = 0):
    """(chunk, lines per layer) that fit ``free`` bytes of VRAM. ``arena``: bytes of the
    prefill arena (already allocated, so not in ``free``) the QSA pack can use."""
    if chunk and chunk > 0:
        while chunk > 2048 and GRAPHS_BYTES + chunk * ACT_BYTES_PER_TOKEN > 0.7 * free:
            chunk //= 2
    left = free - GRAPHS_BYTES - max(chunk or 0, 0) * ACT_BYTES_PER_TOKEN
    reserve = max(PACK_BYTES - arena, 0)
    budget = max(left - reserve, left * 0.5 if reserve else left, 0)
    fit = int(budget // max(1, layers * bytes_per_line))
    return chunk, max(WAYS, min(wanted_lines, fit) // WAYS * WAYS)


@triton.jit
def _invalidate(tags, locs, n, nsets, WAYS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    slot = tl.load(locs + offs, mask=m, other=-1).to(tl.int64)
    base = (slot % nsets) * WAYS
    ways = tl.arange(0, WAYS)
    ptr = tags + base[:, None] + ways[None, :]
    mm = m[:, None] & (slot[:, None] >= 0)
    t = tl.load(ptr, mask=mm, other=-1)
    tl.store(ptr, tl.full(t.shape, -1, t.dtype), mask=mm & (t == slot[:, None]))


@triton.jit
def _gather(
    k, v, ck, cv, tags, ref, miss,
    req_to_token, req_indices, indices, seq_lens, cu_k, out_k, out_v,
    nsets,
    topk: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
    req_stride: tl.constexpr, idx_stride: tl.constexpr,
    WAYS: tl.constexpr, BLOCK_TOPK: tl.constexpr, BLOCK_D: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0), mask=valid, other=0
    ).to(tl.int64)
    ways = tl.arange(0, WAYS)
    base = (slots % nsets) * WAYS
    t = tl.load(tags + base[:, None] + ways[None, :], mask=valid[:, None], other=-1)
    way = tl.max(tl.where(t == slots[:, None], ways[None, :], -1), axis=1)
    hit = valid & (way >= 0)
    lost = valid & (way < 0)
    line = base + tl.where(hit, way, 0)
    dmask = dims[None, :] < dim
    off = head * dim + dims[None, :]
    csrc = line[:, None] * heads * dim + off
    hsrc = slots[:, None] * heads * dim + off
    # masked lanes issue no loads: a hit never touches host memory
    kc = tl.load(ck + csrc, mask=hit[:, None] & dmask, other=0.0)
    vc = tl.load(cv + csrc, mask=hit[:, None] & dmask, other=0.0)
    kh = tl.load(k + hsrc, mask=lost[:, None] & dmask, other=0.0)
    vh = tl.load(v + hsrc, mask=lost[:, None] & dmask, other=0.0)
    row = (pack_start + cols).to(tl.int64)
    dst = row[:, None] * heads * dim + off
    smask = valid[:, None] & dmask
    tl.store(out_k + dst, tl.where(hit[:, None], kc, kh.to(kc.dtype)).to(out_k.dtype.element_ty), mask=smask)
    tl.store(out_v + dst, tl.where(hit[:, None], vc, vh.to(vc.dtype)).to(out_v.dtype.element_ty), mask=smask)
    if head == 0:
        tl.store(ref + line, tl.full(line.shape, 1, tl.int8), mask=hit)
        tl.store(miss + row, tl.where(lost, slots, -1).to(tl.int32), mask=cols < valid_count)


@triton.jit
def _pick(ref, hand, claim, miss, lines_out, cu_k, nsets, WAYS: tl.constexpr, BLOCK: tl.constexpr):
    """Choose a line for every missed row (CLOCK hand per set) and bid for it. Rows of one step can pick the same line (more than WAYS
    misses in a set, or the second CLOCK round); the highest row wins in ``_admit``."""
    batch, block = tl.program_id(0), tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    pack_start = tl.load(cu_k + batch)
    row = (pack_start + cols).to(tl.int64)
    inb = cols < tl.load(cu_k + batch + 1) - pack_start
    slot = tl.load(miss + row, mask=inb, other=-1).to(tl.int64)
    m = inb & (slot >= 0)
    sidx = tl.where(m, slot % nsets, 0)
    # CLOCK: a referenced line gets one more round (its bit is cleared)
    h = tl.atomic_add(hand + sidx, 1, mask=m)
    line = sidx * WAYS + h % WAYS
    r = tl.load(ref + line, mask=m, other=0)
    again = m & (r != 0)
    tl.store(ref + line, tl.zeros(line.shape, tl.int8), mask=again)
    h2 = tl.atomic_add(hand + sidx, 1, mask=again)
    line = tl.where(again, sidx * WAYS + h2 % WAYS, line)
    tl.atomic_max(claim + line, row.to(tl.int32) + 1, mask=m)
    tl.store(lines_out + row, line.to(tl.int32), mask=m)


@triton.jit
def _admit(
    ck, cv, tags, ref, claim, slots_in, lines_in, cu_k, out_k, out_v,
    topk: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
    BLOCK_TOPK: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Copy the rows that won their line; one writer a line, so tag and K / V agree."""
    batch, block = tl.program_id(0), tl.program_id(1)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    pack_start = tl.load(cu_k + batch)
    row = (pack_start + cols).to(tl.int64)
    inb = cols < tl.load(cu_k + batch + 1) - pack_start
    slot = tl.load(slots_in + row, mask=inb, other=-1)
    m = inb & (slot >= 0)
    line = tl.load(lines_in + row, mask=m, other=0).to(tl.int64)
    m = m & (tl.load(claim + line, mask=m, other=0) == row.to(tl.int32) + 1)
    dims = tl.arange(0, BLOCK_D)
    dmask = m[:, None] & (dims[None, :] < dim)
    for hd in tl.static_range(heads):
        src = row[:, None] * heads * dim + hd * dim + dims[None, :]
        dst = line[:, None] * heads * dim + hd * dim + dims[None, :]
        tl.store(ck + dst, tl.load(out_k + src, mask=dmask).to(ck.dtype.element_ty), mask=dmask)
        tl.store(cv + dst, tl.load(out_v + src, mask=dmask).to(cv.dtype.element_ty), mask=dmask)
    tl.store(tags + line, slot, mask=m)
    tl.store(ref + line, tl.zeros(line.shape, tl.int8), mask=m)
    # the winner clears the bid; a loser that reads it later sees 0, not its own row
    tl.store(claim + line, tl.zeros(line.shape, tl.int32), mask=m)


class _Layer:
    def __init__(self, lines, heads, dim, dtype, device):
        self.nsets = lines // WAYS
        n = self.nsets * WAYS
        self.k = torch.zeros((n, heads, dim), dtype=dtype, device=device)
        self.v = torch.zeros((n, heads, dim), dtype=dtype, device=device)
        self.tags = torch.full((n,), -1, dtype=torch.int32, device=device)
        self.ref = torch.zeros((n,), dtype=torch.int8, device=device)
        self.hand = torch.zeros((self.nsets,), dtype=torch.int32, device=device)
        self.claim = torch.zeros((n,), dtype=torch.int32, device=device)  # bids of one step


class HotKVCache:
    def __init__(self, requests: int, device):
        self.lines = tokens_per_request() * max(1, requests)
        self.device = device
        self.layers: Dict[int, _Layer] = {}
        self.miss: Optional[torch.Tensor] = None
        self.line: Optional[torch.Tensor] = None  # the line each missed row picked
        self.hits = None
        self._kept: list = []

    def fit(self, layers: int, heads: int, dim: int, dtype, device):
        """Fit the prefill chunk and ``lines`` to the VRAM free now; call once, before
        the first ``ensure``, on every TP rank (the chunk is agreed across ranks)."""
        from sglang.srt.runtime_context import get_context, get_schedule

        per_line = 2 * heads * dim * torch.finfo(dtype).bits // 8 + 9  # K, V, tag, ref, bid
        free = free_vram_bytes(device)
        want = get_schedule().chunked_prefill_size
        arena = 0
        if os.environ.get("SGLANG_PASCAL_PREFILL_ARENA", "1") != "0":
            from sglang.srt.pascal import host_experts

            arena = host_experts.arena_bytes()
        chunk, lines = plan(free, want, self.lines, layers, per_line, arena=arena)
        from sglang.srt.runtime_context import get_parallel

        if get_parallel().launch_world_size > 1:
            t = torch.tensor([chunk or 0, lines], dtype=torch.int64)
            torch.distributed.all_reduce(
                t, op=torch.distributed.ReduceOp.MIN, group=get_parallel().world_group.cpu_group
            )
            chunk, lines = (int(t[0]) or want), int(t[1])
        if want and chunk != want:
            get_context().override("pascal.kv_hot.fit", chunked_prefill_size=chunk)
        logger.info(
            "KV hot cache fitted to %.2f GiB free VRAM: %d -> %d tokens/layer, %d layers; "
            "prefill chunk %s -> %s; prefill arena %.0f MiB", free / (1 << 30), self.lines, lines,
            layers, want, chunk, arena / 2**20,
        )
        if lines < self.lines:
            msg = (
                f"KV hot cache got {lines} of the {self.lines} tokens/layer asked for "
                f"(SGLANG_PASCAL_KV_HOT_TOKENS x requests): only {free / (1 << 30):.2f} GiB VRAM "
                "free when it was fitted (weights, staging slots or graphs took the rest); "
                "decode at long context will miss to host RAM"
            )
            if os.environ.get("SGLANG_PASCAL_KV_HOT_STRICT", "0") == "1":
                raise RuntimeError(msg + " (SGLANG_PASCAL_KV_HOT_STRICT=1)")
            logger.warning(msg)
        self.lines = lines

    def ensure(self, layer_id, k_buffer, dtype):
        """Allocate a layer's cache; call outside CUDA-graph capture."""
        if layer_id not in self.layers:
            _, heads, dim = k_buffer.shape
            self.layers[layer_id] = _Layer(self.lines, heads, dim, dtype, k_buffer.device)
            if len(self.layers) == 1:
                mb = 2 * self.lines * heads * dim * torch.finfo(dtype).bits / 8 / 2**20
                logger.info(
                    "KV hot cache in VRAM: %d tokens/layer (%.0f MiB a layer)",
                    self.lines, mb,
                )
        return self.layers[layer_id]

    def ensure_miss(self, capacity, device):
        if self.miss is None or self.miss.numel() < capacity:
            self._kept.append((self.miss, self.line))  # captured graphs hold raw pointers
            self.miss = torch.full((capacity,), -1, dtype=torch.int32, device=device)
            self.line = torch.zeros((capacity,), dtype=torch.int32, device=device)
        return self.miss

    def invalidate(self, layer_id, locs):
        c = self.layers.get(layer_id)
        if c is None or locs is None or locs.numel() == 0:
            return
        n = locs.numel()
        _invalidate[(triton.cdiv(n, 128),)](c.tags, locs, n, c.nsets, WAYS=WAYS, BLOCK=128)

    def gather(self, layer_id, k, v, req_to_token, req_indices, indices, seq_lens,
               cu_k, out_k, out_v, batch, topk):
        c = self.layers[layer_id]
        _, heads, dim = k.shape
        miss = self.ensure_miss(out_k.shape[0], out_k.device)
        bt = 16
        bd = triton.next_power_of_2(dim)
        _gather[(batch, heads, triton.cdiv(topk, bt))](
            k, v, c.k, c.v, c.tags, c.ref, miss,
            req_to_token, req_indices, indices, seq_lens, cu_k, out_k, out_v,
            c.nsets, topk, heads, dim, req_to_token.stride(0), indices.stride(0),
            WAYS=WAYS, BLOCK_TOPK=bt, BLOCK_D=bd, num_warps=8,
        )
        _pick[(batch, triton.cdiv(topk, 128))](
            c.ref, c.hand, c.claim, miss, self.line, cu_k, c.nsets, WAYS=WAYS, BLOCK=128,
        )
        _admit[(batch, triton.cdiv(topk, 64))](
            c.k, c.v, c.tags, c.ref, c.claim, miss, self.line, cu_k, out_k, out_v,
            topk, heads, dim, BLOCK_TOPK=64, BLOCK_D=bd, num_warps=4,
        )
