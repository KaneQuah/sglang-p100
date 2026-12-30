"""VRAM hot cache for full-attention K/V kept in host RAM (SGLANG_PASCAL_KV_HOST=1).

QSA decode reads ~2048 selected tokens per layer per step; with the pool in host
RAM every read crosses PCIe. Selections repeat from step to step: a 32k-token
CLOCK cache hit 99.8 / 95.0 / 92.1% at 32k / 128k / 512k context (Qwen4 IQ3_S,
512-step summaries), within 0.3 points of true LRU.

One cache per full-attention layer, shared by all requests, 8-way set associative,
keyed by the pool slot (``set = slot % nsets``). Each decode step:

  1. ``put``: K/V written this step (slots out_cache_loc), a prompt's too, replace what the
     cache held for those slots, so a slot handed to a new token never serves stale K/V.
  2. ``attend`` (kernels/jit/csrc/attention/hot_attn_pascal.cuh), three launches: look up
     every selected token; copy the misses from host RAM over the least recently used
     lines that this step does not read; attend with K / V read in place.

A prompt chunk attends to all of its requests' tokens (``pack``): rows come from the cache and only
the ones it has no room for cross PCIe. Reading them all from host RAM for every 1,024-token chunk
took 190 ms of a 1.4 s step at 50k tokens (PCIe Gen2).

Lines are q8_0: int8 and an fp16 scale per 32 values, 1,096 bytes a token and layer (Qwen4: 2 KV heads of 256)
instead of 2,056. The pool in host RAM stays fp16.

Every step is a fixed set of launches on fixed tensors (CUDA-graph capturable), and
stream order is the only synchronisation needed.

Env: SGLANG_PASCAL_KV_HOT=0 disables it; SGLANG_PASCAL_KV_HOT_TOKENS lines per
running request per layer (default 32768). Memory is fitted when the cache is
allocated (``plan``), from the VRAM free then: first the prefill chunk is halved
(down to 2048) until its activations (~190 KB a token) plus decode graphs fit 70% of
free VRAM (graphs: ``graphs_bytes`` of the largest step); then the cache takes what is left after a spare
(SGLANG_PASCAL_KV_HOT_SPARE_MB) and the scratch of ``pack`` (544 B a context token;
SGLANG_PASCAL_KV_HOT_PACK_GB sets it), and never less than half of what is left.
A cache smaller than asked for logs a warning; SGLANG_PASCAL_KV_HOT_STRICT=1 makes it an error.
"""

import logging
import os
from typing import Dict

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.pascal import vram

logger = logging.getLogger(__name__)

WAYS = 8
PUT_MAX = 16


def enabled() -> bool:
    from sglang.srt.pascal import kv_host

    return kv_host.enabled() and os.environ.get("SGLANG_PASCAL_KV_HOT", "1") == "1"


def query_heads(text_config) -> int:
    """Query heads a KV head, or 0 if they do not divide."""
    heads = getattr(text_config, "num_attention_heads", 0) or 0
    kv_heads = getattr(text_config, "num_key_value_heads", 0) or 0
    return heads // kv_heads if kv_heads and heads % kv_heads == 0 else 0


def covers(text_config) -> bool:
    """Whether the attention kernel reads this model's K / V: 8 to 16 query heads a KV head, 256 wide
    (hot_attn_pascal.cuh). Qwen4 35B has 8, Qwen3.8 Flash Next 12."""
    return 8 <= query_heads(text_config) <= 16 and getattr(text_config, "head_dim", 0) == 256


def head_passes(heads: int) -> list[slice]:
    """The query heads of one KV head in groups of the 8 a kernel takes. The last group may
    overlap the first: a head both have gets the same values twice."""
    return [slice(0, 8)] if heads == 8 else [slice(0, 8), slice(heads - 8, heads)]


def tokens_per_request() -> int:
    return int(os.environ.get("SGLANG_PASCAL_KV_HOT_TOKENS", "32768"))


def free_vram_bytes(device=None) -> int:
    """Driver-free VRAM plus what the caching allocator holds unused."""
    if not torch.cuda.is_available():
        return 1 << 62  # CPU tests: no VRAM limit
    free, _ = torch.cuda.mem_get_info(device)
    return int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


GRAPHS_BYTES = int(0.3 * (1 << 30))  # decode CUDA graphs and their scratch, when their rows are not known
SPARE_BYTES = int(os.environ.get("SGLANG_PASCAL_KV_HOT_SPARE_MB", "112")) << 20
ACT_BYTES_PER_TOKEN = 190 << 10  # prefill activations a chunk token (measured 184 KiB, IQ3_S)
OVERLAP_ACT_BYTES_PER_TOKEN = 124 << 10  # measured 120 KiB, UD-Q4_K_XL, 3,072 a chunk
PACK_TOKEN = 544  # ``pack`` scratch: one KV head of every token of a request, q8_0


def activation_bytes_per_token() -> int:
    """VRAM a prefill chunk needs per token of it. Reading in two halves (prefill_overlap.py) keeps half the streams."""
    return OVERLAP_ACT_BYTES_PER_TOKEN if envs.SGLANG_PASCAL_PREFILL_OVERLAP.get() else ACT_BYTES_PER_TOKEN


def graphs_bytes(rows: int) -> int:
    """VRAM the decode / verify graphs take after the fit: kernel code, scratch and logits. ``rows``: tokens of the
    largest step. Measured on one P100 (Qwen4, MiB): 102 for 8 rows; with lookup widths 2, 4 and 8, 191 for 16 and
    313 for 32."""
    return (48 << 20) + rows * (9 << 20) if rows else GRAPHS_BYTES


def pack_bytes() -> int:
    """VRAM kept for the scratch of ``pack``: one context, or SGLANG_PASCAL_KV_HOT_PACK_GB."""
    gb = os.environ.get("SGLANG_PASCAL_KV_HOT_PACK_GB")
    if gb:
        return int(float(gb) * (1 << 30))
    from sglang.srt.runtime_context import get_server_args

    ctx = getattr(get_server_args(), "context_length", None) or 131072
    return ctx * PACK_TOKEN + (32 << 20)


def plan(free: int, chunk: int, wanted_lines: int, layers: int, bytes_per_line: int, arena: int = 0, pack: int = 0,
         graphs: int = GRAPHS_BYTES):
    """(chunk, lines per layer) that fit ``free`` bytes of VRAM. ``arena``: bytes of the
    prefill arena (already allocated, so not in ``free``) the QSA pack can use."""
    act = activation_bytes_per_token()
    if chunk and chunk > 0:
        while chunk > 2048 and graphs + chunk * act > 0.7 * free:
            chunk //= 2
    # SPARE: VRAM left for what is allocated after the fit (draft/verify graphs, prompt logprobs)
    left = free - graphs - max(chunk or 0, 0) * act - SPARE_BYTES
    reserve = max(pack - arena, 0)
    budget = max(left - reserve, left * 0.5 if reserve else left, 0)
    fit = int(budget // max(1, layers * bytes_per_line))
    return chunk, max(WAYS, min(wanted_lines, fit) // WAYS * WAYS)


@triton.jit
def _invalidate(tags, stamp, clock, locs, n, nsets, WAYS: tl.constexpr, BLOCK: tl.constexpr):
    if tl.program_id(0) == 0:
        tl.store(clock, tl.load(clock) + 1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    slot = tl.load(locs + offs, mask=m, other=-1).to(tl.int64)
    ptr = ((slot % nsets) * WAYS)[:, None] + tl.arange(0, WAYS)[None, :]
    mm = m[:, None] & (slot[:, None] >= 0)
    t = tl.load(tags + ptr, mask=mm, other=-1)
    stale = mm & (t == slot[:, None])
    tl.store(tags + ptr, tl.full(t.shape, -1, t.dtype), mask=stale)
    tl.store(stamp + ptr, tl.zeros(t.shape, tl.int32), mask=stale)


@cache_once
def _module():
    return load_jit(
        "hot_attn_pascal",
        cuda_files=["attention/hot_attn_pascal.cuh"],
        cuda_wrappers=[("run", "hot_attn_pascal_run"), ("put", "hot_put_pascal_run"), ("pack", "hot_pack_pascal_run")],
    )


class _Layer:
    def __init__(self, lines, heads, dim, device):
        self.nsets = lines // WAYS
        n = self.nsets * WAYS
        self.k, self.v = (torch.zeros((n, heads, dim), dtype=torch.int8, device=device) for _ in "kv")
        self.ks, self.vs = (torch.zeros((n, heads, dim // 32), dtype=torch.float16, device=device) for _ in "kv")
        self.tags = torch.full((n,), -1, dtype=torch.int32, device=device)
        self.stamp = torch.zeros((n,), dtype=torch.int32, device=device)  # step of the last read
        self.clock = torch.ones((1,), dtype=torch.int32, device=device)
        self.lock = torch.zeros((self.nsets,), dtype=torch.int32, device=device)
        self.rows = (self.k, self.v, self.ks, self.vs)
        self.state = (self.tags, self.stamp, self.clock)


def line_bytes(heads: int, dim: int) -> int:
    return 2 * heads * (dim + dim // 16) + 8  # K, V with their scales, tag, stamp


_FEW_KEYS = 40  # kFewKeys of hot_attn_pascal.cuh: the most CTAs a row's scratch is for
_fitted = 0  # lines a layer of the first cache; a draft model's cache gets as many, kept free by the first


class HotKVCache:
    def __init__(self, requests: int, device):
        self.lines = tokens_per_request() * max(1, requests)
        self.device = device
        self.layers: Dict[int, _Layer] = {}
        self.tickets = torch.zeros((4096,), dtype=torch.int32, device=device)

    def fit(self, layers: int, heads: int, dim: int, dtype, device, rows: int = 0):
        """Fit the prefill chunk and ``lines`` to the VRAM free now; call once, before
        the first ``ensure``, on every TP rank (the chunk is agreed across ranks). ``rows``: see ``graphs_bytes``."""
        from sglang.srt.runtime_context import get_context, get_schedule

        global _fitted
        if _fitted:
            self.lines = _fitted
            return
        from sglang.srt.runtime_context import get_server_args

        layers += int(bool(getattr(get_server_args(), "speculative_algorithm", None)))  # the draft model's layer
        per_line = line_bytes(heads, dim)
        free = free_vram_bytes(device)
        want = get_schedule().chunked_prefill_size
        arena = 0
        if os.environ.get("SGLANG_PASCAL_PREFILL_ARENA", "1") != "0":
            from sglang.srt.pascal import host_experts

            arena = host_experts.arena_bytes()
        chunk, lines = plan(free, want, self.lines, layers, per_line, arena=arena, pack=pack_bytes(),
                            graphs=graphs_bytes(rows))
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
            "prefill chunk %s -> %s; prefill arena %.0f MiB; %.0f MiB kept for graphs of %d rows", free / (1 << 30), self.lines, lines,
            layers, want, chunk, arena / 2**20, graphs_bytes(rows) / 2**20, rows,
        )
        vram.mark("before the hot cache")
        _fitted = lines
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
            self.layers[layer_id] = _Layer(self.lines, heads, dim, k_buffer.device)
            if len(self.layers) == 1:
                mb = self.lines * line_bytes(heads, dim) / 2**20
                logger.info(
                    "KV hot cache in VRAM: %d tokens/layer as q8_0 (%.1f MiB a layer)",
                    self.lines, mb,
                )
        return self.layers[layer_id]

    def invalidate(self, layer_id, locs):
        c = self.layers.get(layer_id)
        if c is None or locs is None or locs.numel() == 0:
            return
        n = locs.numel()
        _invalidate[(triton.cdiv(n, 128),)](
            c.tags, c.stamp, c.clock, locs, n, c.nsets, WAYS=WAYS, BLOCK=128
        )

    def put(self, layer_id, locs, k, v):
        """Keys / values [n, G * 256] written to the pool slots ``locs`` by this step go straight into the cache."""
        c = self.layers.get(layer_id)
        n = 0 if locs is None else locs.numel()
        if c is None or n == 0 or k.dtype != torch.float16 or k.shape[0] < n:
            return self.invalidate(layer_id, locs)
        if n > PUT_MAX:
            self.invalidate(layer_id, locs)
        shape = (n, *c.k.shape[1:])
        _module().put(locs, k[:n].reshape(shape).contiguous(), v[:n].reshape(shape).contiguous(), *c.rows, *c.state)

    def pack(self, layer_id, k, v, req_to_token, req_indices, cu_k, total: int, g: int, out):
        """KV head ``g`` of every token of the requests, as q8_0 rows in the uint8 scratch ``out`` [>= total * 544]."""
        c, i32 = self.layers[layer_id], torch.int32
        _module().pack(k, v, *c.rows, *c.state, req_to_token, req_indices.to(i32), cu_k.to(i32), out, total, g)

    def attend(self, layer_id, q, k, v, req_to_token, req_indices, indices, n_valid, scale):
        """Attention of q [R, 8 to 16 a KV head, 256] over the first n_valid[r] selected positions of each row."""
        c = self.layers[layer_id]
        (rows, topk), groups, i32 = indices.shape, k.shape[1], torch.int32
        n = rows * groups * len(head_passes(q.shape[1] // groups)) * -(-topk // _FEW_KEYS)
        scratch = torch.empty((n * 2064,), dtype=torch.float32, device=q.device)
        out = torch.empty_like(q)
        _module().run(
            q, k, v, *c.rows, *c.state, c.lock, indices.to(i32), req_to_token, req_indices.to(i32), n_valid.to(i32),
            torch.empty((rows * topk,), dtype=i32, device=q.device), scratch[: n * 2048], scratch[n * 2048 :],
            self.tickets, out, float(scale),
        )
        return out
