"""RAM spillover for MoE expert weights (SGLANG_PASCAL_HOST_EXPERTS).

The packed expert tensors of the chosen MoE layers live in pinned host memory
instead of VRAM. Pinned memory is device-mapped under UVA, so the tensor handed
to the kernels is a CUDA tensor aliasing the host pages: every GGUF MoE kernel
reads it in place over PCIe, unchanged. A decode step touches only the routed
experts' rows (top-k of the layer's experts), so the PCIe traffic per token is a
small fraction of the layer.

Those layers' blocks are stacked on the host while loading and never stage
through the GPU as a whole, so a model larger than the card loads.

SGLANG_PASCAL_HOST_EXPERTS: MoE layer ids, e.g. "0-9" or "0-4,20,30-39".
A bare number N means layers 0..N-1. Empty or unset turns this off.
SGLANG_PASCAL_EXPERT_SLOTS: experts each of those layers keeps in VRAM (ExpertSlots).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.paged_experts.store import pinned_host

logger = logging.getLogger(__name__)

_hosted_bytes = 0
# Pinned buffers live for the process: param.data = view keeps only the storage, not
# attributes of the view object, so the backing must be held here.
_backings: list[torch.Tensor] = []


@lru_cache(maxsize=1)
def host_layers() -> frozenset[int]:
    spec = os.environ.get("SGLANG_PASCAL_HOST_EXPERTS", "").strip()
    if not spec:
        return frozenset()
    if spec.isdigit():
        return frozenset(range(int(spec)))
    ids: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ids.update(range(int(a), int(b) + 1))
        else:
            ids.add(int(part))
    return frozenset(ids)


def is_host_layer(layer_id) -> bool:
    return layer_id is not None and int(layer_id) in host_layers()


class _CudaView:
    """__cuda_array_interface__ over a mapped host pointer (torch.as_tensor aliases it)."""

    def __init__(self, ptr: int, shape, typestr: str):
        self.__cuda_array_interface__ = {
            "data": (ptr, False),
            "shape": tuple(shape),
            "typestr": typestr,
            "version": 2,
        }


_TYPESTR = {torch.uint8: "|u1", torch.float16: "<f2", torch.float32: "<f4", torch.int32: "<i4"}


def to_host_mapped(t: torch.Tensor, layer_id=None) -> torch.Tensor:
    """Copy ``t`` (CPU or CUDA) into pinned host memory and return a contiguous CUDA
    tensor aliasing it. The pinned buffer is kept alive on the returned tensor."""
    global _hosted_bytes
    t = t.contiguous()
    # Exact size: torch's pinned allocator rounds up to a power of two, which cost
    # several GB of RAM over the expert layers.
    host = pinned_host(t.shape, t.dtype)
    host.copy_(t)
    dev = torch.device("cuda", torch.cuda.current_device())
    view = torch.as_tensor(_CudaView(host.data_ptr(), t.shape, _TYPESTR[t.dtype]), device=dev)
    assert view.data_ptr() == host.data_ptr(), "pinned memory is not device-mapped (no UVA?)"
    _backings.append(host)
    _hosted_bytes += t.numel() * t.element_size()
    if layer_id is not None:
        logger.info(
            "Pascal host experts: layer %s %s %.0f MB in pinned RAM (total %.2f GB)",
            layer_id, tuple(t.shape), t.numel() * t.element_size() / 2**20, _hosted_bytes / 2**30,
        )
    return view


class ExpertSlots:
    """The experts a host layer used last, kept in VRAM (SGLANG_PASCAL_EXPERT_SLOTS).

    Consecutive tokens of a chat reuse many experts, and one read from RAM costs far
    more than one in VRAM. Each step the paged-experts kernels look up the routed
    experts, copy the missing ones over the least recently used slots and return
    slot ids, all on the GPU, so decode graphs capture it. The slots are allocated
    while loading, before the KV cache is sized.
    """

    def __init__(self, hosts: list[torch.Tensor], num_slots: int):
        num_experts = hosts[0].shape[0]
        device = hosts[0].device
        self.num_slots = min(num_slots, num_experts)
        self.tables = [
            torch.empty((self.num_slots, *h.shape[1:]), dtype=h.dtype, device=device)
            for h in hosts
        ]

        def address(tensors):
            return torch.tensor(
                [t.data_ptr() for t in tensors], dtype=torch.int64, device=device
            )

        self._hosts = hosts
        self._host_ptrs = address(hosts)
        self._table_ptrs = address(self.tables)
        self._expert_bytes = torch.tensor(
            [h[0].numel() * h.element_size() for h in hosts],
            dtype=torch.int64,
            device=device,
        )

        def state(size, fill):
            return torch.full((size,), fill, dtype=torch.int32, device=device)

        self._step = state(1, 0)
        self._slot_expert = state(self.num_slots, -1)
        self._expert_slot = state(num_experts, -1)
        self._slot_last_use = state(self.num_slots, 0)
        self._src = state(self.num_slots, 0)
        self._dst = state(self.num_slots, 0)
        self._count = state(1, 0)

    def holds(self, topk_ids: torch.Tensor) -> bool:
        """Whether every routed expert of the batch is sure to get a slot."""
        return 0 < topk_ids.numel() <= self.num_slots

    def resident(self, topk_weights: torch.Tensor, topk_ids: torch.Tensor):
        """(w1, w2, weights, slot ids) of the batch; ids < 0 get weight 0."""
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_decide,
            paged_experts_gather,
        )

        ids = topk_ids.to(torch.int32).contiguous().view(-1)
        weights = topk_weights.float().contiguous().view(-1)
        slot_ids, slot_weights = torch.empty_like(ids), torch.empty_like(weights)
        paged_experts_decide(
            ids,
            weights,
            self._step,
            self._slot_expert,
            self._expert_slot,
            self._slot_last_use,
            self._src,
            self._dst,
            self._count,
            slot_ids,
            slot_weights,
        )
        paged_experts_gather(
            self._host_ptrs,
            self._table_ptrs,
            self._expert_bytes,
            self._src,
            self._dst,
            self._count,
        )
        shape = topk_ids.shape
        return *self.tables, slot_weights.view(shape), slot_ids.view(shape)


def finalize_host_module(module) -> None:
    """Move a SGLANG_PASCAL_HOST_EXPERTS layer's packed GGUF expert tensors to pinned RAM.

    Call after the loader's post-load staging context: those tensors were stacked on
    the host while loading, processed (repacks) on a one-layer GPU copy, and handed
    back on the CPU; this maps them for the kernels."""
    if not host_layers() or not is_host_layer(getattr(module, "layer_id", None)):
        return
    hosts = []
    for name in ("w13_qweight", "w2_qweight"):
        param = getattr(module, name, None)
        if isinstance(param, torch.Tensor) and not param.is_meta:
            param.data = to_host_mapped(param.data, layer_id=f"{module.layer_id} {name}")
            hosts.append((name, _backings[-1]))
    if hosts and torch.cuda.is_available():
        if len(hosts) == 2:
            _register_staging(module, hosts)
            module._pascal_host_experts = True
            module._pascal_expert_slots = None
            num_slots = envs.SGLANG_PASCAL_EXPERT_SLOTS.get()
            if num_slots > 0:
                module._pascal_expert_slots = ExpertSlots(
                    [module.w13_qweight.data, module.w2_qweight.data], num_slots
                )
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Prefill staging. A large batch reads every expert of a layer, and the kernels'
# small scattered reads of mapped memory reach only ~3-4.5 GB/s over PCIe. For a
# batch of at least SGLANG_PASCAL_HX_STAGE_MIN tokens (default 65, the size where
# the Pascal prefill MoE kernel takes over) the layer's whole packed tensors are
# bulk-copied (cudaMemcpyAsync from the pinned backing, ~12 GB/s) into a VRAM
# staging slot and the normal kernel runs on the copy. With 2 slots
# (SGLANG_PASCAL_HX_STAGE_BUFS, default 2) the copy of the next host layer runs
# on a side stream while this layer computes. Slots are allocated while loading,
# so the KV cache is sized without them. Decode and CUDA graph capture keep the
# zero-copy path. SGLANG_PASCAL_HX_STAGE=0 turns staging off.
#
# The slots are also the QSA prefill K/V pack's scratch: one prefill arena, sized
# max(staging, pack) instead of the sum. Attention and the MoE of a layer run one
# after the other on the compute stream; the pack borrows a slot that holds no
# pending prefetch (the one the last MoE read), waits on its copy event, drops its
# layer (the next acquire recopies) and takes the slot's tail; its ``scratch`` event is
# recorded after the attention kernel is queued. The next side-stream copy into that
# slot starts on the bytes below the tail at once and waits on ``scratch`` only for
# the tail, so the pack does not hold back the next layer's staging. SGLANG_PASCAL_PREFILL_ARENA=0 keeps the pack separate.
# ---------------------------------------------------------------------------

_ALIGN = 256


def _aligned(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


class _Slot:
    __slots__ = ("buf", "layer", "ready", "free", "last_use", "prefetch", "scratch", "lo")

    def __init__(self, buf):
        self.buf = buf
        self.layer = None  # host layer id whose tensors are (or are being copied) here
        self.ready = torch.cuda.Event()  # copy into buf done (side stream)
        self.free = torch.cuda.Event()  # last kernel reading buf done (compute stream)
        self.last_use = 0
        self.prefetch = False  # copied ahead for a later layer, not read yet
        self.scratch = torch.cuda.Event()  # last kernel reading a borrowed tail done
        self.lo = buf.numel()  # start of the tail lent as scratch since the last copy


class _Stager:
    def __init__(self):
        self.min_tokens = int(os.environ.get("SGLANG_PASCAL_HX_STAGE_MIN", "65"))
        self.nbufs = max(1, int(os.environ.get("SGLANG_PASCAL_HX_STAGE_BUFS", "2")))
        self.layers: dict[int, list[tuple[str, torch.Tensor, int]]] = {}  # id -> (name, host, offset)
        self.order: list[int] = []
        self.need = 0
        self.slots: list[_Slot] = []
        self.stream = None
        self.tick = 0
        self.copies = 0
        self.borrows = 0

    def register(self, layer_id: int, hosts: list[tuple[str, torch.Tensor]]) -> None:
        entries, off = [], 0
        for name, host in hosts:
            entries.append((name, host, off))
            off += _aligned(host.numel() * host.element_size())
        self.layers[layer_id] = entries
        self.order = sorted(self.layers)
        if off > self.need:
            self.need = off
            dev = torch.device("cuda", torch.cuda.current_device())
            self.slots = []  # drop the smaller slots before allocating the new ones
            self.slots = [
                _Slot(torch.empty(off, dtype=torch.uint8, device=dev)) for _ in range(self.nbufs)
            ]
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=dev)
            logger.info(
                "Pascal host experts: %d prefill staging slot(s) of %.0f MB in VRAM",
                self.nbufs, off / 2**20,
            )

    def _issue(self, layer_id: int, busy: _Slot | None) -> _Slot | None:
        """Start copying layer_id into a slot (unless one holds it); never evict ``busy``."""
        for s in self.slots:
            if s.layer == layer_id:
                return s
        cands = [s for s in self.slots if s is not busy]
        if not cands:
            return None
        s = min(cands, key=lambda s: s.last_use)
        self.stream.wait_event(s.free)
        lo, waited = s.lo, False
        with torch.cuda.stream(self.stream):
            # bytes below a borrowed tail go at once; the tail waits for its last reader
            for name, host, off in self.layers[layer_id]:
                n = host.numel() * host.element_size()
                src = host.view(-1).view(torch.uint8)
                cut = min(max(lo - off, 0), n)
                if cut:
                    s.buf[off : off + cut].copy_(src[:cut], non_blocking=True)
                if cut < n:
                    if not waited:
                        self.stream.wait_event(s.scratch)
                        waited = True
                    s.buf[off + cut : off + n].copy_(src[cut:], non_blocking=True)
            s.ready.record(self.stream)
        s.lo = s.buf.numel()
        s.layer = layer_id
        self.copies += 1
        return s

    def acquire(self, layer_id: int, m: int):
        if m < self.min_tokens or layer_id not in self.layers or not self.slots:
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        s = self._issue(layer_id, None)
        self.tick += 1
        s.last_use = self.tick
        s.prefetch = False
        torch.cuda.current_stream().wait_event(s.ready)
        i = self.order.index(layer_id)
        if i + 1 < len(self.order):
            nxt = self._issue(self.order[i + 1], s)  # overlaps this layer's compute
            if nxt is not None:
                nxt.prefetch = True
        out = {}
        for name, host, off in self.layers[layer_id]:
            n = host.numel() * host.element_size()
            out[name] = s.buf[off : off + n].view(host.dtype).view(host.shape)
        return s, out

    @staticmethod
    def release(s: _Slot) -> None:
        s.free.record(torch.cuda.current_stream())

    def borrow(self, nbytes: int):
        """(slot, first ``nbytes`` of its buffer) as prefill scratch, or None. Never a
        slot with a pending prefetch; pass the slot to ``give_back`` after the kernels
        reading the scratch are queued."""
        if nbytes > self.need or not self.slots or torch.cuda.is_current_stream_capturing():
            return None
        cands = [s for s in self.slots if not s.prefetch]
        if not cands:
            return None
        s = max(cands, key=lambda s: s.last_use)
        torch.cuda.current_stream().wait_event(s.ready)
        s.layer = None
        self.borrows += 1
        # lend the tail: the next copy into s starts below it without waiting for the pack
        lo = (s.buf.numel() - nbytes) // _ALIGN * _ALIGN
        s.lo = min(s.lo, lo)
        return s, s.buf[lo : lo + nbytes]

    @staticmethod
    def give_back(s: _Slot) -> None:
        s.scratch.record(torch.cuda.current_stream())


_stager: _Stager | None = None


def staged_experts(layer, m: int):
    """(slot, {"w13_qweight": t, "w2_qweight": t}) with VRAM copies for a big batch, else None.
    Pass the slot to release_staged after the kernels that read the tensors are queued."""
    if _stager is None:
        return None
    lid = getattr(layer, "layer_id", None)
    if lid is None:
        return None
    return _stager.acquire(int(lid), m)


def release_staged(slot) -> None:
    _Stager.release(slot)


def arena_bytes() -> int:
    """Size of one staging slot (the prefill arena's unit), 0 without staging."""
    return _stager.need if _stager is not None and _stager.slots else 0


def borrow_scratch(nbytes: int):
    """(slot, uint8 VRAM buffer of nbytes) from the prefill arena, or None."""
    if _stager is None or os.environ.get("SGLANG_PASCAL_PREFILL_ARENA", "1") == "0":
        return None
    return _stager.borrow(nbytes)


def return_scratch(slot) -> None:
    _Stager.give_back(slot)


def _register_staging(module, hosts) -> None:
    global _stager
    if os.environ.get("SGLANG_PASCAL_HX_STAGE", "1") == "0" or not torch.cuda.is_available():
        return
    if _stager is None:
        _stager = _Stager()
    _stager.register(int(module.layer_id), hosts)
