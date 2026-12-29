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
SGLANG_PASCAL_EXPERT_PLAN: instead of whole layers, the most used experts of every layer stay
in VRAM and only the others live in RAM (``split_layer``; the file comes from expert_plan.py).
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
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


@lru_cache(maxsize=1)
def expert_plan() -> dict[int, list[int]]:
    """SGLANG_PASCAL_EXPERT_PLAN: layer -> the experts that stay in VRAM."""
    path = envs.SGLANG_PASCAL_EXPERT_PLAN.get()
    if not path:
        return {}
    if host_layers() or envs.SGLANG_PASCAL_EXPERT_SLOTS.get() < 2:
        raise ValueError(
            "SGLANG_PASCAL_EXPERT_PLAN needs SGLANG_PASCAL_EXPERT_SLOTS and excludes "
            "SGLANG_PASCAL_HOST_EXPERTS"
        )
    with open(path) as f:
        plan = json.load(f)["layers"]
    return {int(layer): sorted(set(experts)) for layer, experts in plan.items()}


class _CudaView:
    """__cuda_array_interface__ over a mapped host pointer (torch.as_tensor aliases it)."""

    def __init__(self, ptr: int, shape, typestr: str):
        self.__cuda_array_interface__ = {
            "data": (ptr, False),
            "shape": tuple(shape),
            "typestr": typestr,
            "version": 2,
        }


_TYPESTR = {
    torch.uint8: "|u1",
    torch.float16: "<f2",
    torch.float32: "<f4",
    torch.int32: "<i4",
}


def to_host_mapped(t: torch.Tensor, layer_id=None) -> torch.Tensor:
    """Copy ``t`` (CPU or CUDA) into pinned host memory and return a contiguous CUDA
    tensor aliasing it. The pinned buffer is kept alive on the returned tensor."""
    t = t.contiguous()
    # Exact size: torch's pinned allocator rounds up to a power of two, which cost
    # several GB of RAM over the expert layers.
    host = pinned_host(t.shape, t.dtype)
    host.copy_(t)
    return _map_host(host, layer_id)


def _map_host(host: torch.Tensor, layer_id=None) -> torch.Tensor:
    global _hosted_bytes
    dev = torch.device("cuda", torch.cuda.current_device())
    view = torch.as_tensor(
        _CudaView(host.data_ptr(), host.shape, _TYPESTR[host.dtype]), device=dev
    )
    assert view.data_ptr() == host.data_ptr(), (
        "pinned memory is not device-mapped (no UVA?)"
    )
    _backings.append(host)
    _hosted_bytes += host.numel() * host.element_size()
    if layer_id is not None:
        logger.info(
            "Pascal host experts: layer %s %s %.0f MB in pinned RAM (total %.2f GB)",
            layer_id,
            tuple(host.shape),
            host.numel() * host.element_size() / 2**20,
            _hosted_bytes / 2**30,
        )
    return view


# Blocks of a copy that runs beside compute: one that fills its SM, so no other waits with it.
_BESIDE_COMPUTE_BLOCKS = 1


_FOR_GOOD = 2**31 - 1  # last use of a slot that keeps its expert


def _route_key(topk_ids: torch.Tensor):
    return topk_ids.data_ptr(), topk_ids.shape


class ExpertSlots:
    """The experts a host layer used last, kept in VRAM (SGLANG_PASCAL_EXPERT_SLOTS).

    Consecutive tokens of a chat reuse many experts, and one read from RAM costs far
    more than one in VRAM. Each step the paged-experts kernels look up the routed
    experts, copy the missing ones over the least recently used slots and return
    slot ids, all on the GPU, so decode graphs capture it. The slots are allocated
    while loading, before the KV cache is sized.

    A batch that routes to more experts than there are slots runs in pieces
    (``run_in_pieces``): the kernels' own reads of mapped memory are small and slow,
    and a prompt chunk may read an expert many times, so each expert is copied once.
    ``pinned``: the CPU tensors behind ``hosts``, the source of those copies.

    ``fixed``: experts that never leave VRAM (``split_layer``). They hold the first slots,
    ``tables`` (which has room for ``num_slots`` more) comes with them filled in, and ``hosts``
    has the other experts only, in ascending order.
    """

    def __init__(
        self,
        hosts: list[torch.Tensor],
        num_slots: int,
        pinned: list[torch.Tensor] | None = None,
        fixed: Sequence[int] = (),
        tables: list[torch.Tensor] | None = None,
    ):
        self.num_fixed = len(fixed)
        num_experts = hosts[0].shape[0] + self.num_fixed
        device = hosts[0].device
        self.num_slots = min(self.num_fixed + num_slots, num_experts)
        self.tables = tables or [
            torch.empty((self.num_slots, *h.shape[1:]), dtype=h.dtype, device=device)
            for h in hosts
        ]

        def address(tensors):
            return torch.tensor(
                [t.data_ptr() for t in tensors], dtype=torch.int64, device=device
            )

        self._hosts = hosts
        self._pinned = pinned or hosts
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
        self._row = list(range(num_experts))  # of each expert in ``hosts``
        self._expert_row = None
        if fixed:
            self._slot_expert[: self.num_fixed] = torch.tensor(fixed, dtype=torch.int32)
            for slot, expert in enumerate(fixed):
                self._expert_slot[expert] = slot
            self._slot_last_use[: self.num_fixed] = _FOR_GOOD
            self._row = [-1] * num_experts
            for row, expert in enumerate(sorted(set(range(num_experts)) - set(fixed))):
                self._row[expert] = row
            self._expert_row = torch.tensor(self._row, dtype=torch.int32, device=device)
        self._fixed_expert_slot = self._expert_slot.clone()
        self._src = state(self.num_slots, 0)
        self._dst = state(self.num_slots, 0)
        self._count = state(1, 0)
        self._begun = None  # ``begin``'s routes, until ``resident`` takes them

    def holds(self, topk_ids: torch.Tensor) -> bool:
        """Whether every routed expert of the batch is sure to get a slot."""
        num_experts = self._expert_slot.numel()
        free = self.num_slots - (0 if self.num_slots == num_experts else self.num_fixed)
        return 0 < topk_ids.numel() <= free

    def begin(self, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> None:
        """Start copying a small batch's missing experts beside the kernels that follow;
        ``resident`` for the same routes then waits for the copies."""
        self._finish_begun()
        if not self.holds(topk_ids):
            return
        routes = self._decide(topk_weights, topk_ids)
        streams = _Streams(topk_ids.device)
        copied = streams.start(
            streams.computed(), lambda: self._gather(_BESIDE_COMPUTE_BLOCKS)
        )
        self._begun = _route_key(topk_ids), routes, copied, streams

    def _finish_begun(self):
        """The routes begun last, once their copies are ordered before what follows."""
        if self._begun is None:
            return None, None
        key, routes, copied, streams = self._begun
        self._begun = None
        streams.wait(copied)
        return key, routes

    def resident(self, topk_weights: torch.Tensor, topk_ids: torch.Tensor):
        """(w1, w2, weights, slot ids) of the batch; ids < 0 get weight 0."""
        key, routes = self._finish_begun()
        if key != _route_key(topk_ids):
            routes = self._decide(topk_weights, topk_ids)
            self._gather()
        return *self.tables, *routes

    def _decide(self, topk_weights: torch.Tensor, topk_ids: torch.Tensor):
        """Plan the copies; (weights, slot ids) of the batch."""
        from sglang.kernels.ops.moe.paged_experts import paged_experts_decide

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
            self._expert_row,
        )
        shape = topk_ids.shape
        return slot_weights.view(shape), slot_ids.view(shape)

    def _gather(self, blocks: int = 256) -> None:
        from sglang.kernels.ops.moe.paged_experts import paged_experts_gather

        paged_experts_gather(
            self._host_ptrs,
            self._table_ptrs,
            self._expert_bytes,
            self._src,
            self._dst,
            self._count,
            blocks=blocks,
        )

    def can_run_in_pieces(self) -> bool:
        """The plan is made on the CPU, which a captured graph cannot replay."""
        return self.num_slots - self.num_fixed >= 2 and not (
            self._step.is_cuda and torch.cuda.is_current_stream_capturing()
        )

    def run_in_pieces(self, run, topk_ids: torch.Tensor) -> torch.Tensor:
        """Sum of ``run(w1, w2, slot ids)`` over pieces that cover every routed expert.

        ``run`` must skip negative ids. The slots serve as two copy buffers: one half is
        filled on a side stream while the experts in the other half compute. They end up
        holding the batch's most used experts, for the tokens that follow. Waits for the
        GPU once, for the routes."""
        self._finish_begun()
        num_experts = self._expert_slot.numel()
        ids = topk_ids.to(torch.int32).clamp_min(-1)
        counts = torch.bincount(ids.flatten() + 1, minlength=num_experts + 1)[1:]
        state = torch.cat([counts, self._slot_expert.to(counts.dtype)]).tolist()
        held = state[num_experts:]
        resident, pieces = plan_pieces(state[:num_experts], held, self.num_fixed)

        lookup = torch.full((1 + len(pieces), num_experts), -1, dtype=torch.int32)
        for piece, slots in enumerate([resident, *pieces]):
            for slot, expert in slots:
                lookup[piece, expert] = slot
        for piece in pieces:
            for slot, expert in piece:
                held[slot] = expert
        device = ids.device
        lookup = lookup.to(device)
        streams = _Streams(device)
        routed, first = ids >= 0, ids.clamp_min(0).long()

        def compute(piece: int) -> torch.Tensor:
            slot_ids = lookup[piece][first].masked_fill(~routed, -1)
            return run(*self.tables, slot_ids).float()

        # Without routes, a run over none of the experts gives the zeros.
        total = compute(0) if resident or not pieces else None
        if pieces:
            # Empty until all pieces are in: if one fails, no slot names a wrong expert.
            self._slot_expert[self.num_fixed :] = -1
            self._expert_slot.copy_(self._fixed_expert_slot)
        # Per half, the last kernel that reads it: up to here, any earlier one.
        read = [streams.computed()] * 2
        for piece, slots in enumerate(pieces):
            half = piece % 2
            streams.copy(read[half], lambda slots=slots: self._copy_in(slots))
            part = compute(piece + 1)
            read[half] = streams.computed()
            total = part if total is None else total.add_(part)
        self._remember(held, [slot for slots in pieces for slot, _ in slots])
        return total

    def _copy_in(self, slots: list[tuple[int, int]]) -> None:
        """RAM -> slots, one copy for each run of experts that are neighbours in both."""
        start = 0
        for end in range(1, len(slots) + 1):
            slot, row = slots[start][0], self._row[slots[start][1]]
            count = end - start
            if end < len(slots) and (slots[end][0], self._row[slots[end][1]]) == (
                slot + count,
                row + count,
            ):
                continue
            for table, source in zip(self.tables, self._pinned):
                table[slot : slot + count].copy_(
                    source[row : row + count], non_blocking=True
                )
            start = end

    def _remember(self, held: list[int], filled: list[int]) -> None:
        """The slots' state after ``run_in_pieces``: what they hold, just used if filled."""
        expert_slot = [-1] * self._expert_slot.numel()
        for slot, expert in enumerate(held):
            if expert >= 0:
                expert_slot[expert] = slot
        new = [False] * len(held)
        for slot in filled:
            new[slot] = True
        device = self._step.device
        self._slot_expert.copy_(torch.tensor(held, dtype=torch.int32))
        self._expert_slot.copy_(torch.tensor(expert_slot, dtype=torch.int32))
        self._slot_last_use.copy_(
            torch.where(
                torch.tensor(new, device=device), self._step, self._slot_last_use
            )
        )


Slots = list[tuple[int, int]]  # (slot, expert)


def plan_pieces(
    counts: list[int], held: list[int], num_fixed: int = 0
) -> tuple[Slots, list[Slots]]:
    """How a batch with ``counts`` routes per expert runs through slots that hold
    experts ``held`` (-1: empty): the held experts it uses, then the pieces to copy in.

    Pieces fill the lower and the upper half of the slots after the first ``num_fixed`` in
    turn. The most used
    experts come last, so that they are what the slots hold afterwards."""
    resident = [(slot, e) for slot, e in enumerate(held) if e >= 0 and counts[e]]
    half = (len(held) - num_fixed) // 2
    known = set(held)
    missing = [e for e, count in enumerate(counts) if count and e not in known]
    popular = set(sorted(missing, key=lambda e: counts[e])[-2 * half :])
    order = [e for e in missing if e not in popular] + sorted(popular)
    pieces = []
    for piece, start in enumerate(range(0, len(order), half)):
        first = num_fixed + piece % 2 * half
        pieces.append(
            [(first + i, e) for i, e in enumerate(order[start : start + half])]
        )
    return resident, pieces


class _Streams:
    """Copies on a side stream, ordered with the current one. Nothing to order on a CPU."""

    _side: torch.cuda.Stream | None = None

    def __init__(self, device: torch.device):
        self._on = device.type == "cuda"
        if self._on and _Streams._side is None:
            _Streams._side = torch.cuda.Stream(device=device)

    def computed(self):
        return torch.cuda.current_stream().record_event() if self._on else None

    def start(self, after, copy):
        """Run ``copy`` once ``after`` has passed; returns its end, for ``wait``."""
        if not self._on:
            copy()
            return None
        self._side.wait_event(after)
        with torch.cuda.stream(self._side):
            copy()
            return self._side.record_event()

    def wait(self, copied) -> None:
        """Later kernels of the current stream wait for ``copied``."""
        if self._on:
            torch.cuda.current_stream().wait_event(copied)

    def copy(self, after, copy) -> None:
        """Run ``copy`` once ``after`` has passed; later kernels wait for it."""
        self.wait(self.start(after, copy))


def begin_experts(module, topk_output) -> None:
    """Start a RAM layer's copies of the routed experts (``ExpertSlots.begin``), for a model
    that knows a layer's routes before it needs the experts. Other layers: nothing."""
    slots = getattr(module, "_pascal_expert_slots", None)
    if slots is not None and _stager is None:
        slots.begin(topk_output[0], topk_output[1])


def split_layer(module, name: str, stack: torch.Tensor) -> torch.Tensor | None:
    """For a layer of SGLANG_PASCAL_EXPERT_PLAN: put the planned experts of ``stack`` (the
    layer's packed tensor ``name`` on the CPU) into VRAM and the others into pinned RAM, at
    once, since all layers together do not fit in RAM. Returns the empty tensor that stands in
    for the parameter, or None for other layers. ``finalize_host_module`` makes the slots."""
    plan = expert_plan()
    fixed = plan.get(int(module.layer_id)) if module.layer_id is not None else None
    if fixed is None:
        return None
    num_experts = stack.shape[0]
    if fixed and not 0 <= fixed[0] <= fixed[-1] < num_experts:
        raise ValueError(
            f"expert plan: layer {module.layer_id} has {num_experts} experts"
        )
    others = sorted(set(range(num_experts)) - set(fixed))
    free = min(envs.SGLANG_PASCAL_EXPERT_SLOTS.get(), len(others))
    device = torch.device("cuda", torch.cuda.current_device())
    table = torch.empty(
        (len(fixed) + free, *stack.shape[1:]), dtype=stack.dtype, device=device
    )
    if fixed:
        table[: len(fixed)].copy_(stack[fixed])  # no second copy in VRAM on the way
    host = pinned_host((len(others), *stack.shape[1:]), stack.dtype)
    torch.index_select(stack, 0, torch.tensor(others, dtype=torch.long), out=host)
    view = _map_host(host, layer_id=f"{module.layer_id} {name}")
    if not hasattr(module, "_pascal_split"):
        module._pascal_split = {}
    module._pascal_split[name] = (table, host, view)
    module._pascal_host_experts = True
    return torch.empty(0, dtype=stack.dtype, device=device)


def finalize_host_module(module) -> None:
    """Move a SGLANG_PASCAL_HOST_EXPERTS layer's packed GGUF expert tensors to pinned RAM.

    Call after the loader's post-load staging context: those tensors were stacked on
    the host while loading, processed (repacks) on a one-layer GPU copy, and handed
    back on the CPU; this maps them for the kernels."""
    split = getattr(module, "_pascal_split", None)
    if split is not None:
        del module._pascal_split
        tables, pinned, views = zip(*(split[n] for n in ("w13_qweight", "w2_qweight")))
        module._pascal_expert_slots = ExpertSlots(
            list(views),
            envs.SGLANG_PASCAL_EXPERT_SLOTS.get(),
            pinned=list(pinned),
            fixed=expert_plan()[int(module.layer_id)],
            tables=list(tables),
        )
        return
    if not host_layers() or not is_host_layer(getattr(module, "layer_id", None)):
        return
    hosts = []
    for name in ("w13_qweight", "w2_qweight"):
        param = getattr(module, name, None)
        if isinstance(param, torch.Tensor) and not param.is_meta:
            param.data = to_host_mapped(
                param.data, layer_id=f"{module.layer_id} {name}"
            )
            hosts.append((name, _backings[-1]))
    if hosts and torch.cuda.is_available():
        if len(hosts) == 2:
            _register_staging(module, hosts)
            module._pascal_host_experts = True
            module._pascal_expert_slots = None
            num_slots = envs.SGLANG_PASCAL_EXPERT_SLOTS.get()
            if num_slots > 0:
                module._pascal_expert_slots = ExpertSlots(
                    [module.w13_qweight.data, module.w2_qweight.data],
                    num_slots,
                    pinned=[host for _, host in hosts],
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
    __slots__ = (
        "buf",
        "layer",
        "ready",
        "free",
        "last_use",
        "prefetch",
        "scratch",
        "lo",
    )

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
        self.layers: dict[
            int, list[tuple[str, torch.Tensor, int]]
        ] = {}  # id -> (name, host, offset)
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
                _Slot(torch.empty(off, dtype=torch.uint8, device=dev))
                for _ in range(self.nbufs)
            ]
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=dev)
            logger.info(
                "Pascal host experts: %d prefill staging slot(s) of %.0f MB in VRAM",
                self.nbufs,
                off / 2**20,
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
        if (
            nbytes > self.need
            or not self.slots
            or torch.cuda.is_current_stream_capturing()
        ):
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
    if (
        os.environ.get("SGLANG_PASCAL_HX_STAGE", "1") == "0"
        or not torch.cuda.is_available()
    ):
        return
    if _stager is None:
        _stager = _Stager()
    _stager.register(int(module.layer_id), hosts)
