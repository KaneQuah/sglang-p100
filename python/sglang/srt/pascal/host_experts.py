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
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import torch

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


def _pinned_empty(shape, dtype: torch.dtype) -> torch.Tensor:
    """Pinned host tensor of exactly this size. torch's pin_memory allocator rounds every block up to
    a power of two (a 306 MB expert tensor took 512 MB of RAM). Never freed: see _backings."""
    import ctypes
    import math

    n = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
    ptr = ctypes.c_void_p()
    rt = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
    err = rt.cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(n), ctypes.c_uint(0))
    if err or not ptr.value:
        raise RuntimeError(f"cudaHostAlloc of {n / 2**20:.0f} MB failed (cudaError {err})")
    return torch.frombuffer((ctypes.c_uint8 * n).from_address(ptr.value), dtype=dtype).view(tuple(shape))


def _map_fd(fd: int, n: int) -> tuple[int, int]:
    """Map n bytes of fd, pin them for this process's card: (host address, card address). Never unmapped."""
    import ctypes
    import mmap

    m = mmap.mmap(fd, n)
    _backings.append(m)
    ptr = ctypes.addressof(ctypes.c_uint8.from_buffer(m))
    rt = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
    err = rt.cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(n), ctypes.c_uint(2))  # cudaHostRegisterMapped
    dev = ctypes.c_void_p()
    err = err or rt.cudaHostGetDevicePointer(ctypes.byref(dev), ctypes.c_void_p(ptr), ctypes.c_uint(0))
    if err or not dev.value:
        raise RuntimeError(f"cudaHostRegister of {n / 2**20:.0f} MB of shared memory failed (cudaError {err})")
    return ptr, dev.value


class SharedHost:
    """One host tensor a rank, each mapped and pinned by all ranks of ``gather`` (same shape everywhere, one copy in RAM).

    memfd, not /dev/shm: that is limited to half the RAM. ``gather(obj)`` returns every rank's obj, in rank order."""

    def __init__(self, t: torch.Tensor, rank: int, gather):
        import ctypes

        t = t.contiguous()
        n, dev = t.numel() * t.element_size(), torch.device("cuda", torch.cuda.current_device())
        fd = os.memfd_create("sglang-experts")
        os.ftruncate(fd, n)
        ptr, own = _map_fd(fd, n)
        self.host = torch.frombuffer((ctypes.c_uint8 * n).from_address(ptr), dtype=t.dtype).view(t.shape)
        self.host.copy_(t)
        peers, self.views = gather((os.getpid(), fd, tuple(t.shape), str(t.dtype))), []
        for r, (pid, pfd, shape, dtype) in enumerate(peers):
            if (shape, dtype) != (tuple(t.shape), str(t.dtype)):
                raise RuntimeError(f"shared host experts: rank {r} has {shape} {dtype}, this rank {tuple(t.shape)}")
            if r == rank:
                p = own
            else:
                f = os.open(f"/proc/{pid}/fd/{pfd}", os.O_RDWR)
                p = _map_fd(f, n)[1]
                os.close(f)
            self.views.append(torch.as_tensor(_CudaView(p, t.shape, _TYPESTR[t.dtype]), device=dev))
        gather(None)  # everyone has opened it
        os.close(fd)


class Pool:
    """A layer's experts of both cards (SGLANG_PASCAL_HX_POOL): halves (w13, w2 of card 0, w13, w2 of card 1), and the
    words in which the two compare their cache states."""

    def __init__(self, rank: int, w13: SharedHost, w2: SharedHost, gather):
        self.rank = rank
        self.halves = (w13.views[0], w2.views[0], w13.views[1], w2.views[1])
        self.hash = SharedHost(torch.zeros(128, dtype=torch.int32), rank, gather).views[0]


def _pool_gather(module):
    """(rank, all-gather of a Python object) if this layer's experts can be pooled over the two cards, else None."""
    from sglang.srt.pascal import expert_pull

    if not expert_pull.pool_enabled() or getattr(module, "moe_ep_size", 1) == 1:
        return None
    from sglang.srt.distributed.parallel_state import get_tp_group

    g, d = get_tp_group(), module.dispatcher
    if g.world_size != 2 or module.moe_ep_size != 2 or g.rank_in_group != module.moe_ep_rank or d.num_local_shared_experts:
        raise RuntimeError("SGLANG_PASCAL_HX_POOL needs --tp 2 --ep-size 2 and no fused shared experts")

    def gather(obj):
        out = [None, None]
        torch.distributed.all_gather_object(out, obj, group=g.cpu_group)
        return out

    return g.rank_in_group, gather


def to_host_mapped(t: torch.Tensor, layer_id=None, share=None) -> torch.Tensor:
    """Copy ``t`` (CPU or CUDA) into pinned host memory and return a contiguous CUDA
    tensor aliasing it. The pinned buffer is kept alive on the returned tensor.
    share: (rank, gather), returns the SharedHost instead."""
    global _hosted_bytes
    if share is not None:
        view = SharedHost(t, *share)
        host = view.host
    else:
        t = t.contiguous()
        host = _pinned_empty(t.shape, t.dtype)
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


def finalize_host_module(module) -> None:
    """Move a SGLANG_PASCAL_HOST_EXPERTS layer's packed GGUF expert tensors to pinned RAM.

    Call after the loader's post-load staging context: those tensors were stacked on
    the host while loading, processed (repacks) on a one-layer GPU copy, and handed
    back on the CPU; this maps them for the kernels."""
    if not host_layers() or not is_host_layer(getattr(module, "layer_id", None)):
        return
    hosts, share, shared = [], _pool_gather(module), []
    for name in ("w13_qweight", "w2_qweight"):
        param = getattr(module, name, None)
        if isinstance(param, torch.Tensor) and not param.is_meta:
            view = to_host_mapped(param.data, layer_id=f"{module.layer_id} {name}", share=share)
            if share is not None:
                shared.append(view)
                view = view.views[share[0]]
            param.data = view
            hosts.append((name, _backings[-1]))
    if hosts and torch.cuda.is_available():
        if len(hosts) == 2:
            module._pascal_host_key = _register_staging(module, hosts)
            from sglang.srt.pascal import expert_pull

            expert_pull.reserve(module.w13_qweight.data, module.w2_qweight.data)
            module._pascal_host_experts = True
            if shared:
                module._pascal_pool = Pool(share[0], *shared, share[1])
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
        self.cache = None  # expert_pull.ExpertCache in the slots while writing; False: does not fit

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
        if self.cache:
            self.cache.clear()
            if layer_id == self.order[0]:  # decode steps may have written every slot since the last prompt
                self.stream.wait_stream(torch.cuda.current_stream())
                for s in self.slots:
                    s.layer = None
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
        if self.cache:
            self.cache.clear()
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
    key = getattr(layer, "_pascal_host_key", None)
    return None if key is None else _stager.acquire(key, m)


def release_staged(slot) -> None:
    _Stager.release(slot)


def _trim_heap() -> None:
    """Give the RAM that loading freed inside glibc's heaps back to the system: pinned experts leave little of it."""
    import ctypes

    def anon():
        with open("/proc/self/status") as f:
            return next((int(line.split()[1]) >> 10 for line in f if line.startswith("RssAnon")), 0)

    try:
        a = anon()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        logger.info("Pascal host experts: heap trimmed, private RAM %d -> %d MB", a, anon())
    except (OSError, AttributeError):  # not glibc
        pass


def expert_cache():
    """The decode cache of experts in the staging slots, built at the first decode step; None if it does not fit."""
    if _stager is None or not _stager.slots:
        return None
    if _stager.cache is None:
        if torch.cuda.is_current_stream_capturing():  # its state would be reset by every replay
            logger.warning("Pascal host experts: no eager decode step before graph capture, decode cache off")
            return None
        from sglang.srt.pascal.expert_pull import ExpertCache, max_routes

        sizes = {i: sum(h.numel() * h.element_size() // h.shape[0] for _, h, _ in e) for i, e in _stager.layers.items()}
        _stager.cache = ExpertCache.build(sizes, [s.buf for s in _stager.slots], max_routes()) or False
        logger.info(
            "Pascal host experts: decode cache of %s experts a layer in %d staging slots",
            _stager.cache.ways if _stager.cache else "no", len(_stager.slots),
        )
        _trim_heap()
    return _stager.cache or None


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


def _register_staging(module, hosts):
    """Returns the layer's key in the stager. The MTP draft model numbers its layers from 0 too: a layer id already
    taken gets a key after all others (its prompt pass follows the target's)."""
    global _stager
    if os.environ.get("SGLANG_PASCAL_HX_STAGE", "1") == "0" or not torch.cuda.is_available():
        return None
    if _stager is None:
        _stager = _Stager()
    key = int(module.layer_id)
    while key in _stager.layers:
        key += 1000
    _stager.register(key, hosts)
    return key
