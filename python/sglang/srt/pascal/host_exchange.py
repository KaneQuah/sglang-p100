"""Two Pascal cards without P2P swap tensors through shared host memory, on their copy engines.

NCCL's exchange kernels share the SMs with the model, which slows both; here the SMs stay free.
Each card has a ring of blocks it writes and the peer reads. The cards order the copies themselves
with stream memory operations on two counters a block: `full` (writer) and `read` (reader). A block
is written again only once the peer has read it, so a tensor may be larger than the ring.

An allocation that finds the card full makes torch wait for all work queued on it. A send that
overruns the ring ends only once the peer has queued its receive, so if both cards allocate between
such a send and its receive, neither ever gets there. Hence: no allocation while more than
RING_BYTES are sent and not yet received.

The scheme, swapping prompt rows beside the computation, is the one Project Neo
(github.com/JahadTK/Project-Neo, duo.cu) uses between two P100s; the code is new.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from typing import Optional

import torch
from torch.distributed import ProcessGroup

from sglang.srt.distributed.device_communicators import pascal_host_ar
from sglang.srt.environ import envs

_BLOCKS = 32
_BLOCK_BYTES = 1 << 19  # small enough that the peer's copy starts early
RING_BYTES = _BLOCKS * _BLOCK_BYTES
_COUNTER_STRIDE = 64  # a host cache line each
_COUNTERS = 4096  # bytes before a card's blocks: `full` counters, then `read` counters
_WAIT_GEQ = 0  # CU_STREAM_WAIT_VALUE_GEQ


@lru_cache(maxsize=1)
def _cuda():
    lib = ctypes.CDLL("libcuda.so.1")
    ptr, u32, size = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t
    lib.cuStreamWaitValue32_v2.argtypes = [ptr, ptr, u32, u32]
    lib.cuStreamWriteValue32_v2.argtypes = [ptr, ptr, u32, u32]
    lib.cuMemcpyDtoHAsync_v2.argtypes = [ptr, ptr, size, ptr]
    lib.cuMemcpyHtoDAsync_v2.argtypes = [ptr, ptr, size, ptr]
    return lib


def _check(status: int) -> None:
    if status:
        raise RuntimeError(f"host exchange: CUDA driver error {status}")


class Arriving:
    """A tensor on its way from the peer."""

    def __init__(self, tensor: torch.Tensor, event: torch.cuda.Event):
        self._tensor, self._event = tensor, event

    def get(self) -> torch.Tensor:
        """The tensor; work queued on the current stream from here on finds it complete."""
        stream = torch.cuda.current_stream()
        stream.wait_event(self._event)
        self._tensor.record_stream(stream)
        return self._tensor


class HostExchange:
    """Both ranks must send and receive in the same order: the peer's k-th send is this rank's
    k-th receive, of the same size."""

    def __init__(self, *, group: ProcessGroup, rank: int, device: torch.device):
        ring = _COUNTERS + RING_BYTES
        self._mm = pascal_host_ar._map_shared(group=group, rank=rank, nbytes=2 * ring)
        self._host = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
        with torch.cuda.device(device):
            self._dev = pascal_host_ar._module().register(self._host, 2 * ring)
        self._out, self._in = rank * ring, (1 - rank) * ring
        self._num_sent = self._num_received = 0
        self._send_stream = torch.cuda.Stream(device=device)
        self._receive_stream = torch.cuda.Stream(device=device)
        self._device = device

    def _counters(self, ring: int, block: int) -> tuple[int, int]:
        full = self._dev + ring + block * _COUNTER_STRIDE
        return full, full + _BLOCKS * _COUNTER_STRIDE

    def send(self, x: torch.Tensor) -> None:
        assert x.is_contiguous()
        cuda, stream = _cuda(), self._send_stream
        stream.wait_stream(torch.cuda.current_stream())
        x.record_stream(stream)
        handle, source, nbytes = stream.cuda_stream, x.data_ptr(), x.nbytes
        for offset in range(0, nbytes, _BLOCK_BYTES):
            block = self._num_sent % _BLOCKS
            full, read = self._counters(self._out, block)
            uses = self._num_sent // _BLOCKS
            if uses:
                _check(cuda.cuStreamWaitValue32_v2(handle, read, uses, _WAIT_GEQ))
            host = self._host + self._out + _COUNTERS + block * _BLOCK_BYTES
            size = min(_BLOCK_BYTES, nbytes - offset)
            _check(cuda.cuMemcpyDtoHAsync_v2(host, source + offset, size, handle))
            _check(cuda.cuStreamWriteValue32_v2(handle, full, uses + 1, 0))
            self._num_sent += 1

    def reserve(
        self, *, rows: list[int], width: int, dtype: torch.dtype
    ) -> list[torch.Tensor]:
        """Room for `receive`: [n, width] each, side by side in one tensor."""
        with torch.cuda.stream(self._receive_stream):
            x = torch.empty((sum(rows), width), dtype=dtype, device=self._device)
        return list(x.split(rows))

    def receive(
        self, parts: list[torch.Tensor], *, after: Optional[torch.cuda.Stream] = None
    ) -> list[Arriving]:
        """The peer's next len(parts) sends, into `parts`. Allocates nothing. `after`: the
        stream `parts` were allocated on, when they do not come from `reserve`."""
        cuda, stream = _cuda(), self._receive_stream
        if after is not None:
            stream.wait_stream(after)
        arriving = []
        for part in parts:
            assert part.is_contiguous()
            self._receive_into(part, cuda=cuda, handle=stream.cuda_stream)
            arriving.append(Arriving(part, stream.record_event()))
        return arriving

    def _receive_into(self, x: torch.Tensor, *, cuda, handle: int) -> None:
        target, nbytes = x.data_ptr(), x.nbytes
        for offset in range(0, nbytes, _BLOCK_BYTES):
            block = self._num_received % _BLOCKS
            full, read = self._counters(self._in, block)
            uses = self._num_received // _BLOCKS
            _check(cuda.cuStreamWaitValue32_v2(handle, full, uses + 1, _WAIT_GEQ))
            host = self._host + self._in + _COUNTERS + block * _BLOCK_BYTES
            size = min(_BLOCK_BYTES, nbytes - offset)
            _check(cuda.cuMemcpyHtoDAsync_v2(target + offset, host, size, handle))
            _check(cuda.cuStreamWriteValue32_v2(handle, read, uses + 1, 0))
            self._num_received += 1


_exchange: Optional[HostExchange] = None


def get_host_exchange(tp_group) -> HostExchange:
    """The TP group's exchange; collective over both ranks when first called."""
    global _exchange
    if _exchange is None:
        _exchange = HostExchange(
            group=tp_group.cpu_group,
            rank=tp_group.rank_in_group,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
    return _exchange


_SUM_MIN_BYTES = 1 << 18  # below this pascal_host_ar or NCCL is as fast


def _exchanges(nbytes: int, tp_group) -> bool:
    return (
        envs.SGLANG_PASCAL_PREFILL_OVERLAP.get()
        and tp_group.world_size == 2
        and _SUM_MIN_BYTES <= nbytes <= RING_BYTES
        and not torch.cuda.is_current_stream_capturing()
    )


def sum_over_cards(x: torch.Tensor, tp_group) -> torch.Tensor:
    """``x`` summed over the TP group, in memory of its own or in place.

    Two cards send each other the outputs of a prompt chunk at the same time, on their copy engines;
    NCCL through host memory takes about twice as long."""
    if not _exchanges(x.nbytes, tp_group):
        return tp_group.all_reduce(x)
    sums = SpanSums(tp_group, [x.shape[0]])
    sums.add(x)
    return sums.through(0)


class SpanSums:
    """``sum_over_cards`` for an output that is made in spans of rows: each is on its way while the next is
    computed, and the first ones can be used before the last have arrived."""

    @staticmethod
    def takes(*, nbytes: int, tp_group) -> bool:
        return _exchanges(nbytes, tp_group)

    def __init__(self, tp_group, sizes: list[int]):
        self._exchange = get_host_exchange(tp_group)
        self._sizes = sizes
        self._whole: Optional[torch.Tensor] = None
        self._parts: list[torch.Tensor] = []
        self._owed: list[tuple[torch.Tensor, Arriving]] = []
        self._num_summed = 0

    def add(self, own: torch.Tensor) -> None:
        """Hands over this card's share of the next span."""
        own = own.contiguous()
        if self._whole is None:
            self._whole = self._exchange.reserve(
                rows=[sum(self._sizes)], width=own.shape[1], dtype=own.dtype
            )[0]
            self._parts = list(self._whole.split(self._sizes))
        self._exchange.send(own)
        part = self._parts[len(self._owed)]
        self._owed.append((own, self._exchange.receive([part])[0]))

    def through(self, span: int) -> torch.Tensor:
        """The tensor of all rows, finished up to the end of ``span``."""
        while self._num_summed <= span:
            own, arriving = self._owed[self._num_summed]
            # Into the peer's copy: the copy engine may still be reading its own.
            arriving.get().add_(own)
            self._num_summed += 1
        return self._whole
