"""Host-memory all-reduce for two Pascal GPUs without P2P.

With the IOMMU translating DMA, card-to-card copies on such a machine arrive
corrupted, so NCCL runs through host memory (NCCL_P2P_DISABLE=1) and the fork's
P2P custom all-reduce is off. Inside a CUDA graph NCCL then costs 18-73 us per
4-64 KB decode all-reduce. This path has each rank store tagged 16-byte vectors
straight into the other's inbox in one block of mapped pinned host memory and
spin on its own (kernels/jit/csrc/distributed/pascal_host_ar.cuh).

Opt-in with SGLANG_PASCAL_HOST_AR=1, only for 2-rank groups on one node with
P2P off; messages above SGLANG_PASCAL_HOST_AR_MAX_KB stay on NCCL.
SGLANG_PASCAL_HOST_AR_VERIFY=1 also runs NCCL on a copy of every message and
logs how many words differ.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import threading
import time
import uuid
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_SLOTS = 4  # kSlots in pascal_host_ar.cuh
_VEC_BYTES = 16
_VEC_PAYLOAD = 12  # a vector carries a 4-byte tag and three 32-bit words
# Layout of the shared block: one 1 KB header per rank, then rank 0's inbox,
# then rank 1's. Header words (u32): [0] timed out, [1] tag waited for,
# [2] tag seen, [3] rank, [4] vector; verify counters (u64) at byte 64.
_RANK_HEADER = 1024
_HEADER = 4096
_STATS_OFFSET = 64
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@cache_once
def _module() -> Module:
    return load_jit(
        "pascal_host_ar",
        cuda_files=["distributed/pascal_host_ar.cuh"],
        cuda_wrappers=[
            ("run", "pascal_host_ar_run"),
            ("compare", "pascal_host_ar_compare"),
            ("register", "pascal_host_ar_register"),
            ("unregister", "pascal_host_ar_unregister"),
        ],
    )


def _p2p_off() -> bool:
    if os.environ.get("NCCL_P2P_DISABLE") == "1":
        return True
    n = torch.cuda.device_count()
    return not all(
        torch.cuda.can_device_access_peer(a, b)
        for a in range(n)
        for b in range(n)
        if a != b
    )


def _all_ranks(flag: bool, group: ProcessGroup) -> bool:
    t = torch.tensor([1 if flag else 0], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def create_pascal_host_all_reduce(
    *, group: ProcessGroup, device: torch.device, group_name: str
) -> Optional["PascalHostAllReduce"]:
    """Collective over the CPU group `group`; every rank gets a communicator or None."""
    if not envs.SGLANG_PASCAL_HOST_AR.get() or dist.get_world_size(group) != 2:
        return None
    from sglang.srt.distributed.parallel_state import in_the_same_node_as
    from sglang.srt.pascal import is_pascal

    same_node = all(in_the_same_node_as(group, source_rank=0))  # collective: never skip
    local_ok = same_node and device.type == "cuda" and is_pascal() and _p2p_off()
    if not _all_ranks(local_ok, group):
        logger.info(
            "Pascal host all-reduce not used for group %s: needs Pascal, "
            "2 ranks on one node and P2P off",
            group_name,
        )
        return None
    comm = None
    try:
        comm = PascalHostAllReduce(group=group, device=device)
    except Exception as e:  # every rank must reach the vote below
        logger.warning("Pascal host all-reduce setup failed: %s", e)
    if not _all_ranks(comm is not None, group):
        if comm is not None:
            comm.close()
        return None
    logger.info(
        "Pascal host all-reduce on for group %s: messages up to %d KB, timeout %.0f s%s",
        group_name,
        comm.max_bytes // 1024,
        comm.timeout_s,
        ", verifying against NCCL" if comm.verify else "",
    )
    return comm


class PascalHostAllReduce:
    def __init__(self, *, group: ProcessGroup, device: torch.device):
        self.rank = dist.get_rank(group)
        self.max_bytes = envs.SGLANG_PASCAL_HOST_AR_MAX_KB.get() * 1024
        self.timeout_s = envs.SGLANG_PASCAL_HOST_AR_TIMEOUT_S.get()
        self.verify = envs.SGLANG_PASCAL_HOST_AR_VERIFY.get()
        self.disabled = False
        self._slot_vecs = -(-self.max_bytes // _VEC_PAYLOAD)
        inbox = _SLOTS * self._slot_vecs * _VEC_BYTES
        self._nbytes = -(-(_HEADER + 2 * inbox) // mmap.PAGESIZE) * mmap.PAGESIZE
        self._mm = _map_shared(group=group, rank=self.rank, nbytes=self._nbytes)
        self._host = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
        with torch.cuda.device(device):
            dev = _module().register(self._host, self._nbytes)
        self._peer_inbox = dev + _HEADER + (1 - self.rank) * inbox
        self._my_inbox = dev + _HEADER + self.rank * inbox
        self._err_dev = dev + self.rank * _RANK_HEADER
        hdr = self._host + self.rank * _RANK_HEADER
        self._err = (ctypes.c_uint32 * 8).from_address(hdr)
        self._stats = (ctypes.c_uint64 * 3).from_address(hdr + _STATS_OFFSET)
        # [last tag, block ticket, -, -]; advanced by the kernel, never by the host
        self._state = torch.zeros(4, dtype=torch.int32, device=device)
        self._cnt = torch.zeros(4, dtype=torch.int64, device=device) if self.verify else None
        self._timeout_ns = int(self.timeout_s * 1e9)
        threading.Thread(target=self._watch, name="pascal-host-ar", daemon=True).start()

    def should_use(self, inp: torch.Tensor) -> bool:
        return inp.dtype in _DTYPES and self._fits(inp)

    def should_gather(self, inp: torch.Tensor) -> bool:
        return inp.dtype == torch.int64 and self._fits(inp)

    def _fits(self, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return (
            not self.disabled
            and inp.is_cuda
            and 0 < nbytes <= self.max_bytes
            and nbytes % 4 == 0
            and inp.data_ptr() % 4 == 0
            and inp.is_contiguous()
        )

    def all_reduce_(self, inp: torch.Tensor) -> None:
        """In place; both ranks must issue the same sequence of calls on one stream."""
        _module().run(
            inp,
            self._state,
            inp.numel() * inp.element_size(),
            self._peer_inbox,
            self._my_inbox,
            self._slot_vecs,
            self._err_dev,
            self._timeout_ns,
            self.rank,
        )

    def all_gather_into(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        """int64 only: out is both ranks' inp, in rank order."""
        halves = out.view(2, -1)
        halves.copy_(inp.view(1, -1).expand(2, -1))
        self.all_reduce_(halves[1 - self.rank])  # int64 takes the peer's words

    def compare(self, out: torch.Tensor, ref: torch.Tensor) -> None:
        """Verify mode: count words where out and ref differ bitwise."""
        _module().compare(
            out,
            ref,
            self._cnt,
            out.numel() * out.element_size(),
            self._err_dev + _STATS_OFFSET,
        )

    def verify_stats(self) -> tuple[int, int, int]:
        """(calls, words compared, mismatching words) as last written by the GPU."""
        return int(self._stats[2]), int(self._stats[1]), int(self._stats[0])

    def timed_out(self) -> bool:
        return self._err[0] != 0

    def close(self) -> None:
        self.disabled = True
        try:
            _module().unregister(self._host)
        except Exception as e:
            logger.debug("Pascal host all-reduce unregister: %s", e)

    def _watch(self) -> None:
        # Reads mapped host memory only: a CUDA call could block on the trapped kernel.
        last, last_log = None, 0.0
        while True:
            time.sleep(0.25)
            if self._err[0]:
                logger.error(
                    "Pascal host all-reduce: rank %d waited over %.0f s for the peer "
                    "(tag %d, inbox shows %d, vector %d) and trapped. The other rank "
                    "died or the ranks issued different all-reduces.",
                    self._err[3],
                    self.timeout_s,
                    self._err[1],
                    self._err[2],
                    self._err[4],
                )
                return
            if self.verify and time.monotonic() - last_log > 10:
                now = self.verify_stats()
                if now != last:
                    logger.info(
                        "Pascal host all-reduce verify (rank %d): %d calls, %d words, "
                        "%d differ from NCCL",
                        self.rank,
                        *now,
                    )
                    last, last_log = now, time.monotonic()


def _map_shared(*, group: ProcessGroup, rank: int, nbytes: int) -> mmap.mmap:
    """One zeroed POSIX shared-memory block mapped by both ranks, unlinked once mapped."""
    path = ""
    if rank == 0:
        try:
            path = f"/dev/shm/sglang_pascal_host_ar_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, nbytes)
            os.close(fd)
        except OSError as e:
            logger.warning("Pascal host all-reduce: cannot create %s: %s", path, e)
            path = ""
    box = [path]
    dist.broadcast_object_list(box, src=dist.get_global_rank(group, 0), group=group)
    path = box[0]
    mm = None
    try:
        if path:
            fd = os.open(path, os.O_RDWR)
            try:
                mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
    finally:
        mapped = _all_ranks(mm is not None, group)
        if rank == 0 and path:
            os.unlink(path)
    if not mapped:
        raise RuntimeError("shared host block not mapped on every rank")
    return mm
