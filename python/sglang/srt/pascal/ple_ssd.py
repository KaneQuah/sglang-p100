"""PLE n-gram table read from its memory-mapped GGUF file on SSD (not pinned in host RAM).

GPUs that cannot read pageable host memory (Pascal on the proprietary driver: no HMM) cannot
gather from a memory-mapped file directly. Each lookup therefore runs, in stream order:

  ids (device) --D2H--> pinned ids --host node: ple_host_gather--> pinned rows --H2D--> device rows

Writing steps (up to SMALL_ROWS ids) skip the driver's callback thread and the copy back: one kernel posts the
ids in a pinned mailbox and waits, a polling host thread copies the rows, the next kernel reads them from pinned
memory (SGLANG_PASCAL_PLE_MAILBOX=0: off). The thread spins while steps keep coming and naps otherwise.

The host node is a cuLaunchHostFunc callback (csrc/ple_host_gather.cpp), so CUDA graphs capture
the whole sequence and decode replays it like any other kernel. The rows come from the page cache
when hot and fault in from the SSD otherwise; nothing of the table is pinned or copied at load.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import mmap
import os
import subprocess
from typing import Dict, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(__file__), "csrc", "ple_host_gather.cpp")
_LIB: Optional[ctypes.CDLL] = None
_CUDA: Optional[ctypes.CDLL] = None


def enabled() -> bool:
    """SGLANG_QWEN4_GGUF_TABLE_SSD (default 1): GGUF PLE tables of >= 1 GiB stay on SSD."""
    return os.environ.get("SGLANG_QWEN4_GGUF_TABLE_SSD", "1") != "0"


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        cache = os.path.join(
            os.environ.get("SGLANG_CACHE_DIR", os.path.expanduser("~/.cache/sglang")), "ple_ssd"
        )
        os.makedirs(cache, exist_ok=True)
        so = os.path.join(cache, f"libple_host_gather_{int(os.path.getmtime(_SRC))}.so")
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            subprocess.check_call(
                ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", "-o", tmp, _SRC]
            )
            os.replace(tmp, so)
        _LIB = ctypes.CDLL(so)
        _LIB.ple_host_gather_fn.restype = ctypes.c_void_p
    return _LIB


def _cuda() -> ctypes.CDLL:
    global _CUDA
    if _CUDA is None:
        _CUDA = ctypes.CDLL("libcuda.so.1")
        _CUDA.cuLaunchHostFunc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _CUDA.cuLaunchHostFunc.restype = ctypes.c_int
    return _CUDA


SMALL_ROWS = 2048


@cache_once
def _ask_module():
    return load_jit("host_rows", cuda_files=["memory/host_rows.cuh"], cuda_wrappers=[("ask", "host_rows_ask")])


class _Args(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.c_void_p),
        ("n", ctypes.c_int64),
        ("table", ctypes.c_void_p),
        ("rows", ctypes.c_int64),
        ("row_bytes", ctypes.c_int64),
        ("vstart", ctypes.c_int64),
        ("out", ctypes.c_void_p),
        ("threads", ctypes.c_int64),
    ]


class SsdRowGather:
    """Gathers rows of ``table`` (a CPU tensor over a memory-mapped file: this rank's vocabulary
    shard, [rows, row_bytes] uint8) for global ids into a device buffer, in stream order."""

    def __init__(self, table: torch.Tensor, vstart: int, device: torch.device, max_rows: int = 0):
        assert table.dtype == torch.uint8 and table.dim() == 2 and not table.is_cuda
        self.table = table  # keeps the mapping alive
        self.vstart = int(vstart)
        self.device = device
        self.row_bytes = int(table.shape[1])
        self.threads = int(os.environ.get("SGLANG_QWEN4_GGUF_TABLE_SSD_THREADS", "16"))
        self._fn = _lib().ple_host_gather_fn()
        self._args: Dict[int, _Args] = {}
        mailbox = os.environ.get("SGLANG_PASCAL_PLE_MAILBOX", "1") != "0"
        self._alloc(max_rows or self._prompt_rows(mailbox))
        self._advise_random()
        self._server = None
        if mailbox:
            # buffers of its own: _alloc may replace the others
            self.box = torch.zeros(32, dtype=torch.int32, pin_memory=True)
            self.box_ids = torch.zeros(SMALL_ROWS, dtype=torch.int64, pin_memory=True)
            self.box_rows = torch.zeros((SMALL_ROWS, self.row_bytes), dtype=torch.uint8, pin_memory=True)
            self.asked = torch.zeros(1, dtype=torch.int32, device=device)
            args = _Args(
                self.box_ids.data_ptr(), 0, self.table.data_ptr(), int(self.table.shape[0]),
                self.row_bytes, self.vstart, self.box_rows.data_ptr(), 1,
            )
            lib = _lib()
            lib.ple_server_start.restype = ctypes.c_void_p
            lib.ple_server_start.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.ple_server_us.restype = ctypes.c_double
            lib.ple_server_us.argtypes = [ctypes.c_void_p]
            lib.ple_server_stop.argtypes = [ctypes.c_void_p]
            self._server = lib.ple_server_start(ctypes.addressof(args), self.box.data_ptr())
            atexit.register(self._stop)

    @staticmethod
    def _prompt_rows(mailbox: bool) -> int:
        """Rows of one prompt chunk: 16 a token (Qwen4), 256 bytes each in VRAM. Without the mailbox captured graphs
        read these buffers, which then must never be replaced by larger ones."""
        from sglang.srt.runtime_context import get_schedule

        chunk = get_schedule().chunked_prefill_size if mailbox else None
        return min(1 << 18, 1 << (16 * (chunk + 64) - 1).bit_length()) if chunk and chunk > 0 else 1 << 18

    def _stop(self) -> None:
        if self._server:
            logger.info("PLE mailbox: %.0f us of host time a request", _lib().ple_server_us(self._server))
            _lib().ple_server_stop(self._server)
            self._server = None

    def _alloc(self, n: int) -> None:
        # Fixed buffers: captured graphs keep their addresses (grown only outside capture).
        self.cap = n
        self.ids = torch.empty(n, dtype=torch.int64, pin_memory=True)
        self.out = torch.empty((n, self.row_bytes), dtype=torch.uint8, pin_memory=True)
        self.dev = torch.empty((n, self.row_bytes), dtype=torch.uint8, device=self.device)
        self.arange = torch.arange(n, dtype=torch.int64, device=self.device)
        self._args.clear()

    def _advise_random(self) -> None:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            base = self.table.data_ptr()
            page = mmap.PAGESIZE
            start = base & ~(page - 1)
            length = base + self.table.numel() - start
            libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), 1)  # MADV_RANDOM
        except Exception:  # noqa: BLE001 - only a read-ahead hint
            pass

    def _args_for(self, n: int) -> _Args:
        a = self._args.get(n)
        if a is None:
            a = _Args(
                self.ids.data_ptr(), n, self.table.data_ptr(), int(self.table.shape[0]),
                self.row_bytes, self.vstart, self.out.data_ptr(), self.threads,
            )
            self._args[n] = a
        return a

    def __call__(self, flat_ids: torch.Tensor):
        """-> (rows [n, row_bytes] uint8 in device or pinned memory, local ids [n] = 0..n-1). Rows of ids outside this
        rank's shard are zero."""
        n = flat_ids.numel()
        if self._server and n <= SMALL_ROWS:
            ids = flat_ids.to(torch.int64).contiguous()
            _ask_module().ask(ids, self.asked, self.box_ids.data_ptr(), self.box.data_ptr())
            return self.box_rows[:n], self.arange[:n]
        if n > self.cap:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"PLE SSD gather: {n} rows > {self.cap} during graph capture")
            torch.cuda.current_stream().synchronize()
            self._alloc(1 << (n - 1).bit_length())
        stream = torch.cuda.current_stream()
        self.ids[:n].copy_(flat_ids.to(torch.int64), non_blocking=True)
        err = _cuda().cuLaunchHostFunc(
            ctypes.c_void_p(stream.cuda_stream), ctypes.c_void_p(self._fn),
            ctypes.cast(ctypes.pointer(self._args_for(n)), ctypes.c_void_p),
        )
        if err != 0:
            raise RuntimeError(f"cuLaunchHostFunc failed: {err}")
        self.dev[:n].copy_(self.out[:n], non_blocking=True)
        return self.dev[:n], self.arange[:n]
