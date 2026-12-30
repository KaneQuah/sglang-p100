"""Full-attention KV cache in host RAM (SGLANG_PASCAL_KV_HOST=1, or auto when VRAM is short).

The KV buffers are allocated through a pluggable allocator (csrc/kv_host_alloc.cpp) that returns
pinned, device-mapped host memory, so the attention kernels read and write them over PCIe with no
code change. Only the full-attention layers' K / V move: the linear-attention (GDN) state, the
sparse-attention (QSA) indexer cache and the weights stay in VRAM. The pool is sized from
SGLANG_PASCAL_KV_HOST_GB (GiB of RAM a TP rank) instead of free VRAM.
"""

from __future__ import annotations

import glob
import os
import subprocess
from contextlib import nullcontext
from typing import Optional

import torch

_SRC = os.path.join(os.path.dirname(__file__), "csrc", "kv_host_alloc.cpp")
_POOL = {}


_ACTIVE: Optional[bool] = None  # decided once at KV sizing (see decide)


def mode() -> str:
    """SGLANG_PASCAL_KV_HOST: 1 = KV in RAM, 0 = KV in VRAM, auto (default) = RAM only
    when the VRAM pool cannot hold one --context-length request."""
    return os.environ.get("SGLANG_PASCAL_KV_HOST", "auto").strip().lower()


def enabled() -> bool:
    return _ACTIVE if _ACTIVE is not None else mode() == "1"


def leave_in_vram() -> None:
    """Another way of keeping K/V in RAM is in use (kv_tiers.py): pools are allocated as usual."""
    global _ACTIVE
    _ACTIVE = False


def budget_bytes() -> Optional[int]:
    gb = os.environ.get("SGLANG_PASCAL_KV_HOST_GB")
    return int(float(gb) * (1 << 30)) if (enabled() and gb) else None


def decide(vram_bytes: int, vram_tokens: int, context_len: int, auto: bool = True) -> Optional[int]:
    """Pick the KV placement; return the host budget in bytes, or None for VRAM.

    Without SGLANG_PASCAL_KV_HOST_GB the RAM pool is sized for 1.15 context lengths at
    the VRAM pool's bytes a token."""
    global _ACTIVE
    m = mode()
    if m == "auto":
        _ACTIVE = auto and vram_tokens < context_len
    else:
        _ACTIVE = m == "1"
    if not _ACTIVE:
        return None
    gb = os.environ.get("SGLANG_PASCAL_KV_HOST_GB")
    if gb:
        return int(float(gb) * (1 << 30))
    per_token = vram_bytes / max(1, vram_tokens)
    return int(per_token * context_len * 1.15)


def _so() -> str:
    import torch as _t

    cache = os.path.join(os.environ.get("SGLANG_CACHE_DIR", os.path.expanduser("~/.cache/sglang")), "kv_host")
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libkv_host_alloc_{int(os.path.getmtime(_SRC))}.so")
    if not os.path.exists(so):
        site = os.path.dirname(os.path.dirname(_t.__file__))
        rt = glob.glob(os.path.join(site, "nvidia", "cuda_runtime", "lib", "libcudart.so*"))[0]
        inc = os.environ.get("CUDA_HOME", "/usr/local/cuda-12.9") + "/include"
        tmp = f"{so}.{os.getpid()}.tmp"
        subprocess.check_call(
            ["g++", "-O2", "-shared", "-fPIC", "-I", inc, "-o", tmp, _SRC, rt, f"-Wl,-rpath,{os.path.dirname(rt)}"]
        )
        os.replace(tmp, so)
    return so


def mem_pool(device) -> "torch.cuda.MemPool":
    idx = torch.device(device).index
    idx = torch.cuda.current_device() if idx is None else idx
    if idx not in _POOL:
        alloc = torch.cuda.memory.CUDAPluggableAllocator(_so(), "kv_host_malloc", "kv_host_free")
        _POOL[idx] = torch.cuda.MemPool(alloc._allocator)
    return _POOL[idx]


def region(device):
    """Context in which torch allocations on ``device`` come from host RAM (when enabled)."""
    if not enabled():
        return nullcontext()
    return torch.cuda.use_mem_pool(mem_pool(device))
