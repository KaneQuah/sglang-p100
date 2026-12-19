"""Where one card's VRAM goes (SGLANG_PASCAL_VRAM_LOG=1; =2 also lists who allocated it).

``mark(tag)`` logs, in MiB: driver-free VRAM; tensors (torch allocated) with their peak since the last mark; free
blocks torch keeps; and ``other``: CUDA context, kernel code, stacks and graphs, which torch does not see.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)
LEVEL = int(os.environ.get("SGLANG_PASCAL_VRAM_LOG", "0"))
_peak = 0


def mark(tag: str) -> None:
    if not LEVEL or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return
    free, total = torch.cuda.mem_get_info()
    a, r, p = torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    m = 1 << 20
    logger.info(
        "VRAM %-28s free %6.0f | tensors %6.0f peak %6.0f (+%.0f) | torch cache %5.0f | other %5.0f",
        tag, free / m, a / m, p / m, (p - a) / m, (r - a) / m, (total - free - r) / m,
    )


def mark_peak(tag: str, step_mb: int = 8) -> None:
    """``mark`` when the peak of this forward beats every earlier one."""
    global _peak
    if not LEVEL or torch.cuda.is_current_stream_capturing():
        return
    if (p := torch.cuda.max_memory_allocated()) > _peak + (step_mb << 20):
        _peak = p
        mark(tag)


def record() -> None:
    """Remember who allocates what from here on (level 2); ``census`` reads it."""
    if LEVEL >= 2:
        torch.cuda.memory._record_memory_history(enabled="state", context="state", stacks="python")


def census(tag: str, top: int = 45) -> None:
    """Live blocks by the code that allocated them, largest total first (level 2)."""
    if LEVEL < 2:
        return
    groups = {}
    for seg in torch.cuda.memory._snapshot()["segments"]:
        for b in seg["blocks"]:
            live = b["state"].startswith("active")
            fr = [f"{f['filename'].rsplit('/', 1)[-1]}:{f['line']}({f['name']})" for f in b.get("frames") or []
                  if "sglang" in f["filename"]][:3] if live else ["free in pool %s stream %s" % (seg["segment_pool_id"], seg["stream"])]
            n, t = groups.get(k := " < ".join(fr) or "unknown", (0, 0))
            groups[k] = (n + 1, t + b["size"])
    for k, (n, t) in sorted(groups.items(), key=lambda x: -x[1][1])[:top]:
        logger.info("VRAM census %s %8.1f MiB %5d x %s", tag, t / 2**20, n, k)
