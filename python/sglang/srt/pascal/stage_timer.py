"""Per-stage GPU time of decode steps without CUPTI (SGLANG_PASCAL_STAGE_TIMER=<json path>).

CUPTI refuses NVIDIA CMP cards (P104-100: CUPTI_ERROR_CMP_DEVICE_NOT_SUPPORTED), so neither the torch
profiler nor nsys sees kernels there. Instead a one-thread kernel writes %globaltimer into a device
buffer at each stage boundary (module forward pre/post hooks and wrapped methods). The stamp kernels
run in stream order and are captured into the decode CUDA graph like any other kernel (~3 us each).
A host thread copies the buffer every 0.5 s and accumulates, per stage, the time from the previous
stamp to the stamp that ends the stage; time ending at a stage's start stamp counts as "glue".
Totals per decode step go to the JSON file every few seconds.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

MAX_SLOTS = 4096
_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void stamp_kernel(int64_t* buf, int slot) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  buf[slot] = (int64_t)t;
}
void stamp(torch::Tensor buf, int64_t slot) {
  stamp_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<int64_t>(), (int)slot);
}
"""


class _Timer:
    def __init__(self, path: str):
        from torch.utils.cpp_extension import load_inline

        self.path = path
        self.mod = load_inline("sglang_stage_stamp", "void stamp(torch::Tensor buf, int64_t slot);",
                               cuda_sources=_SRC, functions=["stamp"], extra_cuda_cflags=["-O2"], verbose=False)
        # pinned host memory, device-mapped (UVA): the stamp kernel writes it over PCIe and the reader
        # thread reads it with no CUDA call (none is allowed while a graph is being captured)
        self.buf = torch.zeros(MAX_SLOTS, dtype=torch.int64, pin_memory=True)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.labels: List[str] = []  # slot -> "end:<stage>" / "begin:<stage>"
        self.slot = 0
        self.active_shape = None
        self.acc = defaultdict(float)  # stage -> ns
        self.steps = 0
        self.lock = threading.Lock()

    def begin_step(self, tokens: int):
        # Stamp only while the 1-token decode graph is captured: replays then write exactly the
        # slots whose labels were recorded here, and eager forwards add nothing.
        self.slot = 0
        self.recording = tokens == 1 and torch.cuda.is_current_stream_capturing()
        if self.recording:
            self.labels = []

    def end_capture(self):
        if getattr(self, "recording", False):
            logger.info("stage_timer: captured %d stamps in the decode graph", len(self.labels))
            self.recording = False

    def stamp(self, label: str):
        if not getattr(self, "recording", False) or self.slot >= MAX_SLOTS - 1:
            return
        self.labels.append((label, torch.cuda.current_stream().stream_id))
        self.mod.stamp(self.buf, self.slot)
        self.slot += 1

    def _loop(self):
        last_dump = time.time()
        prev_first = None
        while True:
            time.sleep(0.5)
            try:
                n = len(self.labels)
                if n < 3:
                    continue
                t = self.buf[:n].tolist()
                if t[0] == prev_first or t[0] == 0:
                    continue
                labels = self.labels[:n]
                main = labels[0][1]
                mi = [i for i in range(n) if labels[i][1] == main]
                bad = [i for a_, i in zip(mi, mi[1:]) if t[i] < t[a_]]
                if bad or t[mi[-1]] - t[0] > 5e9:
                    self.skips = getattr(self, "skips", 0) + 1
                    if self.skips % 20 == 1:
                        logger.info("stage_timer: skip (n=%d, first bad %s, span %.1f ms)", n,
                                    bad[:3], (t[-1] - t[0]) / 1e6)
                    continue  # a step being overwritten
                prev_first = t[0]
                side = {}
                with self.lock:
                    for a_, i in zip(mi, mi[1:]):
                        lab = labels[i][0]
                        stage = lab[4:] if lab.startswith("end:") else "Glue (norms, residual, launches)"
                        self.acc[stage] += t[i] - t[a_]
                    for i in range(n):  # side-stream stages: begin..end, overlapped with the main stream
                        lab, sid = labels[i]
                        if sid == main:
                            continue
                        if lab.startswith("begin:"):
                            side[lab[6:]] = t[i]
                        elif lab.startswith("end:") and lab[4:] in side:
                            self.acc["(overlapped, side stream) " + lab[4:]] += t[i] - side.pop(lab[4:])
                    self.acc["__step__"] += t[mi[-1]] - t[0]
                    self.steps += 1
                if time.time() - last_dump > 3:
                    self.dump()
                    last_dump = time.time()
            except Exception as e:  # noqa: BLE001
                logger.warning("stage_timer: %s", e)

    def dump(self):
        with self.lock:
            if not self.steps:
                return
            out = {k: v / self.steps / 1e6 for k, v in sorted(self.acc.items(), key=lambda kv: -kv[1])
                   if k != "__step__"}
            rec = {"steps": self.steps, "stamped_ms": self.acc["__step__"] / self.steps / 1e6, "stages": out,
                   "stamps_per_step": len(self.labels)}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, self.path)

    def reset(self):
        with self.lock:
            self.acc.clear()
            self.steps = 0


_T: Optional[_Timer] = None


def get() -> Optional[_Timer]:
    return _T


def install(model: torch.nn.Module) -> None:
    """Hook the decoder's stages. Called once after the model is loaded."""
    global _T
    path = os.environ.get("SGLANG_PASCAL_STAGE_TIMER")
    if not path or _T is not None:
        return
    _T = _Timer(path)
    T = _T

    def hook(mod, stage):
        mod.register_forward_pre_hook(lambda m, a: T.stamp("begin:" + stage))
        mod.register_forward_hook(lambda m, a, o: T.stamp("end:" + stage))

    n = 0
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "linear_attn":
            hook(mod, "GDN layer (projections + conv + delta rule)"); n += 1
        elif leaf == "self_attn":
            hook(mod, "Full attention layer (projections + QSA)"); n += 1
        elif leaf == "gate" and ".mlp" in name:
            hook(mod, "MoE router"); n += 1
        elif leaf == "experts" and ".mlp" in name:
            hook(mod, "MoE routed experts"); n += 1
        elif leaf == "shared_expert" and ".mlp" in name:
            hook(mod, "MoE shared expert"); n += 1
        elif leaf == "mlp" and ".layers." in name:
            hook(mod, "MoE block (fused) / combine"); n += 1
        elif leaf == "ple":
            hook(mod, "PLE (n-gram embedding)"); n += 1
        elif leaf == "embed_tokens":
            hook(mod, "Token embedding"); n += 1
        elif leaf == "logits_processor":
            hook(mod, "LM head + logits"); n += 1
    from sglang.srt.layers.hyperconnection import GatedResidual

    for meth, stage in (("mix", "HC mix"), ("combine", "HC combine"), ("combine_and_normalize", "HC combine")):
        orig = getattr(GatedResidual, meth, None)
        if orig is None:
            continue

        def wrapped(self, *a, __orig=orig, __stage=stage, **k):
            T.stamp("begin:" + __stage)
            r = __orig(self, *a, **k)
            T.stamp("end:" + __stage)
            return r

        setattr(GatedResidual, meth, wrapped)
    logger.info("stage_timer: %d modules hooked; writing %s", n, path)


def begin_step(num_tokens: int) -> None:
    if _T is not None:
        _T.begin_step(num_tokens)
        _T.stamp("begin:step")


def end_step() -> None:
    if _T is not None:
        _T.stamp("end:Model tail (final HC mix)")
        _T.end_capture()
