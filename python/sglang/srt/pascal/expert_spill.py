"""Routed GGUF experts that do not fit in VRAM: hot experts in VRAM, the rest in pinned host RAM.

For cards whose VRAM is smaller than the expert weights (P104-100: 8 GB for Qwen4-35B-A3B
UD-IQ1_S, whose experts alone are 7.5 GiB). Each MoE layer's stacked expert tensor
([E, rows, bytes]) is one CUDA virtual address range built with the driver's VMM API: its first
pages are VRAM, the tail is pinned host memory (cuMemCreate with a HOST_NUMA location) mapped into
the same range. The decode / prefill kernels index experts as before and need no change; reads of
tail experts cross PCIe (zero copy).

Which experts sit in VRAM: the experts of every layer are reordered so the most used come first
(the router's rows are permuted the same way, so routing picks the same experts and outputs are
unchanged), and a global budget is filled greedily by uses per byte across all layers. Usage comes
from a profile (SGLANG_PASCAL_EXPERT_PROFILE, JSON of per-layer counts in the file's expert order),
recorded by a run with SGLANG_PASCAL_EXPERT_RECORD=<path> (per-op MoE path; counts are dumped
every few seconds). Without a profile every layer keeps the same fraction, in file order.

Env:
  SGLANG_PASCAL_EXPERT_SPILL      auto (default: on when the experts do not fit) | 1 | 0
  SGLANG_PASCAL_EXPERT_VRAM_GB    VRAM for routed experts (GiB); default: total VRAM minus the
                                  file's other tensors minus SGLANG_PASCAL_EXPERT_RESERVE_GB (1.9)
  SGLANG_PASCAL_EXPERT_PROFILE    usage profile to place by
  SGLANG_PASCAL_EXPERT_RECORD     write a usage profile here while serving
"""

from __future__ import annotations

import ctypes as C
import json
import logging
import os
import re
import threading
import time
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

_DEV, _HOST_NUMA = 1, 3


class _Loc(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class _AllocFlags(C.Structure):
    _fields_ = [("compressionType", C.c_ubyte), ("gpuDirectRDMACapable", C.c_ubyte),
                ("usage", C.c_ushort), ("reserved", C.c_ubyte * 4)]


class _Prop(C.Structure):
    _fields_ = [("type", C.c_int), ("requestedHandleTypes", C.c_int), ("location", _Loc),
                ("win32HandleMetaData", C.c_void_p), ("allocFlags", _AllocFlags)]


class _Access(C.Structure):
    _fields_ = [("location", _Loc), ("flags", C.c_int)]


_cu = None


def _driver():
    global _cu
    if _cu is None:
        _cu = C.CDLL("libcuda.so.1")
    return _cu


def _ck(r: int, what: str) -> None:
    if r != 0:
        s = C.c_char_p()
        _driver().cuGetErrorString(r, C.byref(s))
        raise RuntimeError(f"expert_spill {what}: CUDA error {r} {s.value.decode() if s.value else ''}")


def _prop(loc_type: int, loc_id: int) -> _Prop:
    p = _Prop()
    p.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
    p.location = _Loc(loc_type, loc_id)
    return p


class _SplitBuffer:
    """One VA range: ``dev_bytes`` (rounded up to the granularity) of VRAM, the rest host memory.
    Exposes __cuda_array_interface__ so torch wraps it without a copy. Never freed (weights)."""

    def __init__(self, nbytes: int, dev_bytes: int, device: int):
        cu = _driver()
        torch.cuda.init()
        gran = C.c_size_t()
        _ck(cu.cuMemGetAllocationGranularity(C.byref(gran), C.byref(_prop(_DEV, device)), 0), "granularity")
        g = gran.value
        total = (nbytes + g - 1) // g * g
        dev = min(total, (dev_bytes + g - 1) // g * g)
        self.nbytes, self.dev_bytes, self.host_bytes = nbytes, dev, total - dev
        va = C.c_ulonglong()
        _ck(cu.cuMemAddressReserve(C.byref(va), C.c_size_t(total), C.c_size_t(0), C.c_ulonglong(0),
                                   C.c_ulonglong(0)), "reserve")
        self.ptr = va.value
        self._handles = []
        for off, size, loc in ((0, dev, (_DEV, device)), (dev, total - dev, (_HOST_NUMA, 0))):
            if size == 0:
                continue
            h = C.c_ulonglong()
            _ck(cu.cuMemCreate(C.byref(h), C.c_size_t(size), C.byref(_prop(*loc)), C.c_ulonglong(0)),
                f"create {'vram' if loc[0] == _DEV else 'host'} {size >> 20} MiB")
            _ck(cu.cuMemMap(C.c_ulonglong(self.ptr + off), C.c_size_t(size), C.c_size_t(0),
                            C.c_ulonglong(h.value), C.c_ulonglong(0)), "map")
            self._handles.append(h)
        acc = _Access(_Loc(_DEV, device), 3)  # read / write
        _ck(cu.cuMemSetAccess(C.c_ulonglong(self.ptr), C.c_size_t(total), C.byref(acc), C.c_size_t(1)), "access")

    def tensor(self, shape, dtype=torch.uint8) -> torch.Tensor:
        n = 1
        for s in shape:
            n *= s
        assert n * torch.empty((), dtype=dtype).element_size() <= self.nbytes
        self.__cuda_array_interface__ = {
            "shape": tuple(shape), "typestr": "|u1" if dtype == torch.uint8 else torch.empty((), dtype=dtype).numpy().dtype.str,
            "data": (self.ptr, False), "version": 3, "strides": None, "stream": None,
        }
        t = torch.as_tensor(self, device="cuda")
        t._sglang_spill_owner = self  # keep the mapping alive with the tensor
        return t


# ---------------------------------------------------------------------------------------------
# Placement plan


class _Plan:
    def __init__(self):
        self.perm: Dict[int, torch.Tensor] = {}  # layer -> new index i holds file expert perm[i]
        self.n_dev: Dict[int, int] = {}  # layer -> experts kept in VRAM (prefix of the new order)
        self.active = False


_PLAN: Optional[_Plan] = None
_STATS = {"vram": 0, "host": 0}


def mode() -> str:
    return os.environ.get("SGLANG_PASCAL_EXPERT_SPILL", "auto").strip().lower()


def _gguf_expert_bytes(path: str):
    """Per layer: (experts, bytes of one expert's gate+up+down) and the bytes of everything else."""
    import gguf

    r = gguf.GGUFReader(path)
    per_layer: Dict[int, List[int]] = {}
    other = 0
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    blocks = int(r.fields[f"{arch}.block_count"].parts[-1][0]) if f"{arch}.block_count" in r.fields else 0
    nextn_f = r.fields.get(f"{arch}.nextn_predict_layers")
    nextn = int(nextn_f.parts[-1][0]) if nextn_f is not None else 0
    mtp = set(range(blocks - nextn, blocks)) if nextn else set()
    for t in r.tensors:
        m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", t.name)
        if m and int(m.group(1)) in mtp:
            continue  # the NextN (MTP) layer: loaded only by the draft model
        if m:
            li = int(m.group(1))
            e = int(t.shape[-1]) if len(t.shape) == 3 else 0
            rec = per_layer.setdefault(li, [e, 0])
            rec[1] += int(t.n_bytes) // max(1, e)
        else:
            other += int(t.n_bytes)
    return per_layer, other


def _all_gguf_files(path: str) -> List[str]:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def init_plan(gguf_path: str, skip_layers=()) -> _Plan:
    """Decide placement once, from the GGUF header and the usage profile."""
    global _PLAN
    if _PLAN is not None:
        return _PLAN
    plan = _Plan()
    _PLAN = plan
    m = mode()
    if m == "0":
        return plan
    try:  # single GPU only: the budget counts whole experts and the reorder is global
        from sglang.srt.runtime_context import get_server_args

        sa = get_server_args()
        ngpu = max(getattr(sa, "tp_size", 1) or 1, getattr(sa, "ep_size", 1) or 1, getattr(sa, "pp_size", 1) or 1)
    except Exception:  # noqa: BLE001
        ngpu = 1
    if ngpu > 1:
        logger.info("expert_spill: off (%d GPUs; expert spill supports one GPU)", ngpu)
        return plan
    files = [f for f in _all_gguf_files(gguf_path) if os.path.exists(f)]
    per_layer: Dict[int, List[int]] = {}
    other = 0
    for f in files[:1]:  # file 2 of the Qwen4 UD builds is the host-side n-gram table
        pl, ot = _gguf_expert_bytes(f)
        per_layer.update(pl)
        other += ot
    for li in skip_layers:
        per_layer.pop(li, None)
    if not per_layer:
        return plan
    expert_total = sum(e * b for e, b in per_layer.values())
    total_vram = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    reserve = float(os.environ.get("SGLANG_PASCAL_EXPERT_RESERVE_GB", "1.9")) * (1 << 30)
    env_budget = os.environ.get("SGLANG_PASCAL_EXPERT_VRAM_GB")
    budget = int(float(env_budget) * (1 << 30)) if env_budget else int(total_vram - other - reserve)
    if m == "auto" and budget >= expert_total:
        logger.info("expert_spill: experts (%.2f GiB) fit the budget (%.2f GiB); off",
                    expert_total / 2**30, budget / 2**30)
        return plan
    budget = max(0, budget)
    prof_path = os.environ.get("SGLANG_PASCAL_EXPERT_PROFILE")
    counts: Dict[int, List[float]] = {}
    if prof_path and os.path.exists(prof_path):
        with open(prof_path) as f:
            raw = json.load(f)
        counts = {int(k): [float(x) for x in v] for k, v in raw.get("counts", raw).items()}
        logger.info("expert_spill: usage profile %s (%d layers)", prof_path, len(counts))
    # global greedy: highest use rate first; ties (no profile) keep file order per layer and
    # spread the budget evenly over layers by taking experts round-robin by rank
    items = []
    for li, (E, b) in per_layer.items():
        c = counts.get(li)
        order = sorted(range(E), key=lambda e: -c[e]) if c else list(range(E))
        plan.perm[li] = torch.tensor(order, dtype=torch.long)
        tot = sum(c) if c else 0.0
        for rank, e in enumerate(order):
            share = (c[e] / tot) if (c and tot > 0) else 1.0 / E
            # bytes saved per byte of VRAM = use rate (a host expert costs bytes x use rate a token)
            items.append((share, -rank, li, rank, b))
    items.sort(reverse=True)
    used = 0
    n_dev = {li: 0 for li in per_layer}
    for _, _, li, rank, b in items:
        if used + b > budget:
            break
        if rank == n_dev[li]:  # keep a prefix per layer
            n_dev[li] += 1
            used += b
    plan.n_dev = n_dev
    plan.active = True
    for li, (E, _) in per_layer.items():
        if not counts.get(li) and torch.equal(plan.perm[li], torch.arange(E)):
            plan.perm.pop(li)
    logger.info(
        "expert_spill: %.2f of %.2f GiB of routed experts in VRAM (budget %.2f GiB, other tensors "
        "%.2f GiB, total VRAM %.2f GiB); VRAM experts per layer min %d max %d",
        used / 2**30, expert_total / 2**30, budget / 2**30, other / 2**30, total_vram / 2**30,
        min(n_dev.values()), max(n_dev.values()),
    )
    return plan


def plan() -> Optional[_Plan]:
    return _PLAN


def order_blocks(layer_id: int, blocks: list) -> list:
    p = _PLAN
    if p is None or layer_id not in p.perm:
        return blocks
    return [blocks[i] for i in p.perm[layer_id].tolist()]


def alloc_stacked(layer_id: int, stacked: torch.Tensor) -> Optional[torch.Tensor]:
    """A CUDA tensor shaped like ``stacked`` (copied in) whose tail experts live in host RAM, or
    None when this layer is not spilled."""
    p = _PLAN
    if p is None or not p.active or layer_id not in p.n_dev:
        return None
    E = stacked.shape[0]
    per = stacked[0].numel() * stacked.element_size()
    nd = p.n_dev[layer_id]
    if nd >= E:
        return None
    buf = _SplitBuffer(stacked.numel() * stacked.element_size(), nd * per, torch.cuda.current_device())
    t = buf.tensor(stacked.shape, stacked.dtype)
    t.copy_(stacked)
    _STATS["vram"] += buf.dev_bytes
    _STATS["host"] += buf.host_bytes
    return t


def permute_routers(model: torch.nn.Module) -> int:
    """Reorder each spilled layer's router rows to the experts' new order."""
    p = _PLAN
    if p is None or not p.perm:
        return 0
    n = 0
    for mod in model.modules():
        experts = getattr(mod, "experts", None)
        gate = getattr(mod, "gate", None)
        li = getattr(experts, "layer_id", None)
        if li is None or gate is None or li not in p.perm or getattr(mod, "_spill_permuted", False):
            continue
        w = getattr(gate, "weight", None)
        if w is None or w.dim() != 2:
            w = getattr(gate, "qweight", None)  # GGUF linear: F32 / quantized rows
        idx = p.perm[li].to(w.device)
        assert w.shape[0] == idx.numel(), (w.shape, idx.numel())
        w.data = w.data.index_select(0, idx).contiguous()
        b = getattr(gate, "bias", None)
        if b is not None:
            b.data = b.data.index_select(0, idx).contiguous()
        mod._spill_permuted = True
        n += 1
    logger.info(
        "expert_spill: permuted %d routers; mapped %.2f GiB VRAM + %.2f GiB host for spilled layers",
        n, _STATS["vram"] / 2**30, _STATS["host"] / 2**30,
    )
    return n


# ---------------------------------------------------------------------------------------------
# Usage recording (per-op MoE path)

_REC = {"counts": {}, "thread": None}


def record_path() -> Optional[str]:
    return os.environ.get("SGLANG_PASCAL_EXPERT_RECORD")


def record(layer_id: int, topk_ids: torch.Tensor, num_experts: int) -> None:
    path = record_path()
    if not path or layer_id is None:
        return
    c = _REC["counts"].get(layer_id)
    if c is None:
        c = _REC["counts"][layer_id] = torch.zeros(num_experts + 1, dtype=torch.int64, device=topk_ids.device)
        if _REC["thread"] is None:
            th = threading.Thread(target=_dump_loop, args=(path,), daemon=True)
            _REC["thread"] = th
            th.start()
    ids = topk_ids.reshape(-1).to(torch.int64).clamp(-1, num_experts - 1)
    ids = torch.where(ids < 0, torch.full_like(ids, num_experts), ids)
    c.index_add_(0, ids, torch.ones_like(ids))


def _dump_loop(path: str) -> None:
    while True:
        time.sleep(5)
        try:
            out = {}
            for li, c in list(_REC["counts"].items()):
                v = c[:-1].cpu()
                p = _PLAN.perm.get(li) if _PLAN is not None else None
                if p is not None:  # back to the file's expert order
                    w = torch.zeros_like(v)
                    w[p] = v
                    v = w
                out[str(li)] = v.tolist()
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"counts": out}, f)
            os.replace(tmp, path)
        except Exception as e:  # noqa: BLE001
            logger.warning("expert_spill: record dump failed: %s", e)
