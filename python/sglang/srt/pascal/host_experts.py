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


def to_host_mapped(t: torch.Tensor, layer_id=None) -> torch.Tensor:
    """Copy ``t`` (CPU or CUDA) into pinned host memory and return a contiguous CUDA
    tensor aliasing it. The pinned buffer is kept alive on the returned tensor."""
    global _hosted_bytes
    t = t.contiguous()
    host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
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
    moved = False
    for name in ("w13_qweight", "w2_qweight"):
        param = getattr(module, name, None)
        if isinstance(param, torch.Tensor) and not param.is_meta:
            param.data = to_host_mapped(param.data, layer_id=f"{module.layer_id} {name}")
            moved = True
    if moved and torch.cuda.is_available():
        torch.cuda.empty_cache()
