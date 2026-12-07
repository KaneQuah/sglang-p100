"""Load-time GGUF weight preparation on Pascal.

Q8_0 weights are repacked per row into the Q8_0R layout ([int8 values | fp16
scales], same bytes) so the Triton kernels read contiguous int8 runs; see
``sgl_kernel_shim._gguf_kernels``. Called from GGUFLinearMethod after loading.
"""

from __future__ import annotations

import torch

from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _k


def repack_linear_weights(layer: torch.nn.Module) -> None:
    qweight = layer.qweight
    qtype = layer.qweight_type
    offsets = getattr(qweight, "shard_offset_map", None)
    if getattr(qweight, "shard_id", None) and offsets:
        for idx, (start, end, size) in offsets.items():
            if qtype.shard_weight_type.get(idx) == _k.Q8_0:
                region = qweight.data[start:end, :size]
                region.copy_(_k.repack_q8_0(region))
                qtype.shard_weight_type[idx] = _k.Q8_0R
        return
    if qtype.weight_type == _k.Q8_0 and qweight.dim() == 2:
        qweight.data.copy_(_k.repack_q8_0(qweight.data))
        qtype.weight_type = _k.Q8_0R
