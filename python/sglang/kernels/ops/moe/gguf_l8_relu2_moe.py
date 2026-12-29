"""Ungated squared-ReLU GGUF experts of every route: a CUDA JIT kernel for Pascal.

Two launches of routed mat-vecs that fetch each weight row ahead, and one that adds a token's routes.
Q4_K, MXFP4 and the IQ types, down rows of 256 to 2,048 staged bytes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.gguf_l8_multi_mv import ROW_BYTES

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# IQ3_S rows repacked for 16-byte loads (srt/pascal/moe_gguf.repack_iq3s)
_IQ3S_REPACKED = 121
# MXFP4 rows with aligned nibbles (srt/pascal/moe_gguf.repack_mxfp4)
_MXFP4_REPACKED = 139
_ROW_BYTES = {t: b for t, b in ROW_BYTES.items() if t != 1} | {
    _IQ3S_REPACKED: 112,
    _MXFP4_REPACKED: 136,
}
_MAX_STAGED = 2048
_CHUNK = 128  # tokens a pass: bounds the scratch to 9 MB at 10 routes, 768 -> 2048


@cache_once
def _module(up_type: int, down_type: int) -> Module:
    return load_jit(
        "gguf_l8_relu2_moe",
        str(up_type),
        str(down_type),
        cuda_files=["moe/gguf_l8_mv.cuh"],
        cuda_wrappers=[("run", f"gguf_l8_relu2_moe_run<{up_type}, {down_type}>")],
    )


@cache_once
def _blocks(device: torch.device) -> int:
    # Three an SM is what fits; 10, 20 and 40 routes then share 160 of a P100's 168.
    return 3 * torch.cuda.get_device_properties(device).multi_processor_count


def supports(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, up_type: int, down_type: int
) -> bool:
    if up_type not in _ROW_BYTES or down_type not in _ROW_BYTES:
        return False
    hidden, inter = x.shape[1], w1.shape[1]
    return (
        x.dtype == torch.float16
        and hidden % 256 == 0
        and inter % 256 == 0
        and w2.shape[1] == hidden
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1.shape[2] == hidden // 256 * _ROW_BYTES[up_type]
        and w2.shape[2] == inter // 256 * _ROW_BYTES[down_type]
        and max(w1.shape[2], w2.shape[2]) + 31 <= _MAX_STAGED
    )


def gguf_l8_relu2_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    up_type: int,
    down_type: int,
    clamp: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """out [T, H] = sum over a token's routes of weight * W2[id] relu(c tanh(W1[id] x / c))^2.

    Products are FP16, summed in FP32 after every fourth; the activation is rounded to FP16 like ``clamped_relu2``.
    A negative id adds nothing.
    """
    top_k = topk_ids.shape[1]
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.float().contiguous()
    x = x.contiguous()
    module, blocks = _module(up_type, down_type), _blocks(x.device)
    for start in range(0, x.shape[0], _CHUNK):
        part = slice(start, start + _CHUNK)
        routes = x[part].shape[0] * top_k
        up = torch.empty((routes, w1.shape[1]), dtype=torch.float16, device=x.device)
        down = torch.empty((routes, w2.shape[1]), dtype=torch.float32, device=x.device)
        module.run(
            x[part], w1, w2, ids[part], weights[part], up, down, out[part], clamp, blocks
        )  # fmt: skip
    return out
