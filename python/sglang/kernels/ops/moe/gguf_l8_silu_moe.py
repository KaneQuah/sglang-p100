"""Gated SiLU GGUF experts of every route: a CUDA JIT kernel for Pascal.

The gated form of ``gguf_l8_relu2_moe``, for few tokens and for expert sizes that end inside a
super-block of 256 (Qwen3.8 Flash Next: 640, or 320 on each of two cards).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.gguf_l8_multi_mv import ROW_BYTES

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_UP_BYTES = {t: b for t, b in ROW_BYTES.items() if t != 1} | {
    121: 112
}  # 121: repacked IQ3_S
_DOWN_BYTES = _UP_BYTES | {42: 72}  # Q2_0
_BLOCK = {20: 32, 42: 64}  # columns a block, where that is not 256
_MAX_STAGED = 2048  # bytes of one row in shared memory
_MAX_INTER = 2048
_CHUNK = 64  # tokens a pass


@cache_once
def _module(up_type: int, down_type: int) -> Module:
    return load_jit(
        "gguf_l8_silu_moe",
        str(up_type),
        str(down_type),
        cuda_files=["moe/gguf_l8_mv.cuh"],
        cuda_wrappers=[("run", f"gguf_l8_silu_moe_run<{up_type}, {down_type}>")],
    )


@cache_once
def _blocks(device: torch.device) -> int:
    return 3 * torch.cuda.get_device_properties(device).multi_processor_count


def supports(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, up_type: int, down_type: int
) -> bool:
    if up_type not in _UP_BYTES or down_type not in _DOWN_BYTES or w1.dim() != 3:
        return False
    hidden, inter = x.shape[1], w1.shape[1] // 2
    return (
        x.dtype == torch.float16
        and x.shape[0] > 0
        and hidden % 256 == 0
        and 0 < inter <= _MAX_INTER
        and inter % _BLOCK.get(down_type, 256) == 0
        and w2.shape[1] == hidden
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1.shape[2] == hidden // 256 * _UP_BYTES[up_type]
        and w2.shape[2] == inter * _DOWN_BYTES[down_type] // 256
        and max(w1.shape[2], w2.shape[2]) + 31 <= _MAX_STAGED
    )


def gguf_l8_silu_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    up_type: int,
    down_type: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """out [T, H] = sum over a token's routes of weight * W2[id] (silu(gate[id] x) * (up[id] x)).

    w1 [E, 2 I, bytes] holds the gate rows, then the up rows. Products are FP16, summed in FP32 after
    every fourth. A negative id adds nothing.
    """
    top_k = topk_ids.shape[1]
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.float().contiguous()
    x = x.contiguous()
    module, blocks = _module(up_type, down_type), _blocks(x.device)
    for start in range(0, x.shape[0], _CHUNK):
        part = slice(start, start + _CHUNK)
        routes = x[part].shape[0] * top_k
        up = torch.empty((routes, w1.shape[1]), dtype=torch.float32, device=x.device)
        down = torch.empty((routes, w2.shape[1]), dtype=torch.float32, device=x.device)
        module.run(
            x[part], w1, w2, ids[part], weights[part], up, down, out[part], blocks
        )
    return out
