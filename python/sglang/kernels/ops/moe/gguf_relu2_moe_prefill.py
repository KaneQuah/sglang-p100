"""Ungated squared-ReLU GGUF experts of a prompt chunk, grouped by expert: a CUDA JIT kernel for Pascal.

Each weight row is decoded once per tile of up to 32 or 64 routes, and multiplied in FP16 pairs.
The same types and shapes as ``gguf_l8_relu2_moe``, which reads an expert once per route and is for
few tokens.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.gguf_l8_relu2_moe import supports

if TYPE_CHECKING:
    from tvm_ffi.module import Module

__all__ = ["gguf_relu2_moe_prefill", "supports"]

_CHUNK = 1024  # tokens a pass: bounds the scratch to 58 MB at 10 routes, 768 -> 2048
_WIDE_TILE_ROUTES = 128  # routes per expert from which tiles take 64


@cache_once
def _module(up_type: int, down_type: int, tile: int) -> Module:
    return load_jit(
        "gguf_moe_pf_relu2",
        str(up_type),
        str(down_type),
        str(tile),
        cuda_files=["moe/gguf_moe_pf_relu2.cuh"],
        cuda_wrappers=[
            ("run", f"gguf_moe_pf_relu2_run<{up_type}, {down_type}, {tile}>")
        ],
    )


def gguf_relu2_moe_prefill(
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

    A negative id adds nothing.
    """
    experts, inter, hidden = w1.shape[0], w1.shape[1], w2.shape[1]
    top_k = topk_ids.shape[1]
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.float().contiguous()
    x = x.contiguous()

    def scratch(*shape, dtype=torch.float16):
        return torch.empty(shape, dtype=dtype, device=x.device)

    for start in range(0, x.shape[0], _CHUNK):
        part = slice(start, start + _CHUNK)
        routes = x[part].shape[0] * top_k
        tile = 64 if routes >= _WIDE_TILE_ROUTES * experts else 32
        _module(up_type, down_type, tile).run(
            x[part],
            w1,
            w2,
            ids[part],
            weights[part],
            scratch(2 * routes + 1, dtype=torch.int32),
            scratch((routes + tile - 1) // tile + experts, 4, dtype=torch.int32),
            scratch(routes, inter),
            scratch(routes, hidden),
            out[part],
            clamp,
        )
    return out
