"""Gated SiTU experts (Inkling 2) with NVFP4 GGUF or FP16 weights, for Pascal.

Two CUDA JIT paths: a few tokens read an expert once per route, a prompt chunk groups
its routes by expert. Other devices, and shapes that the kernels do not take, run one
expert at a time in PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

F16, NVFP4 = 1, 40  # ggml types

# Above this many tokens, grouping by expert reads the weights fewer times.
_MAX_ROUTED_TOKENS = 40
_CHUNK = 1024  # tokens a pass of the grouped path: bounds its scratch
_WIDE_TILE_ROUTES = 128  # routes per expert from which tiles take 64
_FILE = "moe/situ_moe_pascal.cuh"


def _type(weight: torch.Tensor) -> int:
    return NVFP4 if weight.dtype == torch.uint8 else F16


@cache_once
def _module(up: int, down: int, hidden: int, inter: int, top_k: int) -> Module:
    shape = (up, down, hidden, inter, top_k)
    args = ", ".join(map(str, shape))
    return load_jit(
        "situ_moe_routes",
        *map(str, shape),
        cuda_files=[_FILE],
        cuda_wrappers=[("run", f"situ_moe_routes_run<{args}>")],
    )


@cache_once
def _grouped_module(
    up: int, down: int, hidden: int, inter: int, top_k: int, tile: int
) -> Module:
    shape = (up, down, hidden, inter, top_k, tile)
    args = ", ".join(map(str, shape))
    return load_jit(
        "situ_moe_grouped",
        *map(str, shape),
        cuda_files=[_FILE],
        cuda_wrappers=[("run", f"situ_moe_grouped_run<{args}>")],
    )


@cache_once
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _runs_kernels(x: torch.Tensor, inter: int) -> bool:
    from sglang.srt.pascal import is_pascal

    return (
        x.is_cuda
        and is_pascal()
        and x.dtype == torch.float16
        and x.shape[1] % 64 == 0
        and inter % 64 == 0
    )


def situ_moe(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    beta: float,
    linear_beta: float,
) -> torch.Tensor:
    """[T, H] = sum over a token's routes of weight * down[id] (situ(gate, up)).

    x [T, H]; gate_up [E, 2 I, H] with the gate rows first and down [E, H, I], each FP16
    or as rows of pack_nvfp4(); the scales [E] FP32 multiply a whole matrix; weights and
    ids [T, top_k]. A negative id adds nothing.
    situ(g, u) = beta tanh(g / beta) sigmoid(g) * linear_beta tanh(u / linear_beta)
    """
    inter = gate_up.shape[1] // 2
    if not _runs_kernels(x, inter):
        return _situ_moe_torch(
            x, gate_up, gate_up_scale, down, down_scale, weights, ids, beta, linear_beta
        )
    x = x.contiguous()
    ids = ids.to(torch.int32).contiguous()
    weights = weights.float().contiguous()
    tokens, hidden = x.shape
    top_k = ids.shape[1]
    shape = (_type(gate_up), _type(down), hidden, inter, top_k)
    out = torch.empty_like(x)

    def scratch(*size, dtype=torch.float16):
        return torch.empty(size, dtype=dtype, device=x.device)

    matrices = (gate_up, gate_up_scale, down, down_scale)
    if tokens <= _MAX_ROUTED_TOKENS:
        h = scratch(tokens * top_k, inter)
        sms = _sms(x.device)
        # FP16: two and a half blocks an SM, 144 on a P100, which 8 routes share evenly
        blocks = sms * 5 // 2 // 8 * 8 + 8
        _module(*shape).run(
            x, *matrices, ids, weights, h, out, beta, linear_beta, blocks, sms
        )
        return out
    experts = gate_up.shape[0]
    for start in range(0, tokens, _CHUNK):
        part = slice(start, start + _CHUNK)
        routes = x[part].shape[0] * top_k
        tile = 64 if routes >= _WIDE_TILE_ROUTES * experts else 32
        _grouped_module(*shape, tile).run(
            x[part],
            *matrices,
            ids[part],
            weights[part],
            scratch(routes, inter),
            out[part],
            scratch(2 * routes + 1, dtype=torch.int32),
            scratch((routes + tile - 1) // tile + experts, 4, dtype=torch.int32),
            scratch(routes, hidden),
            beta,
            linear_beta,
        )
    return out


# E2M1, the sign in bit 3
_NIBBLES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


# Which of a word's 8 columns the 3 low bits of each nibble hold, and whose sign the top bit is
_MAGNITUDES = (2, 0, 3, 1, 6, 4, 7, 5)
_SIGNS = (6, 2, 4, 0, 7, 3, 5, 1)


def pack_nvfp4(blocks: torch.Tensor) -> torch.Tensor:
    """GGUF rows [..., n * 36] uint8 -> the rows that situ_moe reads, [..., n * 36 padded to 8 bytes].

    GGUF: blocks of 64 columns, the E4M3 scales of 4 groups of 16 columns and then 8 bytes a
    group, whose low nibbles are columns 0-7 and whose high nibbles are columns 8-15.
    Here the scales follow all groups, and the bits of a word are arranged for a cheap decode
    (kernels/jit/csrc/moe/situ_moe_pascal.cuh)."""
    blocks = blocks.unflatten(-1, (-1, 36))
    scales, data = blocks[..., :4].flatten(-2), blocks[..., 4:].unflatten(-1, (4, 8))
    words = torch.stack([data & 15, data >> 4], dim=-2)  # [..., 2, 8 columns]
    nibbles = (words[..., _MAGNITUDES] & 7) | (words[..., _SIGNS] & 8)
    data = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    row = torch.cat([data.flatten(-4), scales], dim=-1)
    return torch.nn.functional.pad(row, (0, -row.shape[-1] % 8))


def packed_nvfp4_bytes(columns: int) -> int:
    return (columns // 16 * 9 + 7) // 8 * 8


def unpack_nvfp4(rows: torch.Tensor, columns: int) -> torch.Tensor:
    """Rows of pack_nvfp4 -> FP32 [..., columns]."""
    groups = columns // 16
    data, scales = rows[..., : 8 * groups], rows[..., 8 * groups : 9 * groups].int()
    data = data.unflatten(-1, (-1, 4)).long()
    nibbles = torch.stack([data & 15, data >> 4], dim=-1).flatten(-2)
    codes = torch.empty_like(nibbles)
    codes[..., _MAGNITUDES] = nibbles & 7
    signs = torch.empty_like(nibbles)
    signs[..., _SIGNS] = nibbles & 8
    exponent, mantissa = scales >> 3, (scales & 7).float() / 8
    scales = torch.where(
        exponent > 0,
        torch.ldexp(1 + mantissa, exponent - 7),
        torch.ldexp(mantissa, torch.full_like(exponent, -6)),
    )
    table = torch.tensor([*_NIBBLES, *(-v for v in _NIBBLES)], device=rows.device)
    values = table[codes | signs].flatten(-2)
    return values * scales.repeat_interleave(16, dim=-1)


def _situ_moe_torch(
    x, gate_up, gate_up_scale, down, down_scale, weights, ids, beta, linear_beta
) -> torch.Tensor:
    def matrix(packed, scales, expert: int, columns: int) -> torch.Tensor:
        weight = packed[expert]
        if _type(packed) == NVFP4:
            weight = unpack_nvfp4(weight, columns)
        return weight.float() * scales[expert]

    out = torch.zeros_like(x, dtype=torch.float32)
    for expert in ids.unique().tolist():
        if expert < 0:
            continue
        tokens, routes = torch.where(ids == expert)
        hidden = (
            x[tokens].float() @ matrix(gate_up, gate_up_scale, expert, x.shape[1]).t()
        )
        gate, up = hidden.chunk(2, dim=-1)
        hidden = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        hidden = hidden * linear_beta * torch.tanh(up / linear_beta)
        routed = hidden @ matrix(down, down_scale, expert, gate_up.shape[1] // 2).t()
        out.index_add_(0, tokens, routed * weights[tokens, routes, None].float())
    return out.to(x.dtype)
