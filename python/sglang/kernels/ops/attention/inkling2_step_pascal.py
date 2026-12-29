"""The small steps of an Inkling 2 layer on a P100, merged: CUDA JIT kernels.

``inkling2_mix`` and ``inkling2_control`` make the inputs of a layer's projections and experts, ``inkling2_heads`` turns the projections into
what attention reads. The other implementation of each is the chain of PyTorch operations in
srt/models/inkling2_gguf.py, which takes any shape; the kernels of kernels/jit/csrc/inkling2 beside this one compute
in BF16 or need newer cards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TAPS = 4
MAX_STATES = 5
_BANK = 2
_INPUTS = 4
_HEAD_DIM, _REL_DIM = 128, 16
MAX_TOKENS = 8  # a call of inkling2_mix; its blocks must all be on the card at once


class ConvState(NamedTuple):
    """Where a decode step finds its convolution windows ([slots, TAPS - 1, columns])."""

    slots: torch.Tensor  # [T] int64
    live: torch.Tensor  # [T] bool
    track_mask: Optional[torch.Tensor]
    track_slots: Optional[torch.Tensor]


@cache_once
def _module(hidden: int, rank: int) -> Module:
    return load_jit(
        "inkling2_step_pascal",
        str(hidden),
        str(rank),
        cuda_files=["inkling2/step_pascal.cuh"],
        cuda_wrappers=[
            ("mix", f"inkling2_mix_run<{hidden}>"),
            ("control", f"inkling2_control_run<{hidden}, {rank}>"),
            ("heads", f"inkling2_heads_run<{_HEAD_DIM}, {_REL_DIM}>"),
            ("router", f"inkling2_router_run<{hidden}>"),
        ],
    )


@cache_once
def _dense_module(columns: int) -> Module:
    return load_jit(
        "inkling2_dense_pascal",
        str(columns),
        cuda_files=["inkling2/step_pascal.cuh"],
        cuda_wrappers=[("run", f"inkling2_dense_run<{columns}>")],
    )


def supports(hidden: int, rank: int, head_dim: int, rel_dim: int, taps: int) -> bool:
    return (
        hidden % 768 == 0
        and hidden <= 4096
        and (rank, head_dim, rel_dim) == (64, _HEAD_DIM, _REL_DIM)
        and taps == TAPS
    )


@cache_once
def _meeting(device: torch.device, hidden: int) -> torch.Tensor:
    """Where the blocks of inkling2_mix meet. It lives on, because it counts over all calls."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        # Its zeros would come with a replay, not now.
        raise RuntimeError("inkling2_mix must run once before a CUDA graph is captured")
    # meeting_size in step_pascal.cuh
    size = 8 + hidden // 128 * 32
    return torch.zeros(MAX_TOKENS, size, dtype=torch.int64, device=device)


class Mixed(NamedTuple):
    x: torch.Tensor
    out: Optional[torch.Tensor]  # normalized inputs [T, Q, D] fp16, without a loop
    messages: Optional[torch.Tensor]  # with one: [T, 4, D]
    mixes: Optional[torch.Tensor]  # [T, C, D]
    pairs: Optional[torch.Tensor]  # [T, C, 2 D] fp16


def inkling2_mix(
    x: torch.Tensor,
    states: torch.Tensor,
    finished: int,
    queries: Optional[torch.Tensor],
    *,
    rank: int,
    mix_eps: float,
    delta: Optional[torch.Tensor] = None,
    conv_weight: Optional[torch.Tensor] = None,
    conv_cache: Optional[torch.Tensor] = None,
    conv_state: Optional[ConvState] = None,
    add: bool = True,
    norm: Optional[torch.Tensor] = None,
    norm_eps: float = 0.0,
    controllers: int = 0,
    bank: Optional[torch.Tensor] = None,
    message_queries: Optional[torch.Tensor] = None,
    messages: Optional[torch.Tensor] = None,
) -> Mixed:
    """Update the residual x [T, D] fp32 of up to MAX_TOKENS tokens, then mix over the depth.

    With ``delta`` [T, D] fp16, x becomes conv(delta), plus x if ``add``; the windows move on. ``states``
    [T, MAX_STATES, D] fp32 holds ``finished`` normalized blocks; the normalized x is written behind them. A mix is
    the attention of a query [Q, D] over these rows, or x itself without queries. Without ``controllers`` the mixes
    are normalized with the weights ``norm`` [Q, D], or not returned without these. With 3 or 1 of them (attention or experts), their inputs are
    made instead, from ``messages``, or from ``bank`` [T, 2, D] and ``message_queries`` [4, D] in a layer's first call.
    """
    tokens, hidden = x.shape
    x_new = x if delta is None else torch.empty_like(x)
    out = mixes = pairs = None
    if controllers:
        if messages is None:
            messages = x.new_empty(tokens, _INPUTS, hidden)
        mixes = x.new_empty(tokens, controllers, hidden)
        pairs = x.new_empty(tokens, controllers, 2 * hidden, dtype=torch.float16)
    elif norm is not None:
        out = x.new_empty(tokens, norm.shape[0], hidden, dtype=torch.float16)
    slots, live, track_mask, track_slots = conv_state or (None,) * 4
    _module(hidden, rank).mix(
        x,
        delta,
        conv_weight,
        conv_cache,
        slots,
        live,
        track_mask,
        track_slots,
        None if delta is None else x_new,
        add,
        states,
        finished,
        queries,
        norm,
        out,
        bank,
        message_queries,
        messages,
        mixes,
        pairs,
        _meeting(x.device, hidden),
        mix_eps,
        norm_eps,
    )
    return Mixed(x_new, out, messages, mixes, pairs)


def inkling2_control(mixed: Mixed, table: torch.Tensor, rank: int) -> torch.Tensor:
    """The mixes [T, C, D] fp32 after their controllers. ``table`` [3, C] int64 on the device: the addresses of the
    contiguous fp16 matrices down [rank, 2 D], gain and forget [D, rank]; keep them alive."""
    tokens, controllers, hidden = mixed.mixes.shape
    scratch = mixed.mixes.new_empty(tokens, controllers, rank)
    out = torch.empty_like(mixed.mixes)
    _module(hidden, rank).control(
        mixed.pairs, mixed.mixes, mixed.messages, table, scratch, out
    )
    return out


def inkling2_heads(
    hidden: int,
    rank: int,
    query: torch.Tensor,
    rel: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    taps: Optional[tuple[torch.Tensor, torch.Tensor]],
    conv_weights: tuple[torch.Tensor, torch.Tensor],
    conv_caches: tuple[torch.Tensor, torch.Tensor],
    conv_state: ConvState,
    query_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    rel_table: torch.Tensor,
    tau: Optional[torch.Tensor],
    *,
    qk_clip: float,
    rel_clip: float,
    value_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The clipped queries, keys and values (fp16) and the position biases [T, heads, extent] (fp32) of T tokens.

    ``taps``: the keys' and values' taps a token, [T, kv heads * TAPS] fp16, newest first; the conv weights are then
    [TAPS, columns] instead of [columns, TAPS] (oldest first). ``tau`` [T] scales queries and biases."""
    tokens, extent = query.shape[0], rel_table.shape[0]
    outputs = tuple(
        part.new_empty(tokens, part.shape[1]) for part in (query, key, value)
    )
    bias = rel_table.new_empty(tokens, rel_scale.shape[0], extent)
    _module(hidden, rank).heads(
        query,
        rel,
        key,
        value,
        *(taps or (None, None)),
        *conv_weights,
        *conv_caches,
        *conv_state,
        query_scale,
        rel_scale,
        rel_table,
        tau,
        *outputs,
        bias,
        qk_clip,
        rel_clip,
        value_eps,
    )
    return (*outputs, bias)


def inkling2_dense_table(matrices: list[tuple[torch.Tensor, int]]) -> torch.Tensor:
    """The list of ``inkling2_dense``: (fp16 matrix [rows, K], the input it reads). It holds addresses: keep them alive."""
    table = []
    for weight, row in matrices:
        if (
            weight.dtype != torch.float16
            or weight.dim() != 2
            or weight.stride(1) != 1
            or weight.stride(0) % 8
            or weight.data_ptr() % 16
        ):
            raise ValueError(f"unexpected layout of an fp16 matrix: {weight.shape}")
        table.append((weight.data_ptr(), weight.stride(0) // 8, weight.shape[0], row))
    return torch.tensor(table, dtype=torch.int64)


def inkling2_dense(
    x: torch.Tensor,
    table: torch.Tensor,
    norm: Optional[torch.Tensor] = None,
    eps: float = 0.0,
) -> torch.Tensor:
    """[T, rows of all matrices] fp16, matrix after matrix: each times its row of ``x`` [T, C, K] for a few tokens.

    ``x`` is fp16, or fp32 and then RMS-normalized with the weights ``norm`` [C or 1, K] first. Rows start at
    multiples of 16 bytes. gguf_l8_multi_mv.py takes other weight types and one fp16 input."""
    rows = int(table[:, 2].sum())
    y = x.new_empty(x.shape[0], (rows + 7) // 8 * 8, dtype=torch.float16)[:, :rows]
    _dense_module(x.shape[2]).run(x, norm, table, y, eps)
    return y


def inkling2_router(
    x: torch.Tensor,
    gate: torch.Tensor,
    rank: int,
    norm: Optional[torch.Tensor] = None,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(x [T, D] fp16, logits [T, E] fp32) of ``gate`` [E, D] fp32; an fp32 ``x`` is RMS-normalized first."""
    logits = gate.new_empty(x.shape[0], gate.shape[0])
    out = None if norm is None else torch.empty_like(x, dtype=torch.float16)
    _module(gate.shape[1], rank).router(x, norm, gate, logits, out, eps)
    return x if out is None else out, logits
