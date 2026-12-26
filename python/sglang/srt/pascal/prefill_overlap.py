"""Prompt reading with each card keeping half of the rows (Pascal, two cards).

A layer's hyper-connection mixers work row by row and would do the same on both cards, so each card
holds the streams of its own rows only and mixes those. The GDN, attention and expert blocks are split
over the cards the other way, by heads and expert columns, and need every row: a card starts on its own
rows while the peer's arrive, sends its share of the peer's output first, and finishes its own while
that travels. Both ways the rows go through host memory on the copy engines (host_exchange.py).

The scheme is the one Project Neo (github.com/JahadTK/Project-Neo, DuoHalf) uses; the code is new.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
)
from sglang.srt.pascal import gdn_step
from sglang.srt.pascal.host_exchange import (
    RING_BYTES,
    Arriving,
    HostExchange,
    get_host_exchange,
)
from sglang.srt.runtime_context import get_forward, get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.hyperconnection import GatedResidual
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Below this the parts are too short for the half-precision prompt kernels.
MIN_ROWS = 1024
_TILE = 128  # rows of one tile of the prompt kernels
# A card's rows are mixed, sent and summed in this many parts, so that its mixers start
# on the first part of a block's output while the rest is on its way.
_PARTS = 2


def takes(*, model, rows: int, forward_batch: ForwardBatch) -> bool:
    parallel = get_parallel()
    layer = model.layers[model.start_layer]
    return (
        envs.SGLANG_PASCAL_PREFILL_OVERLAP.get()
        and rows >= MIN_ROWS
        # mix() allocates between its sends
        and _cut(rows, 2)[0] * layer.hidden_size * 2 <= RING_BYTES
        and parallel.tp_size == 2
        and parallel.attn_tp_size == 2
        and parallel.attn_dp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.moe_ep_size == 1
        and model.pp_group.is_first_rank
        and model.pp_group.is_last_rank
        and forward_batch.forward_mode.is_extend()
        and not forward_batch.forward_mode.is_target_verify()
        and forward_batch.input_ids.shape[0] == rows
        and forward_batch.tbo_parent_token_range is None
        and not get_forward().sp_active
        and not gdn_step.is_in_prefill_graph_scope()
        and not model.layers_to_capture
        and not layer.mlp.reduce_results
    )


def _cut(rows: int, parts: int) -> list[int]:
    size = -(-rows // (parts * _TILE)) * _TILE
    cuts = [min(size, rows - i * size) for i in range(parts)]
    return [n for n in cuts if n > 0]


class _Rows:
    """Which rows of a chunk this card keeps, and the cuts of its own and the peer's."""

    def __init__(self, *, total: int, rank: int):
        self.total = total
        halves = _cut(total, 2)
        self._rank = rank
        self.own, self.peer = (_cut(halves[r], _PARTS) for r in (rank, 1 - rank))
        first = halves[0]
        spans = (slice(0, first), slice(first, total))
        self.own_span, self.peer_span = spans[rank], spans[1 - rank]

    def in_order(self, *, own: list, peer: list) -> list:
        return own + peer if self._rank == 0 else peer + own


class _Part:
    """The streams of some of this card's rows, once the peer's share of the last block's
    output has arrived."""

    def __init__(self, streams: Optional[torch.Tensor], owed: Optional[tuple] = None):
        self._streams, self._owed = streams, owed

    def streams(self) -> torch.Tensor:
        if self._owed is not None:
            connection, residuals, output, arriving = self._owed
            self._streams = connection.combine(output + arriving.get(), residuals)
            self._owed = None
        return self._streams


class _Block:
    """One block of a layer: mixes this card's parts on the way in, settles the sums on the
    way out."""

    def __init__(self, *, connection: GatedResidual, rows: _Rows, exchange: HostExchange):
        self._connection, self._rows, self._exchange = connection, rows, exchange
        self._residuals: list = []

    def mix(self, parts: list[_Part]) -> tuple[list[torch.Tensor], list[Arriving]]:
        """This card's mixed parts, already on their way to the peer, and the peer's."""
        mixed = []
        for part in parts:
            x, residuals = self._connection.mix(part.streams())
            x = x.contiguous()
            self._exchange.send(x)
            mixed.append(x)
            self._residuals.append(residuals)
        room = self._exchange.reserve(
            rows=self._rows.peer, width=mixed[0].shape[1], dtype=mixed[0].dtype
        )
        return mixed, self._exchange.receive(room)

    def send(self, output: torch.Tensor) -> list[Arriving]:
        """Hands over this card's share of the output for the peer's rows; returns the peer's
        share for this card's."""
        output = output.contiguous()
        room = self._exchange.reserve(
            rows=self._rows.own, width=output.shape[1], dtype=output.dtype
        )
        for part in output.split(self._rows.peer):
            self._exchange.send(part)
        return self._exchange.receive(room)

    def owed(self, output: torch.Tensor, arriving: list[Arriving]) -> list[_Part]:
        return [
            _Part(None, owed=(self._connection, residuals, part, peer_share))
            for residuals, part, peer_share in zip(
                self._residuals, output.split(self._rows.own), arriving
            )
        ]


def _gdn(*, gdn, block: _Block, parts: list[_Part], rows: _Rows, forward_batch):
    mixed, arriving = block.mix(parts)
    own = [gdn._forward_input_proj(x) for x in mixed]
    peer_mixed = [x.get() for x in arriving]
    peer = [gdn._forward_input_proj(x) for x in peer_mixed]
    qkvz, gates = (torch.cat(x) for x in zip(*rows.in_order(own=own, peer=peer)))
    core = gdn_step.try_forward(gdn, qkvz, gates, forward_batch)
    if core is None:
        output = gdn(torch.cat(rows.in_order(own=mixed, peer=peer_mixed)), forward_batch)
        return block.owed(output[rows.own_span], block.send(output[rows.peer_span]))
    peer_share = block.send(gdn.out_proj(core[rows.peer_span])[0])
    return block.owed(gdn.out_proj(core[rows.own_span])[0], peer_share)


def _attention(*, layer, block: _Block, parts: list[_Part], rows: _Rows, positions, forward_batch):
    mixed, arriving = block.mix(parts)
    peer = [x.get() for x in arriving]
    output = layer.self_attention(
        positions=positions,
        hidden_states=torch.cat(rows.in_order(own=mixed, peer=peer)),
        forward_batch=forward_batch,
    )
    return block.owed(output[rows.own_span], block.send(output[rows.peer_span]))


def _experts(*, mlp, block: _Block, parts: list[_Part], forward_batch):
    mixed, arriving = block.mix(parts)
    own = mlp(torch.cat(mixed), forward_batch, defer_finalize=False)
    peer = torch.cat([x.get() for x in arriving])
    peer_share = block.send(mlp(peer, forward_batch, defer_finalize=False))
    return block.owed(own, peer_share)


def _all_streams(
    *, parts: list[_Part], rows: _Rows, exchange: HostExchange
) -> torch.Tensor:
    own = [part.streams().contiguous() for part in parts]
    # These sends overrun the ring: nothing may be allocated until the receive is queued.
    whole = own[0].new_empty((rows.total, own[0].shape[1]))
    for x in own:
        exchange.send(x)
    arriving = exchange.receive(
        list(whole[rows.peer_span].split(rows.peer)), after=torch.cuda.current_stream()
    )
    for target, x in zip(whole[rows.own_span].split(rows.own), own):
        target.copy_(x)
    for x in arriving:
        x.get()
    return whole


def _own_parts(streams: torch.Tensor, rows: _Rows) -> list[_Part]:
    return [_Part(x) for x in streams[rows.own_span].split(rows.own)]


def _run_layer(
    *, layer, parts, rows, exchange, positions, forward_batch, ple_batch
) -> list[_Part]:
    if layer.ple is not None:
        # its convolution runs along the rows
        streams = _all_streams(parts=parts, rows=rows, exchange=exchange)
        streams = layer.add_ple(streams, forward_batch=forward_batch, ple_batch=ple_batch)
        parts = _own_parts(streams, rows)
    block = _Block(connection=layer.attn_hyper_connection, rows=rows, exchange=exchange)
    if layer.is_linear_attention:
        parts = _gdn(
            gdn=layer.linear_attn,
            block=block,
            parts=parts,
            rows=rows,
            forward_batch=forward_batch,
        )
    else:
        parts = _attention(
            layer=layer,
            block=block,
            parts=parts,
            rows=rows,
            positions=positions,
            forward_batch=forward_batch,
        )
    block = _Block(connection=layer.mlp_hyper_connection, rows=rows, exchange=exchange)
    return _experts(mlp=layer.mlp, block=block, parts=parts, forward_batch=forward_batch)


def run_layers(
    *,
    model,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    ple_batch,
) -> torch.Tensor:
    """The streams after the last layer, as the model's own layer loop leaves them."""
    tp_group = get_parallel().tp_group
    exchange = get_host_exchange(tp_group)
    rows = _Rows(total=hidden_states.shape[0], rank=tp_group.rank_in_group)
    widen = model.layers[model.start_layer]._widen_streams
    parts = [
        _Part(widen(x)) for x in hidden_states[rows.own_span].split(rows.own)
    ]
    recorder = get_global_expert_distribution_recorder()
    for index in range(model.start_layer, model.end_layer):
        following = model.layers[index + 1] if index + 1 < model.end_layer else None
        if following is not None and following.ple is not None:
            following.ple.start_prefetch(batch=ple_batch, forward_batch=forward_batch)
        with recorder.with_current_layer(index):
            parts = _run_layer(
                layer=model.layers[index],
                parts=parts,
                rows=rows,
                exchange=exchange,
                positions=positions,
                forward_batch=forward_batch,
                ple_batch=ple_batch,
            )
    return _all_streams(parts=parts, rows=rows, exchange=exchange)
