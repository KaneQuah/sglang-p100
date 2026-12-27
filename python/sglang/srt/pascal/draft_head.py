"""MTP draft head over the first token ids of the target's packed LM head (Pascal).

Token ids follow BPE merge order, so the rare tokens sit at the end: 0.03% of the tokens of
Python code and 0.14% of English docs lie past id 98,304 of Qwen4's 248,320, against 2-3% past
65,536. The target still checks every token over the whole vocabulary; a token past the cut is
never drafted.

Two cards split the scored ids evenly, though the target's shard keeps all of them on the first
card. Each card then sends only the best token of every 2,048 ids, so the draft needs no logits
gather.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch

from sglang.kernels.ops.speculative.draft_top1 import (
    draft_top1_local,
    draft_top1_merge,
)
from sglang.srt.environ import envs


class _Padded:
    """The target's quant method over fewer rows; logits past them are -inf."""

    def __init__(self, inner, vocab: int):
        self.inner, self.vocab = inner, vocab

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def apply(self, layer, x, bias=None):
        y = self.inner.apply(layer, x, bias)
        out = y.new_full((y.shape[0], self.vocab), float("-inf"))
        out[:, : y.shape[1]] = y
        return out


class TopToken:
    """The target's quant method over this card's ids. Returns [rows, scored ids] fp32 on every
    card: 0 at the best token over all cards, -inf elsewhere. ``probs`` holds the probabilities
    of the last call's best tokens."""

    MAX_PROBS = 64

    def __init__(self, inner, *, tp_group, rows: int, device: torch.device):
        self.inner, self.tp_group = inner, tp_group
        self.vocab = rows * tp_group.world_size
        self._first_token = rows * tp_group.rank_in_group
        self.probs = torch.zeros(self.MAX_PROBS, dtype=torch.float32, device=device)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def apply(self, layer, x, bias=None):
        y = self.inner.apply(layer, x, bias)
        out = torch.full(
            (y.shape[0], self.vocab), float("-inf"), dtype=torch.float32, device=y.device
        )
        if not y.shape[0]:
            return out
        best = draft_top1_local(y, first_token=self._first_token)
        gathered = best.new_empty((self.tp_group.world_size, *best.shape))
        self.tp_group.all_gather_into_tensor(gathered.flatten(0, 1), best)
        tokens, probs = draft_top1_merge(gathered)
        kept = min(probs.shape[0], self.MAX_PROBS)
        self.probs[:kept].copy_(probs[:kept])
        return out.scatter_(1, tokens.unsqueeze(1), 0.0)


def _with_rows(head: torch.nn.Module, rows: torch.Tensor, quant_method) -> torch.nn.Module:
    new = copy.copy(head)
    new._parameters = dict(head._parameters)
    p = torch.nn.Parameter(rows, requires_grad=False)
    p.__dict__.update(head._parameters["qweight"].__dict__)
    new._parameters["qweight"] = p
    new.quant_method = quant_method
    return new


def _rows_of_rank(weight: torch.Tensor, *, tp_group, rows: int) -> torch.Tensor:
    """This rank's ``rows`` of the first ``rows * world`` ids, which rank 0 stores."""
    rank = tp_group.rank_in_group
    tail = weight[rows : rows * tp_group.world_size].cpu() if rank == 0 else torch.empty(
        (rows * (tp_group.world_size - 1), weight.shape[1]), dtype=weight.dtype
    )
    torch.distributed.broadcast(tail, src=tp_group.ranks[0], group=tp_group.cpu_group)
    if rank == 0:
        return weight[:rows]
    return tail[rows * (rank - 1) : rows * rank].to(weight.device)


def draft_head(head: torch.nn.Module, *, tp_group, greedy: bool) -> Optional[torch.nn.Module]:
    """``head`` cut to the first ids, or None to score the whole vocabulary. Every rank decides
    the same. With more than one card the result already holds the gathered choice."""
    from sglang.srt.pascal import is_pascal

    scored = envs.SGLANG_PASCAL_DRAFT_VOCAB.get()
    w = head._parameters.get("qweight")
    if not scored or not is_pascal() or w is None or w.dim() != 2 or w.shape[0] <= scored:
        return None
    world = tp_group.world_size
    if world == 1:
        if w.shape[0] < head.num_embeddings:
            return None
        return _with_rows(head, w.data[:scored], _Padded(head.quant_method, w.shape[0]))
    if not greedy or scored % (64 * world):
        return None
    rows = scored // world
    return _with_rows(
        head,
        _rows_of_rank(w.data, tp_group=tp_group, rows=rows),
        TopToken(head.quant_method, tp_group=tp_group, rows=rows, device=w.device),
    )
