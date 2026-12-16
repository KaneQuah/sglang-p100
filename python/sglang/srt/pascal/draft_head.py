"""MTP draft head over the first rows of the target's packed LM head (Pascal, one card).

Token ids follow BPE merge order, so the rare tokens sit at the end: none of the code, English or
Chinese samples tried use an id past 131,072 of Qwen4's 248,320. A draft step that scores only those
rows reads half the matrix (0.87 -> 0.46 ms on a P100). The target still checks every token over the
whole vocabulary; a token past the cut is just never drafted.

SGLANG_PASCAL_DRAFT_VOCAB: rows to score (default 131072; 0 = all).
"""

from __future__ import annotations

import copy
import os

import torch

ROWS = int(os.environ.get("SGLANG_PASCAL_DRAFT_VOCAB", "131072"))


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


def draft_head(head: torch.nn.Module) -> torch.nn.Module:
    """``head``, or a view of its first ROWS rows (no weight is copied)."""
    from sglang.srt.pascal import is_pascal

    w = getattr(head, "qweight", None)
    if not ROWS or not is_pascal() or w is None or w.dim() != 2 or w.shape[0] <= ROWS or w.shape[0] < head.num_embeddings:
        return head
    new = copy.copy(head)
    new._parameters = dict(head._parameters)
    p = torch.nn.Parameter(w.data[:ROWS], requires_grad=False)
    p.__dict__.update(w.__dict__)
    new._parameters["qweight"] = p
    new.quant_method = _Padded(head.quant_method, w.shape[0])
    return new
