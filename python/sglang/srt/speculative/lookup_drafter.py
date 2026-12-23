"""Prompt-lookup drafts behind the MTP token: ``[x, d1(MTP), l1..lK(copied)]``, one linear chain.

Text that repeats (code edits, quotes) is drafted by copying what followed the
longest recent match of the conversation's last tokens, ``d1`` included. Every
drafted token is verified by the target, so a wrong copy costs time, never
correctness.

Token history, matching and proposals live on the GPU, one row a request slot.
The host only picks the step width (2, 4 or ``SGLANG_SPEC_LOOKUP_WIDTH``; no 4 with ``SGLANG_SPEC_LOOKUP_MID=0``), from the
newest match result that has already arrived: nothing waits for the GPU. Which result
has arrived differs between the cards of a TP group, so rank 0's choice goes to all.

Start with ``--speculative-num-steps W-1 --speculative-num-draft-tokens W``, which
sizes every pool for the wide step, and ``SGLANG_SPEC_LOOKUP_WIDTH=W``.

With ``SGLANG_SPEC_MAX_RUNNING=T`` a batch of more than T requests takes width 1: a
one-token verify, no drafts. History and matching go on, so drafting resumes as
soon as the batch shrinks.
"""

from __future__ import annotations

import bisect
import logging
import os
from collections import deque
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

# tokens that must agree, d1 included, for a step of MID_WIDTH / of the full width
MIN_MATCH, MIN_MATCH_WIDE = (int(x) for x in os.environ.get("SGLANG_SPEC_LOOKUP_MIN_MATCH", "5,9").split(","))
MAX_MATCH = 12  # longer agreement does not rank higher
MID_WIDTH = 4


def mid_tier() -> bool:
    """Whether a width above MID_WIDTH + 1 also gets the MID_WIDTH step. SGLANG_SPEC_LOOKUP_MID=0 drops its graphs
    (80 MiB a card on two T10s), and matches too short for the full width then take a plain MTP step."""
    return os.environ.get("SGLANG_SPEC_LOOKUP_MID", "1") != "0"


def lookup_width() -> int:
    """Tokens a wide verify step checks per request; 0: lookup drafting is off."""
    return int(os.environ.get("SGLANG_SPEC_LOOKUP_WIDTH", "0"))


def widths() -> list[int]:
    w = lookup_width()
    return [2, MID_WIDTH, w] if w > MID_WIDTH + 1 and mid_tier() else [2, w]


@cache_once
def _module():
    return load_jit(
        "lookup_step",
        cuda_files=["speculative/lookup_step.cuh"],
        cuda_wrappers=[("run", "lookup_step_run")],
    )


class LookupDrafter:
    def __init__(self, slots: int, context_len: int, width: int, device, tp_group=None):
        self.tp_group = tp_group if tp_group is not None and tp_group.world_size > 1 else None
        self.disagreed = 0  # steps where this rank alone would have picked another width
        self.width, self.k = width, width - 2
        self.hist = torch.zeros((slots, context_len + 2 * width), dtype=torch.int32, device=device)
        self.next = torch.zeros((slots, self.k), dtype=torch.int32, device=device)
        self.have: dict[int, tuple] = {}  # slot -> (rid, tokens on the GPU)
        self.pending: deque = deque()
        self.match: dict[str, int] = {}
        self.count = dict.fromkeys([1, *widths()], 0)

    # -- history ---------------------------------------------------------------
    def on_prefill(self, batch, next_token_ids: torch.Tensor) -> None:
        offset = 0
        slots = batch.req_pool_indices_cpu.tolist()
        for i, req in enumerate(batch.reqs):
            slot, start, n = slots[i], int(batch.prefix_lens[i]), int(batch.extend_lens[i])
            if start and self.have.get(slot) != (req.rid, start):
                ids = (list(req.origin_input_ids) + list(req.output_ids))[:start]
                self.hist[slot, : len(ids)] = torch.tensor(ids, dtype=torch.int32).to(self.hist.device)
            self.hist[slot, start : start + n] = batch.input_ids[offset : offset + n]
            self.have[slot] = (req.rid, start + n)
            offset += n
        if next_token_ids is not None and next_token_ids.numel() == len(batch.reqs):
            self.hist[batch.req_pool_indices.long(), batch.seq_lens.long()] = next_token_ids.to(torch.int32)

    # -- proposals ---------------------------------------------------------------
    def after_verify(self, batch, old_lens, predict, width: int, lens, d1) -> None:
        """Append the verified tokens and match for the step after this one; the
        match length reaches the host later."""
        n = len(batch.reqs)
        length = torch.empty(n, dtype=torch.int32, device=self.hist.device)
        _module().run(
            self.hist, self.next, length, batch.req_pool_indices, old_lens, lens,
            predict, d1, n, width, MAX_MATCH,
        )
        host = torch.empty(n, dtype=torch.int32, pin_memory=True)
        host.copy_(length, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.pending.append((event, host, [r.rid for r in batch.reqs]))

    def choose(self, batch, gated: bool = False) -> int:
        """Width of this step: the one at least half of the requests want; 1 if ``gated``."""
        while self.pending and self.pending[0][0].query():
            _, host, rids = self.pending.popleft()
            self.match = dict(zip(rids, host.tolist()))
        want = sorted(self._want(self.match.get(r.rid, 0)) for r in batch.reqs)
        width = want[len(want) // 2] if len(want) % 2 else want[len(want) // 2 - 1]
        width = 1 if gated else self._agree(width)
        self.count[width] += 1
        if sum(self.count.values()) % 1000 == 0:
            logger.info("Lookup drafting, steps by width: %s, overruled by rank 0: %d", self.count, self.disagreed)
        return width

    def _agree(self, width: int) -> int:
        """Rank 0's width. Ranks running different widths would hang in the next collective."""
        if self.tp_group is None:
            return width
        box = torch.tensor([width], dtype=torch.int32)
        torch.distributed.broadcast(box, src=self.tp_group.ranks[0], group=self.tp_group.cpu_group)
        self.disagreed += int(box) != width
        return int(box)

    def _want(self, match: int) -> int:
        tiers = widths()
        if match >= MIN_MATCH_WIDE or (match >= MIN_MATCH and tiers[-1] <= MID_WIDTH + 1):
            return tiers[-1]
        return tiers[1] if match >= MIN_MATCH and len(tiers) == 3 else 2

    def tokens(self, batch, d1: torch.Tensor, width: int) -> torch.Tensor:
        """[B, width - 1] drafts."""
        more = self.next[batch.req_pool_indices.long(), : width - 2]
        return torch.cat((d1.view(-1, 1), more.to(d1.dtype)), dim=1)


class LookupPolicy:
    """AdaptiveController policy: builds the narrower states beside the startup one.

    ``max_running`` (SGLANG_SPEC_MAX_RUNNING) > 0 adds the width-1 state for larger batches. Like
    the gate without lookup, it compares the batch size padded to the next captured graph size."""

    def __init__(self, max_running: int = 0):
        self.max_running = max_running
        self.candidate_steps = [0] * (max_running > 0) + [w - 1 for w in widths()[:-1]]
        self._bs: Optional[list[int]] = None

    def set_cuda_graph_bs(self, cuda_graph_bs) -> None:
        self._bs = sorted(cuda_graph_bs) if cuda_graph_bs else None

    def gated(self, batch_size: int) -> bool:
        if self.max_running <= 0:
            return False
        i = bisect.bisect_left(self._bs or [], batch_size)
        return (self._bs[i] if self._bs and i < len(self._bs) else batch_size) > self.max_running

    def cuda_graph_bs_for_step(self, step: int):
        if self._bs is None or self.max_running <= 0:
            return self._bs
        return [b for b in self._bs if self.gated(b) == (step == 0)]

    def get_steps_for_batch(self, batch_size: int) -> int:
        return 0 if self.gated(batch_size) else 1

    def on_verify_complete(self, num_correct_drafts_per_req, batch_size):
        return None
