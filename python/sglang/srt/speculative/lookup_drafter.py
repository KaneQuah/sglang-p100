"""Prompt-lookup drafts behind the MTP token: ``[x, d1(MTP), l1..lK(copied)]``, one linear chain.

Text that repeats (code edits, quotes) is drafted by copying what followed the
longest recent match of the conversation's last tokens, ``d1`` included. Every
drafted token is verified by the target, so a wrong copy costs time, never
correctness.

Token history, matching and proposals live on the GPU, one row a request slot.
The host only picks the step width (2, 4, 8 or ``SGLANG_SPEC_LOOKUP_WIDTH``), from the
newest match result that has already arrived: nothing waits for the GPU. Which result
has arrived differs between the cards of a TP group, so rank 0's choice goes to all.

Start with ``--speculative-num-steps W-1 --speculative-num-draft-tokens W``, which
sizes every pool for the wide step, and ``SGLANG_SPEC_LOOKUP_WIDTH=W``.

With ``SGLANG_SPEC_MAX_RUNNING=T`` a batch of more than T requests takes width 1: a
one-token verify, no drafts. History and matching go on, so drafting resumes as
soon as the batch shrinks.

``SGLANG_SPEC_LOOKUP_ROWS=R`` caps the tokens of one verify step, all requests together:
a width W is only captured, and only taken, for batches of up to R // W requests. With
R=16 and W=8 one or two chats draft 8 wide, four chats 4 wide and eight chats 2 wide, on
the graph memory that 8 requests of 2 tokens need. Without it a server for 8 requests
keeps room for 64 tokens a step, which the KV hot cache then lacks.

``SGLANG_SPEC_LOOKUP_MTP_STEPS=M`` lets the MTP layer draft M tokens, one after the other,
when there is nothing to copy and at most ``SGLANG_SPEC_LOOKUP_MTP_CHATS`` (1) requests run.
A row costs time whether its draft is right or not, so the layer drafts one token while fewer
than ``SGLANG_SPEC_LOOKUP_MTP_MIN_ACCEPT_RATE`` (0.7) of its recent drafts were right. The idea
of weighing the chance of a draft against the price of its row is 404 Engine's.
"""

from __future__ import annotations

import bisect
import logging
import os
from collections import deque
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

logger = logging.getLogger(__name__)

# tokens that must agree, d1 included, for a step of MID_WIDTH / of WIDE_WIDTH or a narrower full width
MIN_MATCH, MIN_MATCH_WIDE = (int(x) for x in os.environ.get("SGLANG_SPEC_LOOKUP_MIN_MATCH", "5,9").split(","))
MAX_MATCH = 12  # longer agreement does not rank higher; a step wider than WIDE_WIDTH asks for it
MID_WIDTH, WIDE_WIDTH = 4, 8
RATE_WEIGHT = 1 / 12  # of the newest draft in the MTP layer's accept rate
RATE_START = 0.8  # of a new request


def lookup_width() -> int:
    """Tokens a wide verify step checks per request; 0: lookup drafting is off."""
    return int(os.environ.get("SGLANG_SPEC_LOOKUP_WIDTH", "0"))


def lookup_rows() -> int:
    """Most tokens a verify step may check, all requests together; 0: no cap."""
    return envs.SGLANG_SPEC_LOOKUP_ROWS.get() if lookup_width() else 0


def cap_capture_bs(capture_bs: list[int], width: Optional[int]) -> list[int]:
    """The batch sizes a graph of ``width`` tokens a request is captured for."""
    rows = lookup_rows()
    if not rows or not width or width <= 2:
        return capture_bs
    return [bs for bs in capture_bs if bs * width <= rows] or capture_bs[:1]


def mtp_steps() -> int:
    """Tokens the MTP layer drafts when nothing can be copied; 1 is the d1 every step has."""
    m = envs.SGLANG_SPEC_LOOKUP_MTP_STEPS.get() if lookup_width() else 1
    return max(1, min(m, lookup_width() - 1)) if m > 1 else 1


def mtp_chats() -> int:
    return envs.SGLANG_SPEC_LOOKUP_MTP_CHATS.get()


def widths() -> list[int]:
    w = lookup_width()
    tiers = {2, w} | {tier for tier in (MID_WIDTH, WIDE_WIDTH) if w > tier + 1}
    return sorted(tiers | ({mtp_steps() + 1} if mtp_steps() > 1 else set()))


@cache_once
def _module():
    return load_jit(
        "lookup_step",
        cuda_files=["speculative/lookup_step.cuh"],
        cuda_wrappers=[("run", "lookup_step_run")],
    )


def _text_only(tokens: torch.Tensor) -> torch.Tensor:
    """``tokens`` as int32 with 0 for images and videos. Their placeholders are 62-bit
    hashes outside the vocabulary: they neither fit the history nor can be drafted."""
    return tokens.masked_fill(tokens >= MM_PAD_SHIFT_VALUE, 0).to(torch.int32)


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
        self.accept_rate: dict[str, float] = {}  # of the MTP layer's recent drafts, by request
        self.count = dict.fromkeys([1, *widths()], 0)
        self.chain = False  # this step's drafts come from the MTP layer, not from the text
        self.chains = 0

    # -- history ---------------------------------------------------------------
    def on_prefill(self, batch, next_token_ids: torch.Tensor) -> None:
        offset = 0
        slots = batch.req_pool_indices_cpu.tolist()
        for i, req in enumerate(batch.reqs):
            slot, start, n = slots[i], int(batch.prefix_lens[i]), int(batch.extend_lens[i])
            if start and self.have.get(slot) != (req.rid, start):
                ids = (list(req.origin_input_ids) + list(req.output_ids))[:start]
                self.hist[slot, : len(ids)] = _text_only(torch.tensor(ids)).to(self.hist.device)
            self.hist[slot, start : start + n] = _text_only(batch.input_ids[offset : offset + n])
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
        # d1 alone is the MTP layer's in a step of 2, all drafts in a chain; copied steps say nothing
        num_drafts = width - 1 if self.chain or width <= 2 else 0
        self.pending.append((event, host, [r.rid for r in batch.reqs], num_drafts))

    def _arrive(self) -> None:
        while self.pending and self.pending[0][0].query():
            _, host, rids, num_drafts = self.pending.popleft()
            got = host.tolist()
            self.match = {rid: n & 255 for rid, n in zip(rids, got)}
            self.accept_rate = {
                rid: self._new_rate(self.accept_rate.get(rid, RATE_START), (n >> 8) - 1, num_drafts)
                for rid, n in zip(rids, got)
            }

    @staticmethod
    def _new_rate(rate: float, num_correct_drafts: int, num_drafts: int) -> float:
        for i in range(min(num_correct_drafts + 1, num_drafts)):  # up to the first wrong one
            rate += RATE_WEIGHT * ((i < num_correct_drafts) - rate)
        return rate

    def choose(self, batch, gated: bool = False, widest: Optional[int] = None) -> int:
        """Width of this step: the one at least half of the requests want, up to ``widest``; 1 if ``gated``.
        Sets ``chain`` when the MTP layer is to draft all of it."""
        self._arrive()
        want = sorted(self._want(self.match.get(r.rid, 0)) for r in batch.reqs)
        width = want[len(want) // 2] if len(want) % 2 else want[len(want) // 2 - 1]
        if widest is not None and width > widest:
            width = widest
        steps = mtp_steps()
        chain = width == 2 and 1 < steps and len(batch.reqs) <= mtp_chats() and (widest is None or steps < widest)
        if chain:
            rate = sum(self.accept_rate.get(r.rid, RATE_START) for r in batch.reqs) / len(batch.reqs)
            chain = rate >= envs.SGLANG_SPEC_LOOKUP_MTP_MIN_ACCEPT_RATE.get()
        if chain:
            width = steps + 1
        width, self.chain = (1, False) if gated else self._agree(width, chain)
        self.count[width] += 1
        self.chains += self.chain
        if sum(self.count.values()) % 1000 == 0:
            logger.info("Lookup drafting, steps by width: %s, of these %d by the MTP layer alone, overruled by rank 0: %d",
                        self.count, self.chains, self.disagreed)
        return width

    def _agree(self, width: int, chain: bool) -> tuple[int, bool]:
        """Rank 0's choice. Ranks running different widths, or of which only one runs the
        MTP layer, would hang in the next collective."""
        if self.tp_group is None:
            return width, chain
        box = torch.tensor([width, int(chain)], dtype=torch.int32)
        torch.distributed.broadcast(box, src=self.tp_group.ranks[0], group=self.tp_group.cpu_group)
        got = int(box[0]), bool(box[1])
        self.disagreed += got != (width, chain)
        return got

    def _want(self, match: int) -> int:
        if match < MIN_MATCH:
            return 2
        w = lookup_width()
        if match < MIN_MATCH_WIDE and w > MID_WIDTH + 1:
            return MID_WIDTH
        return WIDE_WIDTH if match < MAX_MATCH and w > WIDE_WIDTH + 1 else w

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

    def widest(self, batch_size: int) -> int:
        """The widest step that has a graph for this batch under SGLANG_SPEC_LOOKUP_ROWS."""
        tiers = widths()
        if not lookup_rows():
            return tiers[-1]
        for width in reversed(tiers[1:]):
            graphs = cap_capture_bs(self._bs or [batch_size], width)
            if any(batch_size <= bs and bs * width <= lookup_rows() for bs in graphs):
                return width
        return tiers[0]

    def cuda_graph_bs_for_step(self, step: int):
        if self._bs is None or self.max_running <= 0:
            return self._bs
        return [b for b in self._bs if self.gated(b) == (step == 0)]

    def get_steps_for_batch(self, batch_size: int) -> int:
        return 0 if self.gated(batch_size) else 1

    def on_verify_complete(self, num_correct_drafts_per_req, batch_size):
        return None
