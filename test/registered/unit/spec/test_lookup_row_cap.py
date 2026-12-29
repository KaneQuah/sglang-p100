"""SGLANG_SPEC_LOOKUP_ROWS: one server for many requests drafts wide while few are running,
without keeping graph memory for the widest step at the largest batch."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative.lookup_drafter import (
    LookupDrafter,
    LookupPolicy,
    cap_capture_bs,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

BS = [1, 2, 4, 8]


def _env(width, rows=None):
    env = {"SGLANG_SPEC_LOOKUP_WIDTH": str(width)}
    if rows is not None:
        env["SGLANG_SPEC_LOOKUP_ROWS"] = str(rows)
    return mock.patch.dict(os.environ, env)


def _policy(bs=BS):
    p = LookupPolicy()
    p.set_cuda_graph_bs(bs)
    return p


class TestLookupRowCap(CustomTestCase):
    def test_graphs_stay_within_the_rows(self):
        with _env(8, 16):
            self.assertEqual(cap_capture_bs(BS, 8), [1, 2])
            self.assertEqual(cap_capture_bs(BS, 4), [1, 2, 4])
            self.assertEqual(cap_capture_bs(BS, 2), BS)
            self.assertEqual(cap_capture_bs(BS, None), BS)  # a runner without drafts

    def test_off_by_default(self):
        with _env(8):
            self.assertEqual(cap_capture_bs(BS, 8), BS)
            self.assertEqual([_policy().widest(b) for b in BS], [8, 8, 8, 8])
        with mock.patch.dict(os.environ, {"SGLANG_SPEC_LOOKUP_ROWS": "16"}):
            os.environ.pop("SGLANG_SPEC_LOOKUP_WIDTH", None)  # rows alone change nothing
            self.assertEqual(cap_capture_bs(BS, 8), BS)

    def test_widest_step_has_a_graph(self):
        with _env(8, 16):
            self.assertEqual([_policy().widest(b) for b in range(1, 9)], [8, 8, 4, 4, 2, 2, 2, 2])
            # 3 requests are padded to 8 here, and 8 requests of 4 tokens have no graph
            self.assertEqual(_policy([1, 2, 8]).widest(3), 2)
        with _env(8, 32):
            self.assertEqual([_policy().widest(b) for b in BS], [8, 8, 8, 4])

    def test_choose_takes_the_cap(self):
        with _env(8, 16):
            d, p = LookupDrafter(8, 64, 8, "cpu"), _policy()
            for n, want in ((1, 8), (2, 8), (3, 4), (4, 4), (5, 2), (8, 2)):
                batch = SimpleNamespace(reqs=[SimpleNamespace(rid=str(i)) for i in range(n)])
                d.match = {r.rid: 12 for r in batch.reqs}
                self.assertEqual(d.choose(batch, widest=p.widest(n)), want, n)
                d.match = {}  # nothing to copy: the MTP token only
                self.assertEqual(d.choose(batch, widest=p.widest(n)), 2, n)

    def test_sixteen_wide_asks_for_a_long_match(self):
        with _env(16, 16):
            d, p = LookupDrafter(8, 64, 16, "cpu"), _policy()
            self.assertEqual(p.candidate_steps, [1, 3, 7])
            for n, match, want in (
                (1, 4, 2), (1, 5, 4), (1, 9, 8), (1, 11, 8), (1, 12, 16),
                (2, 12, 8), (4, 12, 4), (8, 12, 2),
            ):  # fmt: skip
                batch = SimpleNamespace(reqs=[SimpleNamespace(rid=str(i)) for i in range(n)])
                d.match = {r.rid: match for r in batch.reqs}
                self.assertEqual(d.choose(batch, widest=p.widest(n)), want, (n, match))

    def test_mtp_layer_drafts_when_nothing_repeats(self):
        extra = {"SGLANG_SPEC_LOOKUP_MTP_STEPS": "3"}
        with _env(8, 16), mock.patch.dict(os.environ, extra):
            d, p = LookupDrafter(8, 64, 8, "cpu"), _policy()
            self.assertEqual(p.candidate_steps, [1, 3])
            # chats running, match length -> width, drafted by the MTP layer
            for n, match, want in (
                (1, 0, (4, True)), (1, 6, (4, False)), (1, 12, (8, False)),
                (2, 0, (2, False)), (4, 12, (4, False)), (8, 12, (2, False)),
            ):  # fmt: skip
                batch = SimpleNamespace(reqs=[SimpleNamespace(rid=str(i)) for i in range(n)])
                d.match = {r.rid: match for r in batch.reqs}
                got = d.choose(batch, widest=p.widest(n))
                self.assertEqual((got, d.chain), want, (n, match))
            self.assertEqual((d.choose(batch, gated=True), d.chain), (1, False))

    def test_mtp_layer_drafts_one_token_while_it_is_often_wrong(self):
        batch = SimpleNamespace(reqs=[SimpleNamespace(rid="a")])
        arrived = SimpleNamespace(query=lambda: True)

        def step(d, num_accept_tokens):
            """One step whose verify gave ``num_accept_tokens``; the next one's width."""
            num_drafts = 3 if d.chain else 1
            got = min(num_accept_tokens, num_drafts + 1)
            d.pending.append((arrived, torch.tensor([3 | got << 8]), ["a"], num_drafts))
            return d.choose(batch)

        extra = {"SGLANG_SPEC_LOOKUP_MTP_STEPS": "3"}
        with _env(8), mock.patch.dict(os.environ, extra):
            d = LookupDrafter(8, 64, 8, "cpu")
            self.assertEqual(d.choose(batch), 4)
            self.assertEqual([step(d, 4) for _ in range(5)], [4] * 5)
            self.assertEqual(d.match, {"a": 3})
            self.assertEqual([step(d, 1) for _ in range(8)][-1], 2)
            self.assertFalse(d.chain)
            self.assertEqual([step(d, 2) for _ in range(12)][-1], 4)
            rate = d.accept_rate["a"]
            d.pending.append((arrived, torch.tensor([12 | 1 << 8]), ["a"], 0))  # copied drafts
            self.assertEqual(d.choose(batch), 8)
            self.assertEqual(d.accept_rate["a"], rate)
            with mock.patch.dict(os.environ, {"SGLANG_SPEC_LOOKUP_MTP_MIN_ACCEPT_RATE": "0"}):
                d.match, d.accept_rate = {}, {"a": 0.0}
                self.assertEqual(d.choose(batch), 4)

    def test_a_depth_of_its_own_gets_a_state(self):
        with _env(8), mock.patch.dict(os.environ, {"SGLANG_SPEC_LOOKUP_MTP_STEPS": "2"}):
            self.assertEqual(LookupPolicy().candidate_steps, [1, 2, 3])
        with _env(8):
            self.assertEqual(LookupPolicy().candidate_steps, [1, 3])


if __name__ == "__main__":
    unittest.main()
