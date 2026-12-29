"""ExpertSlots (host-RAM experts kept in VRAM slots) on CPU, with the two CUDA
kernels replaced by their documented contracts."""

import ctypes
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.pascal.expert_plan import choose
from sglang.srt.pascal.host_experts import ExpertSlots, plan_pieces
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

KERNELS = "sglang.kernels.ops.moe.paged_experts"
EXPERTS, SLOTS, TOP_K = 16, 6, 3


def _decide(
    topk,
    topk_weights,
    step,
    slot_expert,
    expert_slot,
    slot_lastuse,
    src,
    dst,
    count,
    run_ids,
    run_w,
    expert_row=None,
):
    step += 1
    needed = [e for e in topk.tolist() if e >= 0]
    for e in needed:
        if expert_slot[e] >= 0 and slot_lastuse[expert_slot[e]] != 2**31 - 1:
            slot_lastuse[expert_slot[e]] = step
    count.zero_()
    for e in needed:
        if expert_slot[e] >= 0:
            continue
        free = [s for s in range(len(slot_expert)) if slot_lastuse[s] != step]
        victim = min(free, key=lambda s: (int(slot_lastuse[s]), s))
        if slot_expert[victim] >= 0:
            expert_slot[slot_expert[victim]] = -1
        slot_expert[victim], expert_slot[e] = e, victim
        slot_lastuse[victim] = step
        src[count] = e if expert_row is None else expert_row[e]
        dst[count] = victim
        count += 1
    for i, e in enumerate(topk.tolist()):
        run_ids[i] = expert_slot[e] if e >= 0 else 0
        run_w[i] = topk_weights[i] if e >= 0 else 0.0


def _gather(hosts, gpus, row_bytes, src, dst, count, blocks):
    for host, gpu, size in zip(hosts.tolist(), gpus.tolist(), row_bytes.tolist()):
        for i in range(int(count)):
            ctypes.memmove(gpu + int(dst[i]) * size, host + int(src[i]) * size, size)


class TestExpertSlots(CustomTestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.up = torch.randint(
            0, 256, (EXPERTS, 4, 32), dtype=torch.uint8, generator=generator
        )
        self.down = torch.randint(
            0, 256, (EXPERTS, 2, 48), dtype=torch.uint8, generator=generator
        )
        self.slots = ExpertSlots([self.up, self.down], SLOTS)
        for name, fake in (("decide", _decide), ("gather", _gather)):
            patcher = patch(f"{KERNELS}.paged_experts_{name}", fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _step(self, ids, begin=False):
        ids = torch.tensor(ids)
        weights = torch.rand(ids.shape)
        if begin:
            self.slots.begin(weights, ids)
        up, down, slot_weights, slot_ids = self.slots.resident(weights, ids)
        routed = ids >= 0
        torch.testing.assert_close(up[slot_ids[routed]], self.up[ids[routed]])
        torch.testing.assert_close(down[slot_ids[routed]], self.down[ids[routed]])
        torch.testing.assert_close(slot_weights, weights * routed)
        return int(self.slots._count)

    def test_slot_ids_name_copies_of_the_routed_experts(self):
        self.assertEqual(self._step([[3, 9, 1]]), 3)
        self.assertEqual(self._step([[1, 3, 5]]), 1)
        # Two tokens sharing an expert, and a route of another rank
        self.assertEqual(self._step([[7, 5, -1], [7, 1, 8]]), 2)
        for seed in range(20):
            order = torch.randperm(
                EXPERTS, generator=torch.Generator().manual_seed(seed)
            )
            self._step([order[:TOP_K].tolist()])

    def test_copies_begun_early_serve_the_same_routes(self):
        self.assertEqual(self._step([[3, 9, 1]], begin=True), 3)
        self.assertEqual(int(self.slots._step), 1)
        # Begun for other routes, or for a batch too large for the slots
        self.slots.begin(torch.rand(1, TOP_K), torch.tensor([[4, 5, 6]]))
        self.assertEqual(self._step([[7, 8, 1]]), 2)
        self.slots.begin(torch.rand(3, TOP_K), torch.zeros(3, TOP_K))
        self.assertIsNone(self.slots._begun)

    def test_only_batches_that_fit_use_the_slots(self):
        self.assertTrue(self.slots.holds(torch.zeros(2, TOP_K)))
        self.assertFalse(self.slots.holds(torch.zeros(3, TOP_K)))

    def test_a_long_prompt_runs_in_pieces_and_leaves_its_popular_experts(self):
        self._step([[3, 9, 1]])
        generator = torch.Generator().manual_seed(1)
        # 2 and 11 are the most used of the experts that have no slot yet.
        ids = torch.randint(-1, EXPERTS, (40, TOP_K), generator=generator)
        ids[:15, 0], ids[15:30, 0] = 2, 11
        weights = torch.rand(ids.shape)
        seen = []

        def run(up, down, slot_ids):
            # An expert's stand-in: a token adds its route's weight times row sums.
            routed = slot_ids >= 0
            rows = up.float().sum((1, 2)) + down.float().sum((1, 2)) * 3
            seen.append(slot_ids[routed].unique().numel())
            values = rows[slot_ids.clamp_min(0).long()] * routed
            return (values * weights).sum(1, keepdim=True)

        want = run(self.up, self.down, ids)
        seen.clear()
        got = self.slots.run_in_pieces(run, ids)
        torch.testing.assert_close(got, want)
        self.assertLessEqual(max(seen), SLOTS)
        held = set(self.slots._slot_expert.tolist())
        self.assertTrue({2, 11} <= held)
        # The state still names true copies, and short batches go on from it.
        self.assertEqual(self._step([[2, 11, -1]]), 0)
        self._step([[4, 5, 6]])
        self.assertEqual(self.slots.run_in_pieces(run, ids * 0 - 1).abs().sum(), 0)

    def test_a_failed_piece_leaves_no_wrong_expert_in_the_slots(self):
        self._step([[3, 9, 1]])

        def fail(up, down, slot_ids):
            raise MemoryError

        with self.assertRaises(MemoryError):
            self.slots.run_in_pieces(fail, torch.tensor([[2, 11, 5]]))
        self.assertEqual(self._step([[3, 9, 1]]), 3)
        self.assertEqual(self._step([[2, 11, 5]]), 3)

    def test_pieces_cover_each_missing_expert_once(self):
        counts = [0, 5, 1, 1, 9, 1, 2, 1, 0, 1]
        resident, pieces = plan_pieces(counts, [4, 0, -1, -1])
        self.assertEqual(resident, [(0, 4)])
        self.assertEqual([[e for _, e in piece] for piece in pieces][:1], [[2, 3]])
        copied = [e for piece in pieces for _, e in piece]
        self.assertEqual(sorted(copied), [1, 2, 3, 5, 6, 7, 9])
        self.assertTrue({1, 6} <= set(copied[-4:]))
        for index, piece in enumerate(pieces):
            self.assertTrue(
                {slot for slot, _ in piece} <= ({0, 1} if index % 2 == 0 else {2, 3})
            )


class TestExpertSlotsWithFixedExperts(TestExpertSlots):
    """The same with experts 2, 3 and 12 in VRAM for good and only the others in RAM."""

    FIXED = [2, 3, 12]

    def setUp(self):
        super().setUp()
        others = [e for e in range(EXPERTS) if e not in self.FIXED]
        tables = []
        for whole in (self.up, self.down):
            table = torch.zeros(
                (len(self.FIXED) + SLOTS, *whole.shape[1:]), dtype=torch.uint8
            )
            table[: len(self.FIXED)] = whole[self.FIXED]
            tables.append(table)
        # Referenced here: the slots keep addresses of the RAM tensors
        self.hosts = [self.up[others], self.down[others]]
        self.slots = ExpertSlots(self.hosts, SLOTS, fixed=self.FIXED, tables=tables)

    def test_slot_ids_name_copies_of_the_routed_experts(self):
        self.assertEqual(self._step([[3, 9, 1]]), 2)
        self.assertEqual(self._step([[2, 3, 12]]), 0)
        for seed in range(40):
            order = torch.randperm(
                EXPERTS, generator=torch.Generator().manual_seed(seed)
            )
            self._step([order[:TOP_K].tolist()])
        self.assertEqual(self.slots._slot_expert[:3].tolist(), self.FIXED)
        self.assertEqual(self._step([[2, 3, 12]]), 0)

    def test_copies_begun_early_serve_the_same_routes(self):
        self.assertEqual(self._step([[3, 9, 1]], begin=True), 2)
        self.assertEqual(self._step([[9, 1, 2]]), 0)

    def test_a_failed_piece_leaves_no_wrong_expert_in_the_slots(self):
        def fail(up, down, slot_ids):
            raise MemoryError

        self._step([[3, 9, 1]])
        with self.assertRaises(MemoryError):
            self.slots.run_in_pieces(fail, torch.tensor([[7, 11, 5]]))
        self.assertEqual(self._step([[3, 9, 1]]), 2)


class TestExpertPlan(CustomTestCase):
    def test_most_used_experts_per_byte_stay_in_vram(self):
        use = np.array([[9, 1, 5, 0], [8, 8, 0, 7]])
        # layer 4's experts are twice as large: 9 and 5 per byte beat its 8, 8 and 7
        plan = choose(use, {1: 100, 4: 200}, budget=800, slots=1)
        self.assertEqual(plan, {1: [0, 2], 4: [0]})
        with self.assertRaises(ValueError):
            choose(use, {1: 100, 4: 200}, budget=200, slots=1)


if __name__ == "__main__":
    unittest.main()
