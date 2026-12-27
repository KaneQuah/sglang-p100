"""ExpertSlots (host-RAM experts kept in VRAM slots) on CPU, with the two CUDA
kernels replaced by their documented contracts."""

import ctypes
import unittest
from unittest.mock import patch

import torch

from sglang.srt.pascal.host_experts import ExpertSlots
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
):
    step += 1
    needed = [e for e in topk.tolist() if e >= 0]
    for e in needed:
        if expert_slot[e] >= 0:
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
        src[count], dst[count] = e, victim
        count += 1
    for i, e in enumerate(topk.tolist()):
        run_ids[i] = expert_slot[e] if e >= 0 else 0
        run_w[i] = topk_weights[i] if e >= 0 else 0.0


def _gather(hosts, gpus, row_bytes, src, dst, count):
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

    def _step(self, ids):
        ids = torch.tensor(ids)
        weights = torch.rand(ids.shape)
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

    def test_only_batches_that_fit_use_the_slots(self):
        self.assertTrue(self.slots.holds(torch.zeros(2, TOP_K)))
        self.assertFalse(self.slots.holds(torch.zeros(3, TOP_K)))


if __name__ == "__main__":
    unittest.main()
