"""Lookup drafting on a TP group: each rank polls its own GPU event, so a match can
have arrived on one rank and not on another. All ranks must still run one width."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.speculative.lookup_drafter import LookupDrafter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# match length per step that has arrived on each rank
ARRIVED = {0: [12, 0, 6, 0], 1: [0, 12, 0, 0]}


def _rank(rank: int, path: str, out) -> None:
    os.environ["SGLANG_SPEC_LOOKUP_WIDTH"] = "8"
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    group = SimpleNamespace(world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD)
    d = LookupDrafter(2, 64, 8, "cpu", tp_group=group)
    batch = SimpleNamespace(reqs=[SimpleNamespace(rid="a")])
    got = []
    for n in ARRIVED[rank]:
        d.match = {"a": n}
        got.append(d.choose(batch))
    out[rank] = (got, d.disagreed)
    dist.destroy_process_group()


class TestLookupWidthTpSync(CustomTestCase):
    def test_every_rank_takes_rank_0_width(self):
        with tempfile.TemporaryDirectory() as tmp, mp.Manager() as manager:
            out = manager.dict()
            mp.spawn(_rank, args=(os.path.join(tmp, "init"), out), nprocs=2)
            self.assertEqual(out[0], ([8, 2, 4, 2], 0))
            self.assertEqual(out[1], ([8, 2, 4, 2], 3))

    def test_one_card_has_no_group(self):
        d = LookupDrafter(2, 64, 8, "cpu", tp_group=SimpleNamespace(world_size=1))
        self.assertIsNone(d.tp_group)


if __name__ == "__main__":
    unittest.main()
