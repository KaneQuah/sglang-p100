"""SGLANG_SPEC_LOOKUP_MID=0: lookup drafting without the width-4 step, and the VRAM that leaves for the KV hot cache."""

import os
import unittest
from unittest import mock

from sglang.srt.pascal import kv_hot
from sglang.srt.speculative import lookup_drafter as ld
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def env(width, mid=None):
    e = {"SGLANG_SPEC_LOOKUP_WIDTH": str(width), "SGLANG_PASCAL_KV_HOT_SPARE_MB": "850"}
    return mock.patch.dict(os.environ, e | ({} if mid is None else {"SGLANG_SPEC_LOOKUP_MID": mid}))


class TestLookupMidTier(CustomTestCase):
    def _wants(self, width, mid=None):
        with env(width, mid):
            d = ld.LookupDrafter(1, 64, width, "cpu")
            return ld.widths(), ld.LookupPolicy().candidate_steps, [d._want(m) for m in (0, 4, 5, 8, 9, 12)]

    def test_default_keeps_three_widths(self):
        self.assertEqual(self._wants(8), ([2, 4, 8], [1, 3], [2, 2, 4, 4, 8, 8]))

    def test_without_the_mid_tier(self):
        self.assertEqual(self._wants(8, "0"), ([2, 8], [1], [2, 2, 2, 2, 8, 8]))

    def test_narrow_lookup_is_unchanged(self):
        for mid in (None, "0"):
            self.assertEqual(self._wants(4, mid), ([2, 4], [1], [2, 2, 4, 4, 4, 4]))

    def test_freed_graphs_go_to_the_hot_cache(self):
        # Flash-Next on two T10s, spare 850: 1.74 GiB free at the fit
        def lines(width, rows, mid=None):
            with env(width, mid):
                return kv_hot.plan(1782 * MIB, 4096, 65536, 13, kv_hot.line_bytes(1, 256),
                                   graphs=kv_hot.graphs_bytes(rows))[1]

        self.assertEqual(lines(8, 16), kv_hot.WAYS)
        self.assertGreater(lines(8, 16, "0"), 7000)
        self.assertEqual(lines(0, 4), lines(0, 4, "0"))


if __name__ == "__main__":
    unittest.main()
