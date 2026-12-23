"""The KV hot cache keeps a useful size when drafting graphs take the VRAM left for it (Pascal / T10)."""

import os
import unittest
from unittest import mock

from sglang.srt.pascal import kv_hot
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
LINE = kv_hot.line_bytes(1, 256)  # one KV head a card


class TestHotCacheFloor(CustomTestCase):
    def _lines(self, free_mib, spare_mib, rows):
        with mock.patch.dict(os.environ, {"SGLANG_PASCAL_KV_HOT_SPARE_MB": str(spare_mib)}):
            return kv_hot.plan(free_mib * MIB, 4096, 65536, 13, LINE, graphs=kv_hot.graphs_bytes(rows))[1]

    def test_lookup_server_keeps_a_cache(self):
        # Flash-Next on two T10s: 1.74 GiB free, graphs of 16 rows, spare 850: nothing is left over
        self.assertGreater(self._lines(1782, 850, 16), 14000)

    def test_mtp_server_is_unchanged(self):
        # 1.76 GiB free, graphs of 4 rows: got 16080 before the floor existed
        self.assertAlmostEqual(self._lines(1802, 850, 4), 16080, delta=600)

    def test_small_spare_has_no_floor(self):
        self.assertEqual(self._lines(650, 112, 16), kv_hot.WAYS)


if __name__ == "__main__":
    unittest.main()
