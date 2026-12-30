"""Which models the VRAM cache in front of K/V in system RAM (pascal/kv_hot.py) serves."""

import unittest
from types import SimpleNamespace

from sglang.srt.pascal import kv_hot
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def config(heads, kv_heads, head_dim=256):
    return SimpleNamespace(
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim
    )


class TestKvHotHeads(CustomTestCase):
    def test_models(self):
        self.assertTrue(kv_hot.covers(config(16, 2)))  # Qwen4 35B
        self.assertTrue(kv_hot.covers(config(24, 2)))  # Qwen3.8 Flash Next
        self.assertFalse(kv_hot.covers(config(24, 4)))  # 6 heads a KV head
        self.assertFalse(kv_hot.covers(config(25, 2)))
        self.assertFalse(kv_hot.covers(config(32, 2, head_dim=128)))
        self.assertFalse(kv_hot.covers(SimpleNamespace()))

    def test_passes_reach_every_head(self):
        for heads in range(8, 17):
            passes = kv_hot.head_passes(heads)
            self.assertEqual(len(passes), 1 if heads == 8 else 2)
            self.assertEqual({p.stop - p.start for p in passes}, {8})
            reached = {h for p in passes for h in range(p.start, p.stop)}
            self.assertEqual(reached, set(range(heads)))


if __name__ == "__main__":
    unittest.main()
