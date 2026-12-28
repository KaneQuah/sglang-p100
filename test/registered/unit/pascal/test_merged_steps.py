"""Which kernel runs NemoChonk's routed experts, by prompt length and by where the experts are."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import gguf_l8_relu2_moe, gguf_relu2_moe_prefill
from sglang.srt.pascal import merged_steps
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRelu2Experts(CustomTestCase):
    def path(self, tokens: int, in_host_memory: bool, enabled: bool = True):
        x = torch.zeros(tokens, 256, device="cpu")
        with (
            patch.object(merged_steps, "enabled", return_value=enabled),
            patch.object(gguf_l8_relu2_moe, "supports", return_value=True),
            patch.object(
                gguf_l8_relu2_moe, "gguf_l8_relu2_moe", return_value="per route"
            ),
            patch.object(
                gguf_relu2_moe_prefill, "gguf_relu2_moe_prefill", return_value="grouped"
            ),
        ):
            return merged_steps.relu2_experts(
                x, *[None] * 4, 18, 22, 100.0, None, in_host_memory=in_host_memory
            )

    def test_experts_in_vram_are_grouped_for_long_prompts(self):
        self.assertEqual(self.path(1, False), "per route")
        self.assertEqual(self.path(128, False), "per route")
        self.assertEqual(self.path(129, False), "grouped")
        self.assertEqual(self.path(4096, False), "grouped")

    def test_experts_in_ram_are_read_once_per_batch(self):
        self.assertEqual(self.path(64, True), "per route")
        self.assertIsNone(self.path(65, True))
        self.assertIsNone(self.path(4096, True))

    def test_separate_operations_run_otherwise(self):
        self.assertIsNone(self.path(0, False))
        self.assertIsNone(self.path(8, False, enabled=False))


if __name__ == "__main__":
    unittest.main()
