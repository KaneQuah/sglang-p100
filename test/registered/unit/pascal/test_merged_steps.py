"""Which kernel runs NemoChonk's routed experts, by prompt length and by where the experts are."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention import gdp_step_pascal
from sglang.kernels.ops.moe import gguf_l8_relu2_moe, gguf_relu2_moe_prefill
from sglang.srt.configs.nemochonk import NemoChonkConfig, NemoChonkLayout
from sglang.srt.environ import envs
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


class TestGdpStep(CustomTestCase):
    """The recurrent layers' decode step: which passes take the merged kernel, and what it is given."""

    def run_step(self, decode: bool = True, enabled: bool = True, conv=None):
        heads, slots = 2, 4
        weights = SimpleNamespace(
            conv1d=SimpleNamespace(weight=torch.ones(704 * heads, 1, 4).half()),
            A_log=torch.ones(heads),
            dt_bias=torch.ones(heads),
            norm=SimpleNamespace(weight=torch.ones(64 * heads).half(), eps=1e-5),
            attn=SimpleNamespace(layer_id=3),
        )
        if conv is None:
            conv = torch.zeros(slots, 704 * heads, 3, dtype=torch.float16)
        cache = SimpleNamespace(
            conv=[conv], temporal=torch.zeros(slots, heads, 64, 128)
        )
        linear = MagicMock(num_householder=3)
        linear.state_layer_cache.return_value = cache
        linear.forward_metadata.mamba_cache_indices = torch.tensor([2, 0, 1])
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: decode, is_target_verify=lambda: False))
        with (
            patch.object(merged_steps, "enabled", return_value=enabled),
            patch.object(gdp_step_pascal, "gdp_step", return_value="merged") as kernel,
            patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=SimpleNamespace(linear_attn_backend=linear),
            ),
        ):
            x = torch.zeros(2, 772 * heads, dtype=torch.float16)
            out = merged_steps.gdp_step(weights, x, batch)
        return out, kernel, linear

    def test_decode_runs_merged_and_tracks_the_states(self):
        out, kernel, linear = self.run_step()
        self.assertEqual(out, "merged")
        _, _, conv_weight, *_, slots, norm_weight, eps = kernel.call_args.args
        self.assertEqual(conv_weight.shape, (1408, 4))
        self.assertEqual({conv_weight.dtype, norm_weight.dtype}, {torch.float32})
        self.assertEqual((slots.tolist(), slots.dtype), ([2, 0], torch.int32))
        linear.track_mamba_state_decode.assert_called_once()

    def test_conv_windows_have_the_type_the_kernel_reads(self):
        config = NemoChonkConfig()
        with (
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=2),
            ),
            patch("sglang.srt.pascal.is_pascal", return_value=True),
        ):
            dtype = NemoChonkLayout(config).mamba2_cache_params.dtype
            self.assertEqual(dtype.conv, torch.float16)
            with envs.SGLANG_MAMBA_CONV_DTYPE.override("bfloat16"):
                dtype = NemoChonkLayout(config).mamba2_cache_params.dtype
            self.assertEqual(dtype.conv, torch.bfloat16)

    def test_other_passes_run_the_separate_steps(self):
        self.assertIsNone(self.run_step(decode=False)[0])
        self.assertIsNone(self.run_step(enabled=False)[0])

    def test_other_state_layouts_run_the_separate_steps(self):
        turned = torch.zeros(4, 3, 1408, dtype=torch.float16).transpose(1, 2)
        out, kernel, linear = self.run_step(conv=turned)
        self.assertIsNone(out)
        kernel.assert_not_called()
        linear.track_mamba_state_decode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
