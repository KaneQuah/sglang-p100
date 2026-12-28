"""Long prompts skip the fp16-pair Q8_0 kernel when the weight rows are not 16-byte aligned."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import q8_gemm_half
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestQ8GemmHalfRowAlignment(CustomTestCase):
    def test_kernel_choice(self):
        tokens, rows = 512, 4096
        # Gemma 4 26B A4B down_proj on one of two cards, and an aligned width.
        for cols, takes_half_kernel in ((1056, False), (1024, True)):
            with self.subTest(cols=cols):
                weight = torch.zeros(rows, cols // 32 * 34, dtype=torch.uint8)
                x = torch.zeros(tokens, cols, dtype=torch.float16)
                expanded = torch.zeros(rows, cols, dtype=torch.float16)
                out = torch.zeros(tokens, rows, dtype=torch.float16)
                with (
                    patch.object(q8_gemm_half, "supports", return_value=True),
                    patch.object(
                        q8_gemm_half, "q8_gemm_half", return_value=out
                    ) as half,
                    patch.object(_gguf_kernels, "dequantize", return_value=expanded),
                ):
                    result = _gguf_kernels.matmul(weight, x, _gguf_kernels.Q8_0R, rows)
                self.assertEqual(half.called, takes_half_kernel)
                self.assertEqual(result.shape, (tokens, rows))


if __name__ == "__main__":
    unittest.main()
