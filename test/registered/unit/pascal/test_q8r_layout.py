"""Q8_0 weights in the Pascal layout: aligned rows, and lookups in a repacked embedding."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType

from sglang.srt.layers.quantization import gguf as gguf_quant
from sglang.srt.pascal import gguf as pascal_gguf
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as kernels
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _q8_0(rows, cols):
    dense = np.random.default_rng(5).standard_normal((rows, cols), dtype=np.float32)
    packed = gguf.quants.quantize(dense, GGMLQuantizationType.Q8_0)
    expected = gguf.quants.dequantize(packed, GGMLQuantizationType.Q8_0)
    return torch.from_numpy(packed), torch.from_numpy(expected)


def _decode(rows, cols):
    values = rows[:, :cols].contiguous().view(torch.int8).float()
    scales = rows[:, cols : cols + cols // 16].contiguous().view(torch.float16)
    return values * scales.float().repeat_interleave(32, 1)


class TestQ8RLayout(CustomTestCase):
    def test_linear_rows_are_16_byte_aligned(self):
        for cols, row_bytes in ((1056, 1136), (2816, 2992), (2048, 2176)):
            with self.subTest(cols=cols):
                packed, expected = _q8_0(3, cols)
                layer = torch.nn.Module()
                layer.qweight = torch.nn.Parameter(packed, requires_grad=False)
                layer.qweight_type = SimpleNamespace(weight_type=kernels.Q8_0)
                pascal_gguf.repack_linear_weights(layer)
                self.assertEqual(layer.qweight_type.weight_type, kernels.Q8_0R)
                self.assertEqual(layer.qweight.shape, (3, row_bytes))
                torch.testing.assert_close(_decode(layer.qweight.data, cols), expected)

    def test_embedding_lookup(self):
        cols = 64
        packed, expected = _q8_0(8, cols)
        table = kernels.repack_q8_0(packed)
        ids = torch.tensor([[5, 0], [2, 5]])

        def dequantize(rows, qtype, m, n, dtype):
            self.assertEqual(qtype, kernels.Q8_0R)
            return _decode(rows, cols).to(dtype).view(m, n)

        with patch.object(gguf_quant, "ggml_dequantize", dequantize, create=True):
            out = gguf_quant.apply_gguf_embedding(
                ids, table, kernels.Q8_0R, cols, dtype=torch.float32
            )
        torch.testing.assert_close(out, expected[ids])


if __name__ == "__main__":
    unittest.main()
