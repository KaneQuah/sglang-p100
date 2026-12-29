"""Q6_K matrices of more than 2,048 columns are rearranged at load and go to the wide mat-vec."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import gguf_kq_wide_mv as wide
from sglang.srt.pascal import gguf as pascal_gguf
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as kernels
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _rows(rows, cols):
    return torch.randint(0, 256, (rows, cols // 256 * 210), dtype=torch.uint8)


def _file_rows(w):
    """Q6R rows back in the file's order."""
    n, sb = w.shape[0], w.shape[1] // 210
    parts = w[:, : 192 * sb], w[:, 192 * sb : 208 * sb], w[:, 208 * sb : 210 * sb]
    return torch.cat([p.reshape(n, sb, -1) for p in parts], dim=-1).reshape(n, -1)


class TestWideQ6KRows(CustomTestCase):
    def test_layout(self):
        for cols, width in ((5120, 4208), (8704, 7152), (6144, 5040)):
            with self.subTest(cols=cols):
                packed = _rows(3, cols)
                out, kind = pascal_gguf.repack_matrix(
                    packed.clone(), kernels.Q6_K, wide=True
                )
                self.assertEqual(kind, kernels.Q6R_DENSE)
                self.assertEqual(out.shape, (3, width))
                sb = cols // 256
                blocks = packed.view(3, sb, 210)
                self.assertTrue(torch.equal(out[:, 192:384], blocks[:, 1, :192]))
                self.assertTrue(
                    torch.equal(
                        out[:, 208 * sb : 210 * sb],
                        blocks[..., 208:].reshape(3, -1),
                    )
                )
                self.assertTrue(torch.equal(_file_rows(out), packed))

    def test_fp32_models_keep_the_file_layout(self):
        packed = _rows(3, 5120)
        out, kind = pascal_gguf.repack_matrix(packed, kernels.Q6_K)
        self.assertEqual(kind, kernels.Q6_K)
        self.assertIs(out, packed)

    def test_layers(self):
        packed = _rows(6, 5120)
        plain = torch.nn.Module()
        plain.qweight = torch.nn.Parameter(packed.clone(), requires_grad=False)
        plain.qweight_type = SimpleNamespace(weight_type=kernels.Q6_K)
        merged = torch.nn.Module()
        merged.qweight = torch.nn.Parameter(packed.clone(), requires_grad=False)
        merged.qweight.shard_id = [0, 1]
        merged.qweight.shard_offset_map = {0: (0, 2, 4200), 1: (2, 6, 4200)}
        merged.qweight_type = SimpleNamespace(
            weight_type=kernels.Q6_K,
            shard_weight_type={0: kernels.Q6_K, 1: kernels.Q6_K},
        )
        for layer in (plain, merged):
            pascal_gguf.repack_linear_weights(layer, wide=True)
            self.assertTrue(torch.equal(_file_rows(layer.qweight.data), packed))
        self.assertEqual(plain.qweight_type.weight_type, kernels.Q6R_DENSE)
        self.assertEqual(
            merged.qweight.shard_offset_map, {0: (0, 2, 4208), 1: (2, 6, 4208)}
        )
        self.assertEqual(
            set(merged.qweight_type.shard_weight_type.values()), {kernels.Q6R_DENSE}
        )

    def test_kernel_choice(self):
        cols, rows = 5120, 4
        q6r = wide.q6r_rows(_rows(rows, cols))
        q5k = torch.zeros(rows, cols // 256 * 176, dtype=torch.uint8)
        for weight, kind, tokens, taken in (
            (q6r, kernels.Q6R_DENSE, 1, True),
            (q6r, kernels.Q6R_DENSE, 16, True),
            (q6r, kernels.Q6R_DENSE, 17, False),
            (q5k, kernels.Q5_K, 4, True),
        ):
            with self.subTest(kind=kind, tokens=tokens):
                out = torch.zeros(tokens, rows, dtype=torch.float16)
                dense = torch.zeros(rows, cols, dtype=torch.float16)
                with (
                    patch.object(wide, "gguf_kq_wide_mv", return_value=out) as mv,
                    patch.object(kernels, "dequantize", return_value=dense),
                ):
                    x = torch.zeros(tokens, cols, dtype=torch.float16)
                    y = kernels.matmul(weight, x, kind, rows)
                self.assertEqual(mv.called, taken)
                self.assertEqual(y.shape, (tokens, rows))


if __name__ == "__main__":
    unittest.main()
