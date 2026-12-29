"""Q2_0 weights (Qwen3.8 Flash Next's down projections): gguf tables, layouts and kernel choice."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np
import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

from sglang.kernels.ops.moe import gguf_l8_silu_moe
from sglang.srt.layers.moe.fused_moe_triton.layer import (
    FusedMoE,
    _shard_gguf_expert_weight,
)
from sglang.srt.layers.quantization.gguf import GGUFUninitializedParameter
from sglang.srt.pascal import moe_gguf
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as kernels
from sglang.srt.utils.gguf_reader import FastGGUFReader
from sglang.srt.utils.gguf_types import Q2_0
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

IQ2_XXS, IQ3_S, IQ4_NL = 16, 21, 20


def _u8(*shape):
    return torch.zeros(shape, dtype=torch.uint8)


class TestQ2_0(CustomTestCase):
    def test_values(self):
        block = np.zeros((1, 18), dtype=np.uint8)
        block[0, :2] = np.array([0.5], dtype=np.float16).view(np.uint8)
        block[0, 2] = 0b11100100  # q = 0, 1, 2, 3
        qtype = gguf.GGMLQuantizationType(Q2_0)
        self.assertEqual(qtype.name, "Q2_0")
        out = gguf.quants.dequantize(block, qtype)
        self.assertEqual(out[0, :5].tolist(), [-0.5, 0.0, 0.5, 1.0, -0.5])

    def test_file(self):
        path = f"{self.enterContext(tempfile.TemporaryDirectory())}/q2.gguf"
        rows = np.random.default_rng(0).integers(0, 256, (6, 180), dtype=np.uint8)
        writer = gguf.GGUFWriter(path, "test")
        writer.add_tensor("w", rows, raw_dtype=gguf.GGMLQuantizationType(Q2_0))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        (tensor,) = FastGGUFReader(path).tensors
        self.assertEqual((tensor.tensor_type, tensor.shape.tolist()), (Q2_0, [640, 6]))
        self.assertTrue((np.asarray(tensor.data) == rows).all())

    def test_down_projection_is_split_between_blocks(self):
        rows = torch.randint(0, 256, (8, 180), dtype=torch.uint8)
        parts = [
            _shard_gguf_expert_weight(
                loaded_weight=rows,
                shard_id="w2",
                w2_weight_type=Q2_0,
                tp_size=2,
                tp_rank=r,
            )
            for r in range(2)
        ]
        self.assertTrue(torch.equal(torch.cat(parts, dim=1), rows))

    def test_experts_are_stacked_in_place(self):
        layer = SimpleNamespace(
            layer_id=0, moe_runner_config=SimpleNamespace(is_gated=True)
        )
        for shards in (("w1", "w3"), ("w2",)):
            blocks = {
                (e, s): torch.randint(0, 256, (6, 18), dtype=torch.uint8)
                for s in reversed(shards)
                for e in (2, 0, 1)
            }
            param = GGUFUninitializedParameter(requires_grad=False)
            with patch("sglang.srt.pascal.host_experts.is_host_layer", lambda _: True):
                for n, ((e, s), block) in enumerate(blocks.items()):
                    self.assertIsInstance(param, GGUFUninitializedParameter, n)
                    FusedMoE._stack_gguf_expert(layer, param, block, s, e, 3)
            want = torch.stack(
                [torch.cat([blocks[e, s] for s in shards]) for e in range(3)]
            )
            self.assertNotIsInstance(param, GGUFUninitializedParameter)
            self.assertTrue(torch.equal(param.data, want))

    def test_experts_of_640_and_320_have_kernels(self):
        for inter in (640, 320):
            for up, down in ((IQ2_XXS, Q2_0), (IQ3_S, Q2_0), (IQ3_S, IQ4_NL)):
                w1 = _u8(4, 2 * inter, 10 * moe_gguf._TYPES[up])
                w2 = _u8(4, 2560, inter * moe_gguf._DOWN_TYPES[down] // 256)
                x = torch.zeros(1, 2560, dtype=torch.float16)
                with self.subTest(inter=inter, up=up, down=down):
                    self.assertFalse(moe_gguf.moe_supported(x, w1, w2, up, down))
                    self.assertTrue(gguf_l8_silu_moe.supports(x, w1, w2, up, down))
                    self.assertTrue(moe_gguf.moe_pf_supported(x, w1, w2, up, down))

    def test_refused_shapes(self):
        x = torch.zeros(1, 2560, dtype=torch.float16)
        w1 = _u8(4, 2 * 352, 10 * 66)  # 352 is no whole number of 64-column blocks
        w2 = _u8(4, 2560, 352 * 72 // 256)
        self.assertFalse(gguf_l8_silu_moe.supports(x, w1, w2, IQ2_XXS, Q2_0))
        self.assertFalse(moe_gguf.moe_pf_supported(x, w1, w2, IQ2_XXS, Q2_0))
        up = _u8(4, 1280, 720)  # Q2_0 is read as a down projection only
        self.assertFalse(
            gguf_l8_silu_moe.supports(x, up, _u8(4, 2560, 180), Q2_0, Q2_0)
        )

    def test_dequantize_compiles_for_pascal(self):
        signature = dict(
            w_ptr="*u8", out_ptr="*fp16", lut_ptr="*fp32", M="i32", N="i32",
            row_bytes="i32", stride_out="i32",
            QTYPE="constexpr", BR="constexpr", BK="constexpr",
        )  # fmt: skip
        source = ASTSource(
            fn=kernels._dequant_kernel,
            signature=signature,
            constexprs=dict(QTYPE=Q2_0, BR=16, BK=256),
        )
        compile(source, target=GPUTarget("cuda", 60, 32), options=dict(num_warps=4))


if __name__ == "__main__":
    unittest.main()
