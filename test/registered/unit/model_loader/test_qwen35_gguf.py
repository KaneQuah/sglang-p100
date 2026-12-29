"""Qwen3.5-type GGUF files load as the weights of the original model."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType
from sglang.srt.hf_transformers.config import get_config
from sglang.srt.layers.linear import MergedColumnParallelLinear
from sglang.srt.layers.quantization.gguf import GGUFUninitializedParameter
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.model_loader import qwen35_gguf
from sglang.srt.model_loader.qwen35_gguf import (
    build_qwen35_name_map,
    qwen35_gguf_weights,
)
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

Q4_K = GGMLQuantizationType.Q4_K
Q8_0 = GGMLQuantizationType.Q8_0
F32 = GGMLQuantizationType.F32
NUM_K, V_PER_K, HEAD = 4, 3, 128


def _tile(weight):
    """llama.cpp's value-head order: [K, R, D] columns stored as [R, K, D]."""
    rows = weight.shape[0]
    return weight.reshape(rows, NUM_K, V_PER_K, HEAD).swapaxes(1, 2).reshape(rows, -1)


def _config(**kwargs):
    return SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=NUM_K,
        linear_num_value_heads=NUM_K * V_PER_K,
        linear_key_head_dim=HEAD,
        linear_value_head_dim=HEAD,
        **kwargs,
    )


class TestQwen35Gguf(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.rng = np.random.default_rng(5)
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = str(self.dir / "model.gguf")

    def _load(self, config, tensors):
        writer = gguf.GGUFWriter(self.path, "qwen35moe")
        for name, (data, qtype) in tensors.items():
            writer.add_tensor(name, data, raw_dtype=qtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        stream = gguf_quant_weights_iterator(self.path, build_qwen35_name_map(config))
        return dict(qwen35_gguf_weights(config, stream))

    def test_experts_and_gates(self):
        """The experts of the MTP block after the last layer must not reach the
        model, which has no such layer."""
        config = _config()
        config.model_type = "qwen3_5_moe_text"
        experts = gguf.quants.quantize(
            self.rng.standard_normal((2, 32, 64), dtype=np.float32), Q8_0
        )
        router = self.rng.standard_normal((2, 64), dtype=np.float32)
        gate = self.rng.standard_normal((1, 64), dtype=np.float32)
        loaded = self._load(
            config,
            {
                "blk.0.ffn_up_exps.weight": (experts, Q8_0),
                "blk.1.ffn_up_exps.weight": (experts, Q8_0),
                "blk.0.ffn_up_shexp.weight": (experts[0], Q8_0),
                "blk.0.ffn_gate_inp.weight": (router, F32),
                "blk.0.ffn_gate_inp_shexp.weight": (gate[0], F32),
            },
        )
        mlp = "model.layers.0.mlp"
        for e in range(2):
            np.testing.assert_array_equal(
                loaded[f"{mlp}.experts.{e}.up_proj.qweight"].numpy(), experts[e]
            )
        np.testing.assert_array_equal(
            loaded[f"{mlp}.shared_expert.up_proj.qweight"].numpy(), experts[0]
        )
        np.testing.assert_array_equal(loaded[f"{mlp}.gate.weight"].numpy(), router)
        np.testing.assert_array_equal(
            loaded[f"{mlp}.shared_expert_gate.weight"].numpy(), gate
        )
        self.assertFalse([name for name in loaded if ".layers.1." in name])

    def test_out_proj_with_blocks_wider_than_a_head(self):
        """A 4-bit K-quant block covers two value heads, so the columns cannot go
        back to their heads block by block. Each rank gets its own heads, or, where
        a rank's heads do not fill whole blocks, the matrix loads as fp16."""
        packed = self.rng.integers(
            0, 64, (8, NUM_K * V_PER_K * HEAD // 256 * 144), dtype=np.uint8
        )
        stored = gguf.quants.dequantize(packed, Q4_K)  # tiled [R, K, D]
        original = stored.reshape(8, V_PER_K, NUM_K, HEAD).swapaxes(1, 2).reshape(8, -1)
        np.testing.assert_array_equal(_tile(original), stored)
        tensors = {"blk.0.ssm_out.weight": (packed, Q4_K)}
        name = "model.layers.0.linear_attn.out_proj"
        for tp in (1, 2):
            with (
                self.subTest(tp=tp),
                patch(
                    "sglang.srt.runtime_context.linear_attn_tp_size", return_value=tp
                ),
                patch.object(qwen35_gguf, "SHARD_TILED_OUT_PROJ", set()) as tiled,
            ):
                loaded = self._load(_config(), tensors)
                self.assertEqual(tiled, {0})
                self.assertEqual(int(loaded[f"{name}.qweight_type"]), int(Q4_K))
                values = gguf.quants.dequantize(loaded[f"{name}.qweight"].numpy(), Q4_K)
                heads = NUM_K // tp
                for mine, whole in zip(
                    np.split(values, tp, axis=1), np.split(original, tp, axis=1)
                ):
                    expected = whole.reshape(8, heads, V_PER_K, HEAD).swapaxes(1, 2)
                    np.testing.assert_array_equal(mine, expected.reshape(8, -1))
        with (
            patch("sglang.srt.runtime_context.linear_attn_tp_size", return_value=4),
            patch.object(qwen35_gguf, "SHARD_TILED_OUT_PROJ", set()) as tiled,
        ):
            loaded = self._load(_config(), tensors)
            self.assertEqual(tiled, set())
        self.assertEqual(int(loaded[f"{name}.qweight_type"]), 1)
        np.testing.assert_allclose(
            loaded[f"{name}.qweight"].float().numpy(), original, rtol=1e-3, atol=1e-6
        )

    def test_a_rank_keeps_only_its_part_in_ram(self):
        """Ranks that keep views of whole tensors run a 32 GB host out of RAM."""
        layer = MergedColumnParallelLinear.__new__(MergedColumnParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.tp_group = SimpleNamespace(rank_in_group=1, world_size=2)
        param = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            param,
            {
                "is_gguf_weight": True,
                "output_dim": 0,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        whole = torch.arange(64, dtype=torch.uint8).reshape(8, 8)
        layer.weight_loader(param, whole, 0)
        (part,) = param.data_container
        self.assertEqual(part.tolist(), whole[4:].tolist())
        self.assertEqual(part.untyped_storage().nbytes(), 32)

    def test_original_config_selects_the_text_model(self):
        """The config.json of the release describes a model with vision; the .gguf
        next to it holds the text model only."""
        for kind, architecture in (
            ("qwen3_5", "Qwen3_5ForCausalLM"),
            ("qwen3_5_moe", "Qwen3_5MoeForCausalLM"),
        ):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                Path(folder, "config.json").write_text(
                    json.dumps(
                        {
                            "model_type": kind,
                            "architectures": ["Unused"],
                            "text_config": {
                                "model_type": f"{kind}_text",
                                "num_hidden_layers": 4,
                            },
                            "vision_config": {"model_type": kind},
                        }
                    )
                )
                path = Path(folder, "model.gguf")
                path.write_bytes(b"GGUF")
                config = get_config(str(path), trust_remote_code=False)
                self.assertEqual(config.model_type, f"{kind}_text")
                self.assertEqual(config.architectures, [architecture])
                self.assertEqual(config.num_hidden_layers, 4)


if __name__ == "__main__":
    unittest.main()
