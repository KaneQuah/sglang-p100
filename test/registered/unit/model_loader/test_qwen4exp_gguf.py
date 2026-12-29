"""Qwen3.8 Flash Next GGUF loading: BF16 routers, and pages released once a tensor has been read."""

import re
import tempfile
import unittest
from types import SimpleNamespace

import gguf
import numpy as np
import torch

from sglang.srt.model_loader.qwen4exp_gguf import (
    build_qwen4exp_name_map,
    qwen4exp_gguf_weights,
)
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN, EXPERTS = 64, 8
BF16, Q8_0 = gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q8_0


def _config():
    return SimpleNamespace(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        hidden_size=HIDDEN,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        hc_lowrank=4,
        indexer_n_heads=2,
        indexer_head_dim=8,
        ple_layer_ids=[],
    )


def _write(path, tensors):
    writer = gguf.GGUFWriter(path, "qwen4exp")
    for name, data, qtype in tensors:
        writer.add_tensor(name, gguf.quants.quantize(data, qtype), raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _mapped_kb(path):
    """Pages of the file that this process has mapped in."""
    with open("/proc/self/smaps") as f:
        maps = re.split(r"\n(?=[0-9a-f]+-[0-9a-f]+ )", f.read())
    return sum(
        int(re.search(r"^Rss:\s+(\d+)", m, re.M)[1])
        for m in maps
        if path in m.split("\n", 1)[0]
    )


class TestQwen4ExpGGUF(CustomTestCase):
    def setUp(self):
        self.path = self.enterContext(tempfile.TemporaryDirectory()) + "/m.gguf"

    def test_bf16_routers_load_as_plain_weights(self):
        rng = np.random.default_rng(0)
        gate = rng.standard_normal((EXPERTS, HIDDEN), dtype=np.float32)
        shared = rng.standard_normal((1, HIDDEN), dtype=np.float32)
        _write(
            self.path,
            [
                ("blk.0.ffn_gate_inp.weight", gate, BF16),
                ("blk.0.ffn_gate_inp_shexp.weight", shared, BF16),
            ],
        )
        config = _config()
        raw = gguf_quant_weights_iterator(self.path, build_qwen4exp_name_map(config))
        loaded = dict(qwen4exp_gguf_weights(config, raw))
        prefix = "model.layers.0.mlp."
        self.assertEqual(
            set(loaded), {prefix + "gate.weight", prefix + "shared_expert_gate.weight"}
        )
        for name, want in (("gate", gate), ("shared_expert_gate", shared)):
            got = loaded[f"{prefix}{name}.weight"]
            self.assertEqual(got.shape, want.shape)
            torch.testing.assert_close(
                got, torch.from_numpy(want), rtol=5e-3, atol=1e-4
            )

    def test_experts_after_their_pages_are_released(self):
        data = np.ones((EXPERTS, 1024, 1024), dtype=np.float32)  # 8.5 MB as Q8_0
        _write(self.path, [("blk.0.ffn_down_exps.weight", data, Q8_0)])
        weights = [
            t
            for name, t in gguf_quant_weights_iterator(self.path, {})
            if name.endswith(".qweight")
        ]
        self.assertEqual(len(weights), EXPERTS)
        value = gguf.quants.dequantize(weights[-1].numpy(), Q8_0)
        self.assertTrue(np.allclose(value, 1, atol=1e-2))


class TestUnmap(CustomTestCase):
    def test_only_views_of_a_file_are_released(self):
        from sglang.srt.model_loader.weight_utils import _unmap_read_pages

        with tempfile.NamedTemporaryFile() as f:
            f.write(b"\1" * (4 << 20))
            f.flush()
            view = np.memmap(f.name, dtype=np.uint8, mode="r")[100:]
            self.assertEqual(int(view.sum()), (4 << 20) - 100)
            before = _mapped_kb(f.name)
            _unmap_read_pages(view)
            self.assertLess(_mapped_kb(f.name), before / 10)
            self.assertEqual(int(view.sum()), (4 << 20) - 100)
            copy = view.copy()
            _unmap_read_pages(copy)
            self.assertEqual(int(copy.sum()), (4 << 20) - 100)


if __name__ == "__main__":
    unittest.main()
