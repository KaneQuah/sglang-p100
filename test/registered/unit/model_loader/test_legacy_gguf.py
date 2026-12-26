"""GGUF files of Llama, Mixtral, Gemma and GPT-OSS load as the original weights."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType

from sglang.srt.hf_transformers.config import get_config
from sglang.srt.layers.quantization.gguf import fused_moe_gguf_gpt_oss
from sglang.srt.model_loader.legacy_gguf import (
    build_gpt_oss_name_map,
    build_mixtral_name_map,
    gemma_gguf_weights,
    gpt_oss_gguf_weights,
    llama_gguf_weights,
    mixtral_gguf_weights,
    mxfp4_to_q8_0,
)
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

Q8_0 = GGMLQuantizationType.Q8_0
F32 = GGMLQuantizationType.F32
MXFP4 = GGMLQuantizationType.MXFP4


def _llama_cpp_permute(weights, n_head):
    """llama.cpp conversion/llama.py ``LlamaModel.permute``."""
    return (
        weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
        .swapaxes(1, 2)
        .reshape(weights.shape)
    )


def _write_gguf(path, arch, tensors, **metadata):
    writer = gguf.GGUFWriter(path, arch)
    for key, value in metadata.items():
        if isinstance(value, str):
            writer.add_string(f"{arch}.{key}", value)
        else:
            writer.add_uint32(f"{arch}.{key}", value)
    for name, (data, qtype) in tensors.items():
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _dense(tensors, name):
    """The float values of ``name`` in a {hf_name: tensor} stream."""
    if f"{name}.weight" in tensors:
        return tensors[f"{name}.weight"].float().numpy()
    return gguf.quants.dequantize(
        tensors[f"{name}.qweight"].numpy(),
        GGMLQuantizationType(int(tensors[f"{name}.qweight_type"])),
    )


class TestLegacyGguf(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.rng = np.random.default_rng(3)
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = str(self.dir / "model.gguf")

    def _q8(self, *shape):
        dense = self.rng.standard_normal(shape, dtype=np.float32)
        packed = gguf.quants.quantize(dense, Q8_0)
        return packed, gguf.quants.dequantize(packed, Q8_0)

    def test_llama_attention_rows_return_to_their_heads(self):
        """Loaded as stored, the file gives a model that runs and writes nonsense:
        llama.cpp regroups the rotary pairs inside every query and key head."""
        config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2)
        query, query_values = self._q8(32, 64)
        key, key_values = self._q8(16, 64)
        bias = self.rng.standard_normal(16, dtype=np.float32)
        prefix = "model.layers.0.self_attn"
        stored = [
            (f"{prefix}.q_proj.qweight_type", torch.tensor(int(Q8_0))),
            (
                f"{prefix}.q_proj.qweight",
                torch.from_numpy(_llama_cpp_permute(query, 4)),
            ),
            (f"{prefix}.k_proj.qweight_type", torch.tensor(int(Q8_0))),
            (f"{prefix}.k_proj.qweight", torch.from_numpy(_llama_cpp_permute(key, 2))),
            (f"{prefix}.k_proj.bias", torch.from_numpy(_llama_cpp_permute(bias, 2))),
        ]
        loaded = dict(llama_gguf_weights(config, stored))
        np.testing.assert_array_equal(_dense(loaded, f"{prefix}.q_proj"), query_values)
        np.testing.assert_array_equal(_dense(loaded, f"{prefix}.k_proj"), key_values)
        np.testing.assert_array_equal(loaded[f"{prefix}.k_proj.bias"].numpy(), bias)

    def test_mixtral_reads_packed_and_per_expert_files(self):
        """Files from before llama.cpp's packed expert tensors hold one per expert."""
        config = SimpleNamespace(
            num_hidden_layers=1,
            num_local_experts=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        experts = {proj: self._q8(2, 32, 32) for proj in ("gate", "down", "up")}
        packed = {
            f"blk.0.ffn_{proj}_exps.weight": (data, Q8_0)
            for proj, (data, _) in experts.items()
        }
        split = {
            f"blk.0.ffn_{proj}.{expert}.weight": (data[expert], Q8_0)
            for proj, (data, _) in experts.items()
            for expert in range(2)
        }
        for layout, tensors in (("packed", packed), ("split", split)):
            with self.subTest(layout=layout):
                _write_gguf(self.path, "llama", tensors)
                stream = gguf_quant_weights_iterator(
                    self.path, build_mixtral_name_map(config)
                )
                loaded = dict(mixtral_gguf_weights(config, stream))
                for proj, name in (("gate", "w1"), ("down", "w2"), ("up", "w3")):
                    for expert in range(2):
                        module = (
                            f"model.layers.0.block_sparse_moe.experts.{expert}.{name}"
                        )
                        np.testing.assert_array_equal(
                            _dense(loaded, module), experts[proj][1][expert]
                        )

    def test_gemma_norms_and_embedding(self):
        """Gemma files store norms plus one, and drop the embedding rows that no
        token uses; SGLang's Gemma adds the one itself and builds every row."""
        config = SimpleNamespace(vocab_size=10)
        embedding, values = self._q8(8, 32)
        loaded = dict(
            gemma_gguf_weights(
                config,
                [
                    ("model.embed_tokens.qweight_type", torch.tensor(int(Q8_0))),
                    ("model.embed_tokens.qweight", torch.from_numpy(embedding)),
                    ("model.norm.weight", torch.tensor([1.5, 0.75])),
                    ("model.layers.0.self_attn.q_norm.weight", torch.tensor([1.0])),
                ],
            )
        )
        self.assertEqual(loaded["model.norm.weight"].tolist(), [0.5, -0.25])
        self.assertEqual(loaded["model.layers.0.self_attn.q_norm.weight"].item(), 0.0)
        table = loaded["model.embed_tokens.weight"].float().cpu()
        self.assertEqual(tuple(table.shape), (10, 32))
        np.testing.assert_allclose(table[:8].numpy(), values, rtol=1e-3, atol=1e-6)
        self.assertEqual(table[8:].abs().sum().item(), 0.0)

    def test_mxfp4_to_q8_0_is_exact(self):
        """Exact over the block exponents a fp16 scale reaches, both ends included."""
        packed = self.rng.integers(0, 256, (4, 40 * 17), dtype=np.uint8)
        packed[:, ::17] = np.arange(104, 144, dtype=np.uint8)
        converted = mxfp4_to_q8_0(torch.from_numpy(packed)).numpy()
        np.testing.assert_array_equal(
            gguf.quants.dequantize(converted, Q8_0),
            gguf.quants.dequantize(packed, MXFP4),
        )

    def test_gpt_oss_expert_weights_and_biases(self):
        """The biases share the ``ffn_*_exps`` prefix with the weights, whose
        per-expert split must not swallow them."""
        config = SimpleNamespace(num_hidden_layers=1)
        weight = self.rng.integers(0, 256, (2, 32, 17), dtype=np.uint8)
        weight[..., 0] = 120
        bias = self.rng.standard_normal((2, 32), dtype=np.float32)
        _write_gguf(
            self.path,
            "gpt-oss",
            {
                "blk.0.ffn_up_exps.weight": (weight, MXFP4),
                "blk.0.ffn_up_exps.bias": (bias, F32),
            },
        )
        stream = gguf_quant_weights_iterator(self.path, build_gpt_oss_name_map(config))
        loaded = dict(gpt_oss_gguf_weights(config, stream))
        experts = "model.layers.0.mlp.experts"
        np.testing.assert_array_equal(loaded[f"{experts}.up_proj_bias"].numpy(), bias)
        for expert in range(2):
            np.testing.assert_array_equal(
                _dense(loaded, f"{experts}.{expert}.up_proj"),
                gguf.quants.dequantize(weight[expert], MXFP4),
            )


class TestGptOssExperts(CustomTestCase):
    def test_matches_the_reference_formula(self):
        """gate * sigmoid(alpha * gate) * (up + 1) with clamped inputs and expert
        biases, on routes that include an inactive one."""
        torch.manual_seed(0)
        tokens, hidden, inner, experts = 6, 16, 8, 4
        x = torch.randn(tokens, hidden) * 4
        w1, w2 = (
            torch.randn(experts, 2 * inner, hidden),
            torch.randn(experts, hidden, inner),
        )
        b1, b2 = torch.randn(experts, 2 * inner), torch.randn(experts, hidden)
        ids = torch.tensor([[0, 1], [3, 0], [2, -1], [1, 2], [3, 1], [0, 2]])
        weights = torch.rand(tokens, 2)
        expected = torch.zeros(tokens, hidden)
        for t in range(tokens):
            for e, w in zip(ids[t].tolist(), weights[t]):
                if e < 0:
                    continue
                h = w1[e] @ x[t] + b1[e]
                gate, up = h[:inner].clamp(max=7.0), h[inner:].clamp(-7.0, 7.0)
                h = gate * torch.sigmoid(1.702 * gate) * (up + 1)
                expected[t] += w * (w2[e] @ h + b2[e])
        actual = fused_moe_gguf_gpt_oss(
            x, w1, w2, b1, b2, weights, ids, int(F32), int(F32), 1.702, 7.0
        )
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


class TestGgufConfig(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = str(self.dir / "model.gguf")
        self.tensors = {"output_norm.weight": (np.ones(32, dtype=np.float32), F32)}

    def test_files_with_unreadable_settings_need_a_config_json(self):
        """Without one, transformers drops these settings and the model answers badly."""
        rope_freqs = {"rope_freqs.weight": (np.ones(16, dtype=np.float32), F32)}
        cases = {
            "mixtral": ("llama", {}, {"expert_count": 8}),
            "llama 3.1": ("llama", rope_freqs, {}),
            "gemma 3 4b": ("gemma3", {}, {"rope.scaling.type": "linear"}),
            "gpt-oss": ("gpt-oss", {}, {}),
        }
        for index, (case, (arch, extra, metadata)) in enumerate(cases.items()):
            with self.subTest(case=case):
                path = str(self.dir / f"{index}.gguf")
                _write_gguf(path, arch, {**self.tensors, **extra}, **metadata)
                with self.assertRaisesRegex(RuntimeError, "config.json"):
                    get_config(path, trust_remote_code=False)

    def test_config_json_of_the_original_model(self):
        """Its quantization is that of the safetensors, and a multimodal Gemma 3
        GGUF holds the language model only."""
        _write_gguf(self.path, "gemma3", self.tensors)
        (self.dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma3",
                    "architectures": ["Gemma3ForConditionalGeneration"],
                    "text_config": {
                        "model_type": "gemma3_text",
                        "num_hidden_layers": 3,
                        "quantization_config": {"quant_method": "mxfp4"},
                    },
                }
            )
        )
        config = get_config(self.path, trust_remote_code=False)
        self.assertEqual(config.architectures, ["Gemma3ForCausalLM"])
        self.assertEqual(config.num_hidden_layers, 3)
        self.assertFalse(hasattr(config, "quantization_config"))


if __name__ == "__main__":
    unittest.main()
