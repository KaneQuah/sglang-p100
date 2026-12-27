"""Gemma 4 GGUF files load as the weights and settings of the original model."""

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
from transformers import Gemma4TextConfig

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.hf_transformers.config import get_config
from sglang.srt.layers.quantization import gguf as gguf_quant
from sglang.srt.model_loader.gemma4_gguf import (
    build_gemma4_name_map,
    gemma4_gguf_weights,
)
from sglang.srt.model_loader.loader import GGUFModelLoader
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

Q8_0 = GGMLQuantizationType.Q8_0
F32 = GGMLQuantizationType.F32


def _write_gguf(path, tensors, metadata):
    writer = gguf.GGUFWriter(path, "gemma4")
    for key, value in metadata.items():
        key = f"gemma4.{key}"
        if isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        else:
            writer.add_uint32(key, value)
    for name, (data, qtype) in tensors.items():
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class TestGemma4Gguf(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.rng = np.random.default_rng(4)
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = str(self.dir / "model.gguf")

    def _q8(self, *shape):
        dense = self.rng.standard_normal(shape, dtype=np.float32)
        packed = gguf.quants.quantize(dense, Q8_0)
        return packed, gguf.quants.dequantize(packed, Q8_0)

    def _load(self, config, tensors):
        _write_gguf(self.path, tensors, {})
        names = build_gemma4_name_map(config)
        return dict(
            gemma4_gguf_weights(config, gguf_quant_weights_iterator(self.path, names))
        )

    def _assert_q8(self, tensors, name, expected):
        self.assertEqual(int(tensors[f"{name}.qweight_type"]), int(Q8_0))
        actual = gguf.quants.dequantize(tensors[f"{name}.qweight"].numpy(), Q8_0)
        np.testing.assert_array_equal(actual, expected)

    def test_experts_router_and_scales(self):
        """26B A4B: experts are packed with the gate rows before the up rows."""
        experts, inner, hidden = 4, 32, 64
        config = Gemma4TextConfig(
            num_hidden_layers=1,
            hidden_size=hidden,
            enable_moe_block=True,
            num_experts=experts,
            hidden_size_per_layer_input=0,
        )
        gate_up, gate_up_dense = self._q8(experts, 2 * inner, hidden)
        down, down_dense = self._q8(experts, hidden, inner)
        router = self.rng.standard_normal((experts, hidden), dtype=np.float32)
        router_scale = self.rng.standard_normal(hidden, dtype=np.float32)
        expert_scale = self.rng.standard_normal(experts, dtype=np.float32)
        loaded = self._load(
            config,
            {
                "blk.0.ffn_gate_up_exps.weight": (gate_up, Q8_0),
                "blk.0.ffn_down_exps.weight": (down, Q8_0),
                "blk.0.ffn_down_exps.scale": (expert_scale, F32),
                "blk.0.ffn_gate_inp.weight": (router, F32),
                "blk.0.ffn_gate_inp.scale": (router_scale, F32),
            },
        )
        layer = "model.layers.0"
        for e in range(experts):
            prefix = f"{layer}.moe.experts.{e}"
            self._assert_q8(loaded, f"{prefix}.gate_proj", gate_up_dense[e, :inner])
            self._assert_q8(loaded, f"{prefix}.up_proj", gate_up_dense[e, inner:])
            self._assert_q8(loaded, f"{prefix}.down_proj", down_dense[e])
        # The router is a quantized linear, so its F32 weight is a qweight too.
        self.assertEqual(int(loaded[f"{layer}.router.proj.qweight_type"]), int(F32))
        for name, expected in (
            ("router.proj.qweight", router),
            ("router.scale", router_scale),
            ("router.per_expert_scale", expert_scale),
        ):
            np.testing.assert_array_equal(loaded[f"{layer}.{name}"].numpy(), expected)

    def test_layers_that_share_kv_get_the_projections_they_never_use(self):
        """E2B and E4B files may omit them; the fused QKV needs all three shards."""
        config = Gemma4TextConfig(
            num_hidden_layers=3,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=32,
            layer_types=["full_attention", "sliding_attention", "full_attention"],
            num_kv_shared_layers=2,
        )
        # What get_config() makes of the per-layer shapes.
        shapes = SimpleNamespace(
            num_hidden_layers=3,
            num_kv_shared_layers=2,
            layer_types=config.layer_types,
            num_key_value_heads=2,
            head_dim=32,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
        )
        tensors = {"blk.0.attn_k.weight": (self._q8(64, 64)[0], Q8_0)}
        for layer, rows in ((1, 64), (2, 128)):
            tensors[f"blk.{layer}.attn_q.weight"] = (self._q8(rows, 64)[0], Q8_0)
        loaded = self._load(shapes, tensors)
        self.assertNotIn("model.layers.0.self_attn.v_proj.qweight", loaded)
        for layer, rows in ((1, 32), (2, 64)):
            for proj in ("k_proj", "v_proj"):
                name = f"model.layers.{layer}.self_attn.{proj}"
                self._assert_q8(loaded, name, np.zeros((rows, 64), np.float32))

    def test_embeddings_are_padded_to_the_vocabulary(self):
        config = Gemma4TextConfig(
            num_hidden_layers=1, vocab_size=8, vocab_size_per_layer_input=8
        )
        embed, embed_dense = self._q8(6, 64)
        loaded = self._load(
            config,
            {
                "token_embd.weight": (embed, Q8_0),
                "per_layer_token_embd.weight": (embed, Q8_0),
            },
        )
        expected = np.concatenate([embed_dense, np.zeros((2, 64), np.float32)])
        self._assert_q8(loaded, "model.embed_tokens", expected)
        self._assert_q8(loaded, "model.embed_tokens_per_layer", expected)

    def test_settings_without_a_config_json(self):
        """transformers' reader keeps E4B defaults for most of these, and refuses
        the two MLP widths of E2B."""
        ones = (np.ones((8, 64), dtype=np.float32), F32)
        rope_freqs = {"rope_freqs.weight": (np.ones(16, dtype=np.float32), F32)}
        common = {
            "block_count": 4,
            "embedding_length": 64,
            "attention.head_count": 4,
            "attention.key_length": 32,
            "attention.key_length_swa": 16,
            "attention.sliding_window_pattern": [True, False, True, False],
            "rope.freq_base": 1000000.0,
            "rope.freq_base_swa": 10000.0,
        }
        _write_gguf(
            self.path,
            {
                "token_embd.weight": ones,
                "per_layer_token_embd.weight": ones,
                **rope_freqs,
            },
            {
                **common,
                "feed_forward_length": [128, 128, 256, 256],
                "attention.head_count_kv": 2,
                "attention.shared_kv_layers": 2,
                "embedding_length_per_layer_input": 16,
            },
        )
        config = get_config(self.path, trust_remote_code=False)
        self.assertEqual(config.architectures, ["Gemma4ForCausalLM"])
        self.assertEqual(
            config.layer_types, ["sliding_attention", "full_attention"] * 2
        )
        self.assertEqual((config.head_dim, config.swa_head_dim), (32, 16))
        self.assertEqual(config.intermediate_size, 128)
        self.assertTrue(config.use_double_wide_mlp)
        self.assertEqual(config.hidden_size_per_layer_input, 16)
        self.assertEqual(config.vocab_size_per_layer_input, 8)
        self.assertFalse(config.enable_moe_block)

        moe = str(self.dir / "moe.gguf")
        _write_gguf(
            moe,
            {"token_embd.weight": ones, "blk.1.attn_k.weight": ones, **rope_freqs},
            {
                **common,
                "feed_forward_length": 128,
                "attention.head_count_kv": [4, 2, 4, 2],
                "attention.shared_kv_layers": 0,
                "embedding_length_per_layer_input": 0,
                "expert_count": 8,
                "expert_used_count": 2,
                "expert_feed_forward_length": 64,
            },
        )
        config = get_config(moe, trust_remote_code=False)
        self.assertTrue(config.enable_moe_block)
        self.assertTrue(config.attention_k_eq_v)
        self.assertEqual((config.num_experts, config.top_k_experts), (8, 2))
        self.assertEqual(config.moe_intermediate_size, 64)
        self.assertEqual(config.hidden_size_per_layer_input, 0)
        self.assertEqual(
            (config.num_key_value_heads, config.swa_num_key_value_heads), (2, 4)
        )

    def test_multimodal_config_json_selects_the_text_model(self):
        # The config.json of the 12B has no per-layer embedding settings.
        for model_type, settings in (
            ("gemma4", {"hidden_size_per_layer_input": 0}),
            ("gemma4_unified", {}),
        ):
            with self.subTest(model_type=model_type):
                directory = self.dir / model_type
                directory.mkdir()
                path = str(directory / "model.gguf")
                _write_gguf(path, {}, {"block_count": 2})
                (directory / "config.json").write_text(
                    json.dumps(
                        {
                            "model_type": model_type,
                            "architectures": ["Gemma4ForConditionalGeneration"],
                            "text_config": {
                                "model_type": f"{model_type}_text",
                                "num_hidden_layers": 2,
                                **settings,
                            },
                        }
                    )
                )
                config = get_config(path, trust_remote_code=False)
                self.assertEqual(config.architectures, ["Gemma4ForCausalLM"])
                self.assertEqual(config.num_hidden_layers, 2)
                self.assertEqual(config.hidden_size_per_layer_input, 0)
                loader = GGUFModelLoader(LoadConfig(load_format=LoadFormat.GGUF))
                names = loader._get_gguf_weights_map(SimpleNamespace(hf_config=config))
                self.assertEqual(
                    names["blk.1.ffn_gate_inp.scale"], "model.layers.1.router.scale"
                )

    def test_unpacked_linears_take_the_model_dtype(self):
        """The real files keep the router and per-layer gates in F32 and the
        per-layer model projection in BF16, whatever --dtype says."""
        weight = torch.randn(4, 8)
        for stored, model_dtype in (
            (torch.float32, torch.float16),
            (torch.bfloat16, torch.float32),
            (torch.bfloat16, torch.float16),
        ):
            with self.subTest(stored=stored, model_dtype=model_dtype):
                method = gguf_quant.GGUFLinearMethod(gguf_quant.GGUFConfig())
                layer = torch.nn.Module()
                method.create_weights(layer, 8, [4], 8, 4, model_dtype)
                layer.qweight.materialize((4, 8), dtype=stored)
                layer.qweight.data.copy_(weight)
                qtype = {torch.float32: "F32", torch.bfloat16: "BF16"}[stored]
                layer.qweight_type.weight_type = int(GGMLQuantizationType[qtype])
                method.process_weights_after_loading(layer)
                x = torch.randn(3, 8, dtype=model_dtype)
                expected = x @ weight.to(stored).to(model_dtype).T
                torch.testing.assert_close(method.apply(layer, x), expected)

    @staticmethod
    def _gelu_tanh_and_mul(x):
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.gelu(gate, approximate="tanh") * up

    def test_gated_gelu_experts(self):
        """The experts' tanh GELU against the formula, through GGUFMoEMethod."""
        torch.manual_seed(0)
        tokens, hidden, inner, experts = 5, 16, 8, 4
        x = torch.randn(tokens, hidden)
        w1 = torch.randn(experts, 2 * inner, hidden)
        w2 = torch.randn(experts, hidden, inner)
        ids = torch.tensor([[0, 1], [3, 0], [2, 1], [1, 2], [3, 1]])
        weights = torch.rand(tokens, 2)
        expected = torch.zeros(tokens, hidden)
        for t in range(tokens):
            for e, w in zip(ids[t].tolist(), weights[t]):
                expected[t] += w * (w2[e] @ self._gelu_tanh_and_mul(w1[e] @ x[t]))
        f32 = SimpleNamespace(weight_type=int(F32))
        layer = SimpleNamespace(
            w13_qweight=w1, w2_qweight=w2, w13_qweight_type=f32, w2_qweight_type=f32
        )
        method = gguf_quant.GGUFMoEMethod(gguf_quant.GGUFConfig())
        method.moe_runner_config = SimpleNamespace(
            activation="gelu_tanh", is_gated=True, gemm1_alpha=None
        )
        dispatched = SimpleNamespace(hidden_states=x, topk_output=(weights, ids, None))
        # The activation op is only imported where a GPU backend is found.
        with patch.object(
            gguf_quant, "gelu_tanh_and_mul", self._gelu_tanh_and_mul, create=True
        ):
            actual = method.apply(layer, dispatched).hidden_states
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
