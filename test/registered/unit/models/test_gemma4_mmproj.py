"""A Gemma 4 GGUF takes its vision tower from the llama.cpp mmproj file next to it.
Its features are compared with those of transformers on CPU."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gguf
import numpy as np
import torch
from transformers import Gemma4Config
from transformers import Gemma4ForConditionalGeneration as ReferenceModel

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.configs.load_config import LoadConfig, LoadFormat  # noqa: E402
from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.model_loader.gemma4_gguf import gemma4_mm_gguf_weights  # noqa: E402
from sglang.srt.model_loader.loader import GGUFModelLoader  # noqa: E402
from sglang.srt.model_loader.mmproj_gguf import mmproj_weights  # noqa: E402
from sglang.srt.models import gemma4_mm, gemma4_vision  # noqa: E402
from sglang.srt.pascal import vision as pascal_vision  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PATCH = 4
TEXT = {
    "vocab_size": 64,
    "vocab_size_per_layer_input": 64,
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "layer_types": ["sliding_attention", "full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "hidden_size_per_layer_input": 0,
    "max_position_embeddings": 128,
}
VISION = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "patch_size": PATCH,
    "pooling_kernel_size": 3,
    "position_embedding_size": 32,
}
# conversion/gemma.py of llama.cpp, as (checkpoint name, GGUF name)
_RENAMES = (
    ("vision_tower.encoder.layers.", "v.blk."),
    ("vision_tower.patch_embedder.input_proj.", "v.patch_embd."),
    ("patch_embedder.position_embedding_table", "position_embd.weight"),
    ("vision_tower.", "v."),
    ("embed_vision.embedding_projection.", "mm.input_projection."),
    (".linear.", "."),
    ("pre_feedforward_layernorm", "ln2"),
    ("post_feedforward_layernorm", "ffn_post_norm"),
    ("post_attention_layernorm", "attn_post_norm"),
    ("input_layernorm", "ln1"),
    ("self_attn.o_proj", "attn_out"),
    ("self_attn.", "attn_"),
    ("mlp.", "ffn_"),
    ("_proj.", "."),
)


def _reference(standardize, clipped):
    config = Gemma4Config(
        text_config=TEXT,
        vision_config={
            **VISION,
            "standardize": standardize,
            "use_clipped_linears": clipped,
        },
        audio_config=None,
        architectures=["Gemma4ForConditionalGeneration"],
    )
    model = ReferenceModel(config).float().eval()
    tower = model.model.vision_tower
    for name, value in [*tower.named_parameters(), *tower.named_buffers()]:
        if name.endswith(("_min", "_max")):
            value.data.fill_(-0.8 if name.endswith("_min") else 0.8)
        elif "norm" in name or name.startswith("std_"):
            value.data.uniform_(0.5, 1.5)
        elif "inv_freq" not in name:
            value.data.normal_(std=0.2)
    return model


def _write_mmproj(path, model, hidden_size=VISION["hidden_size"]):
    writer = gguf.GGUFWriter(str(path), "clip")
    writer.add_string("clip.vision.projector_type", "gemma4v")
    for key, value in {
        "block_count": VISION["num_hidden_layers"],
        "embedding_length": hidden_size,
        "feed_forward_length": VISION["intermediate_size"],
        "attention.head_count": VISION["num_attention_heads"],
        "patch_size": PATCH,
    }.items():
        writer.add_uint32(f"clip.vision.{key}", value)
    for name, value in model.model.state_dict().items():
        if not name.startswith(("vision_tower.", "embed_vision.")):
            continue
        for old, new in _RENAMES:
            name = name.replace(old, new)
        if name == "v.patch_embd.weight":
            value = value.reshape(-1, PATCH, PATCH, 3).permute(0, 3, 1, 2)
        writer.add_tensor(name, np.atleast_1d(value.contiguous().numpy()))
    writer.add_tensor("a.conv1d.0.weight", np.zeros((2, 2), np.float32))
    writer.add_tensor("mm.a.input_projection.weight", np.zeros((2, 2), np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _images(*sizes, max_patches=144):
    """What the processor makes of images of (columns, rows) patches: every one is
    padded to the largest size."""
    pixels = torch.zeros(len(sizes), max_patches, 3 * PATCH**2)
    positions = torch.full((len(sizes), max_patches, 2), -1)
    for i, (columns, rows) in enumerate(sizes):
        n = columns * rows
        pixels[i, :n] = torch.rand(n, 3 * PATCH**2)
        positions[i, :n, 0] = torch.arange(columns).repeat(rows)
        positions[i, :n, 1] = torch.arange(rows).repeat_interleave(columns)
    return pixels, positions


class TestGemma4Mmproj(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(6)
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = str(self.dir / "model.gguf")
        writer = gguf.GGUFWriter(self.model, "gemma4")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    def _write_config(self, model, **changes):
        config = {**model.config.to_dict(), **changes}
        (self.dir / "config.json").write_text(json.dumps(config))

    def _get_config(self):
        return get_config(self.model, trust_remote_code=False)

    def _features(self, config, pixels, positions, dtype, pascal):
        """Of a model that is built and loaded as the GGUF loader does it."""
        quant_config = SimpleNamespace(get_name=lambda: "gguf")
        config.language_model_only = False
        with (
            published_topology(tp_size=1),
            get_parallel().override(
                tp_group=None,
                pp_group=SimpleNamespace(
                    is_first_rank=True, is_last_rank=True, world_size=1
                ),
            ),
            mock.patch.object(gemma4_mm, "is_pascal", lambda: pascal),
            mock.patch.object(gemma4_vision, "is_pascal", lambda: pascal),
            mock.patch.object(pascal_vision, "to_host_mapped", torch.clone),
            mock.patch.object(torch.cuda, "empty_cache"),
            # Only the vision side is compared.
            mock.patch.object(gemma4_mm, "Gemma4TextModel", _TextModel),
            torch.no_grad(),
        ):
            torch.set_default_dtype(dtype)
            try:
                model = gemma4_mm.Gemma4ForConditionalGeneration(config, quant_config)
            finally:
                torch.set_default_dtype(torch.float32)
            for param in model.parameters():
                param.fill_(float("nan"))
            model.load_weights(mmproj_weights(self.model, config))
            item = SimpleNamespace(feature=pixels, image_position_ids=positions)
            return model.get_image_feature([item])

    def test_features_match_the_reference(self):
        pixels, positions = _images((12, 9), (6, 12), (9, 9), (12, 12))
        for standardize, clipped in ((True, False), (False, True)):
            reference = _reference(standardize, clipped)
            _write_mmproj(self.dir / "mmproj-F32.gguf", reference)
            self._write_config(reference)
            with torch.no_grad():
                expected = reference.get_image_features(
                    pixel_values=pixels, image_position_ids=positions
                ).pooler_output
            if isinstance(expected, (list, tuple)):
                expected = torch.cat(expected)
            self.assertEqual(len(expected), 12 + 8 + 9 + 16)
            for dtype, pascal, tolerance in (
                (torch.float32, False, 1e-4),
                (torch.float32, True, 1e-4),
                (torch.float16, True, 2e-2),
            ):
                with self.subTest(clipped=clipped, dtype=dtype, pascal=pascal):
                    get_config.cache_clear()
                    config = self._get_config()
                    actual = self._features(config, pixels, positions, dtype, pascal)
                    self.assertEqual(actual.dtype, dtype)
                    torch.testing.assert_close(
                        actual.float(), expected, rtol=tolerance, atol=tolerance
                    )

    def test_config_with_and_without_an_mmproj(self):
        reference = _reference(True, False)
        self._write_config(reference)
        config = self._get_config()
        self.assertEqual(config.architectures, ["Gemma4ForCausalLM"])
        self.assertIsNone(mmproj_weights(self.model, config))

        _write_mmproj(self.dir / "mmproj-F16.gguf", reference)
        audio = {"model_type": "gemma4_audio"}
        self._write_config(reference, audio_config=audio)
        get_config.cache_clear()
        config = self._get_config()
        self.assertEqual(config.architectures, ["Gemma4ForConditionalGeneration"])
        # Requests with audio are refused, since the audio tower is not loaded.
        self.assertIsNone(config.audio_config)
        config.language_model_only = True
        self.assertIsNone(mmproj_weights(self.model, config))

        loader = GGUFModelLoader(LoadConfig(load_format=LoadFormat.GGUF))
        names = loader._get_gguf_weights_map(SimpleNamespace(hf_config=config))
        weights = {
            names["blk.1.attn_q_norm.weight"]: torch.ones(16),
            names["output_norm.weight"]: torch.ones(64),
        }
        self.assertEqual(
            [name for name, _ in gemma4_mm_gguf_weights(config, weights.items())],
            [
                "model.language_model.layers.1.self_attn.q_norm.weight",
                "model.language_model.norm.weight",
            ],
        )

    def test_a_packed_projection_gets_features_in_the_model_dtype(self):
        seen = []

        class Packed(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.qweight = torch.nn.Parameter(
                    torch.zeros(1, dtype=torch.uint8), requires_grad=False
                )

            def forward(self, x):
                seen.append(x.dtype)
                return x, None

        config = Gemma4Config(text_config=TEXT, vision_config=VISION)
        torch.set_default_dtype(torch.float16)
        try:
            with mock.patch.object(gemma4_mm, "ReplicatedLinear", Packed):
                embedder = gemma4_mm.Gemma4MultimodalEmbedder(
                    config.vision_config, config.text_config
                )
        finally:
            torch.set_default_dtype(torch.float32)
        for dtype in (torch.float16, torch.float32):
            embedder(torch.rand(2, VISION["hidden_size"], dtype=dtype))
        self.assertEqual(seen, [torch.float16] * 2)

    def test_a_tower_for_another_model_is_refused(self):
        reference = _reference(True, False)
        self._write_config(reference)
        _write_mmproj(self.dir / "mmproj-F16.gguf", reference, hidden_size=48)
        with self.assertRaisesRegex(ValueError, "hidden_size 48.*says 32"):
            self._get_config()


class _TextModel(torch.nn.Module):
    """Stands for a text model whose first weight is packed."""

    def __init__(self, config, *args, **kwargs):
        super().__init__()
        self.config = config
        self.embed_tokens = torch.nn.Embedding(1, 1)
        self.start_layer, self.end_layer = 0, config.num_hidden_layers

    def dtype(self):
        return torch.uint8

    def tie_weights(self):
        pass


if __name__ == "__main__":
    unittest.main()
