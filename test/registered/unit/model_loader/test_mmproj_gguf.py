"""A Qwen4 GGUF takes its vision tower from the llama.cpp mmproj file next to it."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Qwen3VLProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from sglang.srt.hf_transformers.config import get_config
from sglang.srt.hf_transformers.processor import get_processor
from sglang.srt.model_loader.mmproj_gguf import (
    QWEN3VL,
    find_mmproj,
    mmproj_vision_config,
    mmproj_weights,
    qwen3vl_mmproj_weights,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

TEXT_SIZE = 64
VISION = {
    "depth": 3,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_heads": 2,
    "patch_size": 4,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": TEXT_SIZE,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [],
}
# conversion/qwen3vl.py of llama.cpp, as (checkpoint name, GGUF name)
_RENAMES = (
    ("patch_embed.proj.", "v.patch_embd."),
    ("pos_embed.", "v.position_embd."),
    ("blocks.", "v.blk."),
    ("norm1.", "ln1."),
    ("norm2.", "ln2."),
    ("attn.qkv.", "attn_qkv."),
    ("attn.proj.", "attn_out."),
    ("mlp.linear_fc1.", "ffn_up."),
    ("mlp.linear_fc2.", "ffn_down."),
)
_MERGER = {"norm": "v.post_ln", "linear_fc1": "mm.0", "linear_fc2": "mm.2"}


def _gguf_name(name, deepstack):
    if name.startswith("merger."):
        _, part, suffix = name.split(".")
        return f"{_MERGER[part]}.{suffix}"
    if name.startswith("deepstack_merger_list."):
        _, index, part, suffix = name.split(".")
        part = part.removeprefix("linear_")
        return f"v.deepstack.{deepstack[int(index)]}.{part}.{suffix}"
    for old, new in _RENAMES:
        name = name.replace(old, new)
    return name


def write_mmproj(path, vision, tower, projector="qwen3vl_merger", dtype=np.float32):
    writer = gguf.GGUFWriter(path, "clip")
    writer.add_string("clip.projector_type", projector)
    for key, value in (
        ("block_count", vision["depth"]),
        ("embedding_length", vision["hidden_size"]),
        ("feed_forward_length", vision["intermediate_size"]),
        ("attention.head_count", vision["num_heads"]),
        ("patch_size", vision["patch_size"]),
        ("spatial_merge_size", vision["spatial_merge_size"]),
    ):
        writer.add_uint32(f"clip.vision.{key}", value)
    deepstack = vision["deepstack_visual_indexes"]
    if deepstack:
        writer.add_array(
            "clip.vision.is_deepstack_layers",
            [i in deepstack for i in range(vision["depth"])],
        )
    for name, value in tower.state_dict().items():
        value = value.numpy()
        stored = _gguf_name(name, deepstack)
        if value.ndim == 5:
            writer.add_tensor(stored, value[:, :, 0].astype(dtype))
            writer.add_tensor(f"{stored}.1", value[:, :, 1].astype(dtype))
        else:
            writer.add_tensor(stored, value.astype(dtype))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class TestQwen3VLMmproj(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(5)
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = self.dir / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.mmproj = self.dir / "mmproj-model-F16.gguf"

    def _tower(self, **changes):
        vision = {**VISION, **changes}
        return vision, Qwen3VLVisionModel(Qwen3VLVisionConfig(**vision))

    def _write_model_config(self):
        config = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": TEXT_SIZE,
                "num_hidden_layers": 1,
                "num_experts": 4,
                "layer_types": ["full_attention"],
            },
            "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27},
        }
        (self.dir / "config.json").write_text(json.dumps(config))

    def test_weights_and_config_are_the_checkpoints(self):
        for deepstack in ([], [0, 2]):
            with self.subTest(deepstack=deepstack):
                vision, tower = self._tower(deepstack_visual_indexes=deepstack)
                write_mmproj(self.mmproj, vision, tower)
                self.assertEqual(
                    mmproj_vision_config(str(self.mmproj), QWEN3VL), vision
                )
                loaded = dict(qwen3vl_mmproj_weights(str(self.mmproj)))
                expected = {
                    f"model.visual.{name}": value
                    for name, value in tower.state_dict().items()
                }
                self.assertEqual(loaded.keys(), expected.keys())
                for name, value in expected.items():
                    self.assertTrue(torch.equal(loaded[name], value), name)

    def test_quantized_tensors_become_dense(self):
        vision, tower = self._tower()
        write_mmproj(self.mmproj, vision, tower, dtype=np.float16)
        loaded = dict(qwen3vl_mmproj_weights(str(self.mmproj)))
        name = "blocks.1.attn.qkv.weight"
        value = loaded[f"model.visual.{name}"]
        self.assertEqual(value.dtype, torch.float32)
        torch.testing.assert_close(value, tower.state_dict()[name].half().float())

    def test_model_config_describes_the_mmproj_tower(self):
        vision, tower = self._tower()
        write_mmproj(self.mmproj, vision, tower)
        self._write_model_config()
        config = get_config(str(self.model), trust_remote_code=False)
        for key, value in vision.items():
            self.assertEqual(getattr(config.vision_config, key), value, key)
        self.assertFalse(getattr(config, "language_model_only", False))

    def test_model_without_an_mmproj_is_text_only(self):
        self._write_model_config()
        config = get_config(str(self.model), trust_remote_code=False)
        self.assertTrue(config.language_model_only)

    def test_only_a_model_with_its_tower_reads_the_mmproj(self):
        vision, tower = self._tower()
        write_mmproj(self.mmproj, vision, tower)
        for arch, text_only, reads in (
            ("Qwen4ExpForConditionalGeneration", False, True),
            ("Qwen4ExpForConditionalGeneration", True, False),
            ("Qwen4ExpForCausalLMMTP", False, False),
        ):
            config = SimpleNamespace(
                architectures=[arch], language_model_only=text_only
            )
            weights = mmproj_weights(str(self.model), config)
            self.assertEqual(weights is not None, reads, (arch, text_only))

    def test_processor_loads_without_the_repositorys_code(self):
        """Neither the .gguf paths nor the auto_map of Qwen's files stops it."""
        self._write_model_config()
        remote = {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}
        media = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
        vocab = {token: i for i, token in enumerate(["<unk>", "a", *media])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.add_special_tokens(media)
        tokenizer.save(str(self.dir / "tokenizer.json"))
        sizes = {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2}
        for name, values in {
            "tokenizer_config": {"tokenizer_class": "PreTrainedTokenizerFast"},
            "processor_config": {"processor_class": "Qwen4VLProcessor"},
            "preprocessor_config": {
                "image_processor_type": "Qwen2VLImageProcessorFast",
                "size": {"shortest_edge": 65536, "longest_edge": 16777216},
                **sizes,
            },
            "video_preprocessor_config": {
                "video_processor_type": "Qwen3VLVideoProcessor",
                "size": {"shortest_edge": 4096, "longest_edge": 25165824},
                **sizes,
            },
        }.items():
            values = {**values, "auto_map": remote}
            (self.dir / f"{name}.json").write_text(json.dumps(values))

        for tokenizer_path in (str(self.dir), str(self.model)):
            processor = get_processor(tokenizer_path, model_name=str(self.model))
            self.assertIsInstance(processor, Qwen3VLProcessor)
            inputs = processor(
                text=["<|vision_start|><|image_pad|><|vision_end|>"],
                images=[Image.new("RGB", (256, 320))],
                return_tensors="pt",
            )
            self.assertEqual(inputs["image_grid_thw"].tolist(), [[1, 20, 16]])
            image_id = vocab["<|image_pad|>"]
            self.assertEqual((inputs["input_ids"] == image_id).sum().item(), 80)

    def test_files_that_do_not_fit_are_refused(self):
        vision, tower = self._tower(out_hidden_size=TEXT_SIZE * 2)
        write_mmproj(self.mmproj, vision, tower)
        self._write_model_config()
        with self.assertRaisesRegex(ValueError, "projects images to 128"):
            get_config(str(self.model), trust_remote_code=False)

        write_mmproj(self.mmproj, vision, tower, projector="pixtral")
        with self.assertRaisesRegex(ValueError, "'pixtral' projector"):
            mmproj_vision_config(str(self.mmproj), QWEN3VL)

        (self.dir / "mmproj-model-BF16.gguf").write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "Several mmproj files"):
            find_mmproj(self.model)


if __name__ == "__main__":
    unittest.main()
