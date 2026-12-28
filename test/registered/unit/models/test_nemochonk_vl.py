"""NemoChonk's vision tower from an mmproj GGUF on CPU, compared with the Mistral
reference encoder (``VisionTransformer``) that holds the same weights."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gguf
import numpy as np
import torch
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.configs.nemochonk import NemoChonkConfig  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.model_loader.mmproj_gguf import (  # noqa: E402
    PIXTRAL,
    mmproj_vision_config,
    mmproj_weights,
)
from sglang.srt.models.nemochonk_vl import NemoChonkVision  # noqa: E402
from sglang.srt.models.pixtral import (  # noqa: E402
    PatchMerger,
    VisionEncoderArgs,
    VisionLanguageAdapter,
    VisionTransformer,
)
from sglang.srt.runtime_context import get_parallel  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

TEXT, HIDDEN, FF, HEADS, LAYERS, PATCH, IMAGE = 64, 32, 48, 2, 2, 4, 64
# conversion of Mistral's own names by llama.cpp
_RENAMES = (
    ("patch_conv.", "v.patch_embd."),
    ("ln_pre.", "v.pre_ln."),
    ("transformer.layers.", "v.blk."),
    ("attention.wq.", "attn_q."),
    ("attention.wk.", "attn_k."),
    ("attention.wv.", "attn_v."),
    ("attention.wo.", "attn_out."),
    ("feed_forward.w1.", "ffn_gate."),
    ("feed_forward.w2.", "ffn_down."),
    ("feed_forward.w3.", "ffn_up."),
    ("attention_norm.", "ln1."),
    ("ffn_norm.", "ln2."),
)
SPECIAL = ["<unk>", "<s>", "</s>", "[INST]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"]


class _Reference:
    """The encoder as Mistral publishes it: tower, norm, patch merger, adapter."""

    def __init__(self):
        args = VisionEncoderArgs(
            hidden_size=HIDDEN,
            num_channels=3,
            image_size=IMAGE,
            patch_size=PATCH,
            intermediate_size=FF,
            num_hidden_layers=LAYERS,
            num_attention_heads=HEADS,
            rope_theta=10000.0,
            image_token_id=4,
            adapter_bias=False,
            spatial_merge_size=2,
        )
        self.tower = VisionTransformer(args)
        self.norm = torch.nn.Parameter(torch.rand(HIDDEN) + 0.5)
        self.merger = PatchMerger(HIDDEN, 2)
        self.adapter = VisionLanguageAdapter(args, TEXT)

    def tensors(self):
        for name, value in self.tower.state_dict().items():
            for old, new in _RENAMES:
                name = name.replace(old, new)
            yield name, value
        yield "mm.input_norm.weight", self.norm.data
        yield "mm.patch_merger.weight", self.merger.merging_layer.weight.data
        yield "mm.1.weight", self.adapter.w_in.weight.data
        yield "mm.2.weight", self.adapter.w_out.weight.data
        yield "v.token_embd.img_break", torch.zeros(TEXT)

    def __call__(self, image):
        hidden = self.tower([image.unsqueeze(0)])
        hidden = hidden[0] if isinstance(hidden, (list, tuple)) else hidden
        hidden = hidden.reshape(-1, HIDDEN)
        rms = (hidden.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
        grid = (image.shape[-2] // PATCH, image.shape[-1] // PATCH)
        return self.adapter(self.merger(hidden / rms * self.norm, [grid]))


def _write_mmproj(path, reference, projection=TEXT):
    writer = gguf.GGUFWriter(str(path), "clip")
    writer.add_string("clip.projector_type", "pixtral")
    for key, value in {
        "block_count": LAYERS,
        "embedding_length": HIDDEN,
        "feed_forward_length": FF,
        "attention.head_count": HEADS,
        "patch_size": PATCH,
        "image_size": IMAGE,
        "spatial_merge_size": 2,
        "projection_dim": projection,
    }.items():
        writer.add_uint32(f"clip.vision.{key}", value)
    for name, value in reference.tensors():
        writer.add_tensor(name, value.numpy().astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class TestNemoChonkVision(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(3)
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = self.dir / "model.gguf"
        self.mmproj = self.dir / "mmproj-F16.gguf"
        self.reference = _Reference()

    def _config(self):
        config = NemoChonkConfig(
            architectures=["NemoChonkForCausalLM"], hidden_size=TEXT
        )
        config.language_model_only = False
        writer = gguf.GGUFWriter(str(self.model), "nemochonk")
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("tekken-num3")
        writer.add_token_list([*SPECIAL, "a", "b", "ab"])
        control, normal = gguf.TokenType.CONTROL, gguf.TokenType.NORMAL
        writer.add_token_types([control] * len(SPECIAL) + [normal] * 3)
        writer.add_token_merges(["a b"])
        writer.add_bos_token_id(1)
        writer.add_eos_token_id(2)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        config.add_vision(str(self.model), gguf.GGUFReader(str(self.model)))
        return config

    def test_tower_matches_the_reference(self):
        _write_mmproj(self.mmproj, self.reference)
        config = self._config()
        self.assertEqual(config.architectures, ["NemoChonkForConditionalGeneration"])
        self.assertEqual(config.image_token_index, 4)
        with (
            published_topology(tp_size=1),
            get_parallel().override(tp_group=None),
            torch.no_grad(),
        ):
            vision = NemoChonkVision(config.vision_config, TEXT)
            for param in vision.parameters():
                param.fill_(float("nan"))
            weights = mmproj_weights(str(self.model), config)
            vision.load_weights(
                (name.removeprefix("vision."), value) for name, value in weights
            )
            for height, width in ((32, 32), (24, 56), (64, 8)):
                image = torch.randn(3, height, width)
                result = vision(image.unsqueeze(0))
                self.assertEqual(result.shape, (height * width // 64, TEXT))
                torch.testing.assert_close(
                    result, self.reference(image), rtol=1e-4, atol=1e-4
                )

    def test_fp16_tower_takes_a_last_mlp_beyond_the_fp16_range(self):
        last = self.reference.tower.transformer.layers[-1].feed_forward
        last.w2.weight.data *= 1e6
        _write_mmproj(self.mmproj, self.reference)
        config = self._config()
        image = torch.randn(3, 32, 32)
        with (
            published_topology(tp_size=1),
            get_parallel().override(tp_group=None),
            torch.no_grad(),
        ):
            self.assertGreater(self.reference.tower([image[None]]).abs().max(), 65504)
            torch.set_default_dtype(torch.float16)
            try:
                vision = NemoChonkVision(config.vision_config, TEXT)
            finally:
                torch.set_default_dtype(torch.float32)
            vision.load_weights(
                (name.removeprefix("vision."), value)
                for name, value in mmproj_weights(str(self.model), config)
            )
            result = vision(image[None])
        self.assertEqual(result.dtype, torch.float16)
        torch.testing.assert_close(
            result.float(), self.reference(image), rtol=0.05, atol=0.02
        )

    def test_processor_comes_from_the_gguf(self):
        _write_mmproj(self.mmproj, self.reference)
        config = self._config()
        with mock.patch(
            "sglang.srt.hf_transformers.processor.build_gguf_config",
            return_value=config,
        ):
            processor = get_processor(str(self.model), model_name=str(self.model))
        inputs = processor(
            text="a[IMG]b", images=[Image.new("RGB", (24, 16))], return_tensors="pt"
        )
        self.assertEqual(
            inputs["input_ids"][0].tolist()[-10:], [7, 4, 4, 4, 5, 4, 4, 4, 6, 8]
        )
        self.assertEqual(tuple(inputs["pixel_values"].shape[-2:]), (16, 24))

    def test_without_an_mmproj_the_model_stays_text_only(self):
        self.assertEqual(self._config().architectures, ["NemoChonkForCausalLM"])

    def test_a_tower_for_another_model_is_refused(self):
        _write_mmproj(self.mmproj, self.reference, projection=TEXT * 2)
        with self.assertRaisesRegex(ValueError, "projects images to 128"):
            self._config()

    def test_vision_config(self):
        _write_mmproj(self.mmproj, self.reference)
        config = mmproj_vision_config(str(self.mmproj), PIXTRAL)
        self.assertEqual(config["spatial_merge_size"], 2)
        self.assertEqual(config["rope_parameters"]["rope_theta"], 10000.0)


if __name__ == "__main__":
    unittest.main()
