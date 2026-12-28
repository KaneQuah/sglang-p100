# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Vision towers from llama.cpp ``mmproj`` GGUF files.

llama.cpp keeps the vision tower of a multimodal model out of the model's own
``.gguf``, in an ``mmproj`` file.

* ``qwen3vl_merger``: Qwen4 uses the Qwen3-VL tower unchanged. The converter
  renames its tensors and stores the 3D patch convolution as one 2D kernel per
  frame of the temporal patch; the values stay as they are.
* ``pixtral``: NemoChonk (Mistral 5 Nano). ggml rotates neighbouring rows of the
  queries and keys, ``PixtralVisionModel`` the two halves of each head.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import torch
from transformers import PretrainedConfig

QWEN3VL = "qwen3vl_merger"
PIXTRAL = "pixtral"

_PATCH_KERNEL = re.compile(r"v\.patch_embd\.weight(?:\.(\d+))?")

_GLOBAL = {
    "v.patch_embd.bias": "patch_embed.proj.bias",
    "v.position_embd.weight": "pos_embed.weight",
    "v.post_ln": "merger.norm",
    "mm.0": "merger.linear_fc1",
    "mm.2": "merger.linear_fc2",
}
_BLOCK = {
    "ln1": "norm1",
    "ln2": "norm2",
    "attn_qkv": "attn.qkv",
    "attn_out": "attn.proj",
    "ffn_up": "mlp.linear_fc1",
    "ffn_down": "mlp.linear_fc2",
}
_DEEPSTACK = {"norm": "norm", "fc1": "linear_fc1", "fc2": "linear_fc2"}

_PIXTRAL_GLOBAL = {
    "v.patch_embd.weight": "tower.patch_conv.weight",
    "v.pre_ln.weight": "tower.ln_pre.weight",
    "mm.input_norm.weight": "input_norm.weight",
    "mm.patch_merger.weight": "patch_merger.merging_layer.weight",
    "mm.1.weight": "adapter.w_in.weight",
    "mm.2.weight": "adapter.w_out.weight",
    # A copy of the text model's embedding of [IMG_BREAK]
    "v.token_embd.img_break": None,
}
_PIXTRAL_BLOCK = {
    "ln1": "attention_norm",
    "ln2": "ffn_norm",
    "attn_q": "attention.q_proj",
    "attn_k": "attention.k_proj",
    "attn_v": "attention.v_proj",
    "attn_out": "attention.o_proj",
    "ffn_gate": "feed_forward.gate_proj",
    "ffn_up": "feed_forward.up_proj",
    "ffn_down": "feed_forward.down_proj",
}


def find_mmproj(gguf_path: Union[str, os.PathLike]) -> Optional[str]:
    """The mmproj file next to a model's ``.gguf``, or None."""
    found = sorted(
        path
        for path in Path(gguf_path).parent.glob("*.gguf")
        if "mmproj" in path.name.lower()
    )
    if len(found) > 1:
        raise ValueError(
            f"Several mmproj files next to {gguf_path}: "
            f"{[path.name for path in found]}. Keep the one to load there."
        )
    return str(found[0]) if found else None


def mmproj_vision_config(mmproj_path: str, projector_type: str) -> Dict[str, Any]:
    """The ``vision_config`` of an mmproj file, from its metadata."""
    import gguf

    reader = gguf.GGUFReader(mmproj_path)

    def key(name: str, default: Any = None) -> Any:
        field = reader.fields.get(f"clip.{name}")
        return default if field is None else field.contents()

    projector = key("projector_type") or key("vision.projector_type")
    if projector != projector_type:
        raise ValueError(
            f"{mmproj_path} holds a {projector!r} projector; this model takes "
            f"{projector_type!r}."
        )
    if projector == PIXTRAL:
        return {
            "num_hidden_layers": key("vision.block_count"),
            "hidden_size": key("vision.embedding_length"),
            "intermediate_size": key("vision.feed_forward_length"),
            "num_attention_heads": key("vision.attention.head_count"),
            "patch_size": key("vision.patch_size"),
            "image_size": key("vision.image_size"),
            "spatial_merge_size": key("vision.spatial_merge_size", 1),
            "projection_dim": key("vision.projection_dim"),
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": key("rope.freq_base", 10000.0),
            },
        }
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    deepstack = key("vision.is_deepstack_layers") or []
    return {
        "depth": key("vision.block_count"),
        "hidden_size": key("vision.embedding_length"),
        "intermediate_size": key("vision.feed_forward_length"),
        "num_heads": key("vision.attention.head_count"),
        "patch_size": key("vision.patch_size"),
        "spatial_merge_size": key("vision.spatial_merge_size", 2),
        "temporal_patch_size": sum(
            _PATCH_KERNEL.fullmatch(name) is not None for name in tensors
        ),
        # ggml lists dimensions innermost first.
        "out_hidden_size": int(tensors["mm.2.weight"].shape[1]),
        "num_position_embeddings": int(tensors["v.position_embd.weight"].shape[1]),
        "deepstack_visual_indexes": [i for i, on in enumerate(deepstack) if on],
    }


def _hf_name(name: str) -> str:
    if name in _GLOBAL:
        return _GLOBAL[name]
    stem, _, suffix = name.rpartition(".")
    if stem in _GLOBAL:
        return f"{_GLOBAL[stem]}.{suffix}"
    if match := re.fullmatch(r"v\.blk\.(\d+)\.(\w+)", stem):
        if match[2] in _BLOCK:
            return f"blocks.{match[1]}.{_BLOCK[match[2]]}.{suffix}"
    raise ValueError(f"Unexpected tensor {name!r} in the mmproj file.")


def _dense(tensor: Any) -> torch.Tensor:
    import gguf

    return torch.from_numpy(
        gguf.quants.dequantize(tensor.data, tensor.tensor_type).copy()
    )


def pixtral_mmproj_weights(
    mmproj_path: str, num_heads: int
) -> Iterator[Tuple[str, torch.Tensor]]:
    """``(vision.*, tensor)`` pairs for ``NemoChonkVision``, as float32."""
    import gguf

    from sglang.srt.model_loader.legacy_gguf import _unpermute

    for tensor in gguf.GGUFReader(mmproj_path).tensors:
        block = re.fullmatch(r"v\.blk\.(\d+)\.(\w+)\.weight", tensor.name)
        if block and block[2] in _PIXTRAL_BLOCK:
            value = _dense(tensor)
            if block[2] in ("attn_q", "attn_k"):
                value = _unpermute(value, num_heads)
            part = _PIXTRAL_BLOCK[block[2]]
            yield f"vision.tower.transformer.layers.{block[1]}.{part}.weight", value
        elif tensor.name not in _PIXTRAL_GLOBAL:
            raise ValueError(f"Unexpected tensor {tensor.name!r} in the mmproj file.")
        elif name := _PIXTRAL_GLOBAL[tensor.name]:
            yield f"vision.{name}", _dense(tensor)


def qwen3vl_mmproj_weights(mmproj_path: str) -> Iterator[Tuple[str, torch.Tensor]]:
    """``(model.visual.*, tensor)`` pairs under the checkpoint's own names, as float32."""
    import gguf

    tensors = gguf.GGUFReader(mmproj_path).tensors
    # The converter numbers a deepstack merger by the block that feeds it.
    layers = sorted(
        {
            int(match[1])
            for tensor in tensors
            if (match := re.match(r"v\.deepstack\.(\d+)\.", tensor.name))
        }
    )
    kernels: Dict[int, torch.Tensor] = {}
    for tensor in tensors:
        value = _dense(tensor)
        if kernel := _PATCH_KERNEL.fullmatch(tensor.name):
            kernels[int(kernel[1] or 0)] = value
            continue
        if match := re.fullmatch(r"v\.deepstack\.(\d+)\.(\w+)\.(\w+)", tensor.name):
            merger = layers.index(int(match[1]))
            name = f"deepstack_merger_list.{merger}.{_DEEPSTACK[match[2]]}.{match[3]}"
        else:
            name = _hf_name(tensor.name)
        yield f"model.visual.{name}", value
    yield (
        "model.visual.patch_embed.proj.weight",
        torch.stack([kernels[i] for i in range(len(kernels))], dim=2),
    )


def mmproj_weights(
    local_model_path: str, config: PretrainedConfig
) -> Optional[Iterator[Tuple[str, torch.Tensor]]]:
    """The vision weights of a model that is built with its tower, else None."""
    architecture = (config.architectures or [None])[0]
    if architecture not in (
        "Qwen4ExpForConditionalGeneration",
        "NemoChonkForConditionalGeneration",
    ):
        return None
    if config.language_model_only:
        return None
    mmproj = find_mmproj(local_model_path)
    if architecture == "Qwen4ExpForConditionalGeneration":
        return qwen3vl_mmproj_weights(mmproj)
    return pixtral_mmproj_weights(mmproj, config.vision_config.num_attention_heads)
