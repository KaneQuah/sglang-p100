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
"""Qwen3-VL vision tower from a llama.cpp ``mmproj`` GGUF.

llama.cpp keeps the vision tower of a multimodal model out of the model's own
``.gguf``, in an ``mmproj`` file. Qwen4 uses the Qwen3-VL tower unchanged. The
converter renames its tensors and stores the 3D patch convolution as one 2D
kernel per frame of the temporal patch; the values stay as they are.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import torch

PROJECTOR_TYPE = "qwen3vl_merger"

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


def mmproj_vision_config(mmproj_path: str) -> Dict[str, Any]:
    """The ``vision_config`` of an mmproj file, from its metadata."""
    import gguf

    reader = gguf.GGUFReader(mmproj_path)

    def key(name: str, default: Any = None) -> Any:
        field = reader.fields.get(f"clip.{name}")
        return default if field is None else field.contents()

    projector = key("projector_type") or key("vision.projector_type")
    if projector != PROJECTOR_TYPE:
        raise ValueError(
            f"{mmproj_path} holds a {projector!r} projector; this model takes "
            f"{PROJECTOR_TYPE!r}."
        )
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


def mmproj_weights(mmproj_path: str) -> Iterator[Tuple[str, torch.Tensor]]:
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
        value = torch.from_numpy(
            gguf.quants.dequantize(tensor.data, tensor.tensor_type).copy()
        )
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
