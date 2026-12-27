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
"""NemoChonk (Mistral 5 Nano) with its Pixtral vision tower.

The text model comes from its GGUF and the tower from the mmproj file next to it
(``model_loader/mmproj_gguf.py``).
"""

from __future__ import annotations

from array import array
from typing import Iterable, Iterator, List, Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.nemochonk import NemoChonkForCausalLM
from sglang.srt.models.pixtral import PatchMerger, PixtralVisionModel
from sglang.srt.layers.utils.common import add_prefix


class _Adapter(nn.Module):
    def __init__(self, vision_size: int, text_size: int):
        super().__init__()
        self.w_in = nn.Linear(vision_size, text_size, bias=False)
        self.w_out = nn.Linear(text_size, text_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(nn.functional.gelu(self.w_in(x)))


def _stream_from_host(block: nn.Module) -> None:
    """Keep ``block``'s weights in pinned RAM, and in VRAM only while it runs."""
    from sglang.srt.pascal.host_experts import to_host_mapped

    params = list(block.parameters())
    hosted = [to_host_mapped(param.data) for param in params]

    def restore(*_):
        for param, host in zip(params, hosted):
            param.data = host

    def fetch(*_):
        for param, host in zip(params, hosted):
            param.data = host.clone()

    restore()
    block.register_forward_pre_hook(fetch)
    block.register_forward_hook(restore, always_call=True)


class NemoChonkVision(nn.Module):
    """Pixels of one image -> text embeddings, a row per ``[IMG]`` token."""

    def __init__(self, config: PretrainedConfig, text_size: int, prefix: str = ""):
        super().__init__()
        self.patch_size = config.patch_size
        self.tower = PixtralVisionModel(config, prefix=add_prefix("tower", prefix))
        self.input_norm = RMSNorm(config.hidden_size, eps=1e-5)
        self.patch_merger = PatchMerger(config.hidden_size, config.spatial_merge_size)
        self.adapter = _Adapter(config.hidden_size, text_size)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        height, width = pixels.shape[-2:]
        hidden = self.tower(pixels, [(height, width)]).squeeze(0)
        grid = (height // self.patch_size, width // self.patch_size)
        return self.adapter(self.patch_merger(self.input_norm(hidden), [grid]))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        for name, weight in weights:
            if name.startswith("tower."):
                self.tower.load_weights([(name.removeprefix("tower."), weight)])
            else:
                default_weight_loader(params[name], weight)

    def maybe_stream_from_host(self) -> None:
        """On Pascal, leave the VRAM to the text model's experts: they gain more
        from it than the 3.3 GB tower, which only runs for an image."""
        from sglang.srt.pascal import is_pascal

        if self.tower.device.type != "cuda" or not is_pascal():
            return
        for block in self.tower.transformer.layers:
            _stream_from_host(block)
        torch.cuda.empty_cache()


class NemoChonkForConditionalGeneration(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.vision = None
        if not config.language_model_only:
            self.vision = NemoChonkVision(
                config.vision_config,
                config.hidden_size,
                prefix=add_prefix("vision", prefix),
            )
            # Before the text model is built: it needs the VRAM.
            self.vision.maybe_stream_from_host()
        self.language_model = NemoChonkForCausalLM(config, quant_config, prefix)

    @property
    def model(self) -> nn.Module:
        return self.language_model.model

    @property
    def lm_head(self) -> nn.Module:
        return self.language_model.lm_head

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        images = [image for item in items for image in item.feature]
        return torch.cat([self.vision(image.unsqueeze(0)) for image in images])

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs,
    ):
        return general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            multimodal_model=self,
            positions=positions,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        def text_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if name.startswith("vision."):
                    self.vision.load_weights([(name.removeprefix("vision."), weight)])
                else:
                    yield name, weight

        self.language_model.load_weights(text_weights())


EntryClass = NemoChonkForConditionalGeneration
