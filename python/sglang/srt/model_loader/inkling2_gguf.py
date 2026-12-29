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
"""Inkling 2 (llama.cpp archs ``inkling2`` and ``inkling2_loop``) GGUF -> SGLang.

The stored tensors differ from the model class in three ways:

* BF16 matrices become FP16, which GPUs without BF16 arithmetic multiply directly.
* Convolution taps are stored oldest first. Layers that add input-dependent
  taps take the static ones as ``[taps, channels]``, newest first, like those.
* The experts' NVFP4 blocks stay packed; each expert's own scale is a separate
  ``.scale`` tensor.
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, Tuple

import gguf
import torch
from transformers import PretrainedConfig

_GLOBAL = {
    "token_embd.weight": "model.embed_tokens.weight",
    "token_embd_norm.weight": "model.embed_norm.weight",
    "output_res_query.weight": "model.res_query",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

_LAYER = {
    "attn_q.weight": "attn.q_proj.weight",
    "attn_k.weight": "attn.k_proj.weight",
    "attn_v.weight": "attn.v_proj.weight",
    "attn_gate.weight": "attn.gate_proj.weight",
    "attn_output.weight": "attn.o_proj.weight",
    "attn_rel.weight": "attn.rel_proj.weight",
    "attn_sink_proj.weight": "attn.sink_proj.weight",
    "attn_q_clip.weight": "attn.q_clip",
    "attn_rel_clip.weight": "attn.rel_clip",
    "attn_rel_bias.weight": "attn.rel_bias",
    "attn_post_conv.weight": "attn_conv.weight",
    "ffn_post_conv.weight": "mlp_conv.weight",
    "ffn_res_query.weight": "mlp_res_query",
    "ffn_norm.weight": "mlp_norm.weight",
    "ffn_gate_inp.weight": "mlp.gate",
    "exp_probs_b.bias": "mlp.score_bias",
    "ffn_gate_up_exps.weight": "mlp.experts.gate_up.weight",
    "ffn_gate_up_exps.scale": "mlp.experts.gate_up_scale",
    "ffn_down_exps.scale": "mlp.experts.down_scale",
}

_SLIDING = {
    "attn_norm.weight": "attn_norm.weight",
    "attn_k_conv.weight": "attn.k_conv.weight",
    "attn_v_conv.weight": "attn.v_conv.weight",
}

_FULL = {
    "attn_q_inp_norm.weight": "attn_q_norm.weight",
    "attn_k_inp_norm.weight": "attn_k_norm.weight",
    "attn_v_inp_norm.weight": "attn_v_norm.weight",
    "attn_k_conv.weight": "attn.k_conv.static_w",
    "attn_v_conv.weight": "attn.v_conv.static_w",
    "attn_k_conv_proj.weight": "attn.k_tap_proj.weight",
    "attn_v_conv_proj.weight": "attn.v_tap_proj.weight",
}

# In the order of the loop's message queries
LOOP_INPUTS = ("q", "k", "v", "ffn")


def build_inkling2_name_map(config: PretrainedConfig) -> Dict[str, str]:
    name_map = dict(_GLOBAL)
    local = set(config.local_layer_ids)
    for i in range(config.num_hidden_layers):
        tensors = _LAYER | (_SLIDING if i in local else _FULL)
        if i > 0:
            tensors["attn_res_query.weight"] = "attn_res_query"
        if i in config.loop_core_layers:
            tensors["loop_msg_query.weight"] = "loop.message_query"
            for name in LOOP_INPUTS:
                for part in ("down", "gain", "forget"):
                    source = f"loop_{name}_ctrl_{part}.weight"
                    tensors[source] = f"loop.{name}.{part}.weight"
        for source, target in tensors.items():
            name_map[f"blk.{i}.{source}"] = f"model.layers.{i}.{target}"
    return name_map


def _fp16(name: str, weight: torch.Tensor) -> torch.Tensor:
    half = weight.half()
    if not half.isfinite().all():
        raise ValueError(f"{name} does not fit FP16.")
    return half


def inkling2_gguf_weights(
    config: PretrainedConfig, weights: Iterable[Tuple[str, torch.Tensor]]
) -> Iterator[Tuple[str, torch.Tensor]]:
    bf16 = int(gguf.GGMLQuantizationType.BF16)
    f16 = int(gguf.GGMLQuantizationType.F16)
    embedding = "model.embed_tokens"
    bf16_names = set()
    for name, tensor in weights:
        if name.startswith(embedding):
            if name.endswith("qweight_type"):
                if int(tensor) not in (bf16, f16):
                    raise ValueError("Inkling 2's embedding must be BF16 or F16.")
            else:
                # Left as a view of the file; each rank copies its own rows out.
                yield f"{embedding}.weight", tensor
        elif name.endswith("qweight_type"):
            if int(tensor) == bf16:
                bf16_names.add(name.removesuffix("_type"))
                tensor = torch.tensor(f16)
            yield name, tensor
        elif name.endswith("_conv.weight"):
            yield name, tensor.unsqueeze(1)
        elif name.endswith("_conv.static_w"):
            yield name, tensor.flip(1).t().contiguous()
        elif ".experts." in name:
            # Each rank converts its own part. The iterator leaves split BF16 matrices as
            # bytes.
            if name in bf16_names and tensor.dtype == torch.uint8:
                tensor = tensor.view(torch.bfloat16)
            yield name, tensor
        elif tensor.dtype == torch.bfloat16:
            yield name, _fp16(name, tensor)
        else:
            yield name, tensor
