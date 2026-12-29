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
"""NemoChonk (llama.cpp arch ``nemochonk``) GGUF -> SGLang weights.

llama.cpp's converter stores these tensors differently from the model classes:

* ``ssm_a`` is ``-exp(A_log)``.
* ``conv1d`` holds the query, key and value channels in that order; the
  linear-attention backend takes value, key, query.
* A stream mix is a full matrix although the model only scales each stream.
* BF16 tensors become FP16, which GPUs without BF16 arithmetic multiply directly.

The multi-token-prediction block (``blk.{num_hidden_layers}``) is the draft model's: the
target skips it, and the draft skips the rest.
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, Tuple

import gguf
import torch
from transformers import PretrainedConfig

from sglang.srt.configs.nemochonk import MTP_ARCH

_GLOBAL = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
    "hc_head_read.weight": "model.norm.read_weight",
}

_MIXER = {
    "attn_norm.weight": "mixer_residual.weight",
    "hc_attn_read.weight": "mixer_residual.read_weight",
    "hc_attn_write.weight": "mixer_residual.write_weight",
    "hc_attn_mix.weight": "mixer_residual.retention",
}

_GDP = {
    "attn_q.weight": "mixer.q_proj.weight",
    "attn_k.weight": "mixer.k_proj.weight",
    "attn_v.weight": "mixer.v_proj.weight",
    "attn_gate.weight": "mixer.gate_proj.weight",
    "attn_output.weight": "mixer.o_proj.weight",
    "ssm_alpha.weight": "mixer.a_proj.weight",
    "ssm_beta.weight": "mixer.b_proj.weight",
    "ssm_conv1d.weight": "mixer.conv1d.weight",
    "ssm_a.weight": "mixer.A_log",
    "ssm_dt.bias": "mixer.dt_bias",
    "ssm_norm.weight": "mixer.norm.weight",
}

_ATTENTION = {
    "attn_q.weight": "mixer.q_proj.weight",
    "attn_k.weight": "mixer.k_proj.weight",
    "attn_v.weight": "mixer.v_proj.weight",
    "attn_output.weight": "mixer.o_proj.weight",
    "indexer.q_norm.weight": "mixer.indexer.q_norm.weight",
    "indexer.q_norm.bias": "mixer.indexer.q_norm.bias",
    "indexer.k_norm.weight": "mixer.indexer.k_norm.weight",
    "indexer.k_norm.bias": "mixer.indexer.k_norm.bias",
    "indexer.attn_q_b.weight": "mixer.indexer.q_proj.weight",
    "indexer.attn_k.weight": "mixer.indexer.k_proj.weight",
    "indexer.proj.weight": "mixer.indexer.head_weight",
}

_FFN = {
    "ffn_norm.weight": "ffn_residual.weight",
    "hc_ffn_read.weight": "ffn_residual.read_weight",
    "hc_ffn_write.weight": "ffn_residual.write_weight",
    "hc_ffn_mix.weight": "ffn_residual.retention",
}

_MLP = {
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

# The expert tensors themselves are named by gguf_quant_weights_iterator.
_MOE = {
    "ffn_pre_exp_norm.weight": "routed_read.weight",
    "hc_moe_read.weight": "routed_read.read_weight",
    "ffn_gate_inp.weight": "mlp.gate",
    "exp_probs_b.bias": "mlp.score_bias",
    "ffn_latent_down.weight": "mlp.latent_down.weight",
    "ffn_latent_up.weight": "mlp.latent_up.weight",
    "ffn_routed_norm.weight": "mlp.routed_norm.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
}


# The draft's block has a plain residual, and its attention is dense: no indexer.
_MTP = {
    **{k: v for k, v in _ATTENTION.items() if not k.startswith("indexer.")},
    **{k: v for k, v in _MOE.items() if v.startswith("mlp.")},
    "attn_norm.weight": "mixer_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn_pre_exp_norm.weight": "routed_input_norm.weight",
    "nextn.eh_proj.weight": "eh_proj.weight",
    "nextn.enorm.weight": "embed_norm.weight",
    "nextn.hnorm.weight": "hidden_norm.weight",
    "nextn.shared_head_norm.weight": "final_norm.weight",
}


def build_nemochonk_name_map(config: PretrainedConfig) -> Dict[str, str]:
    if config.architectures == [MTP_ARCH]:
        block = config.num_hidden_layers
        return {f"blk.{block}.{k}": f"block.{v}" for k, v in _MTP.items()}
    name_map = dict(_GLOBAL)
    for i, (mixer, ffn) in enumerate(zip(config.layer_types, config.ffn_types)):
        tensors = {**_MIXER, **(_GDP if mixer == "linear_attention" else _ATTENTION)}
        if ffn != "none":
            tensors |= _FFN | (_MOE if ffn == "moe" else _MLP)
        for source, target in tensors.items():
            name_map[f"blk.{i}.{source}"] = f"model.layers.{i}.{target}"
    return name_map


def value_first_conv(weight: torch.Tensor, config: PretrainedConfig) -> torch.Tensor:
    """Channels ``[Q, K_0.., V_0..]`` -> ``[V_0.., K_0.., Q]``, as ``[C, 1, kernel]``."""
    query = config.gdp_num_heads * config.gdp_key_head_dim
    key = config.gdp_num_householder * query
    value = config.gdp_num_householder * config.gdp_num_heads * config.gdp_head_dim
    q, k, v = weight.reshape(query + key + value, -1).split([query, key, value])
    return torch.cat([v, k, q]).unsqueeze(1)


def _stream_retention(name: str, mix: torch.Tensor) -> torch.Tensor:
    retention = mix.diagonal().clone()
    if not torch.equal(mix, torch.diag(retention)):
        raise ValueError(f"{name}: streams that mix with each other are not supported.")
    return retention


def _own_experts(
    config: PretrainedConfig, weights: Iterable[Tuple[str, torch.Tensor]]
) -> Iterator[Tuple[str, torch.Tensor]]:
    """The GGUF iterator yields every block's experts, whatever the name map holds."""
    draft = config.architectures == [MTP_ARCH]
    draft_block = f"model.layers.{config.num_hidden_layers}."
    for name, tensor in weights:
        if name.startswith(draft_block):
            if draft:
                yield "block." + name.removeprefix(draft_block), tensor
        elif not draft or name.startswith("block."):
            yield name, tensor


def nemochonk_gguf_weights(
    config: PretrainedConfig, weights: Iterable[Tuple[str, torch.Tensor]]
) -> Iterator[Tuple[str, torch.Tensor]]:
    bf16 = int(gguf.GGMLQuantizationType.BF16)
    f16 = int(gguf.GGMLQuantizationType.F16)
    # The iterator yields every tensor's type before the first tensor.
    types: Dict[str, int] = {}
    for name, tensor in _own_experts(config, weights):
        if name.endswith(".qweight_type"):
            base = name.removesuffix(".qweight_type")
            types[base] = int(tensor)
            if base != "model.embed_tokens":
                yield name, torch.tensor(f16 if types[base] == bf16 else types[base])
        elif name == "model.embed_tokens.qweight":
            if types["model.embed_tokens"] not in (bf16, f16):
                raise ValueError("NemoChonk's token embedding must be BF16 or F16.")
            # Left as a view of the file; each rank copies its own rows out.
            yield "model.embed_tokens.weight", tensor
        elif name.endswith(".A_log"):
            yield name, torch.log(-tensor)
        elif name.endswith("conv1d.weight"):
            yield name, value_first_conv(tensor, config)
        elif name.endswith("_residual.retention"):
            yield name, _stream_retention(name, tensor)
        elif tensor.dtype == torch.bfloat16:
            yield name, tensor.half()
        else:
            yield name, tensor
