# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from: https://github.com/vllm-project/vllm/blob/ab3e80042eac24dd362408e6d63ad98768046359/vllm/model_executor/layers/quantization/gguf.py
from __future__ import annotations

import functools
import logging
import os
import warnings
from typing import TYPE_CHECKING, Any, List, Optional

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUUnquantMoEMethod,
)
from sglang.srt.hardware_backend.npu.utils import npu_format_cast
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import (
    gguf_types,  # noqa: F401  (adds types to gguf's tables)
    is_cuda,
    is_hip,
    is_musa,
    is_npu,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_musa = is_musa()
_is_npu = is_npu()
_musa_apply_gguf_moe_weights = None

if _is_cuda:
    from sgl_kernel import moe_sum
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.activation.activation import (
        gelu_and_mul,
        gelu_tanh_and_mul,
        silu_and_mul,
    )
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec as ggml_moe_a8_vec
    from sglang.kernels.ops.moe.gguf_moe_weights import apply_gguf_moe_weights
elif _is_musa:
    from sgl_kernel import gelu_and_mul, gelu_tanh_and_mul, moe_sum, silu_and_mul
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_moe_a8_vec,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.moe.gguf_moe_weights_aot import resolve_gguf_moe_weights

    _musa_apply_gguf_moe_weights = resolve_gguf_moe_weights("musa")
elif _is_npu:
    from gguf import dequantize as gguf_dequantize

logger = logging.getLogger(__name__)


def _ordered_gguf_shard_ids(shard_ids: list) -> list:
    """Return checkpoint shards in the fused layer's logical output order."""
    if len(shard_ids) == 3 and set(shard_ids) == {"q", "k", "v"}:
        return ["q", "k", "v"]
    if all(isinstance(shard_id, int) for shard_id in shard_ids) and set(
        shard_ids
    ) == set(range(len(shard_ids))):
        return sorted(shard_ids)
    return list(shard_ids)


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, modules_to_not_convert: list[str] | None = None) -> None:
        super().__init__()
        if _is_hip or not (_is_cuda or _is_musa or _is_npu):
            warnings.warn(
                f"Only CUDA, MUSA and NPU support GGUF quantization currently."
            )
        self.modules_to_not_convert = modules_to_not_convert or []

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_name(self) -> str:
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60 if not _is_musa else 21

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # no extra configs.

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GGUFConfig:
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        return cls(modules_to_not_convert)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if isinstance(layer, LinearBase):
            if is_layer_skipped_gguf(prefix, self.modules_to_not_convert):
                return UnquantizedLinearMethod()
            if _is_npu:
                return GGUFLinearAscendMethod(self)
            return GGUFLinearMethod(self)
        elif isinstance(layer, VocabParallelEmbedding):
            if _is_npu:
                return GGUFEmbeddingAscendMethod(self)
            return GGUFEmbeddingMethod(self)
        elif isinstance(layer, FusedMoE):
            if _is_npu:
                return GGUFMoEAscendMethod(self)
            return GGUFMoEMethod(self)
        return None


def is_layer_skipped_gguf(prefix: str, modules_to_not_convert: list[str]):
    return any(module_name in prefix for module_name in modules_to_not_convert)


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
PASCAL_Q8_0R = 1008  # sglang.srt.pascal: a row's int8 values, then its fp16 scales
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
    WeightType.Q8_1,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
# TODO(Isotr0py): Currently, we don't have MMQ kernel for I-Matrix quantization.
# Consolidate DEQUANT_TYPES, MMVQ_QUANT_TYPES and MMQ_QUANT_TYPES after we add
# MMQ kernel for I-Matrix quantization.
DEQUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES


def ggml_moe_get_block_size(qweight_type: int) -> int:
    # MOE_X in the CUDA/MUSA GGUF MMQ kernels is 4. The released wheel's
    # Tensor-free metadata operator has no catch-all dispatch registration.
    return (
        (8 if _is_hip else 4)
        if qweight_type in MMQ_QUANT_TYPES and qweight_type != WeightType.Q8_1
        else 0
    )


def dequantize_gguf_weight(
    qweight: torch.Tensor, qweight_type: int, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize a packed GGUF matrix using its inferred logical shape."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
    return ggml_dequantize(qweight, qweight_type, *shape, dtype)


@functools.lru_cache(maxsize=1)
def _is_pascal_gguf() -> bool:
    if not _is_cuda:
        return False
    from sglang.srt.pascal import is_pascal

    return is_pascal()


def _pascal_neo() -> bool:
    from sglang.srt.pascal import neo

    return neo.enabled()


def _pascal_split_repack(w: torch.Tensor, qt: int, wide: bool):
    """Q8_0 -> Q8_0R and Q6_K -> Q6R for a split group (as repack_linear_weights)."""
    from sglang.srt.pascal.gguf import repack_matrix

    return repack_matrix(w, qt, wide)


def fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if qweight.shape[0] > 5120 else 6
    # HACK: when doing chunked prefill we don't generate output tokens
    # so input to logits generator is empty which causes invalid parameter
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    # there is no need to call any kernel for fp16/bf16
    if qweight_type in UNQUANTIZED_TYPES:
        if _is_pascal_gguf() and x.dim() == 2 and x.shape[0] <= 8:
            from sglang.srt.pascal.sgl_kernel_shim import _pascal_small

            y = _pascal_small.hmv(x, qweight)
            if y is not None:
                return y
        return x @ qweight.T
    if _is_pascal_gguf():
        from sglang.srt.pascal import neo

        if neo.dense_type(qweight_type):
            return neo.dense(x, qweight, qweight_type)
        # Pascal Triton kernels choose fused vs dequant+cuBLAS by batch size
        # and also take the load-time repacked Q8_0 layout (sglang.srt.pascal.gguf).
        return ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # enable MMVQ in contiguous batching with batch_size=1
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        y = ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    # Use MMQ Kernel if it's available (standard + k-quants)
    elif qweight_type in MMQ_QUANT_TYPES:
        y = ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # If there is no available MMQ kernel, fallback to dequantize
    elif qweight_type in DEQUANT_TYPES:
        weight = dequantize_gguf_weight(qweight, qweight_type, x.dtype)
        y = x @ weight.T
    else:
        # Raise an error if the quantization type is not supported.
        # Might be useful if llama.cpp adds a new quantization type.
        # Wrap to GGMLQuantizationType IntEnum to make sure it's a valid type.
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


def _pascal_moe_by_expert(x, w1, w2, topk_weights, topk_ids, qtype1, qtype2, act, out):
    num_tokens, top_k = topk_ids.shape
    flat = topk_ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sorted_ids = flat[order]
    experts, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    routed = torch.zeros(num_tokens * top_k, x.shape[1], dtype=x.dtype, device=x.device)
    start = 0
    for e, n in zip(experts.tolist(), counts.tolist()):
        rows = order[start : start + n]
        start += n
        if e < 0:
            continue
        h = fused_mul_mat_gguf(x[rows // top_k], w1[e], qtype1)
        w2e = w2[e]
        if qtype2 == 14 and w2e.shape[-1] in (432, 224):  # Pascal Q6R repack
            from sglang.srt.pascal.moe_gguf import unpack_q6r

            w2e = unpack_q6r(w2e)
        routed[rows] = fused_mul_mat_gguf(act(h), w2e, qtype2)
    routed = routed.view(num_tokens, top_k, -1)
    w = topk_weights.masked_fill(topk_ids < 0, 0).to(routed.dtype).unsqueeze(-1)
    torch.sum(routed * w, dim=1, out=out)
    return out


def _swiglu_clamped(
    x: torch.Tensor, alpha: float, limit: Optional[float]
) -> torch.Tensor:
    """GPT-OSS's gated activation on [gate | up] rows."""
    gate, up = x.chunk(2, dim=-1)
    if limit is not None:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return gate * torch.sigmoid(alpha * gate) * (up + 1)


def fused_moe_gguf_gpt_oss(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor,
    bias2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    alpha: float,
    limit: Optional[float],
) -> torch.Tensor:
    """GGUF experts with biases and a clamped SwiGLU; ids < 0 contribute zero."""
    num_tokens, top_k = topk_ids.shape
    flat = topk_ids.reshape(-1)

    if (
        _is_cuda
        and 0 < num_tokens <= 64
        and qweight_type in MMVQ_QUANT_TYPES
        and qweight_type2 in MMVQ_QUANT_TYPES
    ):
        ids = topk_ids.clamp_min(-1).to(torch.int32).contiguous()
        safe = flat.clamp_min(0)
        h = ggml_moe_a8_vec(
            x.contiguous(), w1, ids, top_k, qweight_type, w1.shape[1], num_tokens
        )
        h = _swiglu_clamped(h.float() + bias1[safe], alpha, limit).to(x.dtype)
        routed = ggml_moe_a8_vec(
            h, w2, ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        routed = routed.float() + bias2[safe]
    else:
        # One matmul per routed expert over the tokens it received.
        order = torch.argsort(flat, stable=True)
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        routed = torch.zeros(
            flat.numel(), x.shape[1], dtype=torch.float32, device=x.device
        )
        start = 0
        for e, n in zip(experts.tolist(), counts.tolist()):
            rows = order[start : start + n]
            start += n
            if e < 0:
                continue
            h = fused_mul_mat_gguf(x[rows // top_k], w1[e], qweight_type)
            h = _swiglu_clamped(h.float() + bias1[e], alpha, limit).to(x.dtype)
            out = fused_mul_mat_gguf(h, w2[e], qweight_type2)
            routed[rows] = out.float() + bias2[e]
    weights = topk_weights.masked_fill(topk_ids < 0, 0).float().unsqueeze(-1)
    return (routed.view(num_tokens, top_k, -1) * weights).sum(dim=1).to(x.dtype)


def fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    is_gated: bool = True,
    clamp_limit: float | None = None,
    in_host_memory: bool = False,
) -> torch.Tensor:
    def relu2(x: torch.Tensor) -> torch.Tensor:
        if clamp_limit is not None:
            # relu(c * tanh(x / c))^2, the soft clamp in FP32
            x = (clamp_limit * torch.tanh(x.float() / clamp_limit)).to(x.dtype)
        return torch.relu(x).square()

    def act(x: torch.Tensor, *, routed: bool = False):
        if not is_gated:
            if activation != "relu2":
                raise ValueError(f"Unsupported ungated activation: {activation}")
            activation_fn = relu2
        elif activation == "silu":
            activation_fn = silu_and_mul
        elif activation == "gelu":
            activation_fn = gelu_and_mul
        elif activation == "gelu_tanh":
            activation_fn = gelu_tanh_and_mul
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        if routed and _is_musa and not native_musa:
            x.masked_fill_(inactive.reshape(-1, 1), 0.0)
        return activation_fn(x)

    def sum_expert_outputs(out: torch.Tensor):
        if _is_cuda:
            apply_gguf_moe_weights(out, topk_weights, topk_ids)
        elif native_musa:
            _musa_apply_gguf_moe_weights(out, topk_weights, topk_ids)
        else:
            out.masked_fill_(inactive.reshape(-1, 1), 0.0)
            valid_weights = topk_weights.masked_fill(inactive, 0.0)
            out.view(*topk_ids.shape, -1).mul_(valid_weights.unsqueeze(-1))
        moe_sum(out.view(*topk_ids.shape, -1), out_hidden_states)

    native_musa = _is_musa and _musa_apply_gguf_moe_weights is not None
    if _is_musa and not native_musa:
        inactive = topk_ids < 0
    out_hidden_states = torch.empty_like(x)
    if qweight_type >= 1000:
        from sglang.srt.pascal import neo

        return neo.moe(
            x, w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, out_hidden_states
        )
    if _is_pascal_gguf() and not is_gated and clamp_limit:
        from sglang.srt.pascal import merged_steps

        merged = merged_steps.relu2_experts(
            x, w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, clamp_limit, out_hidden_states,
            in_host_memory=in_host_memory,
        )
        if merged is not None:
            return merged
    if _is_pascal_gguf() and x.shape[0] <= 64 and activation == "silu":
        from sglang.srt.pascal.moe_gguf import moe_gguf, moe_supported

        if moe_supported(x, w1, w2, qweight_type, qweight_type2):
            # fp32-dequant expert mat-vecs, SiLU and the weighted sum fused (2 launches)
            return moe_gguf(
                x, w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, out=out_hidden_states
            )
    if _is_pascal_gguf() and x.shape[0] <= 128 and activation == "silu":
        from sglang.kernels.ops.moe import gguf_l8_silu_moe as silu_moe

        if silu_moe.supports(x, w1, w2, qweight_type, qweight_type2):
            # Other widths (Qwen3.8 Flash Next: 2560 -> 640), and Q2_0 down. About 80 us a token at 320 a
            # card; the prompt kernel below takes 8-27 ms from 65 tokens on, as it reads each expert once.
            return silu_moe.gguf_l8_silu_moe(
                x, w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, out_hidden_states
            )
    if _is_pascal_gguf() and x.shape[0] > 64 and activation == "silu":
        from sglang.srt.pascal.moe_gguf import moe_gguf_prefill, moe_pf_supported

        if moe_pf_supported(x, w1, w2, qweight_type, qweight_type2):
            # experts grouped on the card, weights decoded per token tile, fp32 FMA
            # (4 launches instead of ~10 per expert and a host sync)
            return moe_gguf_prefill(
                x, w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, out=out_hidden_states
            )
    if _is_pascal_gguf() and x.shape[0] <= 64 and w2.shape[-1] in (432, 224) and qweight_type2 == 14:
        from sglang.srt.pascal.moe_gguf import unpack_q6r

        w2 = unpack_q6r(w2)  # Q6R rows the Pascal kernel did not take (rare)
    if _is_pascal_gguf() and x.shape[0] > 64:
        # sm_6x has no ggml_moe_a8 (MMQ) kernel: run each routed expert as one
        # matmul over the tokens it received
        return _pascal_moe_by_expert(
            x, w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, act, out_hidden_states
        )
    # unless we decent expert reuse we are better off running moe_vec kernel
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and x.shape[0] > 64
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        BLOCK_SIZE = ggml_moe_get_block_size(qweight_type)

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, BLOCK_SIZE, E, pad_expert_ids=_is_cuda
        )
        if _is_musa and not native_musa:
            # Released MMQ kernels inspect a slack block before their bound check.
            block_starts = (
                torch.arange(expert_ids.numel(), device=expert_ids.device) * BLOCK_SIZE
            )
            expert_ids.masked_fill_(block_starts >= num_tokens_post_padded, -1)
        out = ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        out = act(out, routed=True)
        out = ggml_moe_a8(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        # TODO(FlamingoPg): maybe we can use moe_sum_reduce here?
        sum_expert_outputs(out)
    elif qweight_type2 in MMVQ_QUANT_TYPES and qweight_type in MMVQ_QUANT_TYPES:
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]

        if _is_cuda or native_musa:
            # The vector ABI reads compact int32 IDs. Normal routes keep their
            # storage; exceptional int64 routes canonicalize negative IDs.
            safe_ids = (
                topk_ids.contiguous()
                if topk_ids.dtype == torch.int32
                else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
            )
        else:
            # Older vector kernels form weight addresses before checking -1.
            safe_ids = topk_ids.clamp_min(0)
        out = ggml_moe_a8_vec(x, w1, safe_ids, top_k, qweight_type, N, num_tokens)
        out = act(out, routed=True)

        out = ggml_moe_a8_vec(
            out, w2, safe_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        sum_expert_outputs(out)
    else:
        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                if ii < 0:
                    continue
                expert_up = w1[ii]

                out = fused_mul_mat_gguf(inp, expert_up, qweight_type)
                out = act(out)

                expert_down = w2[ii]
                current_state = fused_mul_mat_gguf(
                    out, expert_down, qweight_type2
                ).mul_(ww)
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            if current_hidden_state is None:
                out_hidden_states[tok].zero_()
            else:
                out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    elif qweight_type in DEQUANT_TYPES or qweight_type == PASCAL_Q8_0R:
        # Q8_0R holds the bytes of a Q8_0 row in another order.
        file_type = WeightType.Q8_0 if qweight_type == PASCAL_Q8_0R else qweight_type
        block_size, type_size = gguf.GGML_QUANT_SIZES[file_type]
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = ggml_dequantize(
            quant, qweight_type, hidden_size, x_flat.shape[0], dtype
        )
        return dequant.view(*x.shape, hidden_size)
    else:
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (
            qweight_type in UNQUANTIZED_TYPES
            or qweight_type in DEQUANT_TYPES
            or (qweight_type == gguf_types.Q2_0 and _is_pascal_gguf())
        ):
            qweight_type = WeightType(qweight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {qweight_type} in layer {layer}."
            )
        # For MergedColumnParallelLinear and QKVParallelLinear, we need to
        # materialize the padded weight parameter for CUDA Graph compatibility.
        self._create_padded_weight_param(layer)
        qweight = layer.qweight
        if (
            type(self) is GGUFLinearMethod  # an embedding may be a view of the file
            and qweight.is_floating_point()
            and qweight.dtype != self.params_dtype
        ):
            # A matmul needs the dtype of its input, not the one of the file.
            qweight.data = qweight.data.to(self.params_dtype)
        if _is_cuda:
            from sglang.srt.pascal import is_pascal

            if is_pascal():
                from sglang.srt.pascal.gguf import repack_linear_weights

                repack_linear_weights(layer, wide=self.params_dtype == torch.float16)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            widths = {data.shape[1] for data in data_container}
            if (
                # Quantized shards of different widths would share one padded tensor, and
                # apply() would copy each of them out of it on every step.
                (len(dtype) > 1 or len(widths) > 1)
                and _is_pascal_gguf()
                and os.environ.get("SGLANG_PASCAL_GGUF_SPLIT_MIXED", "1") != "0"
                # K-quant / Q8_0 shards only: the IQ lane-8 mat-vec over 4096 rows is slower than
                # the fp16 merge (IQ4_XS q at M=1 58 vs 41 us; Q4_K-Q6_K 28-34 us)
                and all(
                    t in UNQUANTIZED_TYPES
                    or t in (WeightType.Q4_K, WeightType.Q5_K, WeightType.Q6_K, WeightType.Q8_0)
                    or (t == WeightType.IQ4_XS and _pascal_neo())
                    for t in layer.qweight_type.shard_weight_type.values()
                )
            ):
                # Pascal: e.g. an IQ4_XS q_proj merged with BF16 (loaded as fp16) k/v keeps the
                # quantized shard packed; apply() runs one matmul per same-type run of shards
                # (IQ3_S full attention: 4608 x 2048 fp16 at ~42 us -> packed q + fp16 k/v)
                split = []
                for idx in _ordered_gguf_shard_ids(shard_id):
                    data = data_container[shard_id_map[idx]]
                    qt = layer.qweight_type.shard_weight_type[idx]
                    if split and split[-1][1] == qt and split[-1][0][-1].shape[1] == data.shape[1]:
                        split[-1][0].append(data)
                    else:
                        split.append([[data], qt])
                groups = []
                for parts, qt in split:
                    w = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                    w = w.to(qweight.device).contiguous()
                    if _pascal_split_repack is not None:
                        w, qt = _pascal_split_repack(w, qt, self.params_dtype == torch.float16)
                    groups.append((w, qt))
                qweight.data_container.clear()
                layer._gguf_split = groups
                placeholder = Parameter(torch.empty(0, dtype=torch.uint8, device=qweight.device), requires_grad=False)
                set_weight_attrs(placeholder, vars(qweight))
                placeholder.shard_id = _ordered_gguf_shard_ids(shard_id)
                layer.register_parameter("qweight", placeholder)
                return
            if len(dtype) > 1:
                # e.g. an IQ4_XS q_proj merged with BF16 (loaded as fp16) k/v: run the
                # quantized shards as fp16 too
                for idx, i in shard_id_map.items():
                    data = data_container[i]
                    if data.dtype == torch.uint8:
                        qt = layer.qweight_type.shard_weight_type[idx]
                        block, type_size = gguf.GGML_QUANT_SIZES[qt]
                        cols = data.shape[1] // type_size * block
                        dev = data if data.is_cuda else data.cuda()
                        data_container[i] = ggml_dequantize(
                            dev, qt, dev.shape[0], cols, torch.float16
                        ).to(data.device)
                        layer.qweight_type.shard_weight_type[idx] = WeightType.F16
                dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1, ValueError(
                f"Data container has mixed dtypes: {dtype}"
            )
            dtype = next(iter(dtype))
            # concat dim0 and pad dim1
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            # Pad the quantized weights to dense tensor, and create a map
            # with the location of each shard in the padded tensor.
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            # (dim0_start, dim0_end, dim1_size)
            shard_offset_map = dict[str, tuple[int, int, int]]()
            ordered_shard_ids = _ordered_gguf_shard_ids(shard_id)
            cursor = 0
            for idx in ordered_shard_ids:
                id_in_container = shard_id_map[idx]
                start = cursor
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
                cursor = end
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            padded_param.shard_id = ordered_shard_ids
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shard_id = layer.qweight.shard_id
        split = getattr(layer, "_gguf_split", None)
        if split is not None:
            res = [fused_mul_mat_gguf(x, w, qt) for w, qt in split]
            out = res[0] if len(res) == 1 else torch.cat(res, dim=-1)
            if bias is not None:
                out.add_(bias)
            return out

        if shard_id:
            # dequantize shard weights respectively
            qweight = layer.qweight
            groups = getattr(layer, "_gguf_shard_groups", None)
            if groups is None:
                # adjacent shards (rows are concatenated in this order) with the
                # same type and width run as one matmul
                groups = []
                for idx in _ordered_gguf_shard_ids(shard_id):
                    start, end, offset = qweight.shard_offset_map[idx]
                    qtype = layer.qweight_type.shard_weight_type[idx]
                    g = groups[-1] if groups else None
                    if g and g[1] == start and g[2] == offset and g[3] == qtype:
                        g[1] = end
                    else:
                        groups.append([start, end, offset, qtype])
                layer._gguf_shard_groups = groups
            result = [
                fused_mul_mat_gguf(x, qweight[start:end, :offset].contiguous(), qtype)
                for start, end, offset, qtype in groups
            ]
            out = result[0] if len(result) == 1 else torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            qweight_type = layer.qweight_type.weight_type
            out = fused_mul_mat_gguf(x, qweight, qweight_type)
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        # gate up proj
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        # gate down proj
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )

        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

        if extra_weight_attrs.get("with_bias"):
            for name, features in (
                ("w13_weight_bias", 2 * intermediate_size_per_partition),
                ("w2_weight_bias", hidden_size),
            ):
                bias = Parameter(
                    torch.zeros(num_experts, features, dtype=torch.float32),
                    requires_grad=False,
                )
                layer.register_parameter(name, bias)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        # Per-expert GGUF blocks are collected in data_container while loading;
        # stack them into the packed [experts, rows, bytes] tensors the kernels read.
        if hasattr(layer, "materialize_gguf_weights"):
            layer.materialize_gguf_weights()
        device = torch.device("cuda", torch.cuda.current_device()) if _is_cuda else None
        for name in ("w13_qweight", "w2_qweight"):
            param = getattr(layer, name)
            if isinstance(param, UninitializedParameter):
                raise RuntimeError(f"GGUF MoE {name} of {layer} was never loaded")
            if device is not None and param.device != device:
                param.data = param.data.to(device)
            param.data_container.clear() if hasattr(param, "data_container") else None
            if hasattr(param, "expert_data_map"):
                param.expert_data_map.clear()
        if device is not None:
            # the per-expert blocks were collected on the GPU: return their memory now, or the
            # KV cache is sized as if they were still there
            torch.cuda.empty_cache()
        if (
            _is_pascal_gguf()
            and layer.w2_qweight_type.weight_type == 14
            and layer.w2_qweight.dim() == 3
            and layer.w2_qweight.shape[2] in (420, 210)
        ):
            from sglang.srt.pascal import moe_gguf as _pm

            if _pm.enabled():
                # 16-byte aligned Q6_K rows for the Pascal decode kernel (+12 B a row)
                layer.w2_qweight.data = _pm.repack_q6k_down(layer.w2_qweight.data)
        if _is_pascal_gguf():
            from sglang.srt.pascal import neo

            if neo.enabled() and not getattr(layer, "_pascal_host_experts", False):
                t1, t2 = layer.w13_qweight_type, layer.w2_qweight_type
                new = neo.take_weights(
                    layer.w13_qweight.data, layer.w2_qweight.data, t1.weight_type, t2.weight_type
                )
                if new is not None:
                    layer.w13_qweight.data, layer.w2_qweight.data, t1.weight_type, t2.weight_type = new
                    del new
                    torch.cuda.empty_cache()
                    return
                logger.info("Neo expert kernels: types %s / %s stay on the JIT kernels", t1.weight_type, t2.weight_type)
        if _is_pascal_gguf():
            from sglang.srt.pascal import moe_gguf as _pm

            if _pm.enabled() and os.environ.get("SGLANG_PASCAL_IQ3S_REPACK", "0") == "1":
                for wn, tn in (("w13_qweight", "w13_qweight_type"), ("w2_qweight", "w2_qweight_type")):
                    w, tp = getattr(layer, wn), getattr(layer, tn)
                    if tp.weight_type == 21 and w.dim() == 3 and w.shape[2] % 110 == 0:
                        # IQ3_S rows the Pascal lane-8 kernels read with wide loads (+2 B a 256):
                        # prefill +6% (read 1060 vs 1000 tok/s), decode -2%, so off by default
                        w.data = _pm.repack_iq3s(w.data)
                        tp.weight_type = _pm.IQ3SR

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        moe_runner_config = self.moe_runner_config
        expected = (
            ("silu", "gelu", "gelu_tanh") if moe_runner_config.is_gated else ("relu2",)
        )
        assert moe_runner_config.activation in expected, (
            "GGUF experts support gated SiLU or GELU, or ungated squared ReLU, got "
            f"{moe_runner_config.activation} with is_gated={moe_runner_config.is_gated}."
        )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        topk_weights, topk_ids, _ = topk_output
        gemm1_alpha = moe_runner_config.gemm1_alpha
        if gemm1_alpha is not None or hasattr(layer, "w13_weight_bias"):
            if gemm1_alpha is None or not hasattr(layer, "w13_weight_bias"):
                raise NotImplementedError(
                    "GGUF experts support biases and the clamped SwiGLU only together (GPT-OSS)."
                )
            return StandardCombineInput(
                hidden_states=fused_moe_gguf_gpt_oss(
                    x=x,
                    w1=layer.w13_qweight,
                    w2=layer.w2_qweight,
                    bias1=layer.w13_weight_bias,
                    bias2=layer.w2_weight_bias,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    qweight_type=layer.w13_qweight_type.weight_type,
                    qweight_type2=layer.w2_qweight_type.weight_type,
                    alpha=gemm1_alpha,
                    limit=moe_runner_config.gemm1_clamp_limit,
                )
            )
        w1, w2, staged = layer.w13_qweight, layer.w2_qweight, None
        in_host_memory = getattr(layer, "_pascal_host_experts", False)
        if in_host_memory:
            from sglang.srt.pascal.host_experts import staged_experts

            # SGLANG_PASCAL_HOST_EXPERTS layer and a big batch: run on a VRAM copy
            staged = staged_experts(layer, x.shape[0])
            if staged is not None:
                w1, w2 = staged[1]["w13_qweight"], staged[1]["w2_qweight"]
            slots = layer._pascal_expert_slots
            if staged is None and slots is not None and slots.holds(topk_ids):
                # ids become slots of the layer's VRAM copies
                w1, w2, topk_weights, topk_ids = slots.resident(topk_weights, topk_ids)
                in_host_memory = False
            elif staged is not None:
                in_host_memory = False

        def run(w1, w2, topk_ids):
            return fused_moe_gguf(
                x=x,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                qweight_type=layer.w13_qweight_type.weight_type,
                qweight_type2=layer.w2_qweight_type.weight_type,
                activation=moe_runner_config.activation,
                is_gated=moe_runner_config.is_gated,
                clamp_limit=(
                    None
                    if moe_runner_config.is_gated
                    else moe_runner_config.gemm1_clamp_limit
                ),
                in_host_memory=in_host_memory,
            )

        if in_host_memory and slots is not None and slots.can_run_in_pieces():
            in_host_memory = False
            output = slots.run_in_pieces(run, topk_ids).to(x.dtype)
        elif in_host_memory and w1.numel() == 0:  # split_layer: no tensor has every expert
            raise RuntimeError(
                f"{topk_ids.numel()} routes in a captured graph need as many "
                "SGLANG_PASCAL_EXPERT_SLOTS (or a lower --cuda-graph-max-bs-decode)"
            )
        else:
            output = run(w1, w2, topk_ids)
        if staged is not None:
            from sglang.srt.pascal.host_experts import release_staged

            release_staged(staged[0])
        return StandardCombineInput(hidden_states=output)


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]

        return apply_gguf_embedding(
            x, qweight, qweight_type, hidden_size, dtype=self.params_dtype
        )


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]


# =============================================================================
# NPU-specific implementations for Ascend hardware
# =============================================================================
def ggml_dequantize_ascend(
    qweight: torch.Tensor,
    qweight_type: int,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize GGML quantized weights for NPU.

    Uses gguf library's reference implementation which supports all GGML formats
    and is guaranteed to be correct. The dequantization runs on CPU during model
    loading, then the dequantized weights are transferred to NPU for inference.
    """

    # Move to CPU for dequantization using gguf library
    qweight_cpu = qweight.cpu().numpy()

    # Use gguf library's dequantize (supports all GGML formats)
    dequant_np = gguf_dequantize(qweight_cpu, qweight_type)

    # Convert to torch and move to target device
    result = torch.from_numpy(dequant_np).to(dtype=dtype, device=qweight.device)
    result = result.reshape(rows, cols)

    return result


class GGUFLinearAscendMethod(LinearMethodBase):
    """Linear method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            raise ValueError(
                f"Unsupported GGUF quantization type {WeightType(qweight_type)} in layer."
            )
        self._create_padded_weight_param(layer)
        # Pre-dequantize weights for faster inference
        self._pre_dequantize_weights(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1
            dtype = next(iter(dtype))
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            shard_offset_map = dict[str, tuple[int, int, int]]()
            for idx in shard_id:
                id_in_container = shard_id_map[idx]
                start = sum(x.size(0) for x in data_container[:id_in_container])
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def _pre_dequantize_weights(self, layer: torch.nn.Module):
        """Pre-dequantize GGML weights to FP16 for faster inference.

        This eliminates runtime dequantization overhead at the cost of more memory.
        """
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type

        if qweight_type in UNQUANTIZED_TYPES and qweight.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            layer.dequantized_weight = qweight
            return

        shard_id = getattr(qweight, "shard_id", None)
        has_shard_offset = hasattr(qweight, "shard_offset_map")

        if shard_id and has_shard_offset:
            # Handle sharded weights (QKV merged)
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            dequant_shards = []
            for idx in shard_id:
                start, end, offset = qweight.shard_offset_map[idx]
                shard_qtype = layer.qweight_type.shard_weight_type[idx]
                shard_data = qweight[start:end, :offset].contiguous()

                block_size, type_size = gguf.GGML_QUANT_SIZES[shard_qtype]
                shape = (
                    shard_data.shape[0],
                    shard_data.shape[1] // type_size * block_size,
                )
                dequant = ggml_dequantize_ascend(
                    shard_data, shard_qtype, *shape, self.params_dtype
                )
                dequant_shards.append(dequant)

            dequant_weight = torch.cat(dequant_shards, dim=0)
        else:
            # Handle single weight
            block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
            shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
            dequant_weight = ggml_dequantize_ascend(
                qweight, qweight_type, *shape, self.params_dtype
            )

        layer.dequantized_weight = dequant_weight

        if hasattr(layer, "qweight"):
            del layer.qweight
        if hasattr(layer, "qweight_type"):
            del layer.qweight_type

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Use pre-dequantized weight (always available after process_weights_after_loading)
        weight = layer.dequantized_weight
        out = x @ weight.T
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEAscendMethod(FusedMoEMethodBase):
    """MoE method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        self.w13_kernel = NPUUnquantMoEMethod()
        self.w2_kernel = NPUUnquantMoEMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

        # Store params_dtype for pre-dequantization
        self.params_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module):
        """Pre-dequantize MoE weights to FP16 for faster inference."""

        if hasattr(layer, "materialize_gguf_weights"):
            layer.materialize_gguf_weights()

        # Check if weights are actually loaded (not still UninitializedParameter/empty)
        w13_qweight = layer.w13_qweight
        w13_qtype = layer.w13_qweight_type.weight_type

        # Pre-dequantize w13 weights (gate+up projections)
        if w13_qtype not in UNQUANTIZED_TYPES:
            num_experts = w13_qweight.shape[0]
            w13_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w13_qtype]

            for e in range(num_experts):
                qweight_cpu = w13_qweight[e].cpu().numpy()
                rows = w13_qweight[e].shape[0]
                cols = w13_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w13_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w13_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w13_dequant_list.append(dequant)

            w13_full = torch.stack(w13_dequant_list, dim=0)
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_qweight.data), persistent=False
            )

        # Pre-dequantize w2 weights (down projection)
        w2_qweight = layer.w2_qweight
        w2_qtype = layer.w2_qweight_type.weight_type

        if w2_qtype not in UNQUANTIZED_TYPES:
            num_experts = w2_qweight.shape[0]
            w2_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w2_qtype]

            for e in range(num_experts):
                qweight_cpu = w2_qweight[e].cpu().numpy()
                rows = w2_qweight[e].shape[0]
                cols = w2_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w2_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w2_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w2_dequant_list.append(dequant)

            w2_full = torch.stack(w2_dequant_list, dim=0)

            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_qweight.data), persistent=False
            )

        if hasattr(layer, "w2_qweight"):
            del layer.w2_qweight
        if hasattr(layer, "w13_qweight"):
            del layer.w13_qweight

        # GGUF keeps full (non-intermediate-sharded) expert weights, so the
        # Ascend finalize has to all-gather the hidden dim on its own.
        from sglang.srt.hardware_backend.npu.moe import (
            standard_dispatch as ascend_dispatch,
        )

        ascend_dispatch.set_finalize_all_gather(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        layer.w13_kernel = self.w13_kernel
        layer.w2_kernel = self.w2_kernel
        moe_runner_config.layer = layer
        moe_runner_config.use_tp_all_gather_activation = True
        self.moe_runner_config = moe_runner_config
        backend = get_moe_runner_backend()
        if backend.is_auto():
            backend = MoeRunnerBackend.ASCEND
        self.runner = MoeRunner(backend, moe_runner_config)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

        quant_info = AscendQuantInfo(
            w13_weight=layer.w13_dequant,
            w2_weight=layer.w2_dequant,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
            w13_scale_bias=getattr(layer, "w13_scale_bias", None),
            w2_scale_bias=getattr(layer, "w2_scale_bias", None),
        )
        return self.runner.run(dispatch_output, quant_info)


class GGUFEmbeddingAscendMethod(GGUFLinearAscendMethod):
    """Embedding method for GGUF on Ascend NPU."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return torch.embedding(layer.dequantized_weight, x)
