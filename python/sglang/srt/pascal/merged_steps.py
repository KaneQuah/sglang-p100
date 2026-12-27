"""Merged kernels for the small steps of a decode layer on Pascal.

A launch costs about 10 us on a P100 before it does much, and a NemoChonk token makes some 2,800 of
them. The helpers here run several operations as one launch; each returns None where its kernel does
not apply, and the caller then runs the separate operations. ``SGLANG_PASCAL_MERGED_STEPS=0`` turns
all of them off.
"""

from __future__ import annotations

import torch

from sglang.srt.environ import envs
from sglang.srt.pascal import is_pascal


def enabled(x: torch.Tensor) -> bool:
    return x.is_cuda and is_pascal() and envs.SGLANG_PASCAL_MERGED_STEPS.get()


class LinearGroup:
    """GGUF linears without bias that read the same input, in one launch.

    The kernel's list holds the weights' addresses from the first call on: call ``reset`` if they are replaced.
    ``relu2_clamp`` > 0 also applies NemoChonk's soft-clamped squared ReLU to the outputs.
    """

    def __init__(self, *linears: torch.nn.Module, relu2_clamp: float = 0.0):
        self.linears = linears
        self.relu2_clamp = relu2_clamp
        self._matrices: list[tuple[torch.Tensor, int, int]] | None = None
        self._table: torch.Tensor | None = None

    def reset(self) -> None:
        self._matrices = self._table = None

    def _collect(self) -> list[tuple[torch.Tensor, int, int]]:
        matrices = []
        for linear in self.linears:
            weight = linear.qweight
            if linear.bias is not None or weight.shard_id or weight.dim() != 2:
                return []
            qtype = linear.qweight_type.weight_type
            if weight.dtype not in (torch.uint8, torch.float16):
                return []
            matrices.append((weight.data, qtype, weight.shape[0]))
        return matrices

    def __call__(self, x: torch.Tensor) -> torch.Tensor | None:
        """[T, rows of all linears], or None."""
        if not enabled(x) or x.dtype != torch.float16:
            return None
        from sglang.kernels.ops.gemm import gguf_l8_multi_mv as mv

        if self._matrices is None:
            self._matrices = self._collect()
        types = tuple(qtype for _, qtype, _ in self._matrices)
        if not types or not mv.supports(x.shape[0], x.shape[1], types):
            return None
        if self._table is None:
            self._table = mv.matrix_table(self._matrices, x.shape[1])
        rows = sum(rows for _, _, rows in self._matrices)
        return mv.gguf_l8_multi_mv(x, self._table, rows, self.relu2_clamp)


# The routing kernel's launch settings change above this, which would compile it again while serving.
_ROUTE_MAX_TOKENS = 128


def merges_routing(logits: torch.Tensor) -> bool:
    return enabled(logits) and logits.shape[0] <= _ROUTE_MAX_TOKENS


def router_logits(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor | None:
    """x [T, K] fp16 @ gate [N, K].T fp32 for a few tokens, or None."""
    from sglang.kernels.ops.gemm import fp32_mv as mv

    if (
        not enabled(x)
        or x.dtype != torch.float16
        or x.shape[0] > 2
        or not mv.supports(x.shape[1])
    ):
        return None
    return mv.fp32_mv(x, gate)


def layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor | None:
    """LayerNorm of x [T, D] fp16 in FP32 arithmetic, back to fp16, or None."""
    if not enabled(x) or x.dtype != torch.float16 or x.dim() != 2:
        return None
    from sglang.kernels.ops.layernorm import layer_norm_fp16 as norm

    if not norm.supports(x.shape[1]):
        return None
    return norm.layer_norm_fp16(x, weight, bias, eps)


def sparse_mqa(
    q,
    scale: float,
    index_q,
    index_w,
    caches,
    req_to_token,
    requests,
    seq_lens,
    topk: int,
    width: int,
    tickets,
) -> torch.Tensor | None:
    """A decode step of token-sparse MQA (``TokenSparseMQA.decode``), or None."""
    if not enabled(q) or q.shape[0] > tickets.numel():
        return None
    from sglang.kernels.ops.attention import sdsa_decode_pascal as sdsa

    if any(c.dtype != torch.float16 for c in caches) or not sdsa.supports(
        q, index_q, topk
    ):
        return None
    return sdsa.sdsa_decode(
        q,
        scale,
        index_q,
        index_w,
        caches,
        req_to_token,
        requests.long(),
        seq_lens.long(),
        topk,
        width,
        tickets,
    )


# The per-route kernel reads an expert once a route; above the first limit, experts in VRAM are grouped
# and read once per tile of routes. Experts in RAM then run one by one, each as a matmul over its
# tokens: over PCIe the reads decide (a 100-token prompt took 440 ms per layer, against 10 ms in VRAM).
_RELU2_MAX_TOKENS = 128
_RELU2_MAX_TOKENS_HOST = 64


def relu2_experts(
    x,
    w1,
    w2,
    topk_weights,
    topk_ids,
    up_type: int,
    down_type: int,
    clamp: float,
    out,
    in_host_memory: bool = False,
) -> torch.Tensor | None:
    """Ungated squared-ReLU experts, routed and summed into ``out`` [T, H], or None."""
    if not enabled(x) or not x.shape[0]:
        return None
    from sglang.kernels.ops.moe import gguf_l8_relu2_moe as moe

    if not moe.supports(x, w1, w2, up_type, down_type):
        return None
    args = (x, w1, w2, topk_weights, topk_ids, up_type, down_type, clamp, out)
    limit = _RELU2_MAX_TOKENS_HOST if in_host_memory else _RELU2_MAX_TOKENS
    if x.shape[0] <= limit:
        return moe.gguf_l8_relu2_moe(*args)
    if in_host_memory:
        return None
    from sglang.kernels.ops.moe import gguf_relu2_moe_prefill as prefill

    return prefill.gguf_relu2_moe_prefill(*args)
