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

    ``relu2_clamp`` > 0 also applies NemoChonk's soft-clamped squared ReLU to the outputs.
    """

    def __init__(self, *linears: torch.nn.Module, relu2_clamp: float = 0.0):
        self.linears = linears
        self.relu2_clamp = relu2_clamp
        self._matrices: list[tuple[torch.Tensor, int, int]] | None = None
        self._table: torch.Tensor | None = None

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
