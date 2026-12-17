"""Qwen4's n-gram embedding layer of a verify step (up to 8 tokens a request) in one launch after its two
projections: ``kernels/jit/csrc/mamba/ple_step_pascal.cuh``. ~225 us -> ~15 us for 2 tokens on a P100.

``SGLANG_PASCAL_PLE_STEP=0`` turns it off.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_TYPES = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
MAX_W = 8


@cache_once
def _enabled() -> bool:
    from sglang.srt.pascal import is_pascal

    return os.environ.get("SGLANG_PASCAL_PLE_STEP", "1") != "0" and is_pascal()


@cache_once
def _module():
    return load_jit(
        "ple_step_pascal", cuda_files=["mamba/ple_step_pascal.cuh"], cuda_wrappers=[("run", "ple_step_pascal_run")]
    )


def _weights(ple) -> torch.Tensor:
    w = getattr(ple, "_pascal_step_w", None)
    if w is None:
        w = torch.cat(
            [1.0 + n.weight.data.float().reshape(-1) for n in (ple.norm_key, ple.norm_query, ple.norm_conv)]
            + [ple.conv1d.weight.data.float().reshape(-1)]
        )
        ple._pascal_step_w = w
    return w


def supported(ple, hidden: torch.Tensor, batch) -> bool:
    return (
        _enabled()
        and batch.mode.is_target_verify()
        and hidden.dtype == torch.float16
        and hidden.dim() == 2
        and hidden.is_contiguous()
        and 0 < batch.tokens_per_seq <= MAX_W
        and 0 < batch.processed_tokens == batch.physical_tokens == hidden.shape[0]
        and (ple.hc_count, ple.hidden_size, ple.conv_kernel_size, ple.short_conv_dilation) == (4, 2048, 4, 3)
        and ple.norm_key.eps == ple.norm_query.eps == ple.norm_conv.eps
    )


def step(ple, hidden, embeddings, batch, state: torch.Tensor, inter: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """hidden + the layer's output, with every token's conv window stored in ``inter``; None: not applicable."""
    if state.dtype not in _TYPES or not state.is_contiguous():
        return None
    if inter is not None and (inter.dtype != state.dtype or not inter[0].is_contiguous()):
        return None
    embeddings = embeddings()
    key, value = ple.key_proj(embeddings)[0], ple.value_proj(embeddings)[0]
    if key.dtype != torch.float16 or value.dtype != torch.float16:
        key, value = key.half(), value.half()
    out = torch.empty_like(hidden)
    idx = batch.intermediate_state_indices
    idx = idx.to(torch.int32).contiguous() if idx is not None else None
    _module().run(
        key.contiguous(), hidden, value.contiguous(), _weights(ple), state, batch.state_indices.long().contiguous(),
        batch.valid_tokens.contiguous(), inter.data_ptr() if inter is not None else 0,
        idx.data_ptr() if idx is not None else 0, inter.stride(0) if inter is not None else 0, out,
        batch.tokens_per_seq, ple.norm_key.eps, _TYPES[state.dtype],
    )
    return out
