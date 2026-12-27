"""Qwen4's n-gram embedding layer of a verify step (1-8 or 16 tokens a request) in one launch after its two
projections: ``kernels/jit/csrc/mamba/ple_step_pascal.cuh``. ~225 us -> ~15 us for 2 tokens on a P100.

``SGLANG_PASCAL_PLE_STEP=0`` turns it off.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_TYPES = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
WIDTHS = (*range(1, 9), 16)  # the kernel's cases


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
        and batch.tokens_per_seq in WIDTHS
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


# ---- bookkeeping around the step (kernels/jit/csrc/mamba/ple_glue_pascal.cuh) ----


@cache_once
def _glue():
    return load_jit(
        "ple_glue_pascal",
        cuda_files=["mamba/ple_glue_pascal.cuh"],
        cuda_wrappers=[("prep", "ple_prep_pascal"), ("commit", "ple_commit_pascal")],
    )


_INTS = (torch.int32, torch.int64)


def _opt(t: Optional[torch.Tensor], n: int, like: torch.Tensor) -> torch.Tensor:
    return like.new_empty(0) if t is None else t.reshape(-1)[:n].contiguous()


def prep(tokens, lens, slots, loc, ngram, W: int, eos: int):
    """The verify step's layout: (lengths, valid_rows, req_indices, token_offsets, valid_tokens, state_indices,
    context [R, 2 + W], windows [T, 3]), with every token's context stored in the pool; None: not applicable."""
    h, inter = ngram.context, ngram.intermediate_context
    T, dev = tokens.shape[0], tokens.device
    if not (_enabled() and T and W <= 16 and inter is not None and h.shape[1] == 2 and h.is_contiguous()):
        return None
    R = T // W
    if inter.shape[0] < R or inter.shape[1] < W or not inter.is_contiguous():
        return None
    args = tokens.contiguous(), _opt(lens, R, tokens), slots[:R].contiguous(), _opt(loc, T, tokens)
    if any(a.dtype not in _INTS for a in args):
        return None
    i64 = lambda *s: torch.empty(s, dtype=torch.int64, device=dev)  # noqa: E731
    flag = lambda n: torch.empty(n, dtype=torch.bool, device=dev)  # noqa: E731
    req, off, ln, slot, ctx, win, rows, toks = i64(T), i64(T), i64(R), i64(R), i64(R, 2 + W), i64(T, 3), flag(R), flag(T)
    _glue().prep(*args, h, req, off, ln, slot, ctx, win, rows, toks, inter, inter.stride(0), int(eos), W)
    return ln, rows, req, off, toks, slot, ctx, win


def commit(conv, ngram, dst, steps, dst2, steps2) -> bool:
    """The accepted token's conv window and context into slot ``dst`` (and ``dst2``), or False."""
    if not _enabled() or conv is None or ngram is None or conv.conv_state is None or ngram.context is None:
        return False
    s, i, c, ci = conv.conv_state, conv.intermediate_conv_state, ngram.context, ngram.intermediate_context
    if i is None or ci is None or c.shape[1] != 2 or not all(t.is_contiguous() for t in (s, i, c, ci)):
        return False
    if s.dtype != i.dtype or s.shape[2] * s.shape[3] * s.element_size() % 16 or ci.shape[:2] != i.shape[1:3]:
        return False
    if c.shape[0] != s.shape[1] or (dst2 is None) != (steps2 is None):
        return False
    args = [dst, steps, steps.new_empty(0) if dst2 is None else dst2, steps.new_empty(0) if steps2 is None else steps2]
    if any(a.dtype not in _INTS or not a.is_cuda for a in args):
        return False
    if steps.numel():
        _glue().commit(s, i, c, ci, *(a.contiguous() for a in args))
    return True
