"""Token-sparse MQA of decode steps on a P100 (NemoChonk): CUDA JIT kernels, three launches.

Score the causal index keys, pick each row's best ones, attend to them in place. The other
implementation of this contract is the torch one in srt/layers/attention/sdsa_triton_backend.py: any
shape and device, 29 launches and 460 us a row on a P100, always at the length of the longest context.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Shapes the .cuh is written for: query heads x width, index heads x width.
QUERY = (8, 256)
INDEX = (4, 128)
MAX_TOPK = 40 * 64  # kFewKeys * kMaxSplits of hot_attn_pascal.cuh
_KEYS_A_BLOCK = 40


@cache_once
def _module() -> Module:
    return load_jit(
        "sdsa_decode_pascal",
        cuda_files=["attention/sdsa_decode_pascal.cuh"],
        cuda_wrappers=[("run", "sdsa_decode_pascal_run")],
    )


def supports(q: torch.Tensor, index_q: torch.Tensor, topk: int) -> bool:
    return (
        q.dtype == index_q.dtype == torch.float16
        and tuple(q.shape[1:]) == QUERY
        and tuple(index_q.shape[1:]) == INDEX
        and 0 < topk <= MAX_TOPK
    )


def sdsa_decode(
    q: torch.Tensor,
    scale: float,
    index_q: torch.Tensor,
    index_w: torch.Tensor,
    caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    req_to_token: torch.Tensor,
    requests: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int,
    width: int,
    tickets: torch.Tensor,
) -> torch.Tensor:
    """q [R, 8, 256] over each row's ``topk`` best keys among its first min(seq_len, width) tokens.

    ``caches``: keys and values [slots, 1, 256] and index keys [slots, 128], fp16. ``index_w``
    [R, 4] fp32 only ranks keys, so its scale does not matter. ``tickets``: int32, at least R, zero before
    the first call; every call leaves it zero.
    """
    rows, device = q.shape[0], q.device
    splits = -(-topk // _KEYS_A_BLOCK)

    def scratch(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=device)

    keys, values, index_keys = caches
    out = torch.empty_like(q)
    _module().run(
        q,
        index_q,
        index_w,
        keys,
        values,
        index_keys,
        req_to_token,
        requests,
        seq_lens,
        scratch(rows, (width + 3) // 4 * 4, dtype=torch.int32),
        scratch(rows, topk, dtype=torch.int32),
        scratch(rows, dtype=torch.int32),
        scratch(rows * splits * 2048, dtype=torch.float32),
        scratch(rows * splits * 16, dtype=torch.float32),
        tickets,
        out,
        width,
        scale,
    )
    return out
