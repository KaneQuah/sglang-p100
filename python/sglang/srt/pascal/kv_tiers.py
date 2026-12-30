"""8-bit keys and values that start in VRAM and go on in system RAM, for models that read their whole history.

Qwen3.8 27B, Ornith 1.5 (every fourth layer) and Muse Glimmer 1.5 (13 of 52 layers) look at every earlier token for
every token they write, so there is no hot part to cache as for the sparse attention of Qwen4 and NemoChonk. What
helps is to keep as much as possible on the cards: rows take 8 bits a value instead of 16, and only the slots that do
not fit are in RAM. Every written token reads those over PCIe, a prompt once per chunk.

A slot's place is fixed: the first ``cut`` of the pool are in VRAM. A fresh pool hands out low slots first, so a short
chat starts on the cards; once slots have been freed and reused, a chat can have some in RAM earlier than it must.

SGLANG_PASCAL_KV_HOST=1 turns it on; auto, the default, does not, because this has not run on the cards yet.
"""

from __future__ import annotations

import logging
from bisect import bisect_right
from typing import Callable, Optional

import psutil
import torch
from torch.distributed import ProcessGroup

from sglang.kernels.ops.attention import tiered_attn_pascal as kernels
from sglang.srt.environ import envs
from sglang.srt.pascal import kv_host

logger = logging.getLogger(__name__)

MODEL_TYPES = ("qwen3_5_text", "qwen3_5_moe_text", "muse_glimmer")
_SPARE_TOKENS = 1024  # of a pool for one context, for what is not freed yet when the next chunk is placed

_cut: Optional[int] = None  # slots in VRAM; None: the pool is an ordinary one


def active() -> bool:
    return _cut is not None


def cut() -> int:
    assert _cut is not None
    return _cut


def covers(text_config) -> bool:
    """Whether the kernels are written for this model."""
    if getattr(text_config, "model_type", None) not in MODEL_TYPES:
        return False
    heads, kv_heads = text_config.num_attention_heads, text_config.num_key_value_heads
    return (
        heads % kv_heads == 0
        and kernels.heads_a_block(heads // kv_heads) > 0
        and text_config.head_dim in kernels.DIMS
    )


def layer_bytes(kv_heads: int, dim: int) -> int:
    """A token's keys and values in one layer, on one card."""
    return 2 * kv_heads * kernels.row_bytes(dim)


def split(
    *,
    wanted: int,
    vram_bytes: int,
    ram_bytes: int,
    token_bytes: int,
    other_bytes: Callable[[int], int],
) -> tuple[int, int]:
    """(tokens of the pool, how many of them in VRAM), at most ``wanted``.

    ``other_bytes``: VRAM that a pool of so many tokens needs besides these rows (sliding-window layers)."""

    def in_vram(tokens: int) -> int:
        return (vram_bytes - other_bytes(tokens)) // token_bytes

    def missing(tokens: int) -> int:
        return tokens - in_vram(tokens) - ram_bytes // token_bytes

    tokens = max(0, bisect_right(range(wanted + 1), 0, key=missing) - 1)
    return tokens, max(0, min(tokens, in_vram(tokens)))


def decide(
    *,
    vram_bytes: int,
    token_bytes: int,
    other_bytes: Callable[[int], int],
    context_len: int,
    max_total_tokens: Optional[int],
    ranks: int,
    group: Optional[ProcessGroup],
) -> int:
    """Tokens of the pool, the same on all ranks, or 0 to leave it as it is; collective over ``group``."""
    global _cut
    if kv_host.mode() != "1":
        return 0
    reserve = int(envs.SGLANG_PASCAL_KV_HOST_RESERVE_GB.get() * (1 << 30))
    ram_bytes = max(0, psutil.virtual_memory().available - reserve) // ranks
    tokens, in_vram = split(
        wanted=max_total_tokens or context_len + _SPARE_TOKENS,
        vram_bytes=vram_bytes,
        ram_bytes=ram_bytes,
        token_bytes=token_bytes,
        other_bytes=other_bytes,
    )
    if group is not None:
        agreed = torch.tensor([tokens, in_vram], dtype=torch.int64)
        torch.distributed.all_reduce(
            agreed, op=torch.distributed.ReduceOp.MIN, group=group
        )
        tokens, in_vram = agreed.tolist()
    if tokens <= 0:
        raise RuntimeError(
            f"No room for keys and values: {vram_bytes / (1 << 30):.2f} GiB of VRAM and {ram_bytes / (1 << 30):.2f} "
            "GiB of RAM a card. Raise --mem-fraction-static, or with sliding-window layers lower "
            "--swa-full-tokens-ratio."
        )
    _cut = in_vram
    kv_host.leave_in_vram()  # for the other pools
    logger.info(
        "8-bit keys and values in VRAM and system RAM: %d tokens, the first %d in VRAM (%.2f GiB a card), "
        "%d in RAM (%.2f GiB a card)",
        tokens,
        in_vram,
        in_vram * token_bytes / (1 << 30),
        tokens - in_vram,
        (tokens - in_vram) * token_bytes / (1 << 30),
    )
    if tokens < context_len:
        logger.warning(
            "The pool holds %d tokens, less than --context-length %d.",
            tokens,
            context_len,
        )
    return tokens
