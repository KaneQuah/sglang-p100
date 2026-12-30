"""NemoChonk's keys and values in system RAM, one copy for all cards, so that the context is not held to the VRAM left.

A token's sparse attention reads its 2,048 best earlier keys and values and scores the small index keys of all of them.
So only the index keys stay in VRAM (int8, 130 bytes a token and layer), and the keys and values go to pinned RAM as
q8_0 rows (544 bytes). The model has one KV head, which every tensor-parallel rank computes for itself: the ranks map
the same RAM. They run in step and hand out the same slots, so both write the same rows, and a slot is only reused
after an all-reduce that follows its last read on the other rank.

SGLANG_PASCAL_KV_HOST: auto (default) does this when the VRAM pool is shorter than --context-length, 1 always, 0 never.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
from typing import Optional

import psutil
import torch
from torch.distributed import ProcessGroup

from sglang.kernels.ops.attention import sdsa_host_pascal as kernels
from sglang.srt.environ import envs
from sglang.srt.pascal import kv_host

logger = logging.getLogger(__name__)

INDEX_BYTES = kernels.INDEX[1] + 2  # an index key and its scale
_SPARE_TOKENS = 1024  # of a pool for one context, for what is not freed yet when the next chunk is placed

_active = False  # decided once, when the pool is sized


def active() -> bool:
    return _active


def covers(text_config, tp_size: int) -> bool:
    """Whether the kernels are written for this model's shapes on ``tp_size`` cards."""
    if getattr(text_config, "model_type", None) != "nemochonk":
        return False
    return (
        (text_config.num_attention_heads // tp_size, text_config.head_dim)
        == kernels.QUERY
        and (text_config.index_num_heads, text_config.index_head_dim) == kernels.INDEX
        and text_config.index_topk <= kernels.MAX_TOPK
    )


def ram_bytes_per_token(layers: int) -> int:
    return 2 * layers * kernels.row_bytes(envs.SGLANG_PASCAL_KV_HOST_BITS.get())


def pool_tokens(
    *,
    vram_bytes: int,
    vram_tokens: int,
    ram_bytes: int,
    layers: int,
    context_len: int,
    max_total_tokens: Optional[int],
) -> int:
    """Tokens of a pool in RAM, or 0 for a pool in VRAM, which would hold ``vram_tokens`` in ``vram_bytes``."""
    mode = kv_host.mode()
    if mode == "0" or (mode != "1" and vram_tokens >= context_len):
        return 0
    wanted = max_total_tokens or context_len + _SPARE_TOKENS
    tokens = min(
        wanted,
        vram_bytes // (INDEX_BYTES * layers),
        ram_bytes // ram_bytes_per_token(layers),
    )
    # auto never makes the pool smaller
    return tokens if tokens > 0 and (mode == "1" or tokens > vram_tokens) else 0


def decide(
    *,
    vram_bytes: int,
    vram_tokens: int,
    layers: int,
    context_len: int,
    max_total_tokens: Optional[int],
    group: Optional[ProcessGroup],
) -> int:
    """``pool_tokens`` with the RAM that is free now, the same on all ranks; collective over ``group``."""
    global _active
    reserve = int(envs.SGLANG_PASCAL_KV_HOST_RESERVE_GB.get() * (1 << 30))
    ram_bytes = max(0, psutil.virtual_memory().available - reserve)
    tokens = pool_tokens(
        vram_bytes=vram_bytes,
        vram_tokens=vram_tokens,
        ram_bytes=ram_bytes,
        layers=layers,
        context_len=context_len,
        max_total_tokens=max_total_tokens,
    )
    if group is not None:
        agreed = torch.tensor([tokens], dtype=torch.int64)
        torch.distributed.all_reduce(
            agreed, op=torch.distributed.ReduceOp.MIN, group=group
        )
        tokens = int(agreed[0])
    _active = tokens > 0
    if _active:
        logger.info(
            "Keys and values in system RAM: %d tokens (%d in VRAM), %.2f GiB of RAM with %d bits a value, "
            "%.2f GiB of VRAM a card for the index keys; %.2f GiB of RAM and %.2f GiB of VRAM could be used",
            tokens,
            vram_tokens,
            tokens * ram_bytes_per_token(layers) / (1 << 30),
            envs.SGLANG_PASCAL_KV_HOST_BITS.get(),
            tokens * layers * INDEX_BYTES / (1 << 30),
            ram_bytes / (1 << 30),
            vram_bytes / (1 << 30),
        )
        if tokens < context_len:
            logger.warning(
                "The pool in system RAM holds %d tokens, less than --context-length %d.",
                tokens,
                context_len,
            )
    return tokens


_mappings: list[mmap.mmap] = []  # stay mapped and pinned while the process lives


def allocate(
    nbytes: int, *, device: torch.device, group: Optional[ProcessGroup], rank: int
) -> torch.Tensor:
    """uint8 [nbytes], zero, on ``device`` but in pinned RAM that all ranks of ``group`` share; collective."""
    from sglang.srt.distributed.device_communicators import pascal_host_ar

    nbytes = -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE
    if device.type != "cuda":
        return torch.zeros(nbytes, dtype=torch.uint8, device=device)
    if group is None or torch.distributed.get_world_size(group) == 1:
        memory = mmap.mmap(-1, nbytes)
    else:
        memory = pascal_host_ar._map_shared(group=group, rank=rank, nbytes=nbytes)
    _mappings.append(memory)
    host = ctypes.addressof(ctypes.c_char.from_buffer(memory))
    with torch.cuda.device(device):
        pointer = pascal_host_ar._module().register(host, nbytes)
    storage = torch._C._construct_storage_from_data_pointer(pointer, device, nbytes)
    return torch.empty(0, dtype=torch.uint8, device=device).set_(
        storage, 0, (nbytes,), (1,)
    )
