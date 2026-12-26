"""Whole Qwen MoE block for verify windows of a few rows on Pascal, experts split by rows over 2 cards
(``kernels/jit/csrc/moe/gguf_moe_window_neo.cuh``: Project Neo's window kernels, MIT, (c) 2026 JahadTK).

``moe_block`` takes 1-2 rows. Past those the per-op path took ~7 launches and ~200 us a layer at 4 rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.pascal import moe_block

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MIN_ROWS, MAX_ROWS = 3, 16
_IN_BLOCKS = 65  # one task a warp: 256 router rows, 256 shared gate|up pairs, the shared gate
_SCRATCH: dict[torch.device, torch.Tensor] = {}


@cache_once
def _module() -> Module:
    return load_jit(
        "gguf_moe_window_neo_c16",
        cuda_files=["moe/gguf_moe_window_neo.cuh"],
        cuda_wrappers=[
            ("run", "gguf_moe_window_run"),
            ("scratch", "gguf_moe_window_scratch"),
        ],
    )


def _scratch(device: torch.device) -> torch.Tensor:
    if device not in _SCRATCH:
        _SCRATCH[device] = torch.zeros(
            int(_module().scratch()), dtype=torch.int32, device=device
        )
    return _SCRATCH[device]


def run(
    x: torch.Tensor, plan: dict, ntok: Optional[torch.Tensor] = None
) -> torch.Tensor:
    scratch, out = _scratch(x.device), torch.empty_like(x)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    _module().run(
        x, plan["rw"], plan["sgw"], plan["sgu"], plan["sdn"], plan["w1"], plan["w2"],
        scratch[:1] if ntok is None else ntok, scratch, out,
        plan["t1"], plan["t2"], int(ntok is not None), _IN_BLOCKS, sms,
    )
    return out


def _takes(plan: dict) -> bool:
    return (
        plan["t1"] in (12, 13)
        and plan["t2"] in (12, 13, 114)
        and plan["e0"] == 0
        and plan["w1"].shape[:2] == (256, 512)
        and plan["w2"].shape[:2] == (256, 2048)
    )


def block_forward(
    block, hidden_states: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """Partial (pre all-reduce) output of the MoE block, or None when this path does not apply."""
    rows, dim = hidden_states.shape
    if not MIN_ROWS <= rows <= MAX_ROWS or dim != 2048:
        return None
    if hidden_states.dtype != torch.float16:
        return None
    plan = moe_block._block_plan(block)
    if plan is None or not _takes(plan):
        return None
    ntok = moe_block._ntok(forward_batch)
    return run(hidden_states.contiguous(), plan, ntok)
