"""Whole Qwen MoE block for verify windows of a few rows on Pascal, experts split by rows over 2 cards
(``kernels/jit/csrc/moe/gguf_moe_window_neo.cuh``: Project Neo's window kernels, MIT, (c) 2026 JahadTK).

``moe_block`` takes 1-2 rows. Past those the per-op path took ~7 launches and ~200 us a layer at 4 rows.

On a card with 56 SMs (P100) steps of 1 to ``SGLANG_PASCAL_MOE_STREAM_ROWS`` rows run in
``kernels/jit/csrc/moe/gguf_moe_stream_pascal.cuh`` (404 Engine's expert kernel, MIT), which asks for each weight
row before the one in hand is used up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.pascal import moe_block

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MIN_ROWS, MAX_ROWS = 3, 16
_IN_BLOCKS = (
    65  # one task a warp: 256 router rows, 256 shared gate|up pairs, the shared gate
)
_SCRATCH: dict[torch.device, torch.Tensor] = {}
_STREAM_MAX_ROWS, _STREAM_SMS = 8, 56
_STREAM_STATE: dict[torch.device, torch.Tensor] = {}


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


@cache_once
def _stream_module() -> Module:
    return load_jit(
        "gguf_moe_stream_pascal",
        cuda_files=["moe/gguf_moe_stream_pascal.cuh"],
        cuda_wrappers=[
            ("run", "gguf_moe_stream_run"),
            ("state", "gguf_moe_stream_state"),
            ("ones", "gguf_moe_stream_ones"),
            ("slot", "gguf_moe_stream_slot"),
        ],
    )


def _stream_state(device: torch.device) -> torch.Tensor:
    """What the kernel keeps between launches; one stream of launches a card may use it."""
    if device not in _STREAM_STATE:
        state = torch.zeros(
            int(_stream_module().state()), dtype=torch.int32, device=device
        )
        state[: int(_stream_module().ones())] = -1
        _STREAM_STATE[device] = state
    return _STREAM_STATE[device]


def stream_takes(rows: int, plan: dict, device: torch.device) -> bool:
    return (
        rows <= min(envs.SGLANG_PASCAL_MOE_STREAM_ROWS.get(), _STREAM_MAX_ROWS)
        and plan["t2"] in (13, 114)
        and torch.cuda.get_device_properties(device).multi_processor_count
        == _STREAM_SMS
    )


class StreamStart(NamedTuple):
    """What the streamed kernel's first two launches leave in its scratch: shared gate (-1 for a
    padding row) [T], routing weights and experts [T * 8], shared gate|up products [T * 256]."""

    sg: torch.Tensor
    wt: torch.Tensor
    order: torch.Tensor
    hsh: torch.Tensor


def stream_start(rows: int, device: torch.device) -> StreamStart:
    scratch, slot = _scratch(device), _stream_module().slot
    sg, wt, order, hsh = (
        scratch[int(slot(i)) :][: rows * n] for i, n in enumerate((1, 8, 8, 256))
    )
    f32 = torch.float32
    return StreamStart(sg.view(f32), wt.view(f32), order, hsh.view(f32))


def run_stream(
    x: torch.Tensor,
    plan: dict,
    ntok: Optional[torch.Tensor] = None,
    started: bool = False,
) -> torch.Tensor:
    """``started``: ``stream_start`` holds this step's values already."""
    scratch, out = _scratch(x.device), torch.empty_like(x)
    _stream_module().run(
        x,
        plan["rw"],
        plan["sgw"],
        plan["sgu"],
        plan["sdn"],
        plan["w1"],
        plan["w2"],
        scratch[:1] if ntok is None else ntok,
        scratch,
        _stream_state(x.device),
        out,
        plan["t1"],
        plan["t2"],
        int(ntok is not None),
        0 if started else _IN_BLOCKS,
    )
    return out


def run(
    x: torch.Tensor, plan: dict, ntok: Optional[torch.Tensor] = None
) -> torch.Tensor:
    scratch, out = _scratch(x.device), torch.empty_like(x)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    _module().run(
        x,
        plan["rw"],
        plan["sgw"],
        plan["sgu"],
        plan["sdn"],
        plan["w1"],
        plan["w2"],
        scratch[:1] if ntok is None else ntok,
        scratch,
        out,
        plan["t1"],
        plan["t2"],
        int(ntok is not None),
        _IN_BLOCKS,
        sms,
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


def _plan(block, hidden_states: torch.Tensor) -> Optional[dict]:
    if hidden_states.shape[1] != 2048 or hidden_states.dtype != torch.float16:
        return None
    plan = moe_block._block_plan(block)
    return plan if plan is not None and _takes(plan) else None


def stream_plan(block, hidden_states: torch.Tensor) -> Optional[dict]:
    """The block's weights if the streamed kernel takes these rows, else None."""
    rows = hidden_states.shape[0]
    if rows > _STREAM_MAX_ROWS:
        return None
    plan = _plan(block, hidden_states)
    if plan is None or not stream_takes(rows, plan, hidden_states.device):
        return None
    return plan


def stream_forward(
    block, hidden_states: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """``block_forward`` for 1-8 rows in the streamed kernel, or None when it does not apply."""
    from sglang.srt.pascal import hc_step

    plan = stream_plan(block, hidden_states)
    if plan is None:
        return None
    x = hidden_states.contiguous()
    if hc_step.take_moe(x, plan):
        return run_stream(x, plan, started=True)
    return run_stream(x, plan, moe_block._ntok(forward_batch))


def block_forward(
    block, hidden_states: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """Partial (pre all-reduce) output of the MoE block, or None when this path does not apply."""
    if not MIN_ROWS <= hidden_states.shape[0] <= MAX_ROWS:
        return None
    plan = _plan(block, hidden_states)
    if plan is None:
        return None
    return run(hidden_states.contiguous(), plan, moe_block._ntok(forward_batch))
