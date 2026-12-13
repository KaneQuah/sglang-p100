"""Whole Qwen MoE block (router, routed GGUF experts, Q8_0 shared expert) for
1-4 decode rows on Pascal, one CUDA launch (``kernels/jit/csrc/moe/gguf_moe_block_pascal.cuh``).

Replaces, a layer: router mat-vec, softmax top-k, padded-row mask, EP id
remap, gate_up + SiLU and down + weighted sum of the routed experts, the
shared expert's gate_up, SiLU, down and sigmoid gate, and the add (~10
launches). An expert picked by several rows is read once for all of them.

SGLANG_PASCAL_MOE_BLOCK=0 turns it off; SGLANG_PASCAL_MOE_BLOCK_FUSED=0 runs
the three phases as three launches instead of one launch with grid barriers.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

MAX_ROWS = 4
# Rows up to which IQ / Q8_0 / Q6_K expert pairs use the fused block: none by default, the per-op
# lane-8 kernels win end to end (IQ3_S plain decode 84 vs 79 tok/s, 2 chats 122 vs 117).
_L8_MAX_ROWS = int(os.environ.get("SGLANG_PASCAL_MOE_BLOCK_L8_MAX_ROWS", "0"))
# Rows up to which the block runs Q4_K / Q5_K + Q6R pairs (Q6_K down) and the other K-quant pairs:
# past these the block's 4-row grid (189 vs 107 us routed, L30) loses to the per-op kernels:
# Q4_K_XL plain decode 4 streams +2% with both at 2 vs at 4
_Q6R_MAX_ROWS = int(os.environ.get("SGLANG_PASCAL_MOE_BLOCK_Q6R_MAX_ROWS", "2"))
_KQ_MAX_ROWS = int(os.environ.get("SGLANG_PASCAL_MOE_BLOCK_KQ_MAX_ROWS", "2"))
_PAIRS = {(12, 13): 0, (12, 114): 1, (13, 114): 2, (13, 13): 3, (12, 12): 4}
# lane-8 formats (IQ*, Q8_0, IQ4_NL, raw Q6_K): the kL8 kernels decode them with the type read at
# run time, paired with each other or with Q4_K / Q5_K (/ Q6R down) on the other side (fp32 only)
_L8 = frozenset((8, 14, 16, 17, 18, 19, 20, 21, 121, 22, 23, 29))
_L8_PAIRS = {("L", "L"): 5, ("L", 12): 6, ("L", 13): 7, ("L", 114): 8, (12, "L"): 9, (13, "L"): 10}
_L8_PAIR = 5


def _pair(t1: int, t2: int):
    a = "L" if t1 in _L8 else t1
    b = "L" if t2 in _L8 else t2
    if "L" in (a, b):
        return _L8_PAIRS.get((a, b))
    return _PAIRS.get((t1, t2))
_SCR_FLOATS = 4 * 256 * 2 + 16 + 4 * 8 * 512


_MODE = None  # tests: 0 = 3 launches, 1 = fused, 2 / 3 / 4 = phase A / B / C only


def enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_MOE_BLOCK", "1") != "0"


_H2 = None  # tests: override SGLANG_PASCAL_MOE_BLOCK_H2


def _h2() -> int:
    if _H2 is not None:
        return int(_H2)
    from sglang.srt.pascal import has_fast_fp16

    return int(os.environ.get("SGLANG_PASCAL_MOE_BLOCK_H2", "1" if has_fast_fp16() else "0") != "0")


def _fused() -> int:
    return int(os.environ.get("SGLANG_PASCAL_MOE_BLOCK_FUSED", "1") != "0")


@cache_once
def _module() -> Module:
    return load_jit(
        "gguf_moe_block_pascal",
        cuda_files=["moe/gguf_moe_pascal.cuh", "moe/gguf_moe_block_pascal.cuh"],
        cuda_wrappers=[
            ("run", "gguf_moe_block_pascal_run"),
            ("occupancy", "gguf_moe_block_pascal_occupancy"),
        ],
    )


class _DevState:
    def __init__(self, dev: torch.device):
        self.scr = torch.zeros(_SCR_FLOATS, dtype=torch.float32, device=dev)
        # one barrier counter per (type pair, row bucket): a counter's launches
        # must all use the same grid
        self.ctr = torch.zeros((len(_PAIRS) + len(_L8_PAIRS)) * 4, dtype=torch.int64, device=dev)
        self.ntok = torch.zeros(1, dtype=torch.int32, device=dev)
        self.sms = torch.cuda.get_device_properties(dev).multi_processor_count
        self.grid: dict = {}

    def grid_for(self, t1: int, t2: int, mt: int, h2: int = 0, split: int = 0) -> int:
        key = (t1, t2, mt, h2, split)
        g = self.grid.get(key)
        if g is None:
            occ = int(_module().occupancy(t1, t2, mt | (h2 << 4) | (split << 5)))
            g = self.grid[key] = max(1, occ) * self.sms
        return g


_STATE: dict = {}


def _state(dev: torch.device) -> _DevState:
    s = _STATE.get(dev)
    if s is None:
        s = _STATE[dev] = _DevState(dev)
    return s


def run(
    x: torch.Tensor,
    router_w: torch.Tensor,
    sgate_w: torch.Tensor,
    sh_gu: torch.Tensor,
    sh_down: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    type1: int,
    type2: int,
    e0: int,
    ntok: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x [T <= 4, 2048] fp16 -> this rank's partial MoE block output [T, 2048]
    (routed experts e0 .. e0 + E - 1 plus this rank's shared-expert slice)."""
    dev = x.device
    st = _state(dev)
    T = x.shape[0]
    mt = 2 if T <= 2 else 4
    t2 = _type2(type2, w2)
    if out is None:
        out = torch.empty_like(x)
    use_ntok = ntok is not None
    nt = ntok if use_ntok else st.ntok
    fused = _fused() if _MODE is None else _MODE
    h2 = _h2() if _pair(type1, t2) < _L8_PAIR else 0  # the lane-8 kernels are fp32 only
    split = int(w1.shape[1] == 512)  # experts split across 2 ranks (I = 256 here)
    grid = st.grid_for(type1, t2, mt, h2, split) if fused == 1 else 2 * st.sms
    # fp16x2 (HFMA2) dot products: bit 4 of the mode; own barrier counter (own grid)
    ci = (_pair(type1, t2) * 2 + (mt == 4)) * 2 + h2
    _module().run(
        x, router_w, sgate_w.reshape(-1), sh_gu, sh_down, w1, w2, nt, st.scr,
        st.ctr[ci : ci + 1], out, type1, t2, e0, int(use_ntok), grid, int(fused) | (h2 << 4),
    )
    return out


def _type2(type2: int, w2: torch.Tensor) -> int:
    # Q6_K down rows repacked at load (432 / 224 B) are Q6R (114), not lane-8 raw Q6_K
    return 114 if (type2 == 14 and w2.shape[2] in (432, 224)) else type2


def supported_types(type1: int, type2: int, w2: torch.Tensor) -> bool:
    return _pair(type1, _type2(type2, w2)) is not None


def _block_plan(block):
    """Weights of a Qwen2MoeSparseMoeBlock the kernel takes, or None (cached on the block)."""
    plan = getattr(block, "_pascal_moe_block_plan", False)
    if plan is not False:
        return plan
    plan = None
    try:
        from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _k

        ex = block.experts
        se = block.shared_expert
        ok = (
            enabled()
            and se is not None
            and not block.enable_shared_expert_fusion
            and block.shared_expert_gate is not None
            and hasattr(ex, "w13_qweight")
            and hasattr(ex, "w13_qweight_type")
            and hasattr(se.gate_up_proj, "qweight")
            and hasattr(se.down_proj, "qweight")
        )
        if ok:
            w1, w2 = ex.w13_qweight, ex.w2_qweight
            t1, t2 = ex.w13_qweight_type.weight_type, ex.w2_qweight_type.weight_type
            gu, dn = se.gate_up_proj, se.down_proj
            gu_groups = getattr(gu, "_gguf_shard_groups", None)
            offs = getattr(gu.qweight, "shard_offset_map", None) or {}
            gu_types = set(getattr(gu.qweight_type, "shard_weight_type", {}).values())
            rw = block.gate.weight
            sgw = block.shared_expert_gate.weight
            ok = (
                supported_types(t1, t2, w2)
                and w1.dim() == 3 and w1.shape[1] in (1024, 512) and w2.dim() == 3 and w2.shape[1] == 2048
                and w1.shape[0] == w2.shape[0] and w1.is_contiguous() and w2.is_contiguous()
                and gu_types == {_k.Q8_0R}
                and gu.qweight.shape[0] == 512 and gu.qweight.shape[1] >= 2176
                and all(size == 2176 for (_, _, size) in offs.values())
                and dn.qweight_type.weight_type == _k.Q8_0R
                and dn.qweight.shape[0] == 2048 and dn.qweight.shape[1] >= 272
                and rw.dtype == torch.float16 and tuple(rw.shape) == (256, 2048) and rw.is_contiguous()
                and sgw.dtype == torch.float16 and sgw.numel() == 2048
                and block.topk.topk_config.top_k == 8
                and block.topk.topk_config.renormalize
                and getattr(block.topk.topk_config, "correction_bias", None) is None
            )
            # rows 0..255 gate, 256..511 up
            if ok:
                order = sorted(offs.values())
                ok = len(order) == 2 and order[0][:2] == (0, 256) and order[1][:2] == (256, 512)
                ok = ok and list(offs.keys()) and sorted(offs.items(), key=lambda kv: kv[1][0])[0][0] in (0, "0", "gate")
            if ok:
                # all 256 experts here (split across ranks by rows): no offset
                e0 = 0 if w1.shape[0] == 256 else ex._expert_storage_rank * ex._num_local_routed
                plan = dict(
                    rw=rw, sgw=sgw.reshape(-1).contiguous(), sgu=gu.qweight, sdn=dn.qweight,
                    w1=w1, w2=w2, t1=int(t1), t2=_type2(int(t2), w2), e0=int(e0),
                )
    except Exception as e:  # noqa: BLE001 - any unexpected layout: the generic path
        logger.warning("Pascal MoE block: layer %s not taken (%r)", getattr(block, "layer_id", "?"), e)
        plan = None
    if plan is None and enabled():
        logger.info("Pascal MoE block: layer %s stays on the per-op path", getattr(block, "layer_id", "?"))
    block._pascal_moe_block_plan = plan
    return plan


def _ntok(forward_batch):
    try:
        from sglang.srt.layers.moe.topk import get_forward_context, has_forward_context

        n = None
        if has_forward_context():
            get_bound = get_forward_context().moe_num_token_non_padded
            if get_bound is not None:
                n = get_bound()
        elif forward_batch is not None:
            n = forward_batch.moe_num_token_non_padded()
    except Exception:  # noqa: BLE001
        return None
    if n is None or n.dtype != torch.int32 or n.numel() != 1:
        return None
    return n.reshape(1)


def block_forward(block, hidden_states: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """Partial (pre all-reduce) output of the MoE block for <= 4 rows, or None."""
    T = hidden_states.shape[0]
    if not (0 < T <= MAX_ROWS) or hidden_states.dtype != torch.float16 or hidden_states.shape[1] != 2048:
        return None
    plan = _block_plan(block)
    if plan is None:
        return None
    if T > _L8_MAX_ROWS and _pair(plan["t1"], plan["t2"]) >= _L8_PAIR:
        return None  # the lane-8 block costs ~2x per row past 2 rows; per-op kernels win there
    if T > (_Q6R_MAX_ROWS if plan["t2"] == 114 else _KQ_MAX_ROWS):
        return None
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    return run(
        x, plan["rw"], plan["sgw"], plan["sgu"], plan["sdn"], plan["w1"], plan["w2"],
        plan["t1"], plan["t2"], plan["e0"], ntok=_ntok(forward_batch),
    )
