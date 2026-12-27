"""Fused Gated DeltaNet decode / MTP-verify step for Pascal (CUDA JIT, one kernel).

Replaces, per GDN layer and step, the Triton chain
  decode: unpack+conv1d update -> packed recurrent decode -> gated RMSNorm
  verify: unpack -> conv1d update (+windows) -> qkv split -> recurrent verify
          (+per-token states) -> gated RMSNorm
which on sm_60 launches 1-warp CTAs (64 per layer at batch 1) and costs
~10-15 us a launch. See ``kernels/jit/csrc/attention/gdn_pascal.cuh``.

``SGLANG_PASCAL_GDN_STEP=0`` turns it off.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_TICKETS: dict = {}
_TICKET_ROWS = 4096
_CONV_DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}


def enabled() -> bool:
    return os.environ.get("SGLANG_PASCAL_GDN_STEP", "1") != "0"


def _cfg(rows: int) -> tuple[int, int]:
    # (warps, v splits); overridable for tuning
    env = os.environ.get("SGLANG_PASCAL_GDN_CFG")
    if env:
        nw, vs = env.split(",")
        return int(nw), int(vs)
    return (8, 4)


@cache_once
def _module() -> Module:
    return load_jit(
        "gdn_pascal",
        cuda_files=["attention/gdn_pascal.cuh"],
        cuda_wrappers=[("step", "gdn_pascal_step")],
    )


def _tickets(device: torch.device) -> torch.Tensor:
    # [qk tickets | o tickets]; the kernel leaves them zeroed after each call.
    t = _TICKETS.get(device)
    if t is None:
        t = _TICKETS[device] = torch.zeros(2 * _TICKET_ROWS, dtype=torch.int32, device=device)
    return t


def gdn_step(
    qkvz: torch.Tensor,  # [N*T, 2*H*K + 2*HV*V] fp16 or fp32
    ba: torch.Tensor,  # [N*T, 2*HV] fp16
    conv_state: torch.Tensor,  # [slots, qkv_dim, 3] (strided ok)
    conv_w: torch.Tensor,  # [qkv_dim, 4] fp32 contiguous
    A_log: torch.Tensor,  # [HV] fp32
    dt_bias: torch.Tensor,  # [HV] fp32
    ssm: torch.Tensor,  # [slots, HV, V, K] fp32
    slots: torch.Tensor,  # [N] int32
    norm_w: torch.Tensor,  # [V] fp32
    *,
    H: int,
    HV: int,
    T: int,
    eps: float,
    scale: float,
    inter: Optional[torch.Tensor] = None,  # [spec_slots, steps, HV, V, K] fp32
    inter_idx: Optional[torch.Tensor] = None,  # [N] int32
    iconv: Optional[torch.Tensor] = None,  # [spec_slots, steps, qkv_dim, 3] view
    tuples: Optional[tuple] = None,  # lossless verify (u [s,T,HV,V], k [s,T,HV,K], g [s,T,HV]) fp32
    round_beta: bool = False,
    gate_silu: bool = False,
    out_tiled: bool = False,  # heads written [r, H, V] (out_proj loaded shard-tiled), not [H, r, V]
    cfg: Optional[tuple[int, int]] = None,
    out_dtype: torch.dtype = torch.float16,
    verify: Optional[bool] = None,  # default T > 1; True for a 1-token verify (adaptive steps=0)
) -> torch.Tensor:
    rows = qkvz.shape[0]
    n = rows // T
    dev = qkvz.device
    nw, vs = cfg or _cfg(rows)
    out = torch.empty((rows, HV * 128), dtype=out_dtype, device=dev)
    scratch = (
        torch.empty((rows, HV * 128), dtype=torch.float32, device=dev) if vs > 1 else out
    )
    if verify is None:
        verify = T > 1
    if inter is None and tuples is None:
        assert not verify, "verify needs the per-step buffers"
        inter, inter_idx, iconv = ssm, slots, conv_state
    if inter is None:
        inter = ssm
    tu, tk, tg = tuples if tuples is not None else (ssm, ssm, ssm)
    _module().step(
        qkvz, ba, conv_state, conv_w, A_log, dt_bias, ssm, slots, inter, inter_idx,
        iconv, norm_w, out, scratch, _tickets(dev), tu, tk, tg, int(tuples is not None),
        n, T, H, HV, nw, vs, _CONV_DTYPE[conv_state.dtype], int(round_beta),
        int(gate_silu) | (int(out_tiled) << 1) | (int(verify) << 2), float(eps), float(scale),
    )
    return out


PREFILL = os.environ.get("SGLANG_PASCAL_GDN_PREFILL", "1") != "0"
_logged = _logged_prompt = False
_why_seen: set = set()


def _why(reason: str) -> None:
    # one log line per fallback reason, so a silently skipped path is visible
    if reason not in _why_seen:
        _why_seen.add(reason)
        from sglang.srt.utils.log_utils import rank0_log

        rank0_log(f"Pascal fused GDN step not used: {reason}")
    return None


def _params(mod) -> tuple:
    attn = mod.attn
    key = (attn.conv_weights.data_ptr(), mod.norm.weight.data_ptr())
    cached = getattr(mod, "_pascal_gdn_params", None)
    if cached is None or cached[0] != key:
        w = attn.conv_weights
        cached = mod._pascal_gdn_params = (
            key,
            w.reshape(w.shape[0], -1).float().contiguous(),
            attn.A_log.float().contiguous(),
            attn.dt_bias.float().contiguous(),
            mod.norm.weight.float().contiguous(),
        )
    return cached[1:]


@cache_once
def _prefill_module() -> Module:
    return load_jit(
        "gdn_prefill_pascal",
        cuda_files=["attention/gdn_prefill_pascal.cuh"],
        cuda_wrappers=[("run", "gdn_prefill_pascal")],
    )


def gdn_prefill(
    qkvz, ba, conv_state, conv_w, A_log, dt_bias, ssm, cu, slots, norm_w,
    *, H: int, HV: int, eps: float, scale: float, snap=None, snap_slot=None, gate_silu=False, out_tiled=False,
) -> torch.Tensor:
    """[rows, HV*V] for prompts cu[n]..cu[n+1]; advances both states of slots[n] in place. With ``snap_slot[n]`` >= 0
    the recurrent state after ``snap[n]`` tokens of sequence n is also written to that slot."""
    rows, dev, N = qkvz.shape[0], qkvz.device, slots.shape[0]
    if snap is None:
        snap = snap_slot = torch.full((N,), -1, dtype=torch.int32, device=dev)
    u = torch.empty((rows, (2 * H + HV) * 128), dtype=torch.float32, device=dev)
    g = torch.empty((rows, HV, 2), dtype=torch.float32, device=dev)
    out = torch.empty((rows, HV * 128), dtype=qkvz.dtype, device=dev)
    _prefill_module().run(
        qkvz, ba, conv_state, conv_w, A_log, dt_bias, ssm, cu, slots, snap, snap_slot, norm_w, u, g, out,
        N, H, HV, _CONV_DTYPE[conv_state.dtype], int(gate_silu), int(out_tiled), float(eps), float(scale),
    )
    return out


def _prompt(mod, qkvz, ba, forward_batch, lab, md, conv, ssm, H, HV):
    rows = qkvz.shape[0]
    real = forward_batch.global_num_token_non_padded_cpu
    if getattr(lab, "prefill_graph_metadata", None) is not None or (real is not None and real < rows):
        return _why("prompt in a graph or with padded rows")
    cu, slots = md.query_start_loc, md.mamba_cache_indices
    track = md.has_mamba_track_mask
    plan = getattr(md, "_pascal_snap", None)  # once a forward
    if plan is None:
        n = cu.shape[0] - 1
        snap = torch.full((n,), -1, dtype=torch.int32, device=cu.device)
        at = snap
        if track and md.track_ssm_h_dst.numel():
            at = md.track_chunk_idx.to(torch.int32) * lab.mamba_chunk_size
            snap = snap.index_copy(0, md.track_ssm_h_batch_src, md.track_ssm_h_dst.to(torch.int32))
        plan = md._pascal_snap = (cu.to(torch.int32), slots[:n].to(torch.int32), at, snap)
    cu, slots, at, snap = plan
    if track:
        conv[md.conv_states_mask_indices] = qkvz[md.track_conv_indices, : conv.shape[1]].transpose(1, 2).to(conv.dtype)
    conv_w, A_log, dt_bias, norm_w = _params(mod)
    out = gdn_prefill(
        qkvz, ba, conv, conv_w, A_log, dt_bias, ssm, cu, slots, norm_w,
        H=H, HV=HV, eps=mod.norm.eps, scale=128**-0.5, snap=at, snap_slot=snap,
        gate_silu=getattr(mod.norm, "activation", "swish") != "sigmoid",
        out_tiled=bool(getattr(mod, "_shard_tiled", lambda: False)()),
    )
    if track and md.track_ssm_final_src.numel():
        ssm[md.track_ssm_final_dst] = ssm[md.track_ssm_final_src]
    global _logged_prompt
    if not _logged_prompt:
        _logged_prompt = True
        from sglang.srt.utils.log_utils import rank0_log

        rank0_log("Pascal GDN prompt kernels (SGLANG_PASCAL_GDN_PREFILL=0 to disable)")
    return out


def try_forward(mod, qkvz, ba, forward_batch) -> Optional[torch.Tensor]:
    """Fused decode / verify GDN for a Qwen3.5-style GatedDeltaNet module.

    Returns the gated-normed core output [rows, HV*V] (input of out_proj), or
    None when this batch / configuration is not covered (caller falls back)."""
    global _logged
    mode = forward_batch.forward_mode
    is_verify = mode.is_target_verify()
    is_prompt = not is_verify and forward_batch.logical_forward_mode.is_extend()
    if is_prompt and (not PREFILL or is_in_prefill_graph_scope()):
        return None
    if not (mode.is_decode() or is_verify or is_prompt):
        return None
    if not (isinstance(qkvz, torch.Tensor) and isinstance(ba, torch.Tensor)):
        return _why("tuple projections")
    attn = mod.attn
    if (
        mod.head_k_dim != 128
        or mod.head_v_dim != 128
        or qkvz.dtype not in (torch.float16, torch.float32)
        or ba.dtype != torch.float16
        or qkvz.stride(-1) != 1
        or ba.stride(-1) != 1
        or attn.bias is not None
        or attn.activation not in ("silu", "swish")
        or attn.conv_weights is None
        or attn.conv_weights.numel() != attn.conv_weights.shape[0] * 4
        or getattr(mod.norm, "activation", "swish") not in ("sigmoid", "swish", "silu")
    ):
        return _why(f"layer shape/dtype qkvz {qkvz.dtype} {tuple(qkvz.shape)} {qkvz.stride()}")
    from sglang.srt.model_executor.forward_context import get_attn_backend

    lab = get_attn_backend()
    lab = getattr(lab, "linear_attn_backend", lab)
    md = getattr(lab, "forward_metadata", None)
    if md is None or getattr(lab, "mis_metadata", None) is not None:
        return _why("no metadata / MIS")
    if getattr(md, "replayssm_write_pos", None) is not None:
        return _why("replayssm")
    HV = ba.shape[1] // 2
    H = (qkvz.shape[1] - 2 * HV * 128) // 256
    rows = qkvz.shape[0]
    if H <= 0 or HV % H or qkvz.shape[1] != 2 * H * 128 + 2 * HV * 128:
        return None
    if attn.conv_weights.shape[0] != 2 * H * 128 + HV * 128:
        return None
    cache = lab.state_layer_cache(attn.layer_id)
    conv = cache.conv[0]
    ssm = cache.temporal
    if (
        ssm.dtype != torch.float32
        or ssm.dim() != 4
        or ssm.shape[1:] != (HV, 128, 128)
        or ssm.stride()[1:] != (128 * 128 * 1, 128, 1)
        or conv.dtype not in _CONV_DTYPE
        or conv.dim() != 3
        or conv.shape[2] != 3
    ):
        return _why(f"state pool ssm {ssm.dtype} {tuple(ssm.shape)} conv {conv.dtype} {tuple(conv.shape)}")
    cache_indices = md.mamba_cache_indices
    if is_prompt:
        return _prompt(mod, qkvz, ba, forward_batch, lab, md, conv, ssm, H, HV)
    T = 1
    inter = inter_idx = iconv = None
    tuples = None
    round_beta = True
    if is_verify:
        T = forward_batch.spec_info.draft_token_num
        if (T > 8 and T != 16) or rows % T:
            return _why(f"verify rows {rows} T {T}")
        if md.retrieve_parent_token is not None:
            return _why("tree verify (retrieve_parent_token)")
        tu = getattr(cache, "intermediate_ssm_u", None)
        if tu is not None:
            tk, tg = cache.intermediate_ssm_k, cache.intermediate_ssm_g
            if not (
                tu.dtype == tk.dtype == tg.dtype == torch.float32
                and tu.dim() == 4 and tk.dim() == 4 and tg.dim() == 3
                and tu.shape[2:] == (HV, 128) and tk.shape[2:] == (HV, 128)
                and tu.stride()[2:] == (128, 1) and tk.stride()[2:] == (128, 1)
                and tg.stride(2) == 1
            ):
                return _why(f"lossless tuple layout u {tuple(tu.shape)} k {tuple(tk.shape)} g {tuple(tg.shape)}")
            tuples = (tu, tk, tg)
        elif getattr(cache, "intermediate_ssm", None) is None:
            return _why("verify state layout (no intermediate_ssm)")
        pool = lab.state_pool
        if (
            getattr(cache, "replayssm_rawv", None) is not None
            and getattr(pool, "replayssm_spec_fold", False)
            and not getattr(pool, "replayssm_is_kda", False)
        ) or (
            getattr(cache, "replayssm_d", None) is not None
            and getattr(pool, "replayssm_cache_base", None) is not None
            and not getattr(pool, "replayssm_is_kda", False)
        ):
            return _why("replayssm verify")
        inter = cache.intermediate_ssm if tuples is None else ssm.unsqueeze(1)
        iconv = cache.intermediate_conv_window[0]
        if (
            inter.dtype != torch.float32
            or inter.dim() != 5
            or inter.stride()[2:] != (128 * 128, 128, 1)
            or iconv.dim() != 4
            or iconv.dtype != conv.dtype
        ):
            return _why(f"verify buffers inter {inter.dtype} {tuple(inter.shape)} {inter.stride()} iconv {iconv.dtype} {tuple(iconv.shape)}")
        from sglang.srt.layers.attention.linear.utils import (
            select_verify_intermediate_state_indices,
        )

        n = rows // T
        ci = cache_indices
        inter_idx = select_verify_intermediate_state_indices(
            lab.verify_intermediate_state_indices,
            forward_batch.req_pool_indices,
            lambda: ci[:n] >= 0,
            lab.req_to_token_pool.size,
        )[:n]
        if inter_idx.dtype != torch.int32:
            inter_idx = inter_idx.to(torch.int32)
        vk = getattr(lab.kernel_dispatcher.verify_kernel, "_recurrent_kwargs", {})
        round_beta = bool(vk.get("round_beta_to_input_dtype", False))
    n = rows // T
    # decode wins only at 1-2 rows (measured: 8 rows 53 vs 46 us for the Triton chain)
    if n * HV > _TICKET_ROWS or (not is_verify and n > 2):
        return None
    slots = cache_indices[:n]
    if slots.dtype != torch.int32:
        slots = slots.to(torch.int32)
    conv_w, A_log, dt_bias, norm_w = _params(mod)
    if not _logged:
        _logged = True
        from sglang.srt.utils.log_utils import rank0_log

        rank0_log("Pascal fused GDN decode/verify step (SGLANG_PASCAL_GDN_STEP=0 to disable)")
    out = gdn_step(
        qkvz, ba, conv, conv_w, A_log, dt_bias, ssm, slots, norm_w,
        H=H, HV=HV, T=T, eps=mod.norm.eps, scale=128**-0.5,
        inter=inter, inter_idx=inter_idx, iconv=iconv, tuples=tuples, round_beta=round_beta,
        gate_silu=getattr(mod.norm, "activation", "swish") != "sigmoid",
        verify=is_verify,
        out_tiled=bool(getattr(mod, "_shard_tiled", lambda: False)()),
        out_dtype=qkvz.dtype,  # fp32 in: both projections run on Neo's fp32 kernels
    )
    if not is_verify:
        lab.track_mamba_state_decode(forward_batch, conv, ssm, cache_indices, attn.layer_id)
    return out
