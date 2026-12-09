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
    qkvz: torch.Tensor,  # [N*T, 2*H*K + 2*HV*V] fp16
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
    round_beta: bool = False,
    gate_silu: bool = False,
    cfg: Optional[tuple[int, int]] = None,
) -> torch.Tensor:
    rows = qkvz.shape[0]
    n = rows // T
    dev = qkvz.device
    nw, vs = cfg or _cfg(rows)
    out = torch.empty((rows, HV * 128), dtype=torch.float16, device=dev)
    scratch = (
        torch.empty((rows, HV * 128), dtype=torch.float32, device=dev) if vs > 1 else out
    )
    if inter is None:
        inter, inter_idx, iconv = ssm, slots, conv_state
    _module().step(
        qkvz, ba, conv_state, conv_w, A_log, dt_bias, ssm, slots, inter, inter_idx,
        iconv, norm_w, out, scratch, _tickets(dev),
        n, T, H, HV, nw, vs, _CONV_DTYPE[conv_state.dtype], int(round_beta),
        int(gate_silu), float(eps), float(scale),
    )
    return out


_logged = False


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


def try_forward(mod, qkvz, ba, forward_batch) -> Optional[torch.Tensor]:
    """Fused decode / verify GDN for a Qwen3.5-style GatedDeltaNet module.

    Returns the gated-normed core output [rows, HV*V] (input of out_proj), or
    None when this batch / configuration is not covered (caller falls back)."""
    global _logged
    mode = forward_batch.forward_mode
    is_verify = mode.is_target_verify()
    if not (mode.is_decode() or is_verify):
        return None
    if not (isinstance(qkvz, torch.Tensor) and isinstance(ba, torch.Tensor)):
        return None
    attn = mod.attn
    if (
        mod.head_k_dim != 128
        or mod.head_v_dim != 128
        or qkvz.dtype != torch.float16
        or ba.dtype != torch.float16
        or qkvz.stride(-1) != 1
        or ba.stride(-1) != 1
        or attn.bias is not None
        or attn.activation not in ("silu", "swish")
        or attn.conv_weights is None
        or attn.conv_weights.numel() != attn.conv_weights.shape[0] * 4
        or getattr(mod.norm, "activation", "swish") not in ("sigmoid", "swish", "silu")
    ):
        return None
    from sglang.srt.model_executor.forward_context import get_attn_backend

    lab = get_attn_backend()
    lab = getattr(lab, "linear_attn_backend", lab)
    md = getattr(lab, "forward_metadata", None)
    if md is None or getattr(lab, "mis_metadata", None) is not None:
        return None
    if getattr(md, "replayssm_write_pos", None) is not None:
        return None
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
        return None
    cache_indices = md.mamba_cache_indices
    T = 1
    inter = inter_idx = iconv = None
    round_beta = True
    if is_verify:
        T = forward_batch.spec_info.draft_token_num
        if T > 4 or rows % T:
            return None
        if md.retrieve_parent_token is not None:
            return None
        if (
            getattr(cache, "intermediate_ssm", None) is None
            or getattr(cache, "intermediate_ssm_u", None) is not None
            or getattr(cache, "replayssm_rawv", None) is not None
            or getattr(cache, "replayssm_d", None) is not None
        ):
            return None
        inter = cache.intermediate_ssm
        iconv = cache.intermediate_conv_window[0]
        if (
            inter.dtype != torch.float32
            or inter.dim() != 5
            or inter.stride()[2:] != (128 * 128, 128, 1)
            or iconv.dim() != 4
            or iconv.dtype != conv.dtype
        ):
            return None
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
        inter=inter, inter_idx=inter_idx, iconv=iconv, round_beta=round_beta,
        gate_silu=getattr(mod.norm, "activation", "swish") != "sigmoid",
    )
    if not is_verify:
        lab._track_mamba_state_decode(forward_batch, conv, ssm, cache_indices, attn.layer_id)
    return out
