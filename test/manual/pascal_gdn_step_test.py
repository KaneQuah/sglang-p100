"""Fused Pascal GDN step vs the Triton chain and an fp64 reference (Qwen4 TP2 shapes).

Usage: python pascal_gdn_step_test.py [N ...] [--tokens T ...]   (needs the GPU)
"""
import argparse

import torch

from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from sglang.kernels.ops.attention.fla.layernorm_gated import layernorm_fn
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkvzba_split_reshape_cat_contiguous,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.srt.pascal.gdn_step import gdn_step

H, HV, D = 8, 16, 128
QKV = 2 * H * D + HV * D
EPS = 1e-6
SCALE = D**-0.5
dev = "cuda"
torch.manual_seed(0)


def make(N, T, slots_n=12, conv_dtype=torch.bfloat16):
    rows = N * T
    qkvz = (torch.randn(rows, QKV + HV * D, device=dev) * 2).half()
    ba = torch.randn(rows, 2 * HV, device=dev).half()
    conv = (torch.randn(slots_n, QKV, 3, device=dev)).to(conv_dtype)
    convw16 = (torch.randn(QKV, 4, device=dev) * 0.5).half()
    A_log = torch.randn(HV, device=dev) * 0.5
    dt_bias = torch.randn(HV, device=dev) * 0.5
    ssm = torch.randn(slots_n, HV, D, D, device=dev) * 0.05
    slots = torch.randperm(slots_n - 1, device=dev)[:N].int() + 1
    normw = (torch.rand(D, device=dev) + 0.5).half()
    return dict(qkvz=qkvz, ba=ba, conv=conv, convw16=convw16, A_log=A_log,
                dt_bias=dt_bias, ssm=ssm, slots=slots, normw=normw)


def ref64(d, N, T):
    """fp64 math from the same inputs; returns out [rows, HV*D], states [N, T, HV, D, D], conv windows."""
    q_all = d["qkvz"].double()
    conv = d["conv"].double()
    w = d["convw16"].double()
    out = torch.zeros(N * T, HV * D, dtype=torch.float64, device=dev)
    states, wins = [], []
    for n in range(N):
        s = int(d["slots"][n])
        seq = torch.cat([conv[s], q_all[n * T:(n + 1) * T, :QKV].t()], 1)  # [QKV, 3+T]
        x = torch.stack([(seq[:, t:t + 4] * w).sum(1) for t in range(T)], 0)
        x = x * torch.sigmoid(x)
        wins.append(torch.stack([seq[:, t + 1:t + 4] for t in range(T)], 0))
        h = d["ssm"][s].double().clone()
        st = []
        for t in range(T):
            r = n * T + t
            q = x[t, :H * D].view(H, D)
            k = x[t, H * D:2 * H * D].view(H, D)
            v = x[t, 2 * H * D:].view(HV, D)
            q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * SCALE
            k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            ba = d["ba"][r].double()
            xg = ba[HV:] + d["dt_bias"].double()
            g = -torch.exp(d["A_log"].double()) * torch.nn.functional.softplus(xg)
            beta = torch.sigmoid(ba[:HV])
            kk = k.repeat_interleave(HV // H, 0)
            qq = q.repeat_interleave(HV // H, 0)
            h = h * torch.exp(g)[:, None, None]
            u = (v - (h * kk[:, None, :]).sum(-1)) * beta[:, None]
            h = h + u[:, :, None] * kk[:, None, :]
            o = (h * qq[:, None, :]).sum(-1)  # [HV, D]
            st.append(h.clone())
            z = q_all[r, QKV:].view(HV, D)
            rstd = torch.rsqrt((o * o).mean(-1, keepdim=True) + EPS)
            out[r] = (o * rstd * d["normw"].double() * torch.sigmoid(z)).reshape(-1)
        states.append(torch.stack(st, 0))
    return out, torch.stack(states, 0), torch.stack(wins, 0)


def triton_chain(d, N, T, inter=None, inter_idx=None, iconv=None):
    mixed, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(d["qkvz"], d["ba"], H, HV, D, D)
    if inter is None:  # decode
        mixed = causal_conv1d_update(mixed, d["conv"], d["convw16"], None, "silu",
                                     conv_state_indices=d["slots"])
        o = mixed.new_empty(N, 1, HV, D)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed, a=a, b=b, A_log=d["A_log"], dt_bias=d["dt_bias"], scale=SCALE,
            initial_state=d["ssm"], out=o, ssm_state_indices=d["slots"],
            use_qk_l2norm_in_kernel=True)
    else:
        x = mixed.view(N, T, -1).transpose(1, 2)
        x = causal_conv1d_update(x, d["conv"], d["convw16"], None, "silu",
                                 conv_state_indices=d["slots"], intermediate_conv_window=iconv,
                                 intermediate_state_indices=inter_idx)
        mixed = x.transpose(1, 2).reshape(N * T, -1)
        q, k, v = torch.split(mixed, [H * D, H * D, HV * D], -1)
        q = q.reshape(1, N * T, H, D)
        k = k.reshape(1, N * T, H, D)
        v = v.reshape(1, N * T, HV, D)
        qsl = torch.arange(N + 1, device=dev, dtype=torch.int32) * T
        o = fused_sigmoid_gating_delta_rule_update(
            A_log=d["A_log"], dt_bias=d["dt_bias"], q=q, k=k, v=v, a=a, b=b,
            initial_state_source=d["ssm"], initial_state_indices=d["slots"], cu_seqlens=qsl,
            use_qk_l2norm_in_kernel=True, softplus_beta=1.0, softplus_threshold=20.0,
            is_kda=False, disable_state_update=True, intermediate_states_buffer=inter,
            intermediate_state_indices=inter_idx, cache_steps=T, retrieve_parent_token=None)
    y = layernorm_fn(o.reshape(-1, D), d["normw"], None, z=z.reshape(-1, D), eps=EPS,
                     norm_before_gate=True, is_rms_norm=True, activation="sigmoid")
    return y.reshape(N * T, HV * D)


def fused(d, N, T, inter=None, inter_idx=None, iconv=None, cfg=None, verify=None, f32=False):
    return gdn_step(d["qkvz"].float() if f32 else d["qkvz"], d["ba"], d["conv"], d["convw16"].float().contiguous(),
                    d["A_log"], d["dt_bias"], d["ssm"], d["slots"], d["normw"].float(),
                    H=H, HV=HV, T=T, eps=EPS, scale=SCALE, inter=inter, inter_idx=inter_idx,
                    iconv=iconv, round_beta=(inter is None), cfg=cfg, verify=verify,
                    out_dtype=torch.float32 if f32 else torch.float16)


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def clone(d):
    return {k: v.clone() for k, v in d.items()}


def bench(fn, iters=30):
    # time a graph of `iters` calls (in-server the step is a CUDA graph)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for i in range(iters):
            fn(i)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(20):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / 20 / iters * 1000  # us per call


def layers(d, T, mk=None):
    out = []
    for _ in range(30):
        c = clone(d)
        if mk is not None:
            c["inter"], c["iconv"] = mk()
        out.append(c)
    return out


def run(N, T, conv_dtype, verify=False):
    """verify=True with T == 1 is adaptive spec's steps=0: a one-token verify through the per-step buffers."""
    base = make(N, T, conv_dtype=conv_dtype)
    o64, s64, w64 = ref64(base, N, T)
    nsl = 12
    cfgs = [(8, 1), (16, 1), (16, 2), (8, 2), (8, 4), (4, 4), (4, 8)]
    # (warps, splits) with a kernel for T tokens
    cfgs = [c for c in cfgs if (c in ((16, 2), (8, 4)) if T == 16 else c[0] >= T)]
    if T == 1 and not verify:
        dt = clone(base)
        L = layers(base, T)
        yt = triton_chain(dt, N, T)
        res = [f"N={N} T=1 conv={str(conv_dtype)[6:]}: triton out {rel(yt, o64):.2e}"]
        for cfg in cfgs:
            df = clone(base)
            yf = fused(df, N, T, cfg=cfg)
            sl = base["slots"].long()
            res.append(
                f"  cfg{cfg} out {rel(yf, o64):.2e} vs-triton {rel(yf, yt):.2e} "
                f"state {rel(df['ssm'][sl], s64[:, 0]):.2e} st-vs-tri {rel(df['ssm'][sl], dt['ssm'][sl]):.2e} "
                f"conv-eq {torch.equal(df['conv'], dt['conv'])} "
                f"{bench(lambda i: fused(L[i], N, T, cfg=cfg)):.1f} us")
        res.append(f"  triton {bench(lambda i: triton_chain(L[i], N, T)):.1f} us")
    else:
        idx = (torch.arange(N, device=dev, dtype=torch.int32) + 2)
        mk = lambda: (torch.zeros(nsl, T, HV, D, D, device=dev),
                      torch.zeros(nsl, T, QKV, 3, device=dev, dtype=conv_dtype))
        dt = clone(base)
        L = layers(base, T, mk)
        it, ict = mk()
        yt = triton_chain(dt, N, T, it, idx, ict)
        il = idx.long()
        res = [f"N={N} T={T}{' verify' if T == 1 else ''} conv={str(conv_dtype)[6:]}: triton out {rel(yt, o64):.2e} "
               f"states {rel(it[il], s64):.2e}"]
        for cfg in cfgs:
            df = clone(base)
            i_f, ic_f = mk()
            yf = fused(df, N, T, i_f, idx, ic_f, cfg=cfg, verify=True)
            res.append(
                f"  cfg{cfg} out {rel(yf, o64):.2e} vs-triton {rel(yf, yt):.2e} "
                f"states {rel(i_f[il], s64):.2e} st-vs-tri {rel(i_f[il], it[il]):.2e} "
                f"win-eq {torch.equal(ic_f[il], ict[il])} pool-untouched "
                f"{torch.equal(df['ssm'], base['ssm'])} "
                f"{bench(lambda i: fused(L[i], N, T, L[i]['inter'], idx, L[i]['iconv'], cfg=cfg, verify=True)):.1f} us")
        res.append(f"  triton {bench(lambda i: triton_chain(L[i], N, T, L[i]['inter'], idx, L[i]['iconv'])):.1f} us")
        # fp32 in and out: what the writing steps run (KV hot cache, one card)
        df = clone(base)
        i_f, ic_f = mk()
        yf = fused(df, N, T, i_f, idx, ic_f, verify=True, f32=True)
        res.append(f"  fp32 out {rel(yf, o64):.2e} states {rel(i_f[il], s64):.2e} "
                   f"win-eq {torch.equal(ic_f[il], ict[il])} pool-untouched {torch.equal(df['ssm'], base['ssm'])}")
        # padded row check
        dp = clone(base)
        dp["slots"][0] = -1
        yp = fused(dp, N, T, *mk()[:1], idx, mk()[1], verify=True)
        res.append(f"  padded row zeros {bool((yp[:T] == 0).all())}, others {rel(yp[T:], o64[T:]) if N > 1 else 0:.2e}")
    print("\n".join(res), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("requests", type=int, nargs="*", default=[1, 2, 8])
    parser.add_argument("--tokens", type=int, nargs="+", help="verify only, tokens a request")
    args = parser.parse_args()
    shapes = [(T, True) for T in args.tokens or ()] or ((1, False), (1, True), (2, True))
    for N in args.requests:
        for T, ver in shapes:
            for cd in (torch.bfloat16, torch.float16):
                run(N, T, cd, ver)
