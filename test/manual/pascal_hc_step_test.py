"""The joined hyper-connection step (hc_step) against an fp64 reference and the separate kernels, on random weights.

pascal_hc_step_test.py [--soak]  (needs a P100)
"""
import sys
import time
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.pascal  # noqa: F401
from sglang.srt.pascal import hc_step, moe_window
from sglang.srt.pascal.hc_mix import dequantize_q8, hc_combine_inj, hc_mix_fused, pack_fused, quantize_q8
from sglang.srt.pascal.sgl_kernel_shim import _q8r_cuda

d = "cuda"
HC, H, LR, EPS = 4, 2048, 256, 1e-6
LAYERS = 12  # weights that together do not fit in the L2
MAX_ERROR = 2e-3
torch.manual_seed(0)
failed = []


def q8r(rows):
    q, s = quantize_q8(torch.randn(rows, H, device=d) * 0.02)
    return torch.cat([q.view(torch.uint8), s.half().view(torch.uint8)], 1).contiguous()


def dense(w, rows=None):
    return (w[:rows, :H].view(torch.int8).double().view(-1, H // 32, 32) * w[:rows, H : H + 128].contiguous().view(torch.float16).double()[..., None]).flatten(1)


def layer():
    n = torch.randn
    pack = pack_fused(n(LR, HC * H, device=d).half() * 0.02, n(HC * H, LR, device=d).half() * 0.05, n(HC, HC * H, device=d).half() * 0.02, n(HC * H, device=d) * 0.1)
    plan = dict(rw=n(256, H, device=d).half() * 0.05, sgw=n(H, device=d).half() * 0.02, sgu=q8r(512))
    linear = lambda rows: SimpleNamespace(_pascal_q8r_seg=(q8r(rows), rows))  # noqa: E731
    return SimpleNamespace(pack=pack, plan=plan, proj=[linear(6144), linear(32)], qkv=[linear(4608)])


layers = [layer() for _ in range(LAYERS)]


def reference(y, res, inj, ly):
    dq, dd, uq, ud, nw = ly.pack
    dw, uw = (dequantize_q8(q.reshape(-1, 256), s.reshape(-1, 8), torch.float64).view(q.shape) for q, s in ((dq, dd), (uq, ud)))
    new = res.double().unflatten(-1, (HC, H))
    if y is not None:
        new = new + 2 * torch.sigmoid(inj.double() / HC)[..., None] * y.double()[:, None]
    xn = (new * torch.rsqrt(new.pow(2).mean(-1, keepdim=True) + EPS)).flatten(1) * nw.double()
    low = torch.nn.functional.silu(xn @ dw[:LR].T / HC)
    mixed = (torch.sigmoid(low @ uw.T) * xn).unflatten(-1, (HC, H)).mean(1)
    return new.flatten(1), mixed, xn @ dw[LR:].T


def moe_reference(mixed, plan):
    lg = (mixed @ plan["rw"].double().T).half().float()
    w, order = torch.softmax(lg, -1).topk(8)
    g, u = (mixed @ dense(plan["sgu"]).T).chunk(2, -1)
    return torch.sigmoid(mixed @ plan["sgw"].double()), w / w.sum(-1, keepdim=True), order, torch.nn.functional.silu(g) * u


def err(a, b):
    return float((a.double() - b.double()).norm(dim=-1).div(b.double().norm(dim=-1)).max())


def step(y, res, inj, ly, kind, ntok=None):
    """combine + mix + products as the model runs them: (new residual, mixed, inject, products)."""
    consumer = hc_step.Consumer(
        linears={"proj": ly.proj, "qkv": ly.qkv}.get(kind, ()), moe=ly if kind == "moe" else None
    )
    x = res if y is None else hc_step.defer_combine(y, res, inj)
    with mock.patch.object(moe_window, "stream_plan", lambda moe, x: moe.plan), mock.patch.object(hc_step.moe_block, "_ntok", lambda fb: ntok):
        mixed, new_inj = hc_step.mix(x, ly.pack, EPS, consumer)
    if kind == "moe":
        assert hc_step.take_moe(mixed, ly.plan)
        return x, mixed, new_inj, [t.clone() for t in moe_window.stream_start(len(res), res.device)]
    return x, mixed, new_inj, hc_step.take_products(mixed, consumer.linears) if kind else []


def separate(y, res, inj, ly, kind):
    x = hc_combine_inj(y, res, inj, HC)
    mixed, new_inj = hc_mix_fused(x, ly.pack, HC, H, EPS)
    segs = [s._pascal_q8r_seg for s in {"proj": ly.proj, "qkv": ly.qkv}.get(kind, ())]
    return x, mixed, new_inj, _q8r_cuda.gemv_multi(mixed, [w for w, _ in segs], [r for _, r in segs]) if segs else []


def per_call(f, n=20):
    """us a call on the card, replayed from a CUDA graph as the server runs it."""
    for i in range(LAYERS):
        f(i)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(LAYERS):
            f(i)
    graph.replay()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n / LAYERS * 1e6


def check(name, ok):
    if not ok:
        failed.append(name)
    return "" if ok else " FAILED"


Y, RES, INJ = torch.randn(4, H, device=d).half(), (torch.randn(4, HC * H, device=d) * 3).half(), torch.randn(4, HC, device=d) * 4
same = lambda a, b: all(torch.equal(p, q) for p, q in zip([*a[:3], *a[3]], [*b[:3], *b[3]]))  # noqa: E731
full = {}
for rows in (4, 3, 2, 1):
    y, res, inj, ly = Y[:rows], RES[:rows], INJ[:rows], layers[0]
    for kind in ("proj", "qkv", "moe", None):
        got = step(y, res, inj, ly, kind)
        new, mixed, new_inj = reference(y, res, inj, ly)
        old = separate(y, res, inj, ly, kind)
        errors = [max(err(a, b) for a, b in zip(o[:3], (new, mixed, new_inj))) for o in (got, old)]
        if kind == "moe":
            sg, wt, order, hsh = got[3]
            rsg, rwt, rorder, rhsh = moe_reference(mixed, ly.plan)
            near = (order.view(rows, 8) != rorder).sum()  # near ties may swap
            errors[0] = max(errors[0], err(hsh.view(rows, -1), rhsh), err(sg[None], rsg[None]), err(wt.view(rows, 8), rwt))
            flag = check(f"{rows} moe picks", int(near) == 0)
            for n in range(rows):
                p = step(y, res, inj, ly, kind, torch.tensor([n], dtype=torch.int32, device=d))
                sg2, wt2, order2, hsh2 = p[3]
                ok = bool((sg2[n:] == -1).all()) and not wt2[8 * n :].any() and not order2[8 * n :].any()
                ok = ok and torch.equal(sg2[:n], sg[:n]) and torch.equal(wt2[: 8 * n], wt[: 8 * n]) and torch.equal(order2[: 8 * n], order[: 8 * n])
                flag += check(f"{rows} moe ntok {n}", ok and same(p[:3] + ([hsh2],), got[:3] + ([hsh],)))
        elif kind:
            ref = [mixed @ dense(*s._pascal_q8r_seg).T for s in {"proj": ly.proj, "qkv": ly.qkv}[kind]]
            errors = [max(e, *(err(a, b) for a, b in zip(o[3], ref))) for e, o in zip(errors, (got, old))]
            flag = ""
        else:
            flag = ""
        flag += check(f"{rows} {kind} error", errors[0] < MAX_ERROR and errors[0] < 1.2 * errors[1] + 1e-4)
        # the same bits again, after other sizes, and whatever number of rows runs with a row
        for n in (1, 4, 2, 3):
            step(Y[:n], RES[:n], INJ[:n], layers[1], ("moe", "proj", None, "qkv")[n - 1])
        flag += check(f"{rows} {kind} repeat", same(step(y, res, inj, ly, kind), got))
        if rows == 4:
            full[kind] = got
        elif kind != "moe":
            cut = lambda ts: [t[:rows] for t in ts]  # noqa: E731
            flag += check(f"{rows} {kind} alone", same(got, (*cut(full[kind][:3]), cut(full[kind][3]))))
        joined, apart = (per_call(lambda i: f(y, res, inj, layers[i], kind)) for f in (step, separate))
        note = " (without router, picks, shared rows)" if kind == "moe" else ""
        print(f"{rows} rows, then {kind}: error {errors[0]:.1e} (separate {errors[1]:.1e}); {joined:5.1f} us, separate {apart:5.1f} us{note}{flag}", flush=True)
    # a mix without a combine before it
    got = step(None, res, None, ly, "proj")
    e = max(err(a, b) for a, b in zip(got[1:3], reference(None, res, None, ly)[1:]))
    print(f"{rows} rows, no combine: error {e:.1e}{check(f'{rows} no combine', e < MAX_ERROR and torch.equal(got[0], RES[:rows]))}", flush=True)
# a combine nobody took along
owed = hc_step.defer_combine(Y, RES, INJ)
hc_step.flush(before=RES)
print("flush" + check("flush", torch.equal(owed, hc_combine_inj(Y, RES, INJ, HC))))
if "--soak" in sys.argv:
    kinds = ("proj", "moe", "qkv", None)
    cases = [(n, k) for n in range(1, 5) for k in kinds]
    want = {c: step(Y[: c[0]], RES[: c[0]], INJ[: c[0]], layers[0], c[1]) for c in cases}
    wrong, launches = torch.zeros((), dtype=torch.int64, device=d), 40000
    for i in range(launches):
        c = cases[(i * 7 + i // 16) % 16]
        got = step(Y[: c[0]], RES[: c[0]], INJ[: c[0]], layers[0], c[1])
        for a, b in zip([*got[:3], *got[3]], [*want[c][:3], *want[c][3]]):
            wrong += (a != b).any()
    print(f"{launches} launches, {int(wrong)} results with other bits{check('soak', int(wrong) == 0)}")
print("FAILED: " + ", ".join(failed) if failed else "passed")
sys.exit(bool(failed))
