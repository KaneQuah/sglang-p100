"""Pascal fused MoE block (sglang.srt.pascal.moe_block) vs an fp32 reference on
real Qwen4 UD-Q4_K_XL weights, plus timing against the current per-op path.

  gpu.sh lever-6 $PY tools/moe_block_test.py [layers] [--bench] [--split]

--split: experts split across the 2 ranks by rows (--ep-size 1: every rank holds all 256
experts with gate/up rows and down columns rank * 256 .. + 256) instead of EP halves.
"""

import os
import sys
import time

import numpy as np
import torch

import sglang  # noqa: F401
from gguf import GGUFReader, dequantize
from gguf import GGMLQuantizationType as GT

from sglang.srt.pascal import moe_block
from sglang.srt.pascal.moe_gguf import moe_gguf, repack_iq3s, repack_q6k_down

GGUF = os.environ.get("MOE_TEST_GGUF", "/scratch/sglang-p100/models/qwen4-35b-a3b/model-00001-of-00002.gguf")
dev = "cuda"
R = GGUFReader(GGUF)
TT = {t.name: t for t in R.tensors}


def raw(name):
    t = TT[name]
    return t, np.asarray(t.data)


def q8r(rows_raw: np.ndarray, kblocks: int) -> torch.Tensor:
    """Q8_0 rows (raw [rows, nb*34]) restricted to the first kblocks blocks -> Q8_0R [rows, K + K/32*2]."""
    r = rows_raw.reshape(rows_raw.shape[0], -1, 34)[:, :kblocks]
    d = r[:, :, :2].copy().view(np.float16).reshape(r.shape[0], kblocks)
    q = r[:, :, 2:].reshape(r.shape[0], kblocks * 32)
    out = np.concatenate([q.view(np.uint8), d.view(np.uint8).reshape(r.shape[0], -1)], axis=1)
    return torch.from_numpy(np.ascontiguousarray(out)).to(dev)


def deq(t, arr):
    return torch.from_numpy(dequantize(arr, t.tensor_type).astype(np.float32))


SPLIT = "--split" in sys.argv
from gguf import GGML_QUANT_SIZES


def _sb_bytes(ty):  # bytes per 256 columns
    bs, ts = GGML_QUANT_SIZES[GT(ty)]
    return 256 // bs * ts


def load_layer(L, rank=0, ep=2):
    E = 256 if SPLIT else 256 // ep
    e0 = 0 if SPLIT else rank * E
    tg, g = raw(f"blk.{L}.ffn_gate_exps.weight")
    tu, u = raw(f"blk.{L}.ffn_up_exps.weight")
    td, dn = raw(f"blk.{L}.ffn_down_exps.weight")
    type1, type2 = int(tg.tensor_type), int(td.tensor_type)
    if SPLIT:
        ri = slice(rank * 256, rank * 256 + 256)
        B2 = _sb_bytes(type2)
        w1 = torch.from_numpy(np.ascontiguousarray(np.concatenate([g[:, ri], u[:, ri]], axis=1))).to(dev)
        w2 = torch.from_numpy(np.ascontiguousarray(dn[:, :, rank * B2 : rank * B2 + B2])).to(dev)
    else:
        w1 = torch.from_numpy(np.ascontiguousarray(np.concatenate([g[e0 : e0 + E], u[e0 : e0 + E]], axis=1))).to(dev)
        w2 = torch.from_numpy(np.ascontiguousarray(dn[e0 : e0 + E])).to(dev)
    if type2 == 14:
        w2 = repack_q6k_down(w2)
    if os.environ.get("MOE_TEST_IQ3S_REPACK", "0") == "1":  # as SGLANG_PASCAL_IQ3S_REPACK=1 loads it (type 121)
        if type1 == 21:
            w1, type1 = repack_iq3s(w1), 121
        if type2 == 21:
            w2, type2 = repack_iq3s(w2), 121
    _, rw = raw(f"blk.{L}.ffn_gate_inp.weight")
    _, sgw = raw(f"blk.{L}.ffn_gate_inp_shexp.weight")
    tsg, sg = raw(f"blk.{L}.ffn_gate_shexp.weight")
    tsu, su = raw(f"blk.{L}.ffn_up_shexp.weight")
    tsd, sd = raw(f"blk.{L}.ffn_down_shexp.weight")
    assert tsg.tensor_type == GT.Q8_0
    half = 256
    rs = slice(rank * half, rank * half + half)
    sh_gu = q8r(np.concatenate([sg[rs], su[rs]], 0), 64)
    sdk = sd.reshape(2048, 16, 34)[:, rank * 8 : rank * 8 + 8].reshape(2048, -1)
    sh_dn = q8r(sdk, 8)
    W = dict(
        w1=w1, w2=w2, type1=type1, type2=type2, e0=e0, E=E, rank=rank,
        rw=torch.from_numpy(np.asarray(rw, dtype=np.float32)).reshape(256, 2048).to(dev).half(),
        sgw=torch.from_numpy(np.asarray(sgw, dtype=np.float32)).reshape(2048).to(dev).half(),
        sh_gu=sh_gu, sh_dn=sh_dn,
        # reference copies
        g=(tg, g), u=(tu, u), d=(td, dn),
        sg_f=deq(tsg, sg[rs]).to(dev), su_f=deq(tsu, su[rs]).to(dev),
        sd_f=deq(tsd, sd)[:, rank * 256 : rank * 256 + 256].to(dev),
    )
    return W


def reference(W, x, ntok=None, shared=True):
    xf = x.float()
    T = x.shape[0]
    tn = T if ntok is None else ntok
    logits = (xf @ W["rw"].float().T).half().float()
    p = torch.softmax(logits, -1)
    tw, ti = torch.topk(p, 8, -1)
    tw = tw / tw.sum(-1, keepdim=True)
    out = torch.zeros(T, 2048, device=dev)
    cache = {}
    for t in range(tn):
        for k in range(8):
            e = int(ti[t, k])
            if not (W["e0"] <= e < W["e0"] + W["E"]):
                continue
            if e not in cache:
                tg, g = W["g"]
                tu, u = W["u"]
                td, d = W["d"]
                G, U, D = deq(tg, g[e]).to(dev), deq(tu, u[e]).to(dev), deq(td, d[e]).to(dev)
                if SPLIT:  # this rank's rows of gate / up and columns of down
                    ri = slice(W["rank"] * 256, W["rank"] * 256 + 256)
                    G, U, D = G[ri], U[ri], D[:, ri]
                cache[e] = (G, U, D)
            G, U, D = cache[e]
            h = torch.nn.functional.silu(G @ xf[t]) * (U @ xf[t])
            out[t] += tw[t, k] * (D @ h)
        if not shared:
            continue
        hs = torch.nn.functional.silu(W["sg_f"] @ xf[t]) * (W["su_f"] @ xf[t])
        out[t] += torch.sigmoid(W["sgw"].float() @ xf[t]) * (W["sd_f"] @ hs)
    return out, ti


def run_block(W, x, ntok=None):
    return moe_block.run(x, W["rw"], W["sgw"], W["sh_gu"], W["sh_dn"], W["w1"], W["w2"],
                         W["type1"], W["type2"], W["e0"], ntok=ntok)


def bench(fn, iters=200):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters // 20):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    layers = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else [0, 20, 30]
    do_bench = "--bench" in sys.argv
    torch.manual_seed(0)
    worst = 0.0
    for L in layers:
        for rank in (0, 1):
            W = load_layer(L, rank)
            for T in (1, 2, 3, 4):
                for fused in ("1", "0"):
                    os.environ["SGLANG_PASCAL_MOE_BLOCK_FUSED"] = fused
                    x = (torch.randn(T, 2048, device=dev) * 0.7).half()
                    if T == 2:
                        x[1] = (x[0].float() + 0.05 * torch.randn(2048, device=dev)).half()  # verify rows share experts
                    ref, ti = reference(W, x)
                    got = run_block(W, x).float()
                    torch.cuda.synchronize()
                    err = ((got - ref).norm() / ref.norm()).item()
                    worst = max(worst, err)
                    print(f"L{L} rank{rank} T{T} fused={fused} types {W['type1']}/{W['type2']} rel err {err:.2e}")
                # per-op routed kernel (MTP draft layer, > 4 rows) vs the routed-only reference
                if True:
                    lg = (x.float() @ W["rw"].float().T).half().float()
                    tw, ti = torch.topk(torch.softmax(lg, -1), 8, -1)
                    tw = (tw / tw.sum(-1, keepdim=True)).float().contiguous()
                    loc = ti - W["e0"]
                    loc = torch.where((loc >= 0) & (loc < W["E"]), loc, -1).int().contiguous()
                    rr, _ = reference(W, x, shared=False)
                    go = moe_gguf(x, W["w1"], W["w2"], tw, loc, W["type1"], W["type2"]).float()
                    e2 = ((go - rr).norm() / rr.norm()).item()
                    worst = max(worst, e2)
                    print(f"L{L} rank{rank} T{T} per-op moe_gguf rel err {e2:.2e}")
                # padded rows: only the first row is real
            if T == 4:
                nt = torch.tensor([1], dtype=torch.int32, device=dev)
                ref, _ = reference(W, x, ntok=1)
                got = run_block(W, x, ntok=nt).float()
                err = ((got[:1] - ref[:1]).norm() / ref[:1].norm()).item()
                print(f"L{L} rank{rank} T4 ntok=1 rel err {err:.2e}, padded rows zero: {bool((got[1:] == 0).all())}")
                worst = max(worst, err)
            if do_bench:
                for T in (1, 2, 4):
                    x = (torch.randn(T, 2048, device=dev) * 0.7).half()
                    if T == 2:
                        x[1] = (x[0].float() + 0.05 * torch.randn(2048, device=dev)).half()
                    res = {}
                    for mode in (1, 0, 2, 3, 4):
                        moe_block._MODE = mode
                        res[str(mode)] = bench(lambda: run_block(W, x))
                    moe_block._MODE = None
                    z = torch.zeros(1, device=dev)
                    print(f"  empty launch {bench(lambda: z.add_(1)):.1f} us")
                    print(f"  phases L{L} rank{rank} T{T}: A {res['2']:.1f} B {res['3']:.1f} C {res['4']:.1f} us")
                    # old routed kernels only (gate_up + down), same picks
                    logits = (x.float() @ W["rw"].float().T)
                    tw, ti = torch.topk(torch.softmax(logits, -1), 8, -1)
                    tw = (tw / tw.sum(-1, keepdim=True)).float().contiguous()
                    loc = ti - W["e0"]
                    loc = torch.where((loc >= 0) & (loc < W["E"]), loc, -1).int().contiguous()
                    nloc = int((loc >= 0).sum())
                    t_old = bench(lambda: moe_gguf(x, W["w1"], W["w2"], tw, loc, W["type1"], W["type2"]))
                    print(f"  bench L{L} rank{rank} T{T} local picks {nloc}: block fused {res['1']:.1f} us, "
                          f"3-launch {res['0']:.1f} us; old routed gate_up+down only {t_old:.1f} us")
            del W
            torch.cuda.empty_cache()
    print(f"worst rel err {worst:.2e}")


if __name__ == "__main__":
    main()
