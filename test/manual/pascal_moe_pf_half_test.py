"""Routed experts of a prompt chunk in fp16 pairs (gguf_moe_pf_half) against the fp32 reference and the older kernel.

pascal_moe_pf_half_test.py MODEL.gguf [LAYER ...]  (real weights, this card's half of the rows; needs a Pascal card)
"""
import sys
import time

import gguf
import numpy as np
import torch

from sglang.srt.pascal import moe_gguf as mg

d = "cuda"
torch.manual_seed(0)
tensors = {t.name: t for t in gguf.GGUFReader(sys.argv[1]).tensors}


def ms(f, n=8):
    f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def deq(a, ty):
    a = np.ascontiguousarray(a)
    return torch.from_numpy(gguf.quants.dequantize(a, gguf.GGMLQuantizationType(ty)).astype(np.float32)).to(d)


def reference(x, gate, up, down, t1, t2, wts, ids):
    x, out = x.float(), torch.zeros(x.shape, device=d)
    for e in ids.unique().tolist():
        t, k = (ids == e).nonzero(as_tuple=True)
        h = torch.nn.functional.silu(x[t] @ deq(gate[e], t1).T) * (x[t] @ deq(up[e], t1).T)
        out.index_add_(0, t, wts[t, k, None] * (h @ deq(down[e], t2).T))
    return out


for il in [int(a) for a in sys.argv[2:]] or [5]:
    t = [tensors[f"blk.{il}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down")]
    t1, t2 = int(t[0].tensor_type), int(t[2].tensor_type)
    gate, up = (np.asarray(a.data).reshape(256, 512, -1)[:, :256] for a in t[:2])
    down = np.asarray(t[2].data).reshape(256, 2048, -1)[..., : {12: 144, 13: 176, 14: 210}[t2]]
    w1 = torch.from_numpy(np.concatenate([gate, up], 1)).to(d)
    w2 = torch.from_numpy(np.ascontiguousarray(down)).to(d)
    if t2 == 14:
        w2 = mg.repack_q6k_down(w2)
    print(f"layer {il}: gate/up type {t1}, down type {t2}")
    for T in (2048, 1000, 256, 128):
        x = (torch.randn(T, 2048, device=d) * torch.logspace(-1, 1, T, device=d).unsqueeze(1)).half()
        liked = torch.randn(256, device=d) * 1.0  # experts are not equally popular
        top = (torch.randn(T, 256, device=d) + liked).topk(8)
        ids, wts = top.indices.to(torch.int32), torch.softmax(top.values, -1)
        want = reference(x, gate, up, down, t1, t2, wts, ids)
        err = lambda y: float((y.float() - want).norm(dim=1).div(want.norm(dim=1)).max())  # noqa: E731
        run = lambda: mg.moe_gguf_prefill(x, w1, w2, wts, ids, t1, t2)  # noqa: E731
        note = []
        for tile in (64, 128):
            mg._HALF_MIN_TOKENS, mg._HALF_TILE = 1, tile
            e = err(run())
            assert e < 5e-3, e
            note.append(f"tiles of {tile}: {ms(run):5.2f} ms, worst token {e:.1e}")
        mg._HALF_MIN_TOKENS = 10**9
        print(f"  {T:4d} tokens, " + "; ".join(note) + f"; older kernel {ms(run):5.2f} ms, {err(run()):.1e}", flush=True)
