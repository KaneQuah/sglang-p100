"""Per-op GGUF MoE kernel (moe_gguf) vs an fp32 reference on random weights, for every
expert type the per-op path takes. Needs one GPU:  $PY tools/moe_iq_test.py [types...]"""
import sys

import numpy as np
import torch
from gguf import GGMLQuantizationType as GT
from gguf import GGML_QUANT_SIZES
from gguf import quants as gq

from sglang.srt.pascal.moe_gguf import _TYPES, moe_gguf, moe_gguf_prefill, repack_iq3s

rng = np.random.default_rng(0)
BS = {8: 32, 20: 32}  # block size; everything else 256


def rand_rows(qt, rows, cols):
    bs = BS.get(qt, 256)
    ts = GGML_QUANT_SIZES[GT(qt)][1]
    nb = cols // bs
    raw = rng.integers(0, 256, size=(rows, nb, ts), dtype=np.uint8)
    scale = {8: 0.02, 20: 0.02, 23: 0.0005}.get(qt, 0.004)
    d = (rng.uniform(0.5, 1.0, size=(rows, nb)) * scale).astype(np.float16)
    if qt == 29:  # IQ1_M: d in the top nibbles of the 4 scale words
        sc = raw[:, :, 48:56].copy().view(np.uint16)
        dv = d.view(np.uint16)
        for t in range(4):
            sc[..., t] = (sc[..., t] & 0x0FFF) | (((dv >> (4 * t)) & 15) << 12)
        raw[:, :, 48:56] = sc.view(np.uint8)
    else:
        for off in {12: (0, 2), 13: (0, 2), 14: (208,)}.get(qt, (0,)):
            raw[:, :, off:off + 2] = d.view(np.uint8).reshape(rows, nb, 2)
    flat = raw.reshape(rows, nb * ts)
    ref = gq.dequantize(flat, GT(qt)).reshape(rows, cols).astype(np.float32)
    return flat, ref


def _raw(t):
    return 21 if t == 121 else t  # 121 = IQ3_S repacked (repack_iq3s)


def name(t):
    return "IQ3_S/R" if t == 121 else GT(t).name


def run(t1, t2, I, T, E=8, K=2048, topk=8, pf=False):
    w1, r1 = zip(*[rand_rows(_raw(t1), 2 * I, K) for _ in range(E)])
    w2, r2 = zip(*[rand_rows(_raw(t2), K, I) for _ in range(E)])
    dev = "cuda"
    W1 = torch.from_numpy(np.stack(w1)).to(dev)
    W2 = torch.from_numpy(np.stack(w2)).to(dev)
    if t1 == 121:
        W1 = repack_iq3s(W1)
    if t2 == 121:
        W2 = repack_iq3s(W2)
    R1 = torch.from_numpy(np.stack(r1)).to(dev)
    R2 = torch.from_numpy(np.stack(r2)).to(dev)
    x = (torch.randn(T, K, device=dev) * 0.02).half()  # keeps the fp16 output finite
    ids = torch.stack([torch.randperm(E, device=dev)[:topk] for _ in range(T)]).int()
    ids[0, -1] = -1  # another rank's route
    tw = torch.softmax(torch.randn(T, topk, device=dev), -1).float()
    ref = torch.zeros(T, K, device=dev)
    for t in range(T):
        for k in range(topk):
            e = int(ids[t, k])
            if e < 0:
                continue
            gu = R1[e] @ x[t].float()
            h = torch.nn.functional.silu(gu[:I]) * gu[I:]
            ref[t] += tw[t, k] * (R2[e] @ h)
    out = (moe_gguf_prefill if pf else moe_gguf)(x, W1, W2, tw, ids, t1, t2).float()
    return ((out - ref).norm() / ref.norm()).item()


types = [int(a) for a in sys.argv[1:]] or [t for t in _TYPES if t not in (12, 13, 14)]
worst = 0.0
for t in types:
    for I in (512, 256):
        for T in (1, 3):
            e = run(t, t, I, T)
            worst = max(worst, e)
            print(f"{name(t):8s} I={I} T={T} rel err {e:.2e}", flush=True)
# mixed gate/up vs down types as the GSQ-RCO builds have them
for t1, t2 in ((16, 21), (29, 18), (22, 12), (21, 14), (16, 121), (121, 12)):
    e = run(t1, t2, 512, 2)
    worst = max(worst, e)
    print(f"{name(t1)}/{name(t2)} rel err {e:.2e}", flush=True)
# grouped prefill kernel
for t in types:
    for I in (512, 256):
        e = run(t, t, I, 48, pf=True)
        worst = max(worst, e)
        print(f"prefill {name(t):8s} I={I} T=48 rel err {e:.2e}", flush=True)
for t1, t2 in ((14, 12), (14, 21)):  # raw Q6_K gate / up (lane-8 decode in the prefill)
    e = run(t1, t2, 512, 48, pf=True)
    worst = max(worst, e)
    print(f"prefill {name(t1)}/{name(t2)} rel err {e:.2e}", flush=True)
e = run(16, 21, 512, 48, pf=True)
worst = max(worst, e)
print(f"prefill IQ2_XXS/IQ3_S rel err {e:.2e}", flush=True)
print(f"worst rel err {worst:.2e}", "OK" if worst < 5e-3 else "BAD")

# dense lane-8 mat-vec (shim matmul -> l8_mv)
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _gk

for t in [16, 17, 18, 19, 21, 22, 23, 29]:
    for M, K in ((1, 2048), (3, 2048), (4, 4096), (8, 2048)):
        flat, ref = rand_rows(t, 1000, K)
        W = torch.from_numpy(flat).cuda()
        x = torch.randn(M, K, device="cuda").half()
        y = _gk.matmul(W, x, t, 1000).float()
        r = x.float() @ torch.from_numpy(ref).cuda().T
        e = ((y - r).norm() / r.norm()).item()
        print(f"dense {name(t):8s} M={M} K={K} rel err {e:.2e}", "OK" if e < 2e-3 else "BAD", flush=True)
