"""Pascal fused MoE block on random weights for expert type pairs no local model has (Q6_K / Q8_0 /
IQ gate-up with K-quant down and the reverse), vs an fp32 reference. Experts split across 2 ranks
(I = 256 here). Needs one GPU:  $PY tools/moe_block_synth_test.py"""
import numpy as np
import torch
from gguf import GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as GT
from gguf import quants as gq

from sglang.srt.pascal import moe_block
from sglang.srt.pascal.moe_gguf import repack_iq3s, repack_q6k_down

rng = np.random.default_rng(1)
dev = "cuda"
K, I, E = 2048, 256, 256


def rand_rows(qt, rows, cols, scale=0.004):
    bs, ts = GGML_QUANT_SIZES[GT(qt)]
    nb = cols // bs
    raw = rng.integers(0, 256, size=(rows, nb, ts), dtype=np.uint8)
    d = (rng.uniform(0.5, 1.0, size=(rows, nb)) * scale).astype(np.float16)
    if qt == 29:
        sc = raw[:, :, 48:56].copy().view(np.uint16)
        dv = d.view(np.uint16)
        for t in range(4):
            sc[..., t] = (sc[..., t] & 0x0FFF) | (((dv >> (4 * t)) & 15) << 12)
        raw[:, :, 48:56] = sc.view(np.uint8)
    else:
        for off in {12: (0, 2), 13: (0, 2), 14: (208,)}.get(qt, (0,)):
            raw[:, :, off:off + 2] = d.view(np.uint8).reshape(rows, nb, 2)
    flat = raw.reshape(rows, nb * ts)
    return flat, gq.dequantize(flat, GT(qt)).reshape(rows, cols).astype(np.float32)


def q8r(rows, cols):
    q = rng.integers(-127, 128, size=(rows, cols), dtype=np.int8)
    d = (rng.uniform(0.5, 1.0, size=(rows, cols // 32)) * 0.002).astype(np.float16)
    packed = np.concatenate([q.view(np.uint8), d.view(np.uint8)], axis=1)
    ref = q.astype(np.float32) * np.repeat(d.astype(np.float32), 32, axis=1)
    return torch.from_numpy(packed).to(dev), torch.from_numpy(ref).to(dev)


def nm(t):
    return "IQ3_S/R" if t == 121 else GT(t).name


def case(t1, t2, T):
    scale1 = {8: 0.0005, 14: 0.0002}.get(t1, 0.004)
    scale2 = {8: 0.0005, 14: 0.0002}.get(t2, 0.004)
    raw = lambda t: 21 if t == 121 else t
    w1, r1 = zip(*[rand_rows(raw(t1), 2 * I, K, scale1) for _ in range(E)])
    w2, r2 = zip(*[rand_rows(raw(t2), K, I, scale2) for _ in range(E)])
    W1 = torch.from_numpy(np.stack(w1)).to(dev)
    W2 = torch.from_numpy(np.stack(w2)).to(dev)
    if t1 == 121:
        W1 = repack_iq3s(W1)
    if t2 == 121:
        W2 = repack_iq3s(W2)
    tt2 = t2
    if t2 == 14:
        W2 = repack_q6k_down(W2)
        tt2 = 14
    R1 = torch.from_numpy(np.stack(r1)).to(dev)
    R2 = torch.from_numpy(np.stack(r2)).to(dev)
    rw = (torch.randn(256, K, device=dev) * 0.02).half()
    sgw = (torch.randn(K, device=dev) * 0.02).half()
    sgu, sgu_f = q8r(512, K)
    sdn, sdn_f = q8r(K, 256)
    x = (torch.randn(T, K, device=dev) * 0.3).half()
    out = moe_block.run(x, rw, sgw, sgu, sdn, W1, W2, t1, tt2, 0).float()
    xf = x.float()
    p = torch.softmax((xf @ rw.float().T).half().float(), -1)
    tw, ti = torch.topk(p, 8, -1)
    tw = tw / tw.sum(-1, keepdim=True)
    ref = torch.zeros(T, K, device=dev)
    for t in range(T):
        for k in range(8):
            e = int(ti[t, k])
            gu = R1[e] @ xf[t]
            ref[t] += tw[t, k] * (R2[e] @ (torch.nn.functional.silu(gu[:I]) * gu[I:]))
        hs = sgu_f @ xf[t]
        ref[t] += torch.sigmoid(sgw.float() @ xf[t]) * (sdn_f @ (torch.nn.functional.silu(hs[:256]) * hs[256:]))
    return ((out - ref).norm() / ref.norm()).item()


worst = 0.0
for t1, t2 in ((14, 14), (14, 12), (8, 8), (8, 13), (21, 12), (12, 21), (13, 18), (14, 21), (121, 121), (16, 121), (121, 12), (13, 121)):
    if not moe_block.supported_types(t1, t2, torch.empty(1, 1, 224 if t2 == 14 else 1)):
        print(f"{nm(t1)}/{nm(t2)} not supported by the block")
        continue
    for T in (1, 3):
        e = case(t1, t2, T)
        worst = max(worst, e)
        print(f"block {nm(t1)}/{nm(t2)} T={T} rel err {e:.2e}", flush=True)
print(f"worst rel err {worst:.2e}", "OK" if worst < 3e-3 else "BAD")
