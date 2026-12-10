"""Q4_K / Q5_K dense mat-vec (kq_mv) vs fp32 reference and vs the llama.cpp mmvq / fma paths."""
import time

import numpy as np
import torch
from gguf import GGMLQuantizationType as GT
from gguf import quants as gq

from sglang.srt.pascal.moe_gguf import kq_mv

rng = np.random.default_rng(2)


def rows(qt, n, k=2048):
    ts = {12: 144, 13: 176}[qt]
    raw = rng.integers(0, 256, size=(n, k // 256, ts), dtype=np.uint8)
    d = (rng.uniform(0.5, 1, size=(n, k // 256, 2)) * 0.001).astype(np.float16)
    raw[:, :, 0:4] = d.view(np.uint8).reshape(n, k // 256, 4)
    flat = raw.reshape(n, -1)
    return torch.from_numpy(flat).cuda(), torch.from_numpy(gq.dequantize(flat, GT(qt)).reshape(n, k)).cuda()


def t(fn, it=200):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - a) / it * 1e6


from sglang.kernels.ops.gemm.gguf_mmvq import gguf_mmvq_a8
from sglang.kernels.ops.gemm.gguf_fma_mv import gguf_fma_dense

for qt in (12, 13):
    for n in (8192, 4352):
        W, R = rows(qt, n)
        for M in (1, 2, 4):
            x = torch.randn(M, 2048, device="cuda").half()
            y = kq_mv(x, W, qt, n).float()
            r = x.float() @ R.T
            e = ((y - r).norm() / r.norm()).item()
            old = (lambda: gguf_mmvq_a8(x, W, qt, n)) if M == 1 else (lambda: gguf_fma_dense(x, W, qt, n))
            print(f"{GT(qt).name} N={n} M={M} rel err {e:.2e}  kq {t(lambda: kq_mv(x, W, qt, n)):.1f} us  "
                  f"old {t(old):.1f} us", flush=True)
