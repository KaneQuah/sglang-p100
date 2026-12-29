"""gguf_kq_wide_mv against gguf-py (error) and the kernels it replaces (time, weights not in the L2 cache).

Needs a Pascal card: python test/manual/pascal_kq_wide_mv_test.py
"""
import time

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType as T

import sglang  # noqa: F401  (installs the Pascal shim)
from sglang.kernels.ops.gemm import gguf_kq_wide_mv as wide
from sglang.kernels.ops.gemm.gguf_fma_mv import gguf_fma_dense
from sglang.kernels.ops.gemm.gguf_mmvq import gguf_mmvq_a8
from sglang.srt.pascal.sgl_kernel_shim import _gguf_kernels as _k

torch.manual_seed(0)
rng = np.random.default_rng(0)
d = "cuda"


def packed(kind, rows, cols):
    """Random bits with sane scales: any bit pattern is a valid K-quant row but for the fp16 scales."""
    sb, size = cols // 256, wide.SB_BYTES[wide.Q6R if kind == T.Q6_K else int(kind)]
    w = rng.integers(0, 256, (rows, sb, size), dtype=np.uint8)
    f = (rng.random((rows, sb, 2)) * 3e-4 + 1e-5).astype(np.float16)
    if kind == T.Q6_K:
        w[..., 208:] = f[..., :1].copy().view(np.uint8)
    else:
        w[..., :4] = f.copy().view(np.uint8)
    return w.reshape(rows, -1)


def ms(f, copies, n=5):
    """One call per copy of the weight, so that each finds its weight in DRAM."""
    for w in copies:
        f(w)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        for w in copies:
            f(w)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n / len(copies) * 1e3


# prompts read Q6R rows through dequantize
for cols in (2048, 5120, 6656, 8704):
    raw = packed(T.Q6_K, 512, cols)
    want = torch.from_numpy(gguf.quants.dequantize(raw, T.Q6_K)).half()
    q6r = wide.q6r_rows(torch.from_numpy(raw).to(d))
    assert torch.equal(_k.dequantize(q6r, _k.Q6R_DENSE, 512, cols, torch.float16).cpu(), want), cols

# 96-row Q8_0 gates
for cols, rows in ((5120, 96), (6656, 96), (5120, 500)):
    raw = gguf.quants.quantize(rng.standard_normal((rows, cols), dtype=np.float32) * 0.05, T.Q8_0)
    dense = torch.from_numpy(gguf.quants.dequantize(raw, T.Q8_0)).double()
    w = _k.repack_q8_0(torch.from_numpy(raw).to(d))
    for m in (1, 2, 3):
        x = torch.randn(m, cols, device=d).half()
        y = _k.matmul(w, x, _k.Q8_0R, rows).double().cpu()
        want = x.double().cpu() @ dense.T
        err = float((y - want).norm() / want.norm())
        assert err < 1e-3, (cols, rows, m, err)
        t = ms(lambda c: _k.matmul(c, x, _k.Q8_0R, rows), [w.clone() for _ in range(48)])
        print(f"Q8_0 {rows:5d} x {cols:5d}, {m} tokens: error {err:.1e}, {t * 1e3:5.0f} us", flush=True)

for kind in (T.Q6_K, T.Q5_K, T.Q4_K):
    for cols, rows in ((5120, 8704), (8704, 5120), (5120, 6144), (3072, 5120), (6656, 4096), (12288, 512), (4352, 77)):
        raw = packed(kind, rows, cols)
        # gguf-py on a slice of the rows: first, last, and some between
        pick = np.unique(np.linspace(0, rows - 1, 64).astype(int))
        dense = torch.from_numpy(gguf.quants.dequantize(raw[pick], kind)).double()
        w = torch.from_numpy(raw).to(d)
        mine, k = (wide.q6r_rows(w), wide.Q6R) if kind == T.Q6_K else (w, int(kind))
        for m in (1, 2, 4, 5):
            x = (torch.randn(m, cols, device=d) * torch.logspace(-1, 1, m, device=d)[:, None]).half()
            assert wide.supports(x, mine, k)
            y = wide.gguf_kq_wide_mv(x, mine, k, rows)
            want = x.double().cpu() @ dense.T
            err = float(((y[:, pick].double().cpu() - want).norm(dim=1) / want.norm(dim=1)).max())
            assert err < 1e-3 and torch.isfinite(y).all(), (kind, cols, rows, m, err)
            line = f"{kind.name} {rows:5d} x {cols:5d}, {m} tokens: error {err:.1e}"
            if rows > 1000 and m <= 4:
                n = max(2, 24_000_000 // raw.nbytes + 1)
                t = ms(lambda c: wide.gguf_kq_wide_mv(x, c, k, rows), [mine.clone() for _ in range(n)])
                old = gguf_mmvq_a8 if m == 1 else gguf_fma_dense
                t0 = ms(lambda c: old(x, c, int(kind), rows), [w.clone() for _ in range(n)])
                line += f", {t * 1e3:5.0f} us ({raw.nbytes / t / 1e6:3.0f} GB/s), before {t0 * 1e3:5.0f} us"
            print(line, flush=True)
