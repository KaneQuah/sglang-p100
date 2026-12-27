"""q8_gemm_half against dequantize + cuBLAS (time) and fp32 (error), on the shapes of a Qwen4 prompt chunk. Needs a Pascal card."""
import time

import torch

from sglang.kernels.ops.gemm.q8_gemm_half import q8_gemm_half, supports

torch.manual_seed(0)
d = "cuda"


def ms(f, n=10):
    f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def err(y, want):
    return float((y.float() - want).norm() / want.norm())


def weights(rows, k, dtype):
    q = (torch.randn(rows, k, device=d) * 40).round().clamp(-127, 127).to(torch.int8)
    s = (torch.rand(rows, k // 32, device=d) * 3e-4 + 1e-4).half().to(dtype)
    return q, s, (q.view(rows, -1, 32).float() * s.float().unsqueeze(-1)).view(rows, k)


for name, K, rows, dtype in (
    ("GDN in / attention q", 2048, 6144, torch.float16),
    ("GDN out", 2048, 2048, torch.float16),
    ("shared gate + up", 2048, 512, torch.float16),
    ("shared down", 256, 2048, torch.float16),
    ("mix down", 8192, 256, torch.float32),
    ("mix up", 256, 8192, torch.float32),
):
    q, s, w = weights(rows, K, dtype)
    for M in (2048, 1000, 256):
        x = torch.randn(M, K, device=d) * torch.logspace(-3, 3, M, device=d).unsqueeze(1)
        x[:, ::97] *= 8  # outliers
        x = x.half()
        want = x.float() @ w.T
        ok = want.abs().amax(1) < 60000  # fp16 output range
        assert supports(x, rows)
        y = q8_gemm_half(x, q, s, rows)
        wh = w.half()
        e, e0 = err(y[ok], want[ok]), err((x @ wh.T)[ok], want[ok])
        row = float(((y[ok].float() - want[ok]).norm(dim=1) / want[ok].norm(dim=1)).max())
        assert row < 3e-3 and torch.isfinite(y[ok]).all(), (name, M, row)
        t, t0 = ms(lambda: q8_gemm_half(x, q, s, rows)), ms(lambda: x @ wh.T)
        print(f"{name:21s} M {M:4d}: {t:5.2f} ms ({2 * M * K * rows / t / 1e9:4.1f} TFLOPS), error {e:.1e}, worst token {row:.1e}; "
              f"cuBLAS {t0:5.2f} ms, error {e0:.1e}", flush=True)
