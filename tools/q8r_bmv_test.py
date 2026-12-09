"""Q8_0R batched mat-vec: q8r_gemv (old) vs q8r_bmv (decode-once) vs fp32 reference, M = 3..16.
  gpu.sh lever-11 $PY tools/q8r_bmv_test.py"""
import time
import torch
from sglang.srt.pascal.sgl_kernel_shim import _q8r_cuda as q

dev = "cuda"
mod = q._load()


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
    g.replay(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters // 20):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


torch.manual_seed(0)
worst = 0.0
for rows, N in ((6144, 2048), (4096, 2048), (2048, 2048), (1024, 2048), (2048, 4096), (2048, 512)):
    qv = torch.randint(-127, 128, (rows, N), dtype=torch.int8, device=dev)
    d = (torch.rand(rows, N // 32, device=dev) * 0.01 + 1e-3).half()
    w = torch.cat([qv.view(torch.uint8), d.view(torch.uint8).reshape(rows, -1)], 1).contiguous()
    wf = (qv.float().view(rows, N // 32, 32) * d.float().unsqueeze(-1)).view(rows, N)
    for M in (1, 2, 3, 4, 6, 8, 12, 16):
        x = (torch.randn(M, N, device=dev)).half()
        ref = x.float() @ wf.T
        res = {}
        for name, fn in (("gemv", mod.q8r_gemv), ("bmv", mod.q8r_bmv)):
            y = torch.empty(M, rows, dtype=torch.half, device=dev)
            fn(w, x, y)
            err = ((y.float() - ref).norm() / ref.norm()).item()
            if name == "bmv":
                worst = max(worst, err)
            res[name] = (bench(lambda: fn(w, x, y)), err)
        if M <= 2:
            y = torch.empty(M, rows, dtype=torch.half, device=dev)
            res["mv_small"] = (bench(lambda: mod.q8r_mv(w, x, y)), 0.0)
        print(f"{rows}x{N} M{M:2d} " + " | ".join(f"{k} {u:7.1f} us err {e:.1e}" for k, (u, e) in res.items()), flush=True)
print(f"worst bmv rel err {worst:.2e}")
