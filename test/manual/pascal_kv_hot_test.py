"""KV hot cache: attention through the cache matches attention over the pool itself, every tagged line holds its slot's
K / V, and rewritten slots are never served stale.

Run on a P100: python test/manual/pascal_kv_hot_test.py"""
import time

import torch

from sglang.srt.pascal import kv_hot

dev = torch.device("cuda"); assert "P100" in torch.cuda.get_device_name(0); torch.manual_seed(0)
N, D = 40000, 256
for H, TK, lines in ((2, 2051, 8), (2, 2051, 2048), (2, 2051, 4096), (1, 2051, 16384), (2, 300, 1024)):
    K, V = (torch.randn(N, H, D, device=dev).half() for _ in range(2))
    r2t = torch.stack([torch.randperm(N - 1, device=dev) + 1 for _ in range(3)]).int()
    c = kv_hot.HotKVCache(1, dev); c.lines = lines; L = c.ensure(0, K, torch.float16); bad = 0; worst = 0.0; hits = []
    for step in range(120):
        B = 1 + step % 8 if step % 3 else 2; n = 9000 + step; base = 37 * (step // 6); req = torch.arange(B, device=dev).int() % 3
        slots = r2t[0, n - 4 : n].long(); K[slots] = torch.randn(4, H, D, device=dev).half(); V[slots] = torch.randn(4, H, D, device=dev).half()
        c.put(0, slots, K[slots].flatten(1), V[slots].flatten(1)) if step % 4 else c.invalidate(0, slots)
        idx = torch.stack([(torch.randperm(2900, device=dev)[:TK] * 3 + base + b).clamp(max=n - 1).sort().values for b in range(B)]).int().contiguous()
        nv = torch.full((B,), TK, dtype=torch.int32, device=dev); nv[0] = TK - step % 97
        q = (torch.randn(B, 8 * H, D, device=dev) * 2).half()
        out = c.attend(0, q, K, V, r2t, req, idx, nv, D**-0.5)
        for b in range(B):
            s = r2t[req[b], idx[b, : nv[b]].long()].long()
            kk, vv = K[s].float().transpose(0, 1), V[s].float().transpose(0, 1)  # [H, n, D]
            ref = torch.softmax(q[b].float().view(H, 8, D) @ kk.transpose(1, 2) * D**-0.5, -1) @ vv
            worst = max(worst, ((out[b].float().view(H, 8, D) - ref).norm() / ref.norm()).item())
        t = L.tags.long(); m = t >= 0; bad += int(((L.k[m] != K[t[m]]) | (L.v[m] != V[t[m]])).flatten(1).any(1).sum())
    for B in (1, 2, 4, 8):
        a = lambda: c.attend(0, q[:1].expand(B, -1, -1).contiguous(), K, V, r2t, req[:1].expand(B).contiguous(), idx[:1].expand(B, -1).contiguous(), nv[:1].expand(B).contiguous(), D**-0.5)
        [(c.invalidate(0, slots), a()) for _ in range(5)]; torch.cuda.synchronize(); t0 = time.perf_counter(); [a() for _ in range(100)]; torch.cuda.synchronize(); hits.append(f"{(time.perf_counter() - t0) * 1e4:.0f}")
    print(f"KV heads {H} keys {TK} lines {lines:6d}: worst rel err {worst:.1e}, mislabelled lines {bad}, us a launch set at 1 / 2 / 4 / 8 rows {' / '.join(hits)}", flush=True)
    assert bad == 0 and worst < 2e-3
