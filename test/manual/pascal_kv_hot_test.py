"""KV hot cache: attention through the cache matches attention over the pool itself, every tagged line holds its slot's
K / V, and rewritten slots are never served stale.

Run on a P100: python test/manual/pascal_kv_hot_test.py"""
import time

import torch

from sglang.srt.pascal import kv_hot

dev = torch.device("cuda"); assert "P100" in torch.cuda.get_device_name(0); torch.manual_seed(0)
N, D = 40000, 256


def q8(x):  # ggml's q8_0 over the last dim, as (ints, fp16 scales)
    f = x.float().unflatten(-1, (-1, 32)); m = f.abs().amax(-1, keepdim=True)
    return torch.round(f * (127 / m)).flatten(-2).to(torch.int8), (m / 127).half().squeeze(-1)


def de(q, s): return (q.float().unflatten(-1, (-1, 32)) * s.float().unsqueeze(-1)).flatten(-2)


# QG: query heads a KV head (Qwen4 35B 8, Qwen3.8 Flash Next 12)
for H, TK, lines, QG in ((2, 2051, 8, 8), (2, 2051, 2048, 8), (2, 2051, 4096, 8), (1, 2051, 16384, 8), (2, 300, 1024, 8), (2, 2051, 65536, 8), (1, 2051, 16384, 12), (2, 2051, 65536, 12)):
    K, V = (torch.randn(N, H, D, device=dev).half() for _ in range(2))
    r2t = torch.stack([torch.randperm(N - 1, device=dev) + 1 for _ in range(3)]).int()
    c = kv_hot.HotKVCache(1, dev); c.lines = lines; L = c.ensure(0, K, torch.float16); Q = lambda x: de(*q8(x)); bad = 0; worst = 0.0; hits = []
    for step in range(120):
        B = 1 + step % 8 if step % 3 else 2; n = 9000 + step; base = 37 * (step // 6); req = torch.arange(B, device=dev).int() % 3
        slots = r2t[0, n - 4 : n].long(); K[slots] = torch.randn(4, H, D, device=dev).half(); V[slots] = torch.randn(4, H, D, device=dev).half()
        c.put(0, slots, K[slots].flatten(1), V[slots].flatten(1)) if step % 4 else c.invalidate(0, slots)
        assert not L.lock.any()
        idx = torch.stack([(torch.randperm(2900, device=dev)[:TK] * 3 + base + b).clamp(max=n - 1).sort().values for b in range(B)]).int().contiguous()
        nv = torch.full((B,), TK, dtype=torch.int32, device=dev); nv[0] = TK - step % 97
        q = (torch.randn(B, QG * H, D, device=dev) * 2).half()
        out = c.attend(0, q, K, V, r2t, req, idx, nv, D**-0.5)
        for b in range(B):
            s = r2t[req[b], idx[b, : nv[b]].long()].long()
            kk, vv = Q(K[s]).transpose(0, 1), Q(V[s]).transpose(0, 1)  # [H, n, D]
            ref = torch.softmax(q[b].float().view(H, QG, D) @ kk.transpose(1, 2) * D**-0.5, -1) @ vv
            worst = max(worst, ((out[b].float().view(H, QG, D) - ref).norm() / ref.norm()).item())
        t = L.tags.long(); m = t >= 0; assert t[m].unique().numel() == int(m.sum()), 'a token in two lines'; bad += sum(int(((x[m].float() - y.float()).abs() > tol).sum()) for (a, b), z in (((L.k, L.ks), K), ((L.v, L.vs), V)) for x, y, tol in zip((a, b), q8(z[t[m]]), (1, 1e-5)))
    for B in (1, 2, 4, 8):
        a = lambda: c.attend(0, q[:1].expand(B, -1, -1).contiguous(), K, V, r2t, req[:1].expand(B).contiguous(), idx[:1].expand(B, -1).contiguous(), nv[:1].expand(B).contiguous(), D**-0.5)
        [(c.invalidate(0, slots), a()) for _ in range(5)]; torch.cuda.synchronize(); t0 = time.perf_counter(); [a() for _ in range(100)]; torch.cuda.synchronize(); hits.append(f"{(time.perf_counter() - t0) * 1e4:.0f}")
    print(f"KV heads {H} x {QG} keys {TK} lines {lines:6d}: worst rel err {worst:.1e}, mislabelled lines {bad}, us a launch set at 1 / 2 / 4 / 8 rows {' / '.join(hits)}", flush=True)
    assert bad == 0 and worst < (4e-3 if lines > 60000 else 2.5e-2)  # lines a set has no room for are read as fp16

# prompts: put a chunk, pack the whole request, attend; against fp32 over the same q8_0 values
from sglang.srt.pascal.sparse_prefill import sparse_prefill_q8  # noqa: E402

# (12 query heads a KV head, over many seeds and against the stored rows: pascal_kv_hot_heads_check.py)
for lines, QG in ((64, 8), (8192, 8), (32768, 8)):
    H, TK, n = 2, 2051, [17000, 900]; T = [1024, 300]
    K, V = (torch.randn(N, H, D, device=dev).half() for _ in range(2))
    r2t = torch.stack([torch.randperm(N - 1, device=dev) + 1 for _ in range(2)]).int(); r2t[1] = r2t[0].flip(0)
    c = kv_hot.HotKVCache(1, dev); c.lines = lines; L = c.ensure(0, K, torch.float16); req = torch.tensor([0, 1], device=dev)
    for i in range(0, n[0], 1024): s = r2t[0, i : min(i + 1024, n[0])].long(); c.put(0, s, K[s].flatten(1), V[s].flatten(1))
    s = r2t[1, : n[1]].long(); c.put(0, s, K[s].flatten(1), V[s].flatten(1))
    t = L.tags.long(); m = t >= 0; assert t[m].unique().numel() == int(m.sum())
    kq, ks = q8(K[t[m]]); assert int((kq.int() - L.k[m].int()).abs().max()) <= 1 and torch.equal(ks, L.ks[m]), "lines"
    cu = torch.tensor([0, n[0], sum(n)], device=dev).int(); cq = torch.tensor([0, T[0], sum(T)], device=dev).int(); lens = torch.tensor(n, device=dev).int()
    idx = torch.full((sum(T), TK), n[0] + 5, device=dev).int(); q = (torch.randn(sum(T), QG * H, D, device=dev) * 2).half(); out = torch.empty_like(q); rows = []
    for b in range(2):
        for j in range(T[b]):
            vis = n[b] - T[b] + j + 1; x = torch.randperm(vis, device=dev)[:TK].sort().values.int(); idx[int(cq[b]) + j, : x.numel()] = x
            idx[int(cq[b]) + j, x.numel() :] = -1
    buf = torch.empty(sum(n) * 544, dtype=torch.uint8, device=dev)
    for g in range(H):
        c.pack(0, K, V, r2t, req, cu, sum(n), g, buf); a, w = buf[: sum(n) * 256].view(torch.int8).view(-1, 256), buf[sum(n) * 512 : sum(n) * 528].view(torch.float16).view(-1, 8)
        want = torch.cat([K[r2t[b, : n[b]].long(), g] for b in range(2)]); assert (de(a, w) - want.float()).abs().max() < 0.03, "pack"
        [sparse_prefill_q8(q[:, QG * g :][:, p], buf, sum(n), idx, cq, cu, lens, D**-0.5, out[:, QG * g :][:, p]) for p in kv_hot.head_passes(QG)]
    worst = 0
    for r in list(range(0, sum(T), 37)) + [sum(T) - 1]:
        b = int(r >= T[0]); vis = n[b] - T[b] + r - int(cq[b]) + 1; s = r2t[b, idx[r, : min(TK, vis)].long()].long()
        kk, vv = Q(K[s]).transpose(0, 1), Q(V[s]).transpose(0, 1); ref = torch.softmax(q[r].float().view(H, QG, D) @ kk.transpose(1, 2) * D**-0.5, -1) @ vv
        worst = max(worst, ((out[r].float().view(H, QG, D) - ref).norm() / ref.norm()).item())
    def ms(f):
        f(); torch.cuda.synchronize(); t0 = time.perf_counter(); [f() for _ in range(10)]; torch.cuda.synchronize(); return (time.perf_counter() - t0) * 100
    print(f"prompt, {QG} heads, lines {lines}: worst rel err {worst:.1e}, cached {int(m.sum())}, pack {ms(lambda: c.pack(0, K, V, r2t, req, cu, sum(n), 0, buf)):.2f} ms a head,"
          f" attend {ms(lambda: sparse_prefill_q8(q[:, :8], buf, sum(n), idx, cq, cu, lens, D**-0.5, out[:, :8])):.2f} ms a head, put {ms(lambda: c.put(0, r2t[0, :1024], K[:1024].flatten(1), V[:1024].flatten(1))):.2f} ms", flush=True)
    assert worst < 2e-3
print("hot q8 ok")
