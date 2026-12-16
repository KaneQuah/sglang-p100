"""KV hot cache: after every gather, each tagged line holds its slot's K/V and attention gets the right rows.
More misses in a set than it has ways used to give one line two writers (tag of one row, K/V of another).

Run on a P100: python test/manual/pascal_kv_hot_test.py"""
import torch
from sglang.srt.pascal import kv_hot
dev = torch.device("cuda"); assert "P100" in torch.cuda.get_device_name(0); torch.manual_seed(0)
N, H, D, TK = 40000, 2, 256, 512
K = torch.randn(N, H, D, device=dev).half(); V = torch.randn(N, H, D, device=dev).half()
r2t = torch.stack([torch.randperm(N - 1, device=dev) + 1 for _ in range(3)]).int()
for lines in (8, 2048, 4096, 16384):
    c = kv_hot.HotKVCache(1, dev); c.lines = lines; L = c.ensure(0, K, torch.float16); wrong_out = mism = hits = tot = 0
    c.ensure_miss(2 * TK, dev)
    for step in range(300):
        B = 1 + step % 2; n = 9000 + step
        base = 37 * (step // 6)  # selections drift slowly, like a decode
        idx = torch.stack([(torch.randperm(1400, device=dev)[:TK] * 6 + base + 11 * b).clamp(max=n - 1).sort().values for b in range(B)]).int().contiguous()
        cu = (torch.arange(B + 1, device=dev) * TK).int(); ok, ov = torch.empty(B * TK, H, D, dtype=torch.float16, device=dev), torch.empty(B * TK, H, D, dtype=torch.float16, device=dev)
        req = torch.arange(B, device=dev).int(); c.gather(0, K, V, r2t, req, idx, torch.full((B,), n, dtype=torch.int32, device=dev), cu, ok, ov, B, TK)
        slots = torch.cat([r2t[b][idx[b].long()] for b in range(B)]).long()
        wrong_out += int(((ok != K[slots]) | (ov != V[slots])).flatten(1).any(1).sum()); tot += len(slots); hits += int((c.miss[: B * TK] < 0).sum())
        t = L.tags.long(); m = t >= 0; mism += int(((L.k[m] != K[t[m]]) | (L.v[m] != V[t[m]])).flatten(1).any(1).sum())
    print(f"lines {lines:6d}: wrong rows handed to attention {wrong_out} of {tot}, mislabelled lines (summed over steps) {mism}, hit rate {hits / tot:.2f}", flush=True)
    assert wrong_out == 0 and mism == 0
