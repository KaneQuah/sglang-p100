"""kv_hot: the cached gather must equal the plain gather, step after step,
including after slots are rewritten and invalidated. Run on a GPU."""

import torch

from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_kv_extraction_compact_triton,
)
from sglang.srt.pascal import kv_hot

torch.manual_seed(0)
dev = "cuda"
heads, dim, topk, batch = 2, 256, 2051, 3
pool_tokens, ctx = 200_000, 60_000
k = torch.randn(pool_tokens, heads, dim, dtype=torch.float16, device=dev)
v = torch.randn(pool_tokens, heads, dim, dtype=torch.float16, device=dev)
req_to_token = torch.zeros(4, ctx + 64, dtype=torch.int32, device=dev)
perm = torch.randperm(pool_tokens - 1, device=dev)[: 3 * (ctx + 64)] + 1
for b in range(3):
    req_to_token[b] = perm[b * (ctx + 64) : (b + 1) * (ctx + 64)].int()
req_to_token[2, :30000] = req_to_token[0, :30000]  # shared prefix: same slots
req_indices = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
seq_lens = torch.tensor([ctx, ctx - 5000, ctx], dtype=torch.int32, device=dev)

cache = kv_hot.HotKVCache(requests=1, device=dev)  # 32k lines: forces eviction
for lid in (3,):
    cache.ensure(lid, k, torch.float16)

hot = torch.randint(0, ctx - 5000, (batch, 6000), device=dev)
total = hits_seen = 0
for step in range(20):
    pick = torch.full((batch, topk), -1, dtype=torch.int32, device=dev)
    counts = []
    for b in range(batch):
        n = topk - 3 - (b * 100)
        a = hot[b][torch.randperm(6000, device=dev)[: n * 3 // 4]]
        r = torch.randint(0, int(seq_lens[b]), (n - a.numel(),), device=dev)
        sel = torch.unique(torch.cat([a, r]))
        sel = sel[sel < seq_lens[b]]
        pick[b, : sel.numel()] = sel.int()
        counts.append(sel.numel())
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.tensor(counts, device=dev).cumsum(0)
    cap = batch * topk
    ref_k = torch.zeros(cap, heads, dim, dtype=torch.float16, device=dev)
    ref_v = torch.zeros_like(ref_k)
    out_k = torch.zeros_like(ref_k)
    out_v = torch.zeros_like(ref_k)
    qwen_sparse_kv_extraction_compact_triton(
        k, v, req_to_token, req_indices, pick, seq_lens, cu, ref_k, ref_v, batch, topk
    )
    if step == 10:
        # rewrite some selected slots (as if reallocated) and invalidate them
        slots = req_to_token[0, pick[0, :500].long()].long()
        k[slots] = torch.randn_like(k[slots])
        v[slots] = torch.randn_like(v[slots])
        cache.invalidate(3, slots)
        qwen_sparse_kv_extraction_compact_triton(
            k, v, req_to_token, req_indices, pick, seq_lens, cu, ref_k, ref_v, batch, topk
        )
    before = cache.layers[3].tags.clone()
    cache.gather(3, k, v, req_to_token, req_indices, pick, seq_lens, cu,
                 out_k, out_v, batch, topk)
    torch.cuda.synchronize()
    n = int(cu[-1])
    assert torch.equal(out_k[:n], ref_k[:n]), f"K mismatch at step {step}"
    assert torch.equal(out_v[:n], ref_v[:n]), f"V mismatch at step {step}"
    misses = int((cache.miss[:n] >= 0).sum())
    if step >= 3:
        total += n
        hits_seen += n - misses
    print(f"step {step}: rows {n} misses {misses}")
# every cached line must hold its slot's current K/V
c = cache.layers[3]
live = (c.tags >= 0).nonzero().squeeze(1)
assert torch.equal(c.k[live], k[c.tags[live].long()]), "stale cache line"
assert torch.equal(c.v[live], v[c.tags[live].long()]), "stale cache line"
rate = hits_seen / total
print(f"hit rate after warm-up {rate:.3f}, live lines {live.numel()}")
assert rate > 0.5, rate
print("PASS")
