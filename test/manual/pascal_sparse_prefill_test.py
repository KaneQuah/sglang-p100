"""spf_test.py: Pascal sparse prefill CUDA kernel vs Triton _ck kernel vs fp32 reference; timings."""
import torch, time, sys
import sglang.srt.pascal.sparse_prefill as SP
from sglang.srt.pascal.sparse_prefill import sparse_prefill
from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton_ck, sparse_gqa_fwd_interface_triton
torch.manual_seed(0)
dev = "cuda"
def make_idx(R, kv, qlen, overlap, topk_blocks=512, ratio=4):
    rows = []
    nb_all = kv // ratio
    base = torch.randperm(max(nb_all, 1))[:topk_blocks]
    for r in range(R):
        vis = kv - qlen + r + 1
        nvb = vis // ratio
        if vis <= topk_blocks * ratio + ratio - 1:
            t = torch.arange(vis)
        else:
            loc = torch.arange(max(0, nvb - 64), nvb)
            if overlap:
                b = base[base < nvb - 64][: topk_blocks - 64 - 32]
                b = torch.cat([b, torch.randint(0, nvb - 64, (topk_blocks - 64 - b.numel(),))])
            else:
                b = torch.randperm(nvb - 64)[: topk_blocks - 64]
            blocks = torch.cat([b, loc]).unique()
            t = (blocks[:, None] * ratio + torch.arange(ratio)).flatten()
            t = torch.cat([t, torch.arange(nvb * ratio, vis)])  # tail
        t = t[: topk_blocks * ratio + ratio - 1]
        row = torch.full((topk_blocks * ratio + ratio - 1,), -1, dtype=torch.int32)
        row[: t.numel()] = t.to(torch.int32)
        rows.append(row)
    return torch.stack(rows).to(dev)
def ref(q, k, v, idx, kvb, scale, rows):
    out = []
    for r in rows:
        t = idx[r][idx[r] >= 0].long() + kvb
        kk = k[t, 0].float(); vv = v[t, 0].float()
        s = (q[r].float() @ kk.T) * scale
        out.append(torch.softmax(s, -1) @ vv)
    return torch.stack(out)
def tri(f):
    SP.ENABLED = False
    try: return f()
    finally: SP.ENABLED = True
def bench(f, n=5):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
scale = 256 ** -0.5
for kv, qlen, overlap in ((1024, 1024, 0), (2048, 1024, 0), (16384, 1024, 0), (16384, 1024, 1), (16384, 4096, 1)):
    q = torch.randn(qlen, 8, 256, device=dev, dtype=torch.half)
    k = torch.randn(kv, 1, 256, device=dev, dtype=torch.half)
    v = torch.randn(kv, 1, 256, device=dev, dtype=torch.half)
    idx = make_idx(qlen, kv, qlen, overlap).unsqueeze(1).contiguous()
    cu_q = torch.tensor([0, qlen], dtype=torch.int32, device=dev)
    cu_k = torch.tensor([0], dtype=torch.int32, device=dev)
    kvl = torch.tensor([kv], dtype=torch.int32, device=dev)
    o1 = sparse_prefill(q, k, v, idx, cu_q, cu_k, kvl, scale)
    o2 = tri(lambda: sparse_gqa_fwd_interface_triton_ck(q, k, v, idx, cu_q, torch.tensor([0, kv], dtype=torch.int32, device=dev), kvl, scale))
    rows = list(range(0, qlen, max(1, qlen // 48))) + [qlen - 1]
    r = ref(q, k, v, idx[:, 0], 0, scale, rows)
    e1 = ((o1[rows].float() - r).norm() / r.norm()).item(); e2 = ((o2[rows].float() - r).norm() / r.norm()).item()
    t1 = bench(lambda: sparse_prefill(q, k, v, idx, cu_q, cu_k, kvl, scale))
    t2 = tri(lambda: bench(lambda: sparse_gqa_fwd_interface_triton_ck(q, k, v, idx, cu_q, torch.tensor([0, kv], dtype=torch.int32, device=dev), kvl, scale)))
    print(f"kv {kv:6d} q {qlen} overlap {overlap}: cuda {t1:7.2f} ms rel {e1:.2e} | triton {t2:7.2f} ms rel {e2:.2e}", flush=True)
# no-prefix path (first chunk), two requests in a batch
qlen = 1024
q = torch.randn(qlen, 8, 256, device=dev, dtype=torch.half); k = torch.randn(qlen, 1, 256, device=dev, dtype=torch.half); v = torch.randn_like(k)
i1 = make_idx(600, 600, 600, 0); i2 = make_idx(424, 424, 424, 0)
idx = torch.cat([i1, i2]).unsqueeze(1).contiguous()
cu = torch.tensor([0, 600, 1024], dtype=torch.int32, device=dev)
o2 = tri(lambda: sparse_gqa_fwd_interface_triton(q, k, v, 600, idx, cu, scale))
o1 = sparse_prefill(q, k, v, idx, cu, cu[:-1], cu[1:] - cu[:-1], scale)
print("no-prefix batch2: max |cuda - triton|", (o1.float() - o2.float()).abs().max().item(), "rel", ((o1.float()-o2.float()).norm()/o2.float().norm()).item())
