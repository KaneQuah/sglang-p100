import sglang.srt.pascal  # noqa
import torch, torch.nn.functional as F, sys
from sglang.srt.pascal.hc_mix import hc_mix_q8, quantize_q8, dequantize_q8, pack_fused, hc_mix_fused, hc_combine_inj
torch.manual_seed(0)
hc, hs, lr, eps = 4, 2048, 256, 1e-6
NS = 40
def mk():
    down = torch.randn(lr, hc*hs, device="cuda")*0.02
    up = torch.randn(hc*hs, lr, device="cuda")*0.05
    inj = torch.randn(hc, hc*hs, device="cuda")*0.02
    nw = torch.randn(hc*hs, device="cuda")*0.1
    return down, up, inj, nw
raw = [mk() for _ in range(NS)]
packs = [pack_fused(d.half(), u.half(), i.half(), n) for d,u,i,n in raw]
old = [(*quantize_q8(d.half()), *quantize_q8(u.half())) for d,u,i,n in raw]
def ref32(x, p):
    dq, dd, uq, ud, nw = p
    dw = dequantize_q8(dq, dd, torch.float32); uw = dequantize_q8(uq, ud, torch.float32)
    x = x.float().unflatten(-1, (hc, hs))
    xn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2) * nw
    d = F.silu(F.linear(xn, dw[:lr]) / hc)
    g = torch.sigmoid(F.linear(d, uw)).unflatten(-1, (hc, hs))
    return (g * xn.unflatten(-1, (hc, hs))).mean(-2), F.linear(xn, dw[lr:]), xn
def bench(fn, n=5):
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(0); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for i in range(NS): fn(i)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(n): g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (n*NS) * 1000
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
nwh = [r[3].half() for r in raw]
for m in range(1, 17):
    x = (torch.randn(m, hc*hs, device="cuda")*3).half()
    r, ri, xn = ref32(x, packs[0])
    o, inj = hc_mix_fused(x, packs[0], hc, hs, eps)
    e = ((o.float()-r).abs().max()/r.abs().max()).item()
    ei = ((inj-ri).abs().max()/ri.abs().max()).item()
    y = torch.randn(m, hs, device="cuda").half()
    c = hc_combine_inj(y, x, inj, hc)
    cr = x.float().unflatten(-1,(hc,hs)) + y.float().unsqueeze(-2) * (2*torch.sigmoid(ri/hc)).unsqueeze(-1)
    ec = ((c.float()-cr.flatten(-2)).abs().max()/cr.abs().max()).item()
    if m in (1,2,3,4,5,8,9,16) or len(sys.argv) > 1:
        tf = bench(lambda i: hc_mix_fused(x, packs[i], hc, hs, eps))
        def oldp(i):
            n = grouped_gemma_rmsnorm(x, nwh[i], hs, eps)
            if m <= 8: return hc_mix_q8(n, *old[i], hc, hs)
            return torch.cat([hc_mix_q8(n[:8], *old[i], hc, hs), hc_mix_q8(n[8:], *old[i], hc, hs)])
        to = bench(oldp)
        tm = bench(lambda i: hc_mix_q8(x, *old[i], hc, hs)) if m <= 8 else float('nan')
        tc = bench(lambda i: hc_combine_inj(y, x, inj, hc))
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split
        nn_ = grouped_gemma_rmsnorm(x, nwh[0], hs, eps); iw = raw[0][2].half().contiguous()
        tco = bench(lambda i: hc_combine_split(y, x, nn_, iw, hc, hs)) if m <= 32 else float('nan')
        print(f"M={m:2d} fused {tf:6.1f} us | old norm+mix {to:6.1f} (mix only {tm:6.1f}) | combine_inj {tc:5.1f} old combine {tco:5.1f} | relerr out {e:.1e} inj {ei:.1e} comb {ec:.1e}", flush=True)
    else:
        print(f"M={m:2d} relerr out {e:.1e} inj {ei:.1e} comb {ec:.1e}", flush=True)
# repeat-call stability of the barrier
for _ in range(1000): o2, _ = hc_mix_fused(x, packs[0], hc, hs, eps)
torch.cuda.synchronize(); print("repeat ok", (o2.float()-o.float()).abs().max().item())
