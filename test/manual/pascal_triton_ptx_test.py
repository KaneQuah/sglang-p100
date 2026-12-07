"""Run on a Pascal GPU: Triton kernels that need the sm_60 PTX rewrite."""
import torch, triton, triton.language as tl
from sglang.srt.pascal import triton_ptx
triton_ptx.install()

@triton.jit
def evict_copy(a, b, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); m = i < n
    x = tl.load(a + i, mask=m, eviction_policy="evict_last")
    tl.store(b + i, x * 2, mask=m, eviction_policy="evict_first")

@triton.jit
def hist(x, out, n, NB: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); m = i < n
    v = tl.load(x + i, mask=m, other=0.0)
    tl.atomic_add(out + (i % NB), v, mask=m)               # acq_rel default
    tl.atomic_add(out + NB + (i % NB), v, mask=m, sem="relaxed")

@triton.jit
def misc(c, x):
    pid = tl.program_id(0)
    tl.atomic_max(c, pid)                                   # i32 max
    tl.atomic_max(x, pid.to(tl.float32) - 100.0)            # f32 max (sign trick)
    old = tl.atomic_xchg(c + 1, pid, sem="release")
    tl.atomic_cas(c + 2, 0, 1, sem="acquire")

def main():
    dev = "cuda"
    a = torch.randn(1 << 20, device=dev, dtype=torch.float16); b = torch.empty_like(a)
    evict_copy[(triton.cdiv(a.numel(), 1024),)](a, b, a.numel(), B=1024)
    assert torch.equal(b, a * 2), "evict copy"
    x = torch.rand(1 << 22, device=dev, dtype=torch.float32); NB = 7
    out = torch.zeros(2 * NB, device=dev)
    hist[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), NB=NB, B=1024)
    ref = torch.stack([x[k::NB].double().sum() for k in range(NB)]).float()
    assert torch.allclose(out[:NB], ref, rtol=1e-4), (out[:NB], ref)
    assert torch.allclose(out[NB:], ref, rtol=1e-4)
    c = torch.zeros(3, device=dev, dtype=torch.int32); f = torch.full((1,), -1e9, device=dev)
    misc[(4096,)](c, f)
    assert c[0].item() == 4095 and c[2].item() == 1 and 0 <= c[1].item() < 4096, c
    assert f.item() == 4095 - 100.0, f
    torch.cuda.synchronize()
    print("PASS", torch.cuda.get_device_name(), torch.cuda.get_device_capability())

if __name__ == "__main__":
    main()
