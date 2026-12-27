"""The one-launch FP4 round trip of K and V against the PyTorch version, bit for bit (needs a Pascal card)."""
import time

import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.kernels.ops.quantization.fp4_kv_round_trip import fake_quant_compressed_kv_pair, supports

d = "cuda"
torch.manual_seed(0)


def check(k, v, name):
    assert supports(k, v), name
    got = fake_quant_compressed_kv_pair(k, v)
    for a, x in zip(got, (k, v)):
        b = fake_quant_compressed_kv(x)
        nan = torch.isnan(b)
        assert torch.equal(nan, torch.isnan(a)), name
        same = a.view(torch.int16).eq(b.view(torch.int16)) | nan
        assert bool(same.all()), (name, int((~same).sum()), x[~same][:4], a[~same][:4], b[~same][:4])
    print("ok", name)


every = torch.arange(65536, device=d, dtype=torch.int32).to(torch.int16).view(torch.float16)  # all fp16 values
finite = every[torch.isfinite(every)]
check(every.view(-1, 256), every.flip(0).view(-1, 256), "every fp16 value, neighbours")
for i in range(20):
    a, b = (finite[torch.randint(len(finite), (4096 * 256,), device=d)].view(-1, 256) for _ in range(2))
    check(a, b, f"random bits {i}") if i in (0, 19) else fake_quant_compressed_kv_pair(a, b)
# blocks of one magnitude, at every scale: ties of the scale and of the values
s = 2.0 ** torch.randint(-24, 15, (1 << 16, 1), device=d)
for q in (1, 8, 64):
    x = (torch.randint(-6 * q, 6 * q + 1, (1 << 16, 16), device=d) / q * s).clamp(-65504, 65504).half().view(-1, 256)
    check(x, x.flip(0), f"ties at 1/{q}")
for n in (1, 2, 3, 9, 72, 2048):
    k, v = (torch.randn(n, 256, device=d).mul(3).half() for _ in range(2))
    check(k, v, f"{n} tokens")
    for name, f in (("torch", lambda: (fake_quant_compressed_kv(k), fake_quant_compressed_kv(v))), ("one kernel", lambda: fake_quant_compressed_kv_pair(k, v))):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(200):
            f()
        torch.cuda.synchronize()
        print(f"   {name}: {(time.perf_counter() - t) / 200 * 1e6:.0f} us")
