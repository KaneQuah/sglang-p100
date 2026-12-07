"""Pascal sgl_kernel shim ops vs fp32 torch references. Run on a Pascal GPU."""
import torch, torch.nn.functional as F
import sglang  # installs the Pascal shim
from sgl_kernel import (rmsnorm, fused_add_rmsnorm, gemma_rmsnorm, gemma_fused_add_rmsnorm,
                        silu_and_mul, gelu_and_mul, gelu_tanh_and_mul, moe_sum, moe_sum_reduce)
import sgl_kernel
assert "pascal" in sgl_kernel.__version__, sgl_kernel.__version__

def ref_rms(x, w, eps, gemma=False):
    x = x.float(); y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * (w.float() + 1 if gemma else w.float())

def check(name, got, ref, dtype):
    tol = 2e-3 if dtype == torch.float16 else 1.6e-2
    err = ((got.float() - ref.float()).abs() / (ref.float().abs() + 1)).max().item()
    assert err < tol, f"{name} {dtype}: rel err {err}"
    return err

def main():
    torch.manual_seed(0); dev = "cuda"; worst = 0
    for dtype in (torch.float16, torch.bfloat16):
        for rows, h in [(1, 128), (7, 1000), (33, 4096), (5, 5120), (3, 8192)]:
            x = torch.randn(rows, h, device=dev, dtype=dtype) * 3
            w = torch.randn(h, device=dev, dtype=dtype)
            r = torch.randn(rows, h, device=dev, dtype=dtype)
            for gemma, fn, ffn in [(False, rmsnorm, fused_add_rmsnorm), (True, gemma_rmsnorm, gemma_fused_add_rmsnorm)]:
                worst = max(worst, check("rms", fn(x, w, 1e-6), ref_rms(x, w, 1e-6, gemma), dtype))
                xi, ri = x.clone(), r.clone(); ffn(xi, ri, w, 1e-6)
                s = (x.float() + r.float())
                worst = max(worst, check("res", ri, s, dtype))
                worst = max(worst, check("fused", xi, ref_rms(s.to(dtype), w, 1e-6, gemma), dtype))
            # strided rows (a view of a wider buffer)
            big = torch.randn(rows, h + 64, device=dev, dtype=dtype); xv = big[:, :h]
            worst = max(worst, check("strided", rmsnorm(xv, w, 1e-6), ref_rms(xv, w, 1e-6), dtype))
            g = torch.randn(rows, 3, 2 * h, device=dev, dtype=dtype)
            a, b = g.float().chunk(2, -1)
            worst = max(worst, check("silu", silu_and_mul(g), F.silu(a) * b, dtype))
            worst = max(worst, check("gelu", gelu_and_mul(g), F.gelu(a) * b, dtype))
            worst = max(worst, check("gelu_tanh", gelu_tanh_and_mul(g), F.gelu(a, approximate="tanh") * b, dtype))
            out = torch.empty(rows, 3, h, device=dev, dtype=dtype); silu_and_mul(g, out)
            worst = max(worst, check("silu_out", out, F.silu(a) * b, dtype))
        m = torch.randn(9, 4, 256, device=dev, dtype=dtype); o = torch.empty(9, 256, device=dev, dtype=dtype)
        moe_sum(m, o); check("moe_sum", o, m.float().sum(1), dtype)
        moe_sum_reduce(m, o, 2.5); check("moe_sum_reduce", o, m.float().sum(1) * 2.5, dtype)
    try:
        sgl_kernel.int8_scaled_mm(None)
        raise AssertionError("placeholder should raise")
    except NotImplementedError:
        pass
    try:
        from sgl_kernel import definitely_not_a_kernel  # noqa: F401
        raise AssertionError("unknown names must raise ImportError")
    except ImportError:
        pass
    torch.cuda.synchronize()
    print(f"PASS worst rel err {worst:.2e} on {torch.cuda.get_device_name()}")

if __name__ == "__main__":
    main()
