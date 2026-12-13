"""fp16 vs fp32 arithmetic on this GPU: raw FMA throughput, cuBLAS GEMM / GEMV, torch elementwise."""
import os
import time

import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <cuda_fp16.h>
__global__ void ffma(float* out, int iters) {
  float a = threadIdx.x * 1e-3f, b = 1.0001f, c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  for (int i = 0; i < iters; ++i) {
    c0 = fmaf(a, b, c0); c1 = fmaf(a, b, c1); c2 = fmaf(a, b, c2); c3 = fmaf(a, b, c3);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = c0 + c1 + c2 + c3;
}
__global__ void hfma2(float* out, int iters) {
  __half2 a = __float2half2_rn(threadIdx.x * 1e-3f), b = __float2half2_rn(1.0001f);
  __half2 c0 = __float2half2_rn(0.f), c1 = c0, c2 = c0, c3 = c0;
  for (int i = 0; i < iters; ++i) {
    c0 = __hfma2(a, b, c0); c1 = __hfma2(a, b, c1); c2 = __hfma2(a, b, c2); c3 = __hfma2(a, b, c3);
  }
  __half2 s = __hadd2(__hadd2(c0, c1), __hadd2(c2, c3));
  out[blockIdx.x * blockDim.x + threadIdx.x] = __low2float(s) + __high2float(s);
}
void run(torch::Tensor out, int64_t iters, int64_t which) {
  int blocks = out.numel() / 256;
  if (which == 0) ffma<<<blocks, 256>>>(out.data_ptr<float>(), iters);
  else hfma2<<<blocks, 256>>>(out.data_ptr<float>(), iters);
}
"""
CPP = "void run(torch::Tensor out, int64_t iters, int64_t which);"


def t(fn, n=10):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    m = load_inline("fma_bench", CPP, cuda_sources=SRC, functions=["run"],
                    extra_cuda_cflags=["-O3", "-arch=sm_61"], verbose=False)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    out = torch.empty(sms * 8 * 256, device="cuda")
    it = 4096
    flops = out.numel() * it * 4 * 2  # 4 FMAs a loop, 2 flops each
    tf = t(lambda: m.run(out, it, 0))
    th = t(lambda: m.run(out, it, 1))
    print(f"raw FFMA  : {flops / tf / 1e12:7.3f} TFLOP/s")
    print(f"raw HFMA2 : {2 * flops / th / 1e12:7.3f} TFLOP/s (2 lanes)  -> fp16 = {tf / th * 2:.3f}x fp32")

    for (M, K, N, name) in [(1024, 2048, 6144, "prefill GEMM [1024x2048]x[2048x6144]"),
                            (1, 2048, 6144, "decode GEMV  [1x2048]x[2048x6144]"),
                            (4, 2048, 2048, "decode 4 rows [4x2048]x[2048x2048]")]:
        res = {}
        for dt in (torch.float32, torch.float16):
            a = torch.randn(M, K, device="cuda", dtype=dt)
            b = torch.randn(K, N, device="cuda", dtype=dt)
            s = t(lambda: a @ b, 20)
            res[dt] = s
        fl = 2 * M * K * N
        print(f"{name}: fp32 {res[torch.float32]*1e3:8.3f} ms ({fl/res[torch.float32]/1e12:.2f} TF)  "
              f"fp16 {res[torch.float16]*1e3:8.3f} ms ({fl/res[torch.float16]/1e12:.2f} TF)  fp16/fp32 time {res[torch.float16]/res[torch.float32]:.2f}x")
    # fp16 GEMM with fp32 compute forced off reduced-precision reductions
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    a = torch.randn(1024, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 6144, device="cuda", dtype=torch.float16)
    s = t(lambda: a @ b, 20)
    print(f"prefill GEMM fp16 storage, fp32 reduction (allow_fp16_reduced_precision_reduction=False): {s*1e3:.3f} ms")
    for dt in (torch.float32, torch.float16):
        x = torch.randn(64 << 20, device="cuda", dtype=dt)
        s = t(lambda: torch.nn.functional.silu(x) * x, 10)
        print(f"elementwise silu(x)*x {str(dt):14s}: {s*1e3:.2f} ms ({x.numel() * x.element_size() * 3 / s / 1e9:.0f} GB/s)")


if __name__ == "__main__":
    main()
