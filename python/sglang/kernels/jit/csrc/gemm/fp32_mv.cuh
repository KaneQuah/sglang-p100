// y [T, N] = x [T, K] @ W^T for FP32 rows and an FP16 x: a router's logits for a few tokens.
// Every thread holds 4 K / 1024 columns of kRows rows; all weight loads are in flight before the first FMA.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include <cstdint>

namespace sglang {
namespace fp32_mv {

constexpr int kThreads = 256, kRows = 4;

template <int K>
__global__ void __launch_bounds__(kThreads) fp32_mv_kernel(const float* __restrict__ w, const __half* __restrict__ x,
                                                           float* __restrict__ y, int N) {
  constexpr int C = K / (4 * kThreads);
  static_assert(C * 4 * kThreads == K, "K: a multiple of 1024");
  const int tid = threadIdx.x, row0 = blockIdx.x * kRows, t = blockIdx.y;
  float4 wv[kRows][C];
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int c = 0; c < C; ++c)
      wv[r][c] = __ldcg(reinterpret_cast<const float4*>(w + (int64_t)min(row0 + r, N - 1) * K) + tid + c * kThreads);
  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) acc[r] = 0.f;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + (int64_t)t * K) + tid + c * kThreads);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float4 v = wv[r][c];
      acc[r] = fmaf(v.w, b.y, fmaf(v.z, b.x, fmaf(v.y, a.y, fmaf(v.x, a.x, acc[r]))));
    }
  }
  __shared__ float part[kRows][kThreads / 32];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
    if ((tid & 31) == 0) part[r][tid >> 5] = acc[r];
  }
  __syncthreads();
  if (tid < kRows && row0 + tid < N) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) sum += part[tid][i];
    y[(int64_t)t * N + row0 + tid] = sum;
  }
}

}  // namespace fp32_mv

/// y [T, N] fp32 = x [T, K] fp16 @ w [N, K]^T fp32; all contiguous.
template <int K>
void fp32_mv_run(tvm::ffi::TensorView w, tvm::ffi::TensorView x, tvm::ffi::TensorView y) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, N = SymbolicSize{"rows"};
  TensorMatcher({N, K}).with_dtype<fp32_t>().template with_device<kDLGPU>(device).ensure_alignment(16).verify(w);
  TensorMatcher({T, K}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(x);
  TensorMatcher({T, N}).with_dtype<fp32_t>().with_device(device).verify(y);
  const uint32_t n = static_cast<uint32_t>(N.unwrap()), t = static_cast<uint32_t>(T.unwrap());
  if (n == 0 || t == 0) return;
  LaunchKernel(dim3(div_ceil(n, (uint32_t)fp32_mv::kRows), t), fp32_mv::kThreads, device.unwrap())(
      fp32_mv::fp32_mv_kernel<K>, static_cast<const float*>(w.data_ptr()), static_cast<const __half*>(x.data_ptr()),
      static_cast<float*>(y.data_ptr()), static_cast<int>(n));
}

}  // namespace sglang
