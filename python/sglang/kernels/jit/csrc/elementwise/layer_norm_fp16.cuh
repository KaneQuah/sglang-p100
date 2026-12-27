// LayerNorm of FP16 rows with FP32 arithmetic and FP32 weight and bias: one block a row, D / 1024 float4s a thread.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {
namespace layer_norm_fp16 {

template <int D>
constexpr int kThreads = D < 1024 ? D / 4 : 256;

template <int W>
__device__ __forceinline__ float block_sum(float x, float* part) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, o);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < W; ++w)
    sum += part[w];
  __syncthreads();
  return sum;
}

template <int D>
__global__ void __launch_bounds__(kThreads<D>) norm_kernel(
    const uint2* __restrict__ x,
    const float4* __restrict__ weight,
    const float4* __restrict__ bias,
    uint2* __restrict__ y,
    float eps) {
  constexpr int NT = kThreads<D>, N = D / (4 * NT), W = NT / 32;
  static_assert(N * 4 * NT == D && NT % 32 == 0, "D: a multiple of 128 below 1024, else of 1024");
  __shared__ float part[W];
  const int tid = threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (D / 4);
  float4 v[N];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const uint2 raw = x[row + tid + i * NT];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    v[i] = make_float4(a.x, a.y, b.x, b.y);
    sum += (a.x + a.y) + (b.x + b.y);
  }
  const float mean = block_sum<W>(sum, part) / D;
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    v[i] = make_float4(v[i].x - mean, v[i].y - mean, v[i].z - mean, v[i].w - mean);
    sq = fmaf(v[i].w, v[i].w, fmaf(v[i].z, v[i].z, fmaf(v[i].y, v[i].y, fmaf(v[i].x, v[i].x, sq))));
  }
  const float scale = rsqrtf(block_sum<W>(sq, part) / D + eps);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float4 w = weight[tid + i * NT], b = bias[tid + i * NT];
    const __half2 h[2] = {
        __floats2half2_rn(fmaf(v[i].x * scale, w.x, b.x), fmaf(v[i].y * scale, w.y, b.y)),
        __floats2half2_rn(fmaf(v[i].z * scale, w.z, b.z), fmaf(v[i].w * scale, w.w, b.w))};
    y[row + tid + i * NT] = *reinterpret_cast<const uint2*>(h);
  }
}

}  // namespace layer_norm_fp16

/// y [T, D] fp16 = LayerNorm(x [T, D] fp16) with weight, bias [D] fp32; all contiguous.
template <int D>
void layer_norm_fp16_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView y,
    double eps) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"rows"};
  TensorMatcher({T, D})  //
      .with_dtype<fp16_t>()
      .template with_device<kDLGPU>(device)
      .ensure_alignment(8)
      .verify(x)
      .verify(y);
  TensorMatcher({D})  //
      .with_dtype<fp32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(weight)
      .verify(bias);
  const uint32_t rows = static_cast<uint32_t>(T.unwrap());
  if (rows == 0) return;
  LaunchKernel(rows, layer_norm_fp16::kThreads<D>, device.unwrap())(
      layer_norm_fp16::norm_kernel<D>,
      static_cast<const uint2*>(x.data_ptr()),
      static_cast<const float4*>(weight.data_ptr()),
      static_cast<const float4*>(bias.data_ptr()),
      static_cast<uint2*>(y.data_ptr()),
      static_cast<float>(eps));
}

}  // namespace sglang
