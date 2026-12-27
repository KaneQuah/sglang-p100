// Wide-residual step of NemoChonk: write a branch's output to the FP32 streams and read the streams
// for the next branches, in one launch.
//   streams[t, s] = retention[s] * streams[t, s] + write[s] * (update0[t] + update1[t])
//   out_r[t] = fp16(x * rsqrt(mean(x^2) + eps) * norm_r),  x = sum_s read_r[s] * streams[t, s]
// One block a token: 256 threads (fewer below 1024 channels) of 4 channels each, D / 1024 times.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include <cstdint>

namespace sglang {
namespace stream_residual {

__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4(const __half* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 fma4(float a, float4 x, float4 y) {
  return make_float4(fmaf(a, x.x, y.x), fmaf(a, x.y, y.y), fmaf(a, x.z, y.z), fmaf(a, x.w, y.w));
}

struct Read {
  const float* weight;  // [S]
  const float* norm;    // [D]
  __half* out;          // [T, D]
};

template <int D>
constexpr int kThreads = D < 1024 ? D / 4 : 256;

// T_IN: fp32 streams, or fp16 when they are only read. U: branch outputs to write, 0 to 2. R: reads.
template <typename T_IN, int S, int D, int U, int R>
__global__ void __launch_bounds__(kThreads<D>) stream_kernel(T_IN* streams, const float* __restrict__ retention,
                                                             const float* __restrict__ write,
                                                             const __half* __restrict__ update0,
                                                             const __half* __restrict__ update1, Read read0, Read read1,
                                                             float eps) {
  constexpr int NT = kThreads<D>, N = D / (4 * NT), W = NT / 32;
  static_assert(N * 4 * NT == D && NT % 32 == 0, "D: a multiple of 128 below 1024, else of 1024");
  const int t = blockIdx.x, tid = threadIdx.x;
  const Read reads[2] = {read0, read1};
  float4 x[R][N];
  float sq[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sq[r] = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int c = 4 * (tid + i * NT);
    float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (U > 0) u = load4(update0 + (long)t * D + c);
    if constexpr (U > 1) u = fma4(1.f, u, load4(update1 + (long)t * D + c));
#pragma unroll
    for (int r = 0; r < R; ++r) x[r][i] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < S; ++s) {
      T_IN* p = streams + ((long)t * S + s) * D + c;
      float4 v = load4(p);
      if constexpr (U > 0) {
        const float a = retention[s];
        v = fma4(write[s], u, make_float4(a * v.x, a * v.y, a * v.z, a * v.w));
        *reinterpret_cast<float4*>(p) = v;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) x[r][i] = fma4(reads[r].weight[s], v, x[r][i]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float4 v = x[r][i];
      sq[r] = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, sq[r]))));
    }
  }
  __shared__ float part[R][W];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq[r] += __shfl_xor_sync(0xffffffffu, sq[r], o);
    if ((tid & 31) == 0) part[r][tid >> 5] = sq[r];
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) sum += part[r][w];
    const float scale = rsqrtf(sum / D + eps);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const int c = 4 * (tid + i * NT);
      const float4 v = x[r][i], n = load4(reads[r].norm + c);
      const __half2 h[2] = {__floats2half2_rn(v.x * scale * n.x, v.y * scale * n.y),
                            __floats2half2_rn(v.z * scale * n.z, v.w * scale * n.w)};
      *reinterpret_cast<uint2*>(reads[r].out + (long)t * D + c) = *reinterpret_cast<const uint2*>(h);
    }
  }
}

}  // namespace stream_residual

/// Writes update0 + update1 (U = 0: no write, 1: update0 alone) to streams [T, S, D] in place, then
/// reads them R (1 or 2) times. Unused tensors may be any valid one: they are neither checked nor read.
template <typename T_IN, int S, int D, int U, int R>
void stream_residual_run(tvm::ffi::TensorView streams, tvm::ffi::TensorView retention, tvm::ffi::TensorView write,
                         tvm::ffi::TensorView update0, tvm::ffi::TensorView update1, tvm::ffi::TensorView read0,
                         tvm::ffi::TensorView norm0, tvm::ffi::TensorView out0, tvm::ffi::TensorView read1,
                         tvm::ffi::TensorView norm1, tvm::ffi::TensorView out1, double eps) {
  using namespace host;
  static_assert(U >= 0 && U <= 2 && (R == 1 || R == 2), "U, R");
  static_assert(U == 0 || std::is_same_v<T_IN, fp32_t>, "only FP32 streams are written");
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"};
  TensorMatcher({T, S, D}).with_dtype<T_IN>().template with_device<kDLGPU>(device).ensure_alignment(16).verify(streams);
  const auto weights = [&](tvm::ffi::TensorView v) {
    TensorMatcher({S}).with_dtype<fp32_t>().with_device(device).verify(v);
    return static_cast<const float*>(v.data_ptr());
  };
  const auto tokens = [&](tvm::ffi::TensorView v) {
    TensorMatcher({T, D}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(v);
    return static_cast<__half*>(v.data_ptr());
  };
  const auto reads = [&](tvm::ffi::TensorView weight, tvm::ffi::TensorView norm, tvm::ffi::TensorView out) {
    TensorMatcher({D}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(norm);
    return stream_residual::Read{weights(weight), static_cast<const float*>(norm.data_ptr()), tokens(out)};
  };
  const float* ret = U > 0 ? weights(retention) : nullptr;
  const float* wr = U > 0 ? weights(write) : nullptr;
  const __half* u0 = U > 0 ? tokens(update0) : nullptr;
  const __half* u1 = U > 1 ? tokens(update1) : nullptr;
  const auto r0 = reads(read0, norm0, out0);
  const auto r1 = R > 1 ? reads(read1, norm1, out1) : r0;
  const uint32_t tokens_n = static_cast<uint32_t>(T.unwrap());
  if (tokens_n == 0) return;
  LaunchKernel(tokens_n, stream_residual::kThreads<D>, device.unwrap())(
      stream_residual::stream_kernel<T_IN, S, D, U, R>, static_cast<T_IN*>(streams.data_ptr()), ret, wr, u0, u1, r0, r1,
      static_cast<float>(eps));
}

}  // namespace sglang
