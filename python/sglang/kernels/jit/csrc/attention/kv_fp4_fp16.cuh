#pragma once
// FP4 round trip of the keys and values a step writes, both in one launch (kernels/ops/quantization/fp4_kv_round_trip.py).
//
// The same result, bit for bit, as fake_quant_compressed_kv (kernels/ops/quantization/fp4_fake_quant.py), which takes
// ~25 PyTorch kernels a tensor: per 16 values one scale = max|x| / 6 rounded to E4M3 (ties to even, 2^-9 .. 448), the
// values rounded to E2M1 times it (ties to even). A NaN makes its block NaN.
#include <cuda_fp16.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace kv_fp4_fp16 {

// x > 0 rounded to E4M3: 3 mantissa bits, none finer than 2^-9
__device__ __forceinline__ float e4m3(float x) {
  const float ulp = fmaxf(__uint_as_float(__float_as_uint(x) & 0x7f800000u) * 0.125f, 0x1p-9f);
  return rintf(__fdiv_rn(x, ulp)) * ulp;
}

// a pair of lanes holds a block of 16 values, 8 a lane; items [0, n) are the keys, [n, 2 n) the values
__global__ void round_trip_kernel(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* __restrict__ ko,
                                  uint4* __restrict__ vo, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool on = i < 2 * n;
  const bool val = i >= n;
  if (val) i -= n;
  uint4 w = make_uint4(0u, 0u, 0u, 0u);
  if (on) w = val ? v[i] : k[i];
  __half2* h = reinterpret_cast<__half2*>(&w);
  float f[8];
  unsigned m = 0u;  // max |x| on the bits, so that a NaN wins
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a = __half22float2(h[j]);
    f[2 * j] = a.x;
    f[2 * j + 1] = a.y;
    m = max(m, max(__float_as_uint(a.x) & 0x7fffffffu, __float_as_uint(a.y) & 0x7fffffffu));
  }
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
  if (!on) return;
  const float amax = __uint_as_float(m);
  float s = amax * (float)(1.0 / 6.0);
  s = m > 0x7f800000u ? amax : e4m3(fminf(fmaxf(s, 0x1p-9f), 448.f));
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float x = __fdiv_rn(f[j], s), a = fabsf(x);
    if (a != a) { f[j] = a; continue; }
    const float c = fminf(a, 6.f), step = c < 2.f ? 0.5f : c < 4.f ? 1.f : 2.f;
    const float r = rintf(c * (c < 2.f ? 2.f : c < 4.f ? 1.f : 0.5f)) * step;
    f[j] = r * (float)((x > 0.f) - (x < 0.f)) * s;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(f[2 * j], f[2 * j + 1]);
  (val ? vo : ko)[i] = w;
}

}  // namespace kv_fp4_fp16

/// k, v -> ko, vo: [n, D] fp16, D a multiple of 16; ko / vo may be k / v.
inline void kv_fp4_fp16_run(tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView ko, tvm::ffi::TensorView vo) {
  using namespace host;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  auto N = SymbolicSize{"n"}, D = SymbolicSize{"D"};
  TensorMatcher({N, D}).with_dtype(f16).with_device(device).verify(k);
  TensorMatcher({N, D}).with_dtype(f16).with_device(device).verify(v);
  TensorMatcher({N, D}).with_dtype(f16).with_device(device).verify(ko);
  TensorMatcher({N, D}).with_dtype(f16).with_device(device).verify(vo);
  CHECK_HOST(D.unwrap() % 16 == 0);
  const int n = (int)(N.unwrap() * D.unwrap() / 8);
  if (n == 0) return;
  for (const void* p : {k.data_ptr(), v.data_ptr(), ko.data_ptr(), vo.data_ptr()})
    CHECK_HOST(reinterpret_cast<uintptr_t>(p) % 16 == 0);
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  kv_fp4_fp16::round_trip_kernel<<<(2 * n + 255) / 256, 256, 0, st>>>(
      static_cast<const uint4*>(k.data_ptr()), static_cast<const uint4*>(v.data_ptr()), static_cast<uint4*>(ko.data_ptr()),
      static_cast<uint4*>(vo.data_ptr()), n);
  CHECK_CUDA(cudaGetLastError());
}
}  // namespace sglang
