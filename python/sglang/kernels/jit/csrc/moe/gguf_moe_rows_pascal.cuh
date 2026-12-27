// Dense rows (fp16, Q8_0R) of a Qwen MoE block against a few staged activation rows on Pascal: the router and
// the shared expert of gguf_moe_block_pascal.cuh and gguf_moe_window_neo.cuh.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace sglang {
namespace gguf_moe_block {

__device__ __forceinline__ float warp_sum1(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// int8 byte b of v -> float exactly: bits 0x4B0000uu = 2^23 + u, u = q + 128
__device__ __forceinline__ float s8f_i(uint32_t v, int b) {
  return __int_as_float((int)__byte_perm(v ^ 0x80808080u, 0x4B000000u, 0x7640 | b)) - 8388736.f;
}

// smem layouts of phase A: x of row t, column 8 * lane + 256 * c + j at
// t * 2048 + (8 * c + j) * 32 + lane (conflict-free scalar reads)
template <int MT>
__device__ __forceinline__ void stage_a(const __half* __restrict__ x, int T, float* xs) {
  for (int i = threadIdx.x; i < MT * 2048 / 8; i += blockDim.x) {
    const int t = i / (2048 / 8), g = i % (2048 / 8);  // 8 columns 8g .. 8g + 7
    float v[8];
    if (t < T) {
      const uint4 raw = *reinterpret_cast<const uint4*>(x + (long)t * 2048 + 8 * g);
      const uint32_t r[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r[q]));
        v[2 * q] = f.x;
        v[2 * q + 1] = f.y;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = 0.f;
    }
    const int lane = g & 31, c = g >> 5;
#pragma unroll
    for (int j = 0; j < 8; ++j) xs[t * 2048 + (8 * c + j) * 32 + lane] = v[j];
  }
}

// fp16 row . x for MT rows (weights in registers, one row of x at a time)
template <int MT>
__device__ __forceinline__ void dot_h16(const __half* __restrict__ row, const float* xs, int lane, float (&acc)[MT]) {
  uint4 w[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) w[c] = __ldg(reinterpret_cast<const uint4*>(row + 8 * lane + 256 * c));
#pragma unroll 1
  for (int t = 0; t < MT; ++t) {
    float a = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t r[4] = {w[c].x, w[c].y, w[c].z, w[c].w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r[q]));
        a = fmaf(f.x, xs[t * 2048 + (8 * c + 2 * q) * 32 + lane], a);
        a = fmaf(f.y, xs[t * 2048 + (8 * c + 2 * q + 1) * 32 + lane], a);
      }
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = i == t ? a : acc[i];
  }
}

// Q8_0R row (K = 2048) . x for MT rows
template <int MT>
__device__ __forceinline__ void dot_q8r(const uint8_t* __restrict__ row, const float* xs, int lane, float (&acc)[MT]) {
  uint2 w[8];
  uint32_t dr[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    w[c] = __ldcg(reinterpret_cast<const uint2*>(row + 8 * lane + 256 * c));
    dr[c] = __ldg(reinterpret_cast<const unsigned short*>(row + 2048 + 2 * ((lane >> 2) + 8 * c)));
  }
#pragma unroll 1
  for (int t = 0; t < MT; ++t) {
    float acc_t = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        a = fmaf(s8f_i(w[c].x, b), xs[t * 2048 + (8 * c + b) * 32 + lane], a);
        a = fmaf(s8f_i(w[c].y, b), xs[t * 2048 + (8 * c + 4 + b) * 32 + lane], a);
      }
      acc_t = fmaf(__half2float(__ushort_as_half((unsigned short)dr[c])), a, acc_t);
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = i == t ? acc_t : acc[i];
  }
}

template <int MT>
__device__ __forceinline__ void warp_sum_n(float (&a)[MT]) {
#pragma unroll
  for (int t = 0; t < MT; ++t) a[t] = warp_sum1(a[t]);
}

}  // namespace gguf_moe_block
}  // namespace sglang
