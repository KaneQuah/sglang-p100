// Gated SiTU experts (Inkling 2) for Pascal, with NVFP4 (ggml type 40) or fp16 weights:
//
//   h[j]   = b tanh(g / b) sigmoid(g) * l tanh(u / l),  g = x . W1[e, j],  u = x . W1[e, I + j]
//   out[n] = sum over the token's routes of weight * (h . W2[e, n])
//
// The kernels for a few tokens read an expert once per route. A decode step reads every weight from memory, so
// their warps have the next row on the way while they multiply one, and with NVFP4 they are written for few
// instructions a weight: that, not the memory, limits them otherwise. tile_kernel takes a prompt chunk grouped by
// expert (gguf_moe_pf_tiles.cuh) and decodes a weight once per tile of routes.
//
// An NVFP4 row of K columns, as pack_nvfp4() in ops/moe/situ_moe_pascal.py arranges it: 8 bytes for each group of 16
// columns, then the groups' E4M3 scales, a byte each, then zeros to a multiple of 8 bytes. A 32-bit word has 8
// columns c .. c + 7 in E2M1: the low 3 bits of nibbles 0-3 are the magnitudes of c + 2, c, c + 3, c + 1, whose signs
// are bits 7, 15, 23, 31; nibbles 4-7 are the same of c + 4 on, with the signs in bits 3, 11, 19, 27. Each expert's
// matrix also has an fp32 scale. All products are fp16: they are summed up to 32 at a time before the fp32 sums.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include "gguf_moe_pf_tiles.cuh"
#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {
namespace situ_moe {

constexpr int kF16 = 1, kNvfp4 = 40;
constexpr int kWarps = 8;                      // a block of the fp16 kernels
constexpr int kUpWarps = 28, kDownWarps = 16;  // at most, for NVFP4

template <int TY>
__device__ __host__ __forceinline__ constexpr int row_bytes(int K) {
  return TY == kF16 ? 2 * K : (K / 16 * 9 + 7) / 8 * 8;
}

__device__ __forceinline__ __half2 as_half2(uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}

// Four values as the high bytes of their fp16 numbers, whose low bytes are 0
__device__ __forceinline__ uint32_t four_values(uint32_t magnitudes, uint32_t signs) {
  // 0 .5 1 1.5 2 3 4 6; __byte_perm ignores the top bit of a selector
  return __byte_perm(0x3E3C3800u, 0x46444240u, magnitudes) ^ (signs & 0x80808080u);
}
// The 8 columns of a word, in order
__device__ __forceinline__ void decode_word(uint32_t q, __half2* w) {
  const uint32_t v = four_values(q, q), u = four_values(q >> 16, q << 4);
  w[0] = as_half2(v & 0xFF00FF00u);
  w[1] = as_half2(__byte_perm(v, 0u, 0x2404));
  w[2] = as_half2(u & 0xFF00FF00u);
  w[3] = as_half2(__byte_perm(u, 0u, 0x2404));
}

__device__ __forceinline__ float situ(float g, float u, float b, float l) {
  return b * tanhf(g / b) / (1.f + expf(-g)) * (l * tanhf(u / l));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---------------------------------------------------------------- a few tokens
// Inputs in shared memory as fp16, scaled by a power of 2 to a largest value of 256 to 512: the sum of 16 products
// with NVFP4's values, at most 6, then stays in range. Group g of 16 columns is a[g], b[g].
struct Staged {
  uint4* a;
  uint4* b;
  float* unit;  // what a product is worth
  float* tops;  // a warp each
};
__device__ __host__ __forceinline__ constexpr int staged_bytes(int groups, int warps) {
  return 32 * groups + 16 + 4 * warps;
}
__device__ __forceinline__ Staged staged(uint8_t* smem, int groups) {
  Staged s;
  s.a = reinterpret_cast<uint4*>(smem);
  s.b = s.a + groups;
  s.unit = reinterpret_cast<float*>(s.b + groups);
  s.tops = s.unit + 4;
  return s;
}

__device__ __forceinline__ float top2(uint32_t v, float top) {
  const float2 f = __half22float2(as_half2(v));
  return fmaxf(top, fmaxf(fabsf(f.x), fabsf(f.y)));
}

// Ends with a barrier. ``meanwhile`` runs while the first inputs are on their way.
template <int GROUPS, typename F>
__device__ __forceinline__ void stage(Staged s, const __half* __restrict__ x, F meanwhile) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint4* from = reinterpret_cast<const uint4*>(x) + 2 * threadIdx.x;
  uint4 p, q;
  if (threadIdx.x < GROUPS) p = __ldcg(from), q = __ldcg(from + 1);
  meanwhile();
  float top = 0.f;
  for (int g = threadIdx.x; g < GROUPS; g += blockDim.x) {
    if (g != threadIdx.x) {
      from += 2 * blockDim.x;
      p = __ldcg(from), q = __ldcg(from + 1);
    }
    top = top2(p.w, top2(p.z, top2(p.y, top2(p.x, top))));
    top = top2(q.w, top2(q.z, top2(q.y, top2(q.x, top))));
    s.a[g] = p;
    s.b[g] = q;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
  if (lane == 0) s.tops[warp] = top;
  __syncthreads();
  top = 0.f;
  for (int w = 0; w < (int)blockDim.x / 32; ++w)
    top = fmaxf(top, s.tops[w]);
  // 2^k as two exact fp16 factors
  const int k = min(8 - ((__float_as_int(top) >> 23) - 127), 28), k0 = min(k, 14);
  const __half2 up0 = __float2half2_rn(__int_as_float((k0 + 127) << 23));
  const __half2 up1 = __float2half2_rn(__int_as_float((k - k0 + 127) << 23));
  const auto scale = [&](uint4 v) {
    uint32_t* u = &v.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 h = __hmul2(__hmul2(as_half2(u[i]), up0), up1);
      u[i] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return v;
  };
  for (int g = threadIdx.x; g < GROUPS; g += blockDim.x) {
    s.a[g] = scale(s.a[g]);
    s.b[g] = scale(s.b[g]);
  }
  if (threadIdx.x == 0) s.unit[0] = __int_as_float((127 - k) << 23);
  __syncthreads();
}

// What a block needs of its token's routes, in shared memory. A negative id counts as expert 0 with the weight 0.
template <int TOPK>
struct Routes {
  const uint8_t* rows[TOPK];  // the expert's matrix
  float unit[TOPK];
};
// 2^120 corrects the exponent of E4M3's bits read as fp32's, also of the subnormals.
constexpr float kScaleUnit = 0x1p120f;
__device__ __forceinline__ float scale_bits(uint32_t byte) {
  return __int_as_float((int)(byte << 20));
}

// A group of 16 columns times its staged inputs, without the group's scale
__device__ __forceinline__ float nvfp4_group(uint2 q, const uint4& a, const uint4& b) {
  __half2 w[8];
  decode_word(q.x, w);
  decode_word(q.y, w + 4);
  __half2 d = __hmul2(w[0], as_half2(a.x));
  d = __hfma2(w[1], as_half2(a.y), d);
  d = __hfma2(w[2], as_half2(a.z), d);
  d = __hfma2(w[3], as_half2(a.w), d);
  d = __hfma2(w[4], as_half2(b.x), d);
  d = __hfma2(w[5], as_half2(b.y), d);
  d = __hfma2(w[6], as_half2(b.z), d);
  d = __hfma2(w[7], as_half2(b.w), d);
  return __half2float(__hadd(__low2half(d), __high2half(d)));
}

// 8 fp16 weights times staged columns, summed in fp32
__device__ __forceinline__ float f16_word(uint4 w, uint4 x, float acc) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 p = __half22float2(as_half2((&w.x)[i])), q = __half22float2(as_half2((&x.x)[i]));
    acc = fmaf(p.y, q.y, fmaf(p.x, q.x, acc));
  }
  return acc;
}

// NVFP4: h[k I + j] of route k of token t; grid (blocks a token, tokens), the size of a block is free. A warp takes the
// gate row and the up row of an output together. A lane has 4 groups in a row of the first 128 QUADS groups
// of each; the rest of both rows is dealt out a group a lane.
template <int K, int I, int TOPK>
__global__ void __launch_bounds__(kUpWarps * 32) up_nvfp4_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    __half* __restrict__ h,
    float beta,
    float linear_beta) {
  constexpr int RB = row_bytes<kNvfp4>(K), G = K / 16, QUADS = G / 128, REST = G % 128, STRIPS = (2 * REST + 31) / 32;
  static_assert(QUADS == 0 || RB % 16 == 0, "a lane loads 16 bytes of a row at once");
  extern __shared__ __align__(16) uint8_t smem[];
  Routes<TOPK>& routes = *reinterpret_cast<Routes<TOPK>*>(smem);
  const Staged xs = staged(smem + (sizeof(Routes<TOPK>) + 15) / 16 * 16, G);
  const int lane = threadIdx.x & 31, warps = blockDim.x >> 5, stride = gridDim.x * warps, t = blockIdx.y;
  int at = blockIdx.x * warps + (threadIdx.x >> 5);
  // The first row is on its way before anything waits for the scales or the inputs.
  const int mine = threadIdx.x < TOPK ? ids[t * TOPK + threadIdx.x] : 0;
  const int first = at < TOPK * I ? ids[t * TOPK + at / I] : 0;
  struct Rows {
    uint4 quad[2 * QUADS + 1][2];
    uint32_t quad_scales[QUADS + 1][2];
    uint2 rest[STRIPS + 1];
    uint32_t rest_scale[STRIPS + 1];
  } next;
  const auto fetch = [&](const uint8_t* matrix, int at) {
    const uint8_t* gate = matrix + (int64_t)(at % I) * RB;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t* row = gate + r * I * RB;
#pragma unroll
      for (int i = 0; i < QUADS; ++i) {
        const uint4* data = reinterpret_cast<const uint4*>(row + 32 * lane) + 64 * i;
        next.quad[2 * i][r] = __ldcg(data);
        next.quad[2 * i + 1][r] = __ldcg(data + 1);
        next.quad_scales[i][r] = __ldcg(reinterpret_cast<const uint32_t*>(row + 8 * G + 4 * lane) + 32 * i);
      }
    }
#pragma unroll
    for (int i = 0; i < STRIPS; ++i) {
      const int at = 32 * i + lane, g = 128 * QUADS + at % max(REST, 1);
      if (at >= 2 * REST) break;
      const uint8_t* row = gate + (at < REST ? 0 : I * RB);
      next.rest[i] = __ldcg(reinterpret_cast<const uint2*>(row) + g);
      next.rest_scale[i] = __ldcg(row + 8 * G + g);
    }
  };
  stage<G>(xs, x + (int64_t)t * K, [&]() {
    if (at < TOPK * I) fetch(w + (int64_t)max(first, 0) * (2 * I) * RB, at);
    if (threadIdx.x < TOPK) {
      routes.rows[threadIdx.x] = w + (int64_t)max(mine, 0) * (2 * I) * RB;
      routes.unit[threadIdx.x] = mine < 0 ? 0.f : scales[mine] * kScaleUnit;
    }
  });
  while (at < TOPK * I) {
    const Rows now = next;
    const int out = at;
    at += stride;
    if (at < TOPK * I) fetch(routes.rows[at / I], at);
    float acc[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < QUADS; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 a = xs.a[4 * lane + c + 128 * i], b = xs.b[4 * lane + c + 128 * i];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint4 d = now.quad[2 * i + c / 2][r];
          const uint32_t s = now.quad_scales[i][r];
          const float scale = __int_as_float((int)((c == 3 ? s >> 4 : s << (20 - 8 * c)) & 0x0FF00000u));
          acc[r] = fmaf(nvfp4_group(c & 1 ? make_uint2(d.z, d.w) : make_uint2(d.x, d.y), a, b), scale, acc[r]);
        }
      }
#pragma unroll
    for (int i = 0; i < STRIPS; ++i) {
      const int at = 32 * i + lane, g = 128 * QUADS + at % max(REST, 1);
      if (at >= 2 * REST) break;
      const float v = nvfp4_group(now.rest[i], xs.a[g], xs.b[g]) * scale_bits(now.rest_scale[i]);
      if (at < REST)
        acc[0] += v;
      else
        acc[1] += v;
    }
    // The low half of the warp adds up the gate, the high half the other row.
    const bool high = lane & 16;
    float sum = acc[high] + __shfl_xor_sync(0xffffffffu, acc[!high], 16);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float up = __shfl_xor_sync(0xffffffffu, sum, 16);
    if (lane == 0) {
      const float unit = routes.unit[out / I] * xs.unit[0];
      h[(int64_t)t * TOPK * I + out] = __float2half(situ(sum * unit, up * unit, beta, linear_beta));
    }
  }
}

// NVFP4: out [T, N]; grid (blocks a token, tokens). A warp takes a row of all the token's experts: first 32 groups at
// a time of each, then what is left of all.
template <int N, int I, int TOPK>
__global__ void __launch_bounds__(kDownWarps * 32) down_nvfp4_kernel(
    const __half* __restrict__ h,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    const float* __restrict__ wts,
    __half* __restrict__ out) {
  constexpr int RB = row_bytes<kNvfp4>(I), G = I / 16, FULL = G / 32, REST = G % 32, STRIPS = (REST * TOPK + 31) / 32;
  extern __shared__ __align__(16) uint8_t smem[];
  Routes<TOPK>& routes = *reinterpret_cast<Routes<TOPK>*>(smem);
  const Staged xs = staged(smem + (sizeof(Routes<TOPK>) + 15) / 16 * 16, TOPK * G);
  const int lane = threadIdx.x & 31, warps = blockDim.x >> 5, stride = gridDim.x * warps, t = blockIdx.y;
  int n = blockIdx.x * warps + (threadIdx.x >> 5);
  const uint8_t* row[TOPK];
  const uint8_t* rest_row[STRIPS + 1];
  float unit[TOPK], rest_unit[STRIPS + 1];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    row[k] = w + ((int64_t)max(__ldcg(ids + t * TOPK + k), 0) * N + n) * RB;
  }
  // Strip i of the rest: group 32 FULL + at % REST of expert at / REST
#pragma unroll
  for (int i = 0; i < STRIPS; ++i) {
    const int at = 32 * i + lane, k = min(at / max(REST, 1), TOPK - 1);
    rest_row[i] = w + ((int64_t)max(__ldcg(ids + t * TOPK + k), 0) * N + n) * RB;
  }
  struct Rows {
    uint2 q[TOPK * FULL + STRIPS];
    uint32_t scale[TOPK * FULL + STRIPS];
  } next;
  const auto fetch = [&]() {
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
#pragma unroll
      for (int i = 0; i < FULL; ++i) {
        next.q[k * FULL + i] = __ldcg(reinterpret_cast<const uint2*>(row[k] + 8 * lane) + 32 * i);
        next.scale[k * FULL + i] = __ldcg(row[k] + lane + 8 * G + 32 * i);
      }
#pragma unroll
    for (int i = 0; i < STRIPS; ++i) {
      const int g = 32 * FULL + (32 * i + lane) % max(REST, 1);
      next.q[TOPK * FULL + i] = __ldcg(reinterpret_cast<const uint2*>(rest_row[i]) + g);
      next.scale[TOPK * FULL + i] = __ldcg(rest_row[i] + 8 * G + g);
    }
  };
  stage<TOPK * G>(xs, h + (int64_t)t * TOPK * I, [&]() {
    if (n < N) fetch();
    if (threadIdx.x < TOPK) {
      const int r = t * TOPK + threadIdx.x, e = ids[r];
      routes.unit[threadIdx.x] = e < 0 ? 0.f : wts[r] * scales[e] * kScaleUnit;
    }
  });
#pragma unroll
  for (int k = 0; k < TOPK; ++k)
    unit[k] = routes.unit[k];
#pragma unroll
  for (int i = 0; i < STRIPS; ++i) {
    const int at = 32 * i + lane;
    rest_unit[i] = at < TOPK * REST ? routes.unit[min(at / max(REST, 1), TOPK - 1)] : 0.f;
  }
  while (n < N) {
    const Rows now = next;
    const int to = n;
    n += stride;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      row[k] += stride * RB;
#pragma unroll
    for (int i = 0; i < STRIPS; ++i)
      rest_row[i] += stride * RB;
    if (n < N) fetch();
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
#pragma unroll
      for (int i = 0; i < FULL; ++i) {
        const int g = k * G + 32 * i + lane, j = k * FULL + i;
        acc = fmaf(nvfp4_group(now.q[j], xs.a[g], xs.b[g]), scale_bits(now.scale[j]) * unit[k], acc);
      }
#pragma unroll
    for (int i = 0; i < STRIPS; ++i) {
      const int at = 32 * i + lane, k = min(at / max(REST, 1), TOPK - 1), j = TOPK * FULL + i;
      const int g = k * G + 32 * FULL + at % max(REST, 1);
      acc = fmaf(nvfp4_group(now.q[j], xs.a[g], xs.b[g]), scale_bits(now.scale[j]) * rest_unit[i], acc);
    }
    acc = warp_sum(acc) * xs.unit[0];
    if (lane == 0) out[(int64_t)t * N + to] = __float2half(acc);
  }
}

// fp16: h[p] of route p, zeros for a negative id; grid (blocks a route, routes)
template <int K, int I, int TOPK>
__global__ void __launch_bounds__(kWarps * 32) up_fp16_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    __half* __restrict__ h,
    float beta,
    float linear_beta) {
  constexpr int G = K / 16;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps;
  const int p = blockIdx.y, e = ids[p];
  int j = blockIdx.x * kWarps + warp;
  __half* out = h + (int64_t)p * I;
  if (e < 0) {
    for (; j < I; j += stride)
      if (lane == 0) out[j] = __float2half(0.f);
    return;
  }
  const uint4* we = reinterpret_cast<const uint4*>(w + (int64_t)e * (2 * I) * row_bytes<kF16>(K));
  const Staged xs = staged(smem, G);
  stage<G>(xs, x + (int64_t)(p / TOPK) * K, []() {});
  const float unit = scales[e] * xs.unit[0];
  for (; j < I; j += stride) {
    float sum[2];
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      const uint4* row = we + (int64_t)(r * I + j) * (2 * G);
      float acc = 0.f;
#pragma unroll 4
      for (int i = lane; i < 2 * G; i += 32)
        acc = f16_word(__ldcg(row + i), i & 1 ? xs.b[i >> 1] : xs.a[i >> 1], acc);
      sum[r] = warp_sum(acc) * unit;
    }
    if (lane == 0) out[j] = __float2half(situ(sum[0], sum[1], beta, linear_beta));
  }
}

// fp16: grid (blocks a token, tokens). A warp takes a row of all the token's experts, which fills its lanes better
// than one short row after another.
template <int N, int I, int TOPK>
__global__ void __launch_bounds__(kWarps * 32) down_fp16_kernel(
    const __half* __restrict__ h,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    const float* __restrict__ wts,
    __half* __restrict__ out) {
  constexpr int RB = row_bytes<kF16>(I), G = I / 16, WORDS = 2 * G;
  extern __shared__ __align__(16) uint8_t smem[];
  Routes<TOPK>& routes = *reinterpret_cast<Routes<TOPK>*>(smem);
  const Staged xs = staged(smem + (sizeof(Routes<TOPK>) + 15) / 16 * 16, TOPK * G);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps, t = blockIdx.y;
  if (threadIdx.x < TOPK) {
    const int e = ids[t * TOPK + threadIdx.x];
    routes.rows[threadIdx.x] = w + (int64_t)max(e, 0) * N * RB;
    routes.unit[threadIdx.x] = e < 0 ? 0.f : wts[t * TOPK + threadIdx.x] * scales[e];
  }
  __syncthreads();
  stage<TOPK * G>(xs, h + (int64_t)t * TOPK * I, []() {});
  for (int n = blockIdx.x * kWarps + warp; n < N; n += stride) {
    float acc = 0.f;
#pragma unroll 4
    for (int i = lane; i < TOPK * WORDS; i += 32) {
      const int k = i / WORDS;
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(routes.rows[k] + (int64_t)n * RB) + i % WORDS);
      acc += routes.unit[k] * f16_word(v, i & 1 ? xs.b[i >> 1] : xs.a[i >> 1], 0.f);
    }
    acc = warp_sum(acc) * xs.unit[0];
    if (lane == 0) out[(int64_t)t * N + n] = __float2half(acc);
  }
}

// ---------------------------------------------------------------- a prompt chunk
// 16 columns of a weight row, in fp16. NVFP4's block scale is folded in, times 2^-8 to keep sums in range.
template <int TY, int K>
struct RowReader {
  const uint8_t* row;
  uint32_t v[TY == kF16 ? 8 : 9];  // 16 columns, or a block of 64

  __device__ __forceinline__ void load(int step) {
    if constexpr (TY == kF16) {
      const uint4* p = reinterpret_cast<const uint4*>(row) + 2 * step;
      const uint4 a = __ldg(p), b = __ldg(p + 1);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    } else if ((step & 3) == 0) {
      const uint2* p = reinterpret_cast<const uint2*>(row) + step;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 q = __ldg(p + i);
        v[1 + 2 * i] = q.x, v[2 + 2 * i] = q.y;
      }
      v[0] = __ldg(reinterpret_cast<const uint32_t*>(row + K / 2 + step));
    }
  }
  // The values of the 16 columns loaded last; call once for each load.
  __device__ __forceinline__ void pairs(__half2* w) {
    if constexpr (TY == kF16) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        w[i] = as_half2(v[i]);
    } else {
      const uint32_t q0 = v[1], q1 = v[2];
      // E4M3's bits as fp16's have an exponent 8 too small
      const uint32_t s = (v[0] & 127u) << 7;
      const __half2 scale = as_half2(s | (s << 16));
      decode_word(q0, w);
      decode_word(q1, w + 4);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        w[i] = __hmul2(w[i], scale);
      // The block's next group moves up: an index would put v into local memory.
      v[0] >>= 8;
#pragma unroll
      for (int i = 1; i < 7; ++i)
        v[i] = v[i + 2];
    }
  }
};

constexpr int kThreads = 256;
constexpr int KS = 32;   // columns a step
constexpr int BN = 256;  // weight rows a block: 128 gate and 128 up rows, or 256 down rows

// Up: A = x [T, K], h [P, ROWS] of the gate rows j and the up rows ROWS + j. Down: A = h [P, K], y [P, ROWS] times
// the route's weight. P is a route's place in the list sorted by expert. grid (tiles, ROWS / 128 or ROWS / 256)
// Thread (ty, tx) owns tokens ty * TM .. and rows tx * 4 .. + 3 of each half of the block.
template <int TY, bool DOWN, int BT, int K, int ROWS>
__global__ void __launch_bounds__(kThreads, 2) tile_kernel(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scales,
    const int32_t* __restrict__ list,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ ntiles,
    const float* __restrict__ wts,
    __half* __restrict__ out,
    int topk,
    float beta,
    float linear_beta) {
  constexpr int TM = BT / 8, RB = row_bytes<TY>(K), STEPS = K / KS;
  static_assert(K % KS == 0);
  __shared__ __align__(16) __half As[KS][BT];
  __shared__ __align__(16) __half Ws[KS][BN];
  if ((int)blockIdx.x >= ntiles[0]) return;
  const int4 tile = tiles[blockIdx.x];
  const int e = tile.x, p0 = tile.y, cnt = tile.z;
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
  const int first = blockIdx.y * (DOWN ? BN : BN / 2);  // the block's first output column

  const int col = DOWN ? first + tid : first + (tid & 127);
  const bool has_row = col < ROWS;
  RowReader<TY, K> reader;
  reader.row = W + (int64_t)e * (DOWN ? ROWS : 2 * ROWS) * RB + (int64_t)(DOWN || tid < 128 ? col : ROWS + col) * RB;
  constexpr int AV = BT * KS / kThreads;  // inputs a thread stages: 4 (BT 32) or 8 (BT 64)
  constexpr int ATH = KS / AV;            // threads per input row
  const int am = tid / ATH, ak = (tid % ATH) * AV;
  const __half* arow = nullptr;
  if (am < cnt) arow = A + (int64_t)(DOWN ? p0 + am : list[p0 + am] / topk) * K;

  float acc[TM][8];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int c = 0; c < 8; ++c)
      acc[i][c] = 0.f;

  if (has_row) reader.load(0);
  for (int step = 0; step < STEPS; ++step) {
    __half2 v[KS / 2];
    if (has_row) {
#pragma unroll
      for (int i = 0; i < KS / 16; ++i) {
        const int next = step * (KS / 16) + i + 1;
        reader.pairs(v + 8 * i);
        if (next < K / 16) reader.load(next);  // in flight during this step
      }
    }
    __half2 av[AV / 2];
    if (arow) {
#pragma unroll
      for (int i = 0; i < AV / 2; ++i)
        av[i] = reinterpret_cast<const __half2*>(arow + step * KS + ak)[i];
    }
    __syncthreads();  // the previous step's reads are done
    if (has_row) {
#pragma unroll
      for (int i = 0; i < KS / 2; ++i) {
        Ws[2 * i][tid] = __low2half(v[i]);
        Ws[2 * i + 1][tid] = __high2half(v[i]);
      }
    }
    if (arow) {
#pragma unroll
      for (int i = 0; i < AV / 2; ++i) {
        As[ak + 2 * i][am] = __low2half(av[i]);
        As[ak + 2 * i + 1][am] = __high2half(av[i]);
      }
    }
    __syncthreads();
    if (ty * TM >= cnt) continue;
    __half2 sum[TM][4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        sum[i][c] = as_half2(0u);
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      const uint2 u0 = *reinterpret_cast<const uint2*>(&Ws[k][tx * 4]);
      const uint2 u1 = *reinterpret_cast<const uint2*>(&Ws[k][128 + tx * 4]);
      const __half2 w[4] = {as_half2(u0.x), as_half2(u0.y), as_half2(u1.x), as_half2(u1.y)};
#pragma unroll
      for (int i = 0; i < TM; i += 2) {
        const __half2 a = *reinterpret_cast<const __half2*>(&As[k][ty * TM + i]);
        const __half2 a0 = __low2half2(a), a1 = __high2half2(a);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          sum[i][c] = __hfma2(a0, w[c], sum[i][c]);
          sum[i + 1][c] = __hfma2(a1, w[c], sum[i + 1][c]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 f = __half22float2(sum[i][c]);
        acc[i][2 * c] += f.x;
        acc[i][2 * c + 1] += f.y;
      }
  }

  const float unit = scales[e] * (TY == kF16 ? 1.f : 256.f);
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = ty * TM + i;
    if (m >= cnt) break;
    __half* o = out + (int64_t)(p0 + m) * ROWS + first + 4 * tx;
    const int at = first + 4 * tx;
    if constexpr (DOWN) {
      const float s = unit * wts[list[p0 + m]];
      if (at < ROWS) gguf_moe_pf::store4(o, s * acc[i][0], s * acc[i][1], s * acc[i][2], s * acc[i][3]);
      if (at + 128 < ROWS) gguf_moe_pf::store4(o + 128, s * acc[i][4], s * acc[i][5], s * acc[i][6], s * acc[i][7]);
    } else if (at < ROWS) {
      float r[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        r[c] = situ(unit * acc[i][c], unit * acc[i][4 + c], beta, linear_beta);
      gguf_moe_pf::store4(o, r[0], r[1], r[2], r[3]);
    }
  }
}

struct Args {
  int T, S;
  const __half* x;
  const uint8_t *w1, *w2;
  const float *s1, *s2;
  const int32_t* ids;
  const float* wts;
  __half* h;
  __half* out;
  cudaStream_t stream;
};

// x and out [T, K] fp16; w1 [E, 2 I, row], w2 [E, K, row] u8 or fp16; s1, s2 [E]; ids, wts [T, TOPK]; h [T * TOPK, I]
template <int TY1, int TY2, int K, int I, int TOPK>
Args check(
    const tvm::ffi::TensorView& x,
    const tvm::ffi::TensorView& w1,
    const tvm::ffi::TensorView& s1,
    const tvm::ffi::TensorView& w2,
    const tvm::ffi::TensorView& s2,
    const tvm::ffi::TensorView& ids,
    const tvm::ffi::TensorView& wts,
    const tvm::ffi::TensorView& h,
    const tvm::ffi::TensorView& out,
    int64_t& experts) {
  using namespace host;
  static_assert((TY1 == kF16 || TY1 == kNvfp4) && (TY2 == kF16 || TY2 == kNvfp4));
  static_assert(K % 64 == 0 && I % 64 == 0);
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, E = SymbolicSize{"experts"}, S = SymbolicSize{"routes"};
  TensorMatcher({T, K})  //
      .with_dtype<fp16_t>()
      .template with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(x)
      .verify(out);
  const auto weights = [&](const tvm::ffi::TensorView& w, int type, int64_t rows, int64_t columns) {
    if (type == kF16)
      TensorMatcher({E, rows, columns}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(w);
    else
      TensorMatcher({E, rows, (int64_t)row_bytes<kNvfp4>((int)columns)})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(row_bytes<kNvfp4>((int)columns) % 16 == 0 ? 16 : 8)  // of rows too
          .verify(w);
  };
  weights(w1, TY1, 2 * I, K);
  weights(w2, TY2, K, I);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device).verify(s1).verify(s2);
  TensorMatcher({T, TOPK}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T, TOPK}).with_dtype<fp32_t>().with_device(device).verify(wts);
  TensorMatcher({S, I}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(h);
  CHECK_HOST(S.unwrap() == T.unwrap() * TOPK) << "situ_moe: " << S.unwrap() << " routes";
  experts = E.unwrap();
  return {
      (int)T.unwrap(),
      (int)S.unwrap(),
      static_cast<const __half*>(x.data_ptr()),
      static_cast<const uint8_t*>(w1.data_ptr()),
      static_cast<const uint8_t*>(w2.data_ptr()),
      static_cast<const float*>(s1.data_ptr()),
      static_cast<const float*>(s2.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(wts.data_ptr()),
      static_cast<__half*>(h.data_ptr()),
      static_cast<__half*>(out.data_ptr()),
      LaunchKernel::resolve_device(device.unwrap())};
}

}  // namespace situ_moe

/// The experts of a few tokens. h is scratch. fp16: ``blocks`` a launch, while the tokens allow it. NVFP4: a block for
/// each of the ``sms`` SMs and token.
template <int TY1, int TY2, int K, int I, int TOPK>
void situ_moe_routes_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView s1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView out,
    double beta,
    double linear_beta,
    int64_t blocks,
    int64_t sms) {
  using namespace situ_moe;
  int64_t experts;
  const Args a = check<TY1, TY2, K, I, TOPK>(x, w1, s1, w2, s2, ids, wts, h, out, experts);
  if (a.T == 0) return;
  const auto grid = [&](int rows, int items) {
    const int64_t most = (rows + kWarps - 1) / kWarps;
    return dim3((uint32_t)std::max<int64_t>(1, std::min<int64_t>(blocks / items, most)), (uint32_t)items);
  };
  // The warps a block that leave the fewest without a row in the last round, and of those the smallest: more rounds
  // lose less to the wait for the first row and to the last ones.
  const auto warps = [&](int rows, int most) {
    int best = 1;
    double filled = 0;
    for (int n = 8; n <= most; n += 2) {
      const int64_t slots = sms * n;
      const double part = (double)rows / (double)((rows + slots - 1) / slots * slots);
      if (part > filled) best = n, filled = part;
    }
    return best;
  };
  constexpr int kRoutes = (sizeof(Routes<TOPK>) + 15) / 16 * 16;
  constexpr int kUpSmem = kRoutes + staged_bytes(K / 16, kUpWarps);
  constexpr int kDownSmem = kRoutes + staged_bytes(TOPK * I / 16, kDownWarps);
  static_assert(kUpSmem <= 48 * 1024 && kDownSmem <= 48 * 1024);
  const auto b = static_cast<float>(beta), lb = static_cast<float>(linear_beta);
  if constexpr (TY1 == kF16) {
    up_fp16_kernel<K, I, TOPK><<<grid(I, a.S), kWarps * 32, kUpSmem, a.stream>>>(a.x, a.w1, a.s1, a.ids, a.h, b, lb);
  } else {
    const dim3 blocks_each((uint32_t)sms, (uint32_t)a.T);
    up_nvfp4_kernel<K, I, TOPK>
        <<<blocks_each, 32 * warps(TOPK * I, kUpWarps), kUpSmem, a.stream>>>(a.x, a.w1, a.s1, a.ids, a.h, b, lb);
  }
  CHECK_CUDA(cudaGetLastError()) << "situ_moe up";
  if constexpr (TY2 == kF16) {
    down_fp16_kernel<K, I, TOPK>
        <<<grid(K, a.T), kWarps * 32, kDownSmem, a.stream>>>(a.h, a.w2, a.s2, a.ids, a.wts, a.out);
  } else {
    const dim3 blocks_each((uint32_t)sms, (uint32_t)a.T);
    down_nvfp4_kernel<K, I, TOPK>
        <<<blocks_each, 32 * warps(K, kDownWarps), kDownSmem, a.stream>>>(a.h, a.w2, a.s2, a.ids, a.wts, a.out);
  }
  CHECK_CUDA(cudaGetLastError()) << "situ_moe down";
}

/// The experts of a prompt chunk, grouped by expert. Scratch: ints [2 S + 1], tiles [max tiles, 4], h, y [S, K] fp16.
template <int TY1, int TY2, int K, int I, int TOPK, int BT>
void situ_moe_grouped_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView s1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ints,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView y,
    double beta,
    double linear_beta) {
  using namespace host;
  using namespace situ_moe;
  int64_t experts;
  const Args a = check<TY1, TY2, K, I, TOPK>(x, w1, s1, w2, s2, ids, wts, h, out, experts);
  const int E = (int)experts, max_tiles = (a.S + BT - 1) / BT + E;
  CHECK_HOST(E <= 4096) << "situ_moe: " << E << " experts";
  TensorMatcher({2 * (int64_t)a.S + 1}).with_dtype<int32_t>().verify(ints);
  TensorMatcher({(int64_t)max_tiles, 4}).with_dtype<int32_t>().ensure_alignment(16).verify(tiles);
  TensorMatcher({(int64_t)a.S, K}).with_dtype<fp16_t>().ensure_alignment(16).verify(y);
  if (a.T == 0) return;
  auto* list = static_cast<int32_t*>(ints.data_ptr());
  auto* pos = list + a.S;
  auto* ntiles = pos + a.S;
  auto* tile = static_cast<int4*>(tiles.data_ptr());
  auto* yp = static_cast<__half*>(y.data_ptr());
  gguf_moe_pf::prep_kernel<<<1, 1024, 3 * E * sizeof(int), a.stream>>>(a.ids, a.S, E, BT, list, pos, tile, ntiles);
  tile_kernel<TY1, false, BT, K, I><<<dim3(max_tiles, (I + 127) / 128), kThreads, 0, a.stream>>>(
      a.x, a.w1, a.s1, list, tile, ntiles, a.wts, a.h, TOPK, (float)beta, (float)linear_beta);
  tile_kernel<TY2, true, BT, I, K><<<dim3(max_tiles, (K + 255) / 256), kThreads, 0, a.stream>>>(
      a.h, a.w2, a.s2, list, tile, ntiles, a.wts, yp, TOPK, 0.f, 0.f);
  gguf_moe_pf::sum_kernel<<<a.T, 256, 0, a.stream>>>(yp, pos, a.out, K, TOPK);
  CHECK_CUDA(cudaGetLastError()) << "situ_moe grouped";
}

}  // namespace sglang
