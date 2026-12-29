// Dense GGUF mat-vecs whose rows are decoded 8 columns at a time (gguf_iq_lane.cuh): the row step
// shared by the one-matrix kernel (gguf_moe_pascal.cuh) and by the two here. l8_multi_mv_kernel multiplies
// several matrices of different types with the same input; l8_routed_mv_kernel the experts of every route.
// Weights are cold in every decode step, so their warps have the next row on the way while they multiply one.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include "gguf_iq_lane.cuh"
#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

namespace sglang {
namespace gguf_l8_mv {

constexpr int kWarps = 8;

// sum_k byte_k(w) * (x_k with sign bit k of s flipped), over 4 bytes; bit 0 of s = k 0
__device__ __forceinline__ float dot4s(uint32_t w, uint32_t s, const float* x, float a) {
  using gguf_iq::ubyte_f;
  a = fmaf(ubyte_f<0>(w), __int_as_float(__float_as_int(x[0]) ^ ((s << 31) & 0x80000000u)), a);
  a = fmaf(ubyte_f<1>(w), __int_as_float(__float_as_int(x[1]) ^ ((s << 30) & 0x80000000u)), a);
  a = fmaf(ubyte_f<2>(w), __int_as_float(__float_as_int(x[2]) ^ ((s << 29) & 0x80000000u)), a);
  return fmaf(ubyte_f<3>(w), __int_as_float(__float_as_int(x[3]) ^ ((s << 28) & 0x80000000u)), a);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// x staged fp32 with 4 floats of pad every 4 groups of 8 (distinct banks per warp phase)
__device__ __host__ __forceinline__ constexpr int l8x_pos(int G) {
  return 8 * G + 4 * (G >> 2);
}

// The block writes its MT rows of x (rows >= M are zero) to xs, l8x_pos(K / 8) floats a row.
template <int MT>
__device__ __forceinline__ void l8_stage(float* __restrict__ xs, const __half* __restrict__ x, int M, int K, long ldx) {
  const int KP = l8x_pos(K / 8);
  for (int i = threadIdx.x; i < MT * (K / 4); i += blockDim.x) {
    const int m = i / (K / 4), c = i % (K / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m < M) {
      const uint2 raw = *reinterpret_cast<const uint2*>(x + m * ldx + 4 * c);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<float4*>(xs + m * KP + l8x_pos(c >> 1) + 4 * (c & 1)) = v;
  }
}

constexpr int kF16 = 1;  // ggml's F16: plain fp16 rows

// This lane's part of a row's dot with each staged x; lane l takes columns 8 l .. + 7 of a super-block.
template <int TY, int MT, typename P>
__device__ __forceinline__ void
l8_row(P row, const float* __restrict__ xs, int KP, int nsb, int lane, float (&acc)[MT]) {
#pragma unroll
  for (int m = 0; m < MT; ++m)
    acc[m] = 0.f;
#pragma unroll 4
  for (int sb = 0; sb < nsb; ++sb) {
    const int xo = l8x_pos(32 * sb + lane);
    if constexpr (TY == kF16) {
      const uint4 raw = gguf_iq::ld_as<uint4>(row + (512 * sb + 16 * lane));
      const __half2* h = reinterpret_cast<const __half2*>(&raw);
      float2 w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w[i] = __half22float2(h[i]);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const float4 a0 = *reinterpret_cast<const float4*>(xs + m * KP + xo);
        const float4 a1 = *reinterpret_cast<const float4*>(xs + m * KP + xo + 4);
        acc[m] = fmaf(w[1].y, a0.w, fmaf(w[1].x, a0.z, fmaf(w[0].y, a0.y, fmaf(w[0].x, a0.x, acc[m]))));
        acc[m] = fmaf(w[3].y, a1.w, fmaf(w[3].x, a1.z, fmaf(w[2].y, a1.y, fmaf(w[2].x, a1.x, acc[m]))));
      }
    } else {
      const gguf_iq::L8 q = gguf_iq::lane8_raw<TY>(row + sb * gguf_iq::sb_bytes<TY>(), lane >> 2, lane & 3);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const float4 a0 = *reinterpret_cast<const float4*>(xs + m * KP + xo);
        const float4 a1 = *reinterpret_cast<const float4*>(xs + m * KP + xo + 4);
        const float xv0[4] = {a0.x, a0.y, a0.z, a0.w}, xv1[4] = {a1.x, a1.y, a1.z, a1.w};
        float d = dot4s(q.w0, q.s, xv0, 0.f);
        d = dot4s(q.w1, q.s >> 4, xv1, d);
        const float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
        acc[m] += fmaf(q.f, d, q.c * xsum);
      }
    }
  }
}

// The same with fp16 products, for the two kernels below. A weight is stored as a byte and a sign. Under a high byte
// of 0x00 or 0x80 that is already an fp16 number, +-byte * 2^-24, so one byte_perm makes two weights. The staged x is
// scaled to a largest value of 2^14 to 2^15, which keeps the products out of the subnormal range and their sums under 1.
// Only 4 products are summed in fp16. The kernel's rows are then about 3e-4 off.
struct StagedX {
  uint4* v;     // [MT, K / 8]: 8 columns each
  float* sum8;  // [MT, K / 8]: their sums, over unit
  float* unit;  // [MT]: what a product of the fp16 numbers is worth
  float* tops;  // [MT, kWarps]
};
__device__ __host__ __forceinline__ constexpr int staged_x_bytes(int MT, int K) {
  return MT * (K / 8 * 20 + 16 + 4 * kWarps);
}
__device__ __forceinline__ StagedX staged_x(uint8_t* smem, int MT, int K) {
  StagedX s;
  s.v = reinterpret_cast<uint4*>(smem);
  s.sum8 = reinterpret_cast<float*>(s.v + MT * (K / 8));
  s.unit = s.sum8 + MT * (K / 8);
  s.tops = s.unit + 4 * MT;
  return s;
}

__device__ __forceinline__ __half2 as_half2(uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}

// The block writes its MT rows of x (rows >= M are zero). Ends with a barrier.
template <int MT>
__device__ __forceinline__ void l8_stage_half(StagedX s, const __half* __restrict__ x, int M, int K, long ldx) {
  const int n = K / 8, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    float top = 0.f;
    for (int c = threadIdx.x; c < n && m < M; c += blockDim.x) {
      const uint2* from = reinterpret_cast<const uint2*>(x + m * ldx + 8 * c);
      const uint2 lo = from[0], hi = from[1];
      const float2 a = __half22float2(as_half2(lo.x)), b = __half22float2(as_half2(lo.y));
      const float2 d = __half22float2(as_half2(hi.x)), e = __half22float2(as_half2(hi.y));
      s.v[m * n + c] = make_uint4(lo.x, lo.y, hi.x, hi.y);
      s.sum8[m * n + c] = ((a.x + a.y) + (b.x + b.y)) + ((d.x + d.y) + (e.x + e.y));
      top = fmaxf(top, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
      top = fmaxf(top, fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fmaxf(fabsf(e.x), fabsf(e.y))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (lane == 0) s.tops[m * kWarps + warp] = top;
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    float top = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      top = fmaxf(top, s.tops[m * kWarps + w]);
    // 2^k with top * 2^k in [2^14, 2^15), k <= 28, as two exact fp16 factors
    const int e = (__float_as_int(top) >> 23) - 127, k = min(14 - e, 28), k0 = min(k, 14);
    const float per_unit = __int_as_float((k - 24 + 127) << 23);
    const __half2 up0 = __float2half2_rn(__int_as_float((k0 + 127) << 23));
    const __half2 up1 = __float2half2_rn(__int_as_float((k - k0 + 127) << 23));
    for (int c = threadIdx.x; c < n && m < M; c += blockDim.x) {
      uint4 v = s.v[m * n + c];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __half2 h = __hmul2(__hmul2(as_half2((&v.x)[i]), up0), up1);
        (&v.x)[i] = *reinterpret_cast<const uint32_t*>(&h);
      }
      s.v[m * n + c] = v;
      s.sum8[m * n + c] *= per_unit;
    }
    if (m >= M) {
      for (int c = threadIdx.x; c < n; c += blockDim.x) {
        s.v[m * n + c] = make_uint4(0u, 0u, 0u, 0u);
        s.sum8[m * n + c] = 0.f;
      }
    }
    if (threadIdx.x == 0) s.unit[m] = __int_as_float((24 - k + 127) << 23);
  }
  __syncthreads();
}

// A gated expert's down projection stages silu(gate) * up from gu [2 K]: gate, then up, fp32. K <= 8 blockDim.x.
__device__ __forceinline__ void l8_stage_gated(StagedX s, const float* __restrict__ gu, int K) {
  const int n = K / 8, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = threadIdx.x;
  float h[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float top = 0.f;
  if (c < n) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 g = *reinterpret_cast<const float4*>(gu + 8 * c + 4 * i);
      const float4 u = *reinterpret_cast<const float4*>(gu + K + 8 * c + 4 * i);
      h[4 * i] = g.x / (1.f + __expf(-g.x)) * u.x;
      h[4 * i + 1] = g.y / (1.f + __expf(-g.y)) * u.y;
      h[4 * i + 2] = g.z / (1.f + __expf(-g.z)) * u.z;
      h[4 * i + 3] = g.w / (1.f + __expf(-g.w)) * u.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      top = fmaxf(top, fabsf(h[i]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
  if (lane == 0) s.tops[warp] = top;
  __syncthreads();
  top = 0.f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w)
    top = fmaxf(top, s.tops[w]);
  // 2^k with top * 2^k in [2^14, 2^15), as l8_stage_half
  const int k = min(14 - ((__float_as_int(top) >> 23) - 127), 28);
  const float up = __int_as_float((k + 127) << 23);
  if (c < n) {
    uint4 v;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = h[2 * i] * up, b = h[2 * i + 1] * up;
      const __half2 ab = __floats2half2_rn(a, b);
      (&v.x)[i] = *reinterpret_cast<const uint32_t*>(&ab);
      sum += a + b;
    }
    s.v[c] = v;
    s.sum8[c] = sum * __int_as_float((127 - 24) << 23);
  }
  if (c == 0) s.unit[0] = __int_as_float((24 - k + 127) << 23);
  __syncthreads();
}

// PRMT with all four bits of each selector: __byte_perm masks the top one, which repeats the chosen byte's sign.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

template <int TY>
constexpr bool kIq4 = TY == 20 || TY == 23;

// Eight weights of a lane as fp16 pairs, in the order of the lane's columns of x. value = f * (+-byte) + c.
struct L8Half {
  __half2 w[4];
  float f, c;
};

template <int TY, typename P>
__device__ __forceinline__ L8Half lane8_half(P sb, int lane) {
  using namespace gguf_iq;
  static_assert(TY != 8 && TY != 14, "bytes above 31 without a sign do not fit the shift below");
  L8Half r;
  r.c = 0.f;
  const int ib = lane >> 2, g = lane & 3;
  if constexpr (kIq4<TY>) {  // columns 32 ib + 4 g .. + 3 and the same + 16: the two nibbles of 4 bytes
    uint32_t q;
    if constexpr (TY == 20) {
      const P b = sb + 18 * ib;
      r.f = ld_f16(b);
      q = ld_u32_2(b + 2 + 4 * g);
    } else {
      const uint32_t lo = (ld_u8(sb + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
      const uint32_t hi = (ld_u16(sb + 2) >> (2 * ib)) & 3;
      r.f = ld_f16(sb) * (float)((int)(lo | (hi << 4)) - 32);
      q = ld_u32_2(sb + 8 + 16 * ib + 4 * g);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i, q >>= 16) {
      // prmt copies a byte for selectors < 8 and repeats its top bit, here 0, for the others: nibbles
      // below 8 are -127, -104, -83, -65, -49, -35, -22, -10, the others 1, 13, 25, 38, 53, 69, 89, 113
      const uint32_t v = prmt(0x4153687fu, 0x0a162331u, q) | prmt(0x26190d01u, 0x71594535u, q ^ 0x8888u);
      const uint32_t s = prmt(0x40404040u, 0x40404040u, q) << 1;
      r.w[i] = as_half2(__byte_perm(v, s, 0x6240));
      r.w[2 + i] = as_half2(__byte_perm(v, s, 0x7351));
    }
  } else if constexpr (TY == 42) {  // Q2_0: the sign is at hand as a bit of each byte
    const P b = sb + 18 * (ib >> 1);
    const uint2 q = q2_spread(ld_u16(b + 2 + 8 * (ib & 1) + 2 * g));
    r.f = ld_f16(b) * 0.0625f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t v = q2_size(i ? q.y : q.x), s = q2_sign(i ? q.y : q.x);
      r.w[2 * i] = as_half2(__byte_perm(v, s, 0x5140));
      r.w[2 * i + 1] = as_half2(__byte_perm(v, s, 0x7362));
    }
  } else {
    const L8 q = lane8_raw<TY>(sb, ib, g);
    r.f = q.f;
    if constexpr (l8_no_c<TY>()) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t v = i ? q.w1 : q.w0;
        const uint32_t s = ((i ? q.s >> 4 : q.s & 15u) * 0x10204080u) & 0x80808080u;  // bit k to byte k's top bit
        r.w[2 * i] = as_half2(__byte_perm(v, s, 0x5140));
        r.w[2 * i + 1] = as_half2(__byte_perm(v, s, 0x7362));
      }
    } else {  // small unsigned values: times 8 they are clear of the smallest numbers
      r.f *= 0.125f;
      r.c = q.c;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t v = (i ? q.w1 : q.w0) << 3;
        r.w[2 * i] = as_half2(__byte_perm(v, 0u, 0x4140));
        r.w[2 * i + 1] = as_half2(__byte_perm(v, 0u, 0x4342));
      }
    }
  }
  return r;
}

// This lane's part of a row's dot with each staged x. K % 32 == 0: a last part of a super-block goes to its first lanes.
template <int TY, int MT, typename P>
__device__ __forceinline__ void l8_row_half(P row, const StagedX& x, int K, int lane, float (&acc)[MT]) {
  const int n = K / 8, nsb = (K + 224 - 32 * (lane >> 2)) / 256;
#pragma unroll
  for (int m = 0; m < MT; ++m)
    acc[m] = 0.f;
#pragma unroll 4
  for (int sb = 0; sb < nsb; ++sb) {
    const int at = 32 * sb + lane;
    if constexpr (TY == kF16) {
      const uint4 raw = gguf_iq::ld_as<uint4>(row + 16 * at);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint4 v = x.v[m * n + at];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 w = __half22float2(as_half2((&raw.x)[i])), xf = __half22float2(as_half2((&v.x)[i]));
          acc[m] = fmaf(w.y, xf.y, fmaf(w.x, xf.x, acc[m]));
        }
      }
    } else {
      const L8Half q = lane8_half<TY>(row + sb * gguf_iq::sb_bytes<TY>(), lane);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint4 v;
        if constexpr (kIq4<TY>) {
          const uint2* half = reinterpret_cast<const uint2*>(x.v + m * n + 32 * sb) + 8 * (lane >> 2) + (lane & 3);
          const uint2 lo = half[0], hi = half[4];
          v = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          v = x.v[m * n + at];
        }
        const __half2 d2 = __hfma2(
            q.w[3],
            as_half2(v.w),
            __hfma2(q.w[2], as_half2(v.z), __hfma2(q.w[1], as_half2(v.y), __hmul2(q.w[0], as_half2(v.x)))));
        const float2 d = __half22float2(d2);
        acc[m] = fmaf(q.f, d.x + d.y, acc[m]);
        if constexpr (!kIq4<TY> && !gguf_iq::l8_no_c<TY>()) acc[m] = fmaf(q.c, x.sum8[m * n + at], acc[m]);
      }
    }
  }
  constexpr float whole = TY == kF16 ? 1.f / 16777216.f : 1.f;  // fp16 weights are not times 2^24
#pragma unroll
  for (int m = 0; m < MT; ++m)
    acc[m] *= x.unit[m] * whole;
}

constexpr int kMaxSegs = 8;
constexpr int kRowLoads = 4;  // 16-byte loads a lane makes for one row: 2 KB a warp

struct Seg {  // one matrix
  const uint8_t* w;
  int64_t rb;  // bytes from row to row
  int start;   // first output column
  int type;    // ggml type
};
struct Segs {
  Seg s[kMaxSegs];
  int n, rows;
};

/// Bytes of a row staged in shared memory; 0 for fp16 rows, which are read in place.
__device__ __host__ __forceinline__ constexpr int staged_bytes(int type, int K) {
  return type == kF16 ? 0 : K / 256 * (type == 12 ? 144 : gguf_iq::sb_bytes_rt(type));
}

// One row on its way from memory to the warp: the 16-byte words that hold it, 512 bytes a load.
struct RowFetch {
  uint4 v[kRowLoads];
  const uint8_t* row;
  int span;  // bytes from the first word to the end of the row

  __device__ __forceinline__ void load(const uint8_t* from, int bytes, int lane) {
    row = from;
    const int off = (int)(reinterpret_cast<uintptr_t>(row) & 15);
    span = bytes ? bytes + off : 0;
    // __ldcg: past L1, which then keeps the types' lookup tables
#pragma unroll
    for (int i = 0; i < kRowLoads; ++i)
      if (512 * i + 16 * lane < span) v[i] = __ldcg(reinterpret_cast<const uint4*>(row - off) + 32 * i + lane);
  }
  __device__ __forceinline__ gguf_iq::SmemRow store(uint8_t* ws, int lane) const {
#pragma unroll
    for (int i = 0; i < kRowLoads; ++i)
      if (512 * i + 16 * lane < span) reinterpret_cast<uint4*>(ws)[32 * i + lane] = v[i];
    __syncwarp();
    return {ws + (reinterpret_cast<uintptr_t>(row) & 15)};
  }
};

// relu(fp16(clamp tanh(h / clamp)))^2, as nemotron_shortcut.clamped_relu2
__device__ __forceinline__ __half relu2_clamped(__half h, float clamp) {
  const float c = fmaxf(__half2float(__float2half(clamp * tanhf(__half2float(h) / clamp))), 0.f);
  return __float2half(c * c);
}

// y[m, seg.start + r] = x[m] . W_seg[r], over the rows of every matrix; with clamp > 0 its squared ReLU.
template <int MT>
__global__ void __launch_bounds__(kWarps * 32) l8_multi_mv_kernel(
    const Segs segs,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int M,
    int K,
    long ldx,
    long ldy,
    int row_smem,
    float clamp) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps;
  int si = 0, r = blockIdx.x * kWarps + warp;
  RowFetch next;
  const auto fetch = [&]() {
    while (si + 1 < segs.n && r >= segs.s[si + 1].start)
      ++si;
    const Seg& s = segs.s[si];
    next.load(s.w + (r - s.start) * s.rb, staged_bytes(s.type, K), lane);
  };
  if (r < segs.rows) fetch();
  const StagedX xs = staged_x(smem + kWarps * row_smem, MT, K);
  l8_stage_half<MT>(xs, x, M, K, ldx);
  while (r < segs.rows) {
    const gguf_iq::SmemRow row = next.store(smem + warp * row_smem, lane);
    const uint8_t* direct = next.row;
    const int type = segs.s[si].type, out = r;
    r += stride;
    if (r < segs.rows) fetch();
    float acc[MT];
    switch (type) {
#define L8_CASE(T)                             \
  case T:                                      \
    l8_row_half<T, MT>(row, xs, K, lane, acc); \
    break;
      L8_CASE(12)
      L8_CASE(16) L8_CASE(17) L8_CASE(18) L8_CASE(19) L8_CASE(20) L8_CASE(21) L8_CASE(22) L8_CASE(23) L8_CASE(29)
#undef L8_CASE
          default : l8_row_half<kF16, MT>(direct, xs, K, lane, acc);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const float v = warp_sum(acc[m]);
      if (lane == 0 && m < M) {
        const __half h = __float2half(v);
        y[m * ldy + out] = clamp > 0.f ? relu2_clamped(h, clamp) : h;
      }
    }
  }
}

__device__ __forceinline__ void put(__half* y, float v, float clamp) {
  *y = relu2_clamped(__float2half(v), clamp);
}
__device__ __forceinline__ void put(float* y, float v, float weight) {
  *y = v * weight;
}

// Route p sends x[p / per_x] through expert ids[p]: y[p, r] = put(x . W[ids[p], r]); a negative id gives zeros.
// fp16 y: the squared ReLU of the up projection. fp32 y: the projection times the route's weight, or as it is
// without weights. fp32 x: a gated expert's [per_x = 1, 2 K] gate and up values, multiplied while they are staged.
// grid (blocks a route, routes).
template <int TY, typename Y, typename X = __half>
__global__ void __launch_bounds__(kWarps * 32) l8_routed_mv_kernel(
    const X* __restrict__ x,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    Y* __restrict__ y,
    int per_x,
    int N,
    int K,
    int64_t rb,
    int row_smem,
    float clamp) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps;
  const int p = blockIdx.y, e = ids[p], bytes = K / 32 * gguf_iq::sb_bytes<TY>() / 8;
  int r = blockIdx.x * kWarps + warp;
  Y* out = y + (int64_t)p * N;
  if (e < 0) {
    for (; r < N; r += stride)
      if (lane == 0) out[r] = Y{};
    return;
  }
  const uint8_t* we = w + (int64_t)e * N * rb;
  const float arg = weights ? weights[p] : clamp;
  RowFetch next;
  if (r < N) next.load(we + r * rb, bytes, lane);
  const StagedX xs = staged_x(smem + kWarps * row_smem, 1, K);
  if constexpr (std::is_same_v<X, float>)
    l8_stage_gated(xs, x + (int64_t)p * 2 * K, K);
  else
    l8_stage_half<1>(xs, x + (int64_t)(p / per_x) * K, 1, K, K);
  while (r < N) {
    const gguf_iq::SmemRow row = next.store(smem + warp * row_smem, lane);
    const int at = r;
    r += stride;
    if (r < N) next.load(we + r * rb, bytes, lane);
    float acc[1];
    l8_row_half<TY, 1>(row, xs, K, lane, acc);
    const float v = warp_sum(acc[0]);
    if (lane == 0) put(out + at, v, arg);
  }
}

// out[t, n] = fp16(sum_k y[t * top_k + k, n]); grid (N / 128, tokens)
__global__ void __launch_bounds__(128)
    route_sum_kernel(const float* __restrict__ y, __half* __restrict__ out, int top_k, int N) {
  const int n = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
  if (n >= N) return;
  float sum = 0.f;
  for (int k = 0; k < top_k; ++k)
    sum += y[((int64_t)t * top_k + k) * N + n];
  out[(int64_t)t * N + n] = __float2half(sum);
}

}  // namespace gguf_l8_mv

/// Ungated experts of top_k routes a token: x [T, H] fp16, w1 [E, I, bytes] of type TY1, w2 [E, H, bytes] of type
/// TY2, ids and weights [T, top_k], out [T, H] fp16. up [T * top_k, I] fp16 and down [T * top_k, H] fp32 are scratch.
template <int TY1, int TY2>
void gguf_l8_relu2_moe_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView out,
    double clamp,
    int64_t blocks) {
  using namespace host;
  using namespace gguf_l8_mv;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, H = SymbolicSize{"hidden"}, I = SymbolicSize{"intermediate"};
  auto E = SymbolicSize{"experts"}, R = SymbolicSize{"top_k"}, P = SymbolicSize{"routes"};
  auto B1 = SymbolicSize{"up row bytes"}, B2 = SymbolicSize{"down row bytes"};
  TensorMatcher({T, H}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).ensure_alignment(8).verify(x).verify(
      out);
  TensorMatcher({E, I, B1}).with_dtype<uint8_t>().verify(w1);  // may be host memory mapped for the GPU
  TensorMatcher({E, H, B2}).with_dtype<uint8_t>().verify(w2);
  TensorMatcher({T, R}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T, R}).with_dtype<fp32_t>().with_device(device).verify(weights);
  TensorMatcher({P, I}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(up);
  TensorMatcher({P, H}).with_dtype<fp32_t>().with_device(device).verify(down);
  const int h = (int)H.unwrap(), i = (int)I.unwrap(), top_k = (int)R.unwrap(), routes = (int)P.unwrap();
  CHECK_HOST(routes == T.unwrap() * top_k && h % 256 == 0 && i % 256 == 0) << "gguf_l8_relu2_moe: shapes";
  CHECK_HOST(B1.unwrap() == h / 256 * gguf_iq::sb_bytes<TY1>() && B2.unwrap() == i / 256 * gguf_iq::sb_bytes<TY2>())
      << "gguf_l8_relu2_moe: row bytes";
  if (routes == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* idp = static_cast<const int32_t*>(ids.data_ptr());
  auto* upp = static_cast<__half*>(up.data_ptr());
  auto* dnp = static_cast<float*>(down.data_ptr());
  const auto launch = [&](auto kernel,
                          const __half* in,
                          const tvm::ffi::TensorView& w,
                          const float* wts,
                          auto* y,
                          int per_x,
                          int n,
                          int k,
                          int64_t rb) {
    const int row_smem = (int)(rb + 15) / 16 * 16 + 16;
    const size_t smem = (size_t)kWarps * row_smem + staged_x_bytes(1, k);
    CHECK_HOST(row_smem <= 512 * kRowLoads && smem <= 48 * 1024) << "gguf_l8_relu2_moe: rows too long";
    // Never more than `blocks`: a few blocks over a multiple of the SMs leave most of the card waiting for them.
    const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks / routes, (n + kWarps - 1) / kWarps));
    kernel<<<dim3(g, routes), kWarps * 32, smem, st>>>(
        in, static_cast<const uint8_t*>(w.data_ptr()), idp, wts, y, per_x, n, k, rb, row_smem, (float)clamp);
    CHECK_CUDA(cudaGetLastError());
  };
  launch(
      l8_routed_mv_kernel<TY1, __half>,
      static_cast<const __half*>(x.data_ptr()),
      w1,
      (const float*)nullptr,
      upp,
      top_k,
      i,
      h,
      (int64_t)B1.unwrap());
  launch(
      l8_routed_mv_kernel<TY2, float>,
      (const __half*)upp,
      w2,
      static_cast<const float*>(weights.data_ptr()),
      dnp,
      1,
      h,
      i,
      (int64_t)B2.unwrap());
  route_sum_kernel<<<dim3((h + 127) / 128, (int)T.unwrap()), 128, 0, st>>>(
      dnp, static_cast<__half*>(out.data_ptr()), top_k, h);
  CHECK_CUDA(cudaGetLastError());
}

/// Gated SiLU experts of top_k routes a token: x [T, H] fp16, w1 [E, 2 I, bytes] of type TY1 (gate rows, then up
/// rows), w2 [E, H, bytes] of type TY2, ids and weights [T, top_k], out [T, H] fp16. H % 256 == 0; I may end inside a
/// super-block where TY2's blocks allow it. up [T * top_k, 2 I] and down [T * top_k, H] fp32 are scratch.
template <int TY1, int TY2>
void gguf_l8_silu_moe_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView out,
    int64_t blocks) {
  using namespace host;
  using namespace gguf_l8_mv;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, H = SymbolicSize{"hidden"}, I2 = SymbolicSize{"gate and up rows"};
  auto E = SymbolicSize{"experts"}, R = SymbolicSize{"top_k"}, P = SymbolicSize{"routes"};
  auto B1 = SymbolicSize{"up row bytes"}, B2 = SymbolicSize{"down row bytes"};
  TensorMatcher({T, H}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).ensure_alignment(8).verify(x).verify(
      out);
  TensorMatcher({E, I2, B1}).with_dtype<uint8_t>().verify(w1);  // may be host memory mapped for the GPU
  TensorMatcher({E, H, B2}).with_dtype<uint8_t>().verify(w2);
  TensorMatcher({T, R}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T, R}).with_dtype<fp32_t>().with_device(device).verify(weights);
  TensorMatcher({P, I2}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(up);
  TensorMatcher({P, H}).with_dtype<fp32_t>().with_device(device).verify(down);
  const int h = (int)H.unwrap(), i = (int)I2.unwrap() / 2, top_k = (int)R.unwrap(), routes = (int)P.unwrap();
  const int block2 = TY2 == 42 ? 64 : TY2 == 20 ? 32 : 256;
  CHECK_HOST(routes == T.unwrap() * top_k && I2.unwrap() == 2 * i && h % 256 == 0 && i % block2 == 0 && i <= 2048)
      << "gguf_l8_silu_moe: shapes";
  CHECK_HOST(
      B1.unwrap() == h / 256 * gguf_iq::sb_bytes<TY1>() && B2.unwrap() == i / 32 * gguf_iq::sb_bytes<TY2>() / 8)
      << "gguf_l8_silu_moe: row bytes";
  if (routes == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* idp = static_cast<const int32_t*>(ids.data_ptr());
  auto* upp = static_cast<float*>(up.data_ptr());
  auto* dnp = static_cast<float*>(down.data_ptr());
  const auto launch = [&](auto kernel,
                          const auto* in,
                          const tvm::ffi::TensorView& w,
                          const float* wts,
                          float* y,
                          int per_x,
                          int n,
                          int k,
                          int64_t rb) {
    const int row_smem = (int)(rb + 15) / 16 * 16 + 16;
    const size_t smem = (size_t)kWarps * row_smem + staged_x_bytes(1, k);
    CHECK_HOST(row_smem <= 512 * kRowLoads && smem <= 48 * 1024) << "gguf_l8_silu_moe: rows too long";
    const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks / routes, (n + kWarps - 1) / kWarps));
    kernel<<<dim3(g, routes), kWarps * 32, smem, st>>>(
        in, static_cast<const uint8_t*>(w.data_ptr()), idp, wts, y, per_x, n, k, rb, row_smem, 1.f);
    CHECK_CUDA(cudaGetLastError());
  };
  launch(
      l8_routed_mv_kernel<TY1, float>,
      static_cast<const __half*>(x.data_ptr()),
      w1,
      (const float*)nullptr,
      upp,
      top_k,
      2 * i,
      h,
      (int64_t)B1.unwrap());
  launch(
      l8_routed_mv_kernel<TY2, float, float>,
      (const float*)upp,
      w2,
      static_cast<const float*>(weights.data_ptr()),
      dnp,
      1,
      h,
      i,
      (int64_t)B2.unwrap());
  route_sum_kernel<<<dim3((h + 127) / 128, (int)T.unwrap()), 128, 0, st>>>(
      dnp, static_cast<__half*>(out.data_ptr()), top_k, h);
  CHECK_CUDA(cudaGetLastError());
}

/// y [M, rows of all matrices] = x [M, K] @ [W_0; W_1; ..]^T, M <= 2, K % 256 == 0.
/// table: int64 on the CPU, a row {address, row bytes, first output column, type} per matrix; the
/// caller checked the matrices and keeps them alive. clamp > 0 applies the squared ReLU.
inline void gguf_l8_multi_mv_run(
    tvm::ffi::TensorView x, tvm::ffi::TensorView table, tvm::ffi::TensorView y, double clamp, int64_t blocks) {
  using namespace host;
  using namespace gguf_l8_mv;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"}, K_s = SymbolicSize{"K"}, N_s = SymbolicSize{"N"}, S_s = SymbolicSize{"matrices"};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"};
  TensorMatcher({M_s, K_s}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({M_s, N_s}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  TensorMatcher({S_s, 4}).with_dtype<int64_t>().template with_device<kDLCPU>().verify(table);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), n = (int)S_s.unwrap();
  CHECK_HOST(M >= 1 && M <= 2 && K % 256 == 0 && n >= 1 && n <= kMaxSegs) << "gguf_l8_multi_mv: M " << M << ", K " << K;
  int row_smem = 0;  // whole loads, plus one word for rows that start inside one
  Segs segs{};
  segs.n = n;
  segs.rows = (int)N_s.unwrap();
  const auto* t = static_cast<const int64_t*>(table.data_ptr());
  for (int i = 0; i < n; ++i) {
    const Seg s{reinterpret_cast<const uint8_t*>(t[4 * i]), t[4 * i + 1], (int)t[4 * i + 2], (int)t[4 * i + 3]};
    const int bytes = staged_bytes(s.type, K);
    CHECK_HOST(s.type == kF16 || bytes > 0) << "gguf_l8_multi_mv: type " << s.type;
    if (bytes) row_smem = std::max(row_smem, (bytes + 15) / 16 * 16 + 16);
    segs.s[i] = s;
  }
  CHECK_HOST(row_smem <= 512 * kRowLoads) << "gguf_l8_multi_mv: row too long";
  const size_t smem = (size_t)kWarps * row_smem + staged_x_bytes(M, K);
  CHECK_HOST(smem <= 48 * 1024) << "gguf_l8_multi_mv: x too large for smem";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks, (segs.rows + kWarps - 1) / kWarps));
  const auto* X = static_cast<const __half*>(x.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap();
  if (M == 1) {
    l8_multi_mv_kernel<1><<<g, kWarps * 32, smem, st>>>(segs, X, Y, M, K, ldx, ldy, row_smem, (float)clamp);
  } else {
    l8_multi_mv_kernel<2><<<g, kWarps * 32, smem, st>>>(segs, X, Y, M, K, ldx, ldy, row_smem, (float)clamp);
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
