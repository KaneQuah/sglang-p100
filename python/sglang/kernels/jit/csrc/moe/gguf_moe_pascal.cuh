// GGUF routed-expert decode for Pascal (sm_60): fp32 dequant + FMA.
//
// The generic path quantizes activations to q8_1 and runs llama.cpp's
// moe_vec_q (32-thread blocks, dp4a emulated on sm_60): ~50 GB/s on P100.
// Here each lane keeps its slice of the activation row in registers as fp32 and
// decodes 8 weights of every super-block it visits, so a warp reads a row's
// super-block with one coalesced load and nothing waits in shared memory.
//
//   gate_up: h[route, j] = silu(dot(x[t], W1[e, j])) * dot(x[t], W1[e, I + j])
//   down:    out[t, n]   = sum_k wt[t, k] * dot(h[t*topk + k], W2[e_k, n])
//
// Routes with a negative expert id (another EP rank's experts) are skipped.
// Super-block formats: Q4_K (12), Q5_K (13), Q6_K (14), as ggml lays them out.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include "gguf_iq_lane.cuh"

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace gguf_moe_pascal {

constexpr int kWarps = 8;

template <int TY>
struct Fmt;
template <>
struct Fmt<12> {  // Q4_K: d, dmin, scales[12], qs[128]
  static constexpr int kBytes = 144;
  static constexpr int kSums = 2;
};
template <>
struct Fmt<13> {  // Q5_K: d, dmin, scales[12], qh[32], qs[128]
  static constexpr int kBytes = 176;
  static constexpr int kSums = 2;
};
template <>
struct Fmt<14> {  // Q6_K: ql[128], qh[64], scales[16] (int8), d
  static constexpr int kBytes = 210;
  static constexpr int kSums = 4;
};

// ---- IQ, Q8_0 and IQ4_NL experts (gguf_iq_lane.cuh): lane l takes the 8 consecutive
// columns 8l .. 8l + 7 of a 256-column super-block. Signs are applied to x (sign-bit XOR),
// so the dot is unsigned bytes times float x, then the per-group affine map.
using gguf_iq::is_lane8;
#define L8FMT(TY)                                              \
  template <>                                                  \
  struct Fmt<TY> {                                             \
    static constexpr int kBytes = gguf_iq::sb_bytes<TY>();     \
    static constexpr int kSums = 1;                            \
  };
L8FMT(2) L8FMT(142) L8FMT(8) L8FMT(20) L8FMT(16) L8FMT(17) L8FMT(18) L8FMT(19) L8FMT(21) L8FMT(121) L8FMT(22) L8FMT(23) L8FMT(29)
#undef L8FMT

// sum_k byte_k(w) * (x_k with sign bit k of s flipped), over 4 bytes; bit 0 of s = k 0
__device__ __forceinline__ float dot4s(uint32_t w, uint32_t s, const float* x, float a) {
  using gguf_iq::ubyte_f;
  a = fmaf(ubyte_f<0>(w), __int_as_float(__float_as_int(x[0]) ^ ((s << 31) & 0x80000000u)), a);
  a = fmaf(ubyte_f<1>(w), __int_as_float(__float_as_int(x[1]) ^ ((s << 30) & 0x80000000u)), a);
  a = fmaf(ubyte_f<2>(w), __int_as_float(__float_as_int(x[2]) ^ ((s << 29) & 0x80000000u)), a);
  return fmaf(ubyte_f<3>(w), __int_as_float(__float_as_int(x[3]) ^ ((s << 28) & 0x80000000u)), a);
}

// dot of lane's 8 weights of super-block sb with x[0:8]; xsum = sum x[0:8]
template <int TY>
__device__ __forceinline__ float lane8_dot(const uint8_t* __restrict__ sb, int lane, const float (&x)[8], float xsum) {
  const gguf_iq::L8 r = gguf_iq::lane8_raw<TY>(sb, lane >> 2, lane & 3);
  float a = dot4s(r.w0, r.s, x, 0.f);
  a = dot4s(r.w1, r.s >> 4, x + 4, a);
  return fmaf(r.f, a, r.c * xsum);
}

// Column (0..255) within a super-block of this lane's i-th weight (i < 8).
template <int TY>
__device__ __forceinline__ int lane_col(int lane, int i) {
  if constexpr (TY == 14) {
    const int n = lane >> 4, j = lane & 15;
    return 128 * n + 2 * j + (i & 1) + 32 * (i >> 1);
  } else {
    const int q = lane >> 3, s = lane & 7;
    return 64 * q + 4 * s + (i & 3) + 32 * (i >> 2);
  }
}

// this lane's 8 x values of a super-block (smem, conflict-free) and their
// sums per scale group
template <int TY>
struct LaneX {
  float x[8];
  float s[Fmt<TY>::kSums];
  __device__ __forceinline__ void load(const float* __restrict__ xs, int lane) {
    if constexpr (is_lane8<TY>()) {
      const float4 a = *reinterpret_cast<const float4*>(xs + 8 * lane);
      const float4 b = *reinterpret_cast<const float4*>(xs + 8 * lane + 4);
      x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
      x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
      s[0] = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    } else if constexpr (TY == 14) {
      const int n = lane >> 4, j = lane & 15;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float2 v = *reinterpret_cast<const float2*>(xs + 128 * n + 2 * j + 32 * g);
        x[2 * g] = v.x;
        x[2 * g + 1] = v.y;
        s[g] = v.x + v.y;
      }
    } else {
      const int q = lane >> 3, t = lane & 7;
      const float4 a = *reinterpret_cast<const float4*>(xs + 64 * q + 4 * t);
      const float4 b = *reinterpret_cast<const float4*>(xs + 64 * q + 32 + 4 * t);
      x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
      x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
      s[0] = (a.x + a.y) + (a.z + a.w);
      s[1] = (b.x + b.y) + (b.z + b.w);
    }
  }
};

// Q4_K / Q5_K 6-bit scale and min of sub-block j from the 12 scale bytes (words y, z, w)
__device__ __forceinline__ void k4_scale_min(int j, uint32_t y, uint32_t z, uint32_t w, int& sc, int& m) {
  const int sh = 8 * (j & 3);
  const int by = (y >> sh) & 255, bz = (z >> sh) & 255, bw = (w >> sh) & 255;
  const bool lo = j < 4;
  sc = lo ? (by & 63) : ((bw & 15) | ((by >> 6) << 4));
  m = lo ? (bz & 63) : ((bw >> 4) | ((bz >> 6) << 4));
}

// Byte k of v (< 128) as the float 0.5 + v / 256: PRMT puts it in the mantissa
// under exponent byte 0x3F, so no int-to-float conversion (quarter rate on sm_60).
template <int K>
__device__ __forceinline__ float byte_f(uint32_t v) {
  return __int_as_float((int)__byte_perm(v, 0x3F000000u, 0x7044 | (K << 8)));
}

// sum_k (0.5 + v_k / 256) * x_k over the 4 bytes of v
__device__ __forceinline__ float dot4(uint32_t v, const float* x) {
  float a = byte_f<0>(v) * x[0];
  a = fmaf(byte_f<1>(v), x[1], a);
  a = fmaf(byte_f<2>(v), x[2], a);
  return fmaf(byte_f<3>(v), x[3], a);
}

// dot of this lane's 8 weights of super-block `sb` with its x slice;
// sum q*x = 256 * dot4 - 128 * sum x
template <int TY>
__device__ __forceinline__ float sb_dot(const uint8_t* __restrict__ sb, int lane, const float (&x)[8],
                                        const float (&xs)[Fmt<TY>::kSums]) {
  if constexpr (is_lane8<TY>()) {
    return lane8_dot<TY>(sb, lane, x, xs[0]);
  } else if constexpr (TY == 12 || TY == 13) {
    const int q = lane >> 3, s = lane & 7;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(sb));
    constexpr int QS = TY == 12 ? 16 : 48;
    const uint32_t qw = __ldcg(reinterpret_cast<const uint32_t*>(sb + QS + 32 * q + 4 * s));
    uint32_t lo = qw & 0x0F0F0F0Fu, hi = (qw >> 4) & 0x0F0F0F0Fu;
    if constexpr (TY == 13) {
      const uint32_t hw = __ldcg(reinterpret_cast<const uint32_t*>(sb + 16 + 4 * s)) >> (2 * q);
      lo |= (hw & 0x01010101u) << 4;
      hi |= (hw & 0x02020202u) << 3;
    }
    const __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
    const float d = __low2float(dd), dmin = __high2float(dd);
    int s0, m0, s1, m1;
    k4_scale_min(2 * q, hdr.y, hdr.z, hdr.w, s0, m0);
    k4_scale_min(2 * q + 1, hdr.y, hdr.z, hdr.w, s1, m1);
    const float flo = dot4(lo, x), fhi = dot4(hi, x + 4);
    // d*s*(256 f - 128 xs) - dmin*m*xs
    const float a0 = d * (float)s0, a1 = d * (float)s1;
    return 256.f * (a0 * flo + a1 * fhi) - (128.f * a0 + dmin * (float)m0) * xs[0] -
           (128.f * a1 + dmin * (float)m1) * xs[1];
  } else {  // Q6_K: v = ql nibble | qh 2 bits << 4, weight = v - 32
    const int n = lane >> 4, j = lane & 15, is = j >> 3;
    const uint32_t qa = __ldg(reinterpret_cast<const uint16_t*>(sb + 64 * n + 2 * j));
    const uint32_t qb = __ldg(reinterpret_cast<const uint16_t*>(sb + 64 * n + 32 + 2 * j));
    const uint32_t qh = __ldg(reinterpret_cast<const uint16_t*>(sb + 128 + 32 * n + 2 * j));
    // bytes 0,1: group 0 (qa low) ; 2,3: group 1 (qb low) ; next word groups 2, 3 (high nibbles)
    const uint32_t ab = qa | (qb << 16), hh = qh | (qh << 14);  // hh: qh bits for groups 0,1 at 0-1 / 16-17
    const uint32_t v01 = (ab & 0x0F0F0F0Fu) | ((hh & 0x00030003u) << 4) | ((hh & 0x03000300u) << 4);
    const uint32_t v23 = ((ab >> 4) & 0x0F0F0F0Fu) | (((hh >> 4) & 0x00030003u) << 4) | (((hh >> 4) & 0x03000300u) << 4);
    const int8_t* scp = reinterpret_cast<const int8_t*>(sb + 192 + 8 * n + is);
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(sb + 208)));
    const float f0 = byte_f<0>(v01) * x[0] + byte_f<1>(v01) * x[1];
    const float f1 = byte_f<2>(v01) * x[2] + byte_f<3>(v01) * x[3];
    const float f2 = byte_f<0>(v23) * x[4] + byte_f<1>(v23) * x[5];
    const float f3 = byte_f<2>(v23) * x[6] + byte_f<3>(v23) * x[7];
    // sum (v - 32) x = 256 f - 160 xs
    float acc = (float)__ldg(scp) * (256.f * f0 - 160.f * xs[0]);
    acc = fmaf((float)__ldg(scp + 2), 256.f * f1 - 160.f * xs[1], acc);
    acc = fmaf((float)__ldg(scp + 4), 256.f * f2 - 160.f * xs[2], acc);
    acc = fmaf((float)__ldg(scp + 6), 256.f * f3 - 160.f * xs[3], acc);
    return d * acc;
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// grid (I / kWarps, routes); each warp: rows j and I + j of expert e
template <int TY, int NSB>
__global__ void __launch_bounds__(kWarps * 32) gate_up_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ ids,
    float* __restrict__ h,
    int topk,
    int I,
    long expert_bytes,
    int row_bytes) {
  const int route = blockIdx.y;
  const int e = ids[route];
  if (e < 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * kWarps + warp;
  const __half* xr = x + (long)(route / topk) * (NSB * 256);
  __shared__ float xs[NSB * 256];
  for (int i = threadIdx.x; i < NSB * 128; i += kWarps * 32) {
    const float2 v = __half22float2(reinterpret_cast<const __half2*>(xr)[i]);
    xs[2 * i] = v.x;
    xs[2 * i + 1] = v.y;
  }
  __syncthreads();
  if (j >= I) return;
  const uint8_t* wg = w + e * expert_bytes + (long)j * row_bytes;
  const uint8_t* wu = wg + (long)I * row_bytes;
  float g = 0.f, u = 0.f;
#pragma unroll
  for (int b = 0; b < NSB; ++b) {
    LaneX<TY> lx;
    lx.load(xs + 256 * b, lane);
    g += sb_dot<TY>(wg + b * Fmt<TY>::kBytes, lane, lx.x, lx.s);
    u += sb_dot<TY>(wu + b * Fmt<TY>::kBytes, lane, lx.x, lx.s);
  }
  g = warp_sum(g);
  u = warp_sum(u);
  if (lane == 0) h[(long)route * I + j] = g / (1.f + __expf(-g)) * u;
}

constexpr int kDownRows = 2;  // rows per warp
constexpr int kMaxTopk = 8;   // h of a token's routes staged in smem: topk * I <= 8 * 512

// grid (N / (kWarps * kDownRows), tokens)
template <int TY, int NSB>
__global__ void __launch_bounds__(kWarps * 32) down_kernel(
    const float* __restrict__ h,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ ids,
    const float* __restrict__ wts,
    __half* __restrict__ out,
    int topk,
    int N,
    long expert_bytes,
    int row_bytes) {
  const int t = blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * kWarps + warp) * kDownRows;
  float acc[kDownRows];
#pragma unroll
  for (int r = 0; r < kDownRows; ++r) acc[r] = 0.f;
  __shared__ float hs[kMaxTopk * NSB * 256];
  for (int i = threadIdx.x; i < topk * NSB * 64; i += kWarps * 32)
    reinterpret_cast<float4*>(hs)[i] = reinterpret_cast<const float4*>(h + (long)t * topk * (NSB * 256))[i];
  __syncthreads();
  for (int k = 0; k < topk; ++k) {
    const int route = t * topk + k;
    const int e = ids[route];
    if (e < 0) continue;
    const float wt = wts[route];
    const uint8_t* we = w + e * expert_bytes;
#pragma unroll
    for (int b = 0; b < NSB; ++b) {
      LaneX<TY> lx;
      lx.load(hs + k * (NSB * 256) + 256 * b, lane);
#pragma unroll
      for (int r = 0; r < kDownRows; ++r) {
        const int n = min(n0 + r, N - 1);
        const float v = sb_dot<TY>(we + (long)n * row_bytes + b * Fmt<TY>::kBytes, lane, lx.x, lx.s);
        acc[r] = fmaf(wt, v, acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kDownRows; ++r) {
    const float v = warp_sum(acc[r]);
    if (lane == 0 && n0 + r < N) out[(long)t * N + n0 + r] = __float2half(v);
  }
}

// Down rows of KI columns that are no whole super-block (Qwen3.8-Flash-Next on 4 ranks: 640 / 4 = 160), formats
// with blocks of 32. A token's routes are laid end to end: KI / 8 groups of 8 columns a route, the next group to
// the next lane (10 routes of 160: 200 groups in 7 passes of 32 lanes). x is staged already times the route's
// weight. grid (N / (kWarps * kDownRows), tokens)
template <int TY, int KI>
__global__ void __launch_bounds__(kWarps * 32) down_flat_kernel(
    const float* __restrict__ h,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ ids,
    const float* __restrict__ wts,
    __half* __restrict__ out,
    int topk,
    int N,
    long expert_bytes,
    int row_bytes) {
  constexpr int G = KI / 8;  // groups a route
  constexpr int kMaxK = 16;
  __shared__ __align__(16) float4 xa[kMaxK * G], xb[kMaxK * G];
  __shared__ float xc[kMaxK * G];
  const int t = blockIdx.y, n_g = topk * G;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * kWarps + warp) * kDownRows;
  const float* ht = h + (long)t * topk * KI;
  for (int i = threadIdx.x; i < n_g; i += kWarps * 32) {
    const int k = i / G;
    const float s = ids[t * topk + k] < 0 ? 0.f : wts[t * topk + k];
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
    if (ids[t * topk + k] >= 0) {
      a = reinterpret_cast<const float4*>(ht)[2 * i];
      b = reinterpret_cast<const float4*>(ht)[2 * i + 1];
    }
    a.x *= s; a.y *= s; a.z *= s; a.w *= s;
    b.x *= s; b.y *= s; b.z *= s; b.w *= s;
    xa[i] = a;
    xb[i] = b;
    xc[i] = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
  }
  __syncthreads();
  float acc[kDownRows];
#pragma unroll
  for (int r = 0; r < kDownRows; ++r) acc[r] = 0.f;
  for (int i = lane; i < n_g; i += 32) {
    const int k = i / G, g = i - k * G, e = ids[t * topk + k];
    if (e < 0) continue;
    const float4 a = xa[i], b = xb[i];
    const float x0[4] = {a.x, a.y, a.z, a.w}, x1[4] = {b.x, b.y, b.z, b.w};
    const uint8_t* we = w + e * expert_bytes;
#pragma unroll
    for (int r = 0; r < kDownRows; ++r) {
      const gguf_iq::L8 q = gguf_iq::lane8_raw<TY>(we + (long)min(n0 + r, N - 1) * row_bytes, g >> 2, g & 3);
      float d = dot4s(q.w0, q.s, x0, 0.f);
      d = dot4s(q.w1, q.s >> 4, x1, d);
      acc[r] += fmaf(q.f, d, q.c * xc[i]);
    }
  }
#pragma unroll
  for (int r = 0; r < kDownRows; ++r) {
    const float v = warp_sum(acc[r]);
    if (lane == 0 && n0 + r < N) out[(long)t * N + n0 + r] = __float2half(v);
  }
}

// ---- Q4_K / Q5_K, 4 lanes a super-block: lane q = lane & 3 reads qs bytes
// 32q .. 32q + 31 (two 16-byte loads): weights 64q + b (sub-block 2q, low
// nibbles) and 64q + 32 + b (sub-block 2q + 1, high), b < 32. A warp covers 8
// super-blocks per load. x is staged in smem as fp32 with float4 chunk G stored
// at G ^ (q | (sb & 1) << 2) so each 8-lane phase of a 128-bit read hits 8
// distinct bank groups.

// Q6R (Q6_K repacked, see below) lanes read 32 consecutive columns at 128n + 32p
// and 128n + 64 + 32p (q = 2n + p), so its swizzle takes q from other bits.
template <int TY>
__device__ __forceinline__ int swz(int i) {  // float index -> smem index
  const int G = i >> 2;
  const int q = TY == 114 ? ((((G >> 5) & 1) << 1) | ((G >> 3) & 1)) : ((G >> 4) & 3);
  return ((G ^ (q | (((G >> 6) & 1) << 2))) << 2) | (i & 3);
}

template <int TY>
struct WideX {
  float lo[32], hi[32];
  float sl0, sl1, sh0, sh1;  // sums of lo[0:16], lo[16:32], hi[0:16], hi[16:32]
  // xs: the staged vector; s16[i] = sum of columns 16i .. 16i + 15
  __device__ __forceinline__ void load(const float* __restrict__ xs, const float* __restrict__ s16, int sb, int lane) {
    const int q = lane & 3;
    const int f = q | ((sb & 1) << 2);
    const float* base = xs + 256 * sb;
    // chunk (of 4 floats) of lo[0:4] and hi[0:4] within the super-block
    const int clo = TY == 114 ? 32 * (q >> 1) + 8 * (q & 1) : 16 * q;
    const int chi = TY == 114 ? clo + 16 : clo + 8;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float4 a = *reinterpret_cast<const float4*>(base + 4 * ((clo + c) ^ f));
      const float4 b = *reinterpret_cast<const float4*>(base + 4 * ((chi + c) ^ f));
      lo[4 * c] = a.x; lo[4 * c + 1] = a.y; lo[4 * c + 2] = a.z; lo[4 * c + 3] = a.w;
      hi[4 * c] = b.x; hi[4 * c + 1] = b.y; hi[4 * c + 2] = b.z; hi[4 * c + 3] = b.w;
    }
    const float* sp = s16 + 16 * sb;
    sl0 = sp[clo >> 2];
    sl1 = sp[(clo >> 2) + 1];
    sh0 = sp[chi >> 2];
    sh1 = sp[(chi >> 2) + 1];
  }
};

// After the swizzled staging of n floats (and a __syncthreads): s16[i] = sum of
// columns 16i .. 16i + 15. Ends with a __syncthreads.
template <int TY>
__device__ __forceinline__ void sums16(const float* __restrict__ xs, float* __restrict__ s16, int n) {
  for (int i = threadIdx.x; i < n / 16; i += blockDim.x) {
    float a = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float4 v = *reinterpret_cast<const float4*>(xs + swz<TY>(16 * i + 4 * c));
      a += (v.x + v.y) + (v.z + v.w);
    }
    s16[i] = a;
  }
  __syncthreads();
}

// one lane's loads of a super-block: header, 32 qs bytes, (Q5_K) the 32 qh bytes
// Q6R: Q6_K rows repacked at load for 16-byte loads (I = 512: 2 super-blocks):
// [ql|qh of sb 0 (192)][ql|qh of sb 1][scales sb 0 (16)][scales sb 1][d sb 0][d sb 1][pad 12] = 432 B
constexpr int kQ6RRow = 432;
template <>
struct Fmt<114> {
  static constexpr int kBytes = 192;
  static constexpr int kSums = 4;
};

// one lane's loads of super-block sb of a row: header (Q6R: its 16 scales),
// 32 qs bytes, the 32 qh bytes (Q5_K, Q6R) and (Q6R) d
template <int TY>
struct WideW {
  uint4 hdr, q0, q1, h0, h1;
  uint32_t dbits;
  // nsb: super-blocks per row (Q6R layout offsets; 2 for the MoE down rows)
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int sb, int lane, int nsb = 2) {
    const int q = lane & 3;
    if constexpr (TY == 114) {
      // lane q = 2n + p: ql bytes 64n + 32p .. +31, qh bytes 128 + 32n .. +31
      const int n = q >> 1, p = q & 1;
      const uint8_t* a = row + 192 * sb;
      q0 = __ldcg(reinterpret_cast<const uint4*>(a + 64 * n + 32 * p));
      q1 = __ldcg(reinterpret_cast<const uint4*>(a + 64 * n + 32 * p + 16));
      h0 = __ldcg(reinterpret_cast<const uint4*>(a + 128 + 32 * n));
      h1 = __ldcg(reinterpret_cast<const uint4*>(a + 128 + 32 * n + 16));
      hdr = __ldg(reinterpret_cast<const uint4*>(row + 192 * nsb + 16 * sb));
      dbits = __ldg(reinterpret_cast<const uint16_t*>(row + 208 * nsb + 2 * sb));
    } else {
      const uint8_t* b = row + sb * Fmt<TY>::kBytes;
      constexpr int QS = TY == 12 ? 16 : 48;
      hdr = __ldg(reinterpret_cast<const uint4*>(b));
      q0 = __ldcg(reinterpret_cast<const uint4*>(b + QS + 32 * q));
      q1 = __ldcg(reinterpret_cast<const uint4*>(b + QS + 32 * q + 16));
      if constexpr (TY == 13) {
        h0 = __ldcg(reinterpret_cast<const uint4*>(b + 16));
        h1 = __ldcg(reinterpret_cast<const uint4*>(b + 32));
      }
    }
  }
};

// a = sum_k (0.5 + byte_k(v) / 256) * x_k + a
__device__ __forceinline__ float dot4a(uint32_t v, const float* x, float a) {
  a = fmaf(byte_f<0>(v), x[0], a);
  a = fmaf(byte_f<1>(v), x[1], a);
  a = fmaf(byte_f<2>(v), x[2], a);
  return fmaf(byte_f<3>(v), x[3], a);
}

// Q6R: weights 128n + 32p + b (low nibble, qh bits 2p) and 128n + 64 + 32p + b
// (high nibble, qh bits 4 + 2p); value v - 32, int8 scale per 16 weights
__device__ __forceinline__ float sb_dot_q6r(const WideW<114>& wv, int lane, const WideX<114>& x) {
  const uint4 sc = wv.hdr;
  const uint32_t dbits = wv.dbits;
  const int q = lane & 3, n = q >> 1, p = q & 1;
  const uint32_t qw[8] = {wv.q0.x, wv.q0.y, wv.q0.z, wv.q0.w, wv.q1.x, wv.q1.y, wv.q1.z, wv.q1.w};
  const uint32_t hw[8] = {wv.h0.x, wv.h0.y, wv.h0.z, wv.h0.w, wv.h1.x, wv.h1.y, wv.h1.z, wv.h1.w};
  float fl[2] = {0.f, 0.f}, fh[2] = {0.f, 0.f};
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint32_t hb = hw[w] >> (2 * p);
    const uint32_t lo = (qw[w] & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4);
    const uint32_t hi = ((qw[w] >> 4) & 0x0F0F0F0Fu) | (((hb >> 4) & 0x03030303u) << 4);
    fl[w >> 2] = dot4a(lo, x.lo + 4 * w, fl[w >> 2]);
    fh[w >> 2] = dot4a(hi, x.hi + 4 * w, fh[w >> 2]);
  }
  // scales 8n + 2p + {0,1} (lo) and 8n + 4 + 2p + {0,1} (hi), int8
  const uint32_t wl = n ? sc.z : sc.x, wh = n ? sc.w : sc.y;
  const int sh = 16 * p;
  const float l0 = (float)((int)(wl << (24 - sh)) >> 24), l1 = (float)((int)(wl << (16 - sh)) >> 24);
  const float h0 = (float)((int)(wh << (24 - sh)) >> 24), h1 = (float)((int)(wh << (16 - sh)) >> 24);
  const float d = __half2float(__ushort_as_half((unsigned short)dbits));
  // sum (v - 32) x = 256 F - 160 S per group of 16
  float acc = l0 * (256.f * fl[0] - 160.f * x.sl0);
  acc = fmaf(l1, 256.f * fl[1] - 160.f * x.sl1, acc);
  acc = fmaf(h0, 256.f * fh[0] - 160.f * x.sh0, acc);
  acc = fmaf(h1, 256.f * fh[1] - 160.f * x.sh1, acc);
  return d * acc;
}

template <int TY>
__device__ __forceinline__ float sb_dot_wide(const WideW<TY>& wv, int lane, const WideX<TY>& x) {
  if constexpr (TY == 114) return sb_dot_q6r(wv, lane, x);
  const int q = lane & 3;
  const uint32_t qw[8] = {wv.q0.x, wv.q0.y, wv.q0.z, wv.q0.w, wv.q1.x, wv.q1.y, wv.q1.z, wv.q1.w};
  uint32_t hw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if constexpr (TY == 13) {
    hw[0] = wv.h0.x; hw[1] = wv.h0.y; hw[2] = wv.h0.z; hw[3] = wv.h0.w;
    hw[4] = wv.h1.x; hw[5] = wv.h1.y; hw[6] = wv.h1.z; hw[7] = wv.h1.w;
  }
  float flo = 0.f, fhi = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    uint32_t lo = qw[w] & 0x0F0F0F0Fu, hi = (qw[w] >> 4) & 0x0F0F0F0Fu;
    if constexpr (TY == 13) {
      const uint32_t b = hw[w] >> (2 * q);
      lo |= (b & 0x01010101u) << 4;
      hi |= (b & 0x02020202u) << 3;
    }
    flo = dot4a(lo, x.lo + 4 * w, flo);
    fhi = dot4a(hi, x.hi + 4 * w, fhi);
  }
  const __half2 dd = *reinterpret_cast<const __half2*>(&wv.hdr.x);
  const float d = __low2float(dd), dmin = __high2float(dd);
  // 6-bit scales / mins of sub-blocks 0-3 and 4-7, one byte each
  const uint32_t y = wv.hdr.y, z = wv.hdr.z, ww = wv.hdr.w;
  const bool first = q < 2;
  const uint32_t scw = first ? (y & 0x3F3F3F3Fu) : ((ww & 0x0F0F0F0Fu) | ((y >> 2) & 0x30303030u));
  const uint32_t mw = first ? (z & 0x3F3F3F3Fu) : (((ww >> 4) & 0x0F0F0F0Fu) | ((z >> 2) & 0x30303030u));
  const uint32_t sel0 = 0x7044u | ((uint32_t)((2 * q) & 3) << 8), sel1 = sel0 + 0x100u;
  // byte as 0.5 + v / 256: v * c = 256 c f - 128 c
  const float fs0 = __int_as_float((int)__byte_perm(scw, 0x3F000000u, sel0));
  const float fs1 = __int_as_float((int)__byte_perm(scw, 0x3F000000u, sel1));
  const float fm0 = __int_as_float((int)__byte_perm(mw, 0x3F000000u, sel0));
  const float fm1 = __int_as_float((int)__byte_perm(mw, 0x3F000000u, sel1));
  const float d256 = 256.f * d, m256 = 256.f * dmin;
  const float a0 = fmaf(d256, fs0, -128.f * d), a1 = fmaf(d256, fs1, -128.f * d);
  const float b0 = fmaf(m256, fm0, -128.f * dmin), b1 = fmaf(m256, fm1, -128.f * dmin);
  return 256.f * (a0 * flo + a1 * fhi) - (128.f * a0 + b0) * (x.sl0 + x.sl1) - (128.f * a1 + b1) * (x.sh0 + x.sh1);
}

// grid (I / (kWarps * P), routes); warp: P pairs of gate row j and up row I + j,
// the next pair's weights loaded while the current one is computed. K = 2048.
template <int TY, int P>
__global__ void __launch_bounds__(kWarps * 32) gate_up_wide_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ ids,
    float* __restrict__ h,
    int topk,
    int I,
    long expert_bytes,
    int row_bytes) {
  constexpr int NSB = 8;
  const int route = blockIdx.y;
  const int e = ids[route];
  if (e < 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j0 = (blockIdx.x * kWarps + warp) * P;
  const int sb = lane >> 2;
  const uint8_t* pbase = w + e * expert_bytes;
  const long up_off = (long)I * row_bytes;
  WideW<TY> wg, wu;
  {
    const uint8_t* pg = pbase + (long)min(j0, I - 1) * row_bytes;
    wg.load(pg, sb, lane);
    wu.load(pg + up_off, sb, lane);
  }
  const __half* xr = x + (long)(route / topk) * (NSB * 256);
  __shared__ __align__(16) float xs[NSB * 256];
  __shared__ float s16[NSB * 16];
  for (int i = threadIdx.x; i < NSB * 64; i += kWarps * 32) {
    const uint2 raw = reinterpret_cast<const uint2*>(xr)[i];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    *reinterpret_cast<float4*>(xs + swz<TY>(4 * i)) = make_float4(a.x, a.y, b.x, b.y);
  }
  __syncthreads();
  sums16<TY>(xs, s16, NSB * 256);
  WideX<TY> lx;
  lx.load(xs, s16, sb, lane);
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int j = j0 + p;
    WideW<TY> ng, nu;
    if (p + 1 < P) {
      const uint8_t* pg = pbase + (long)min(j + 1, I - 1) * row_bytes;
      ng.load(pg, sb, lane);
      nu.load(pg + up_off, sb, lane);
    }
    float g = warp_sum(sb_dot_wide<TY>(wg, lane, lx));
    float u = warp_sum(sb_dot_wide<TY>(wu, lane, lx));
    if (lane == 0 && j < I) h[(long)route * I + j] = g / (1.f + __expf(-g)) * u;
    if (p + 1 < P) {
      wg = ng;
      wu = nu;
    }
  }
}

// I == 256 NSB2 (NSB2 super-blocks a row: 1 when experts are split across 2 ranks, 2 for whole
// experts): a warp covers 8 / NSB2 rows, 4 NSB2 lanes each. grid (N / (kWarps * 8 / NSB2), tokens)
template <int TY, int NSB2>
__global__ void __launch_bounds__(kWarps * 32) down_wide_kernel(
    const float* __restrict__ h,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ ids,
    const float* __restrict__ wts,
    __half* __restrict__ out,
    int topk,
    int N,
    long expert_bytes,
    int row_bytes) {
  constexpr int KI = 256 * NSB2, LPR = 4 * NSB2, RPW = 32 / LPR;
  const int t = blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int sb = NSB2 == 2 ? (lane >> 2) & 1 : 0;
  const int n_out = (blockIdx.x * kWarps + warp) * RPW + lane / LPR;
  const int n = min(n_out, N - 1);
  __shared__ __align__(16) float hs[kMaxTopk * 512];
  __shared__ float s16[kMaxTopk * 32];
  const float* hsrc = h + (long)t * topk * KI;
  // routes staged at a 512-float stride whatever KI is: the swizzle and the 16-column sums
  // depend on the position within 512 floats, and WideX reads super-block sb of a route
  for (int i = threadIdx.x; i < topk * (KI / 4); i += kWarps * 32) {
    const int k = i / (KI / 4), q = i % (KI / 4);
    if (ids[t * topk + k] < 0) continue;  // another rank's route: h not written
    *reinterpret_cast<float4*>(hs + k * 512 + swz<TY>(4 * q)) = reinterpret_cast<const float4*>(hsrc)[i];
  }
  __syncthreads();
  sums16<TY>(hs, s16, topk * 512);
  float acc = 0.f;
#pragma unroll 2
  for (int k = 0; k < topk; ++k) {
    const int e = ids[t * topk + k];
    if (e < 0) continue;
    WideW<TY> wv;
    wv.load(w + e * expert_bytes + (long)n * row_bytes, sb, lane, NSB2);
    WideX<TY> lx;
    lx.load(hs + k * 512, s16 + k * 32, sb, lane);
    acc = fmaf(wts[t * topk + k], sb_dot_wide<TY>(wv, lane, lx), acc);
  }
#pragma unroll
  for (int o = LPR / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((lane % LPR) == 0 && n_out < N) out[(long)t * N + n_out] = __float2half(acc);
}

// Dense Q6_K mat-vec over Q6R rows, K = 2048 (8 super-blocks):
// [ql|qh sb 0..7 (8 x 192)][scales (8 x 16)][d (8 x 2)] = 1680 B, the Q6_K row
// size. One warp per row (4 lanes per super-block), next row's weights loaded
// while the current one is computed; x for MT <= 2 columns kept in registers.
// Grid-strided over rows. y [M, N], M <= MT <= 4.
constexpr int kQ6RDenseRow = 1680;
template <int MT>
__global__ void __launch_bounds__(kWarps * 32) q6r_mv_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, long ldx,
    long ldy) {
  constexpr int NSB = 8, K = NSB * 256;
  __shared__ __align__(16) float xs[MT * K];
  __shared__ float s16[MT * K / 16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sb = lane >> 2;
  const int stride = gridDim.x * kWarps;
  int r = blockIdx.x * kWarps + warp;
  WideW<114> cur;
  if (r < N) cur.load(w + (long)r * kQ6RDenseRow, sb, lane, NSB);
  for (int i = threadIdx.x; i < MT * K / 4; i += kWarps * 32) {
    const int m = i / (K / 4), c = i % (K / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m < M) {
      const uint2 raw = *reinterpret_cast<const uint2*>(x + m * ldx + 4 * c);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<float4*>(xs + m * K + swz<114>(4 * c)) = v;
  }
  __syncthreads();
  sums16<114>(xs, s16, MT * K);
  constexpr int kHold = MT <= 2 ? MT : 1;
  WideX<114> lx[kHold];
  if constexpr (MT <= 2) {
#pragma unroll
    for (int m = 0; m < MT; ++m) lx[m].load(xs + m * K, s16 + m * (K / 16), sb, lane);
  }
  for (; r < N; r += stride) {
    WideW<114> nxt;
    const int rn = r + stride;
    if (rn < N) nxt.load(w + (long)rn * kQ6RDenseRow, sb, lane, NSB);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v;
      if constexpr (MT <= 2) {
        v = sb_dot_q6r(cur, lane, lx[m]);
      } else {
        lx[0].load(xs + m * K, s16 + m * (K / 16), sb, lane);
        v = sb_dot_q6r(cur, lane, lx[0]);
      }
      v = warp_sum(v);
      if (lane == 0 && m < M) y[m * ldy + r] = __float2half(v);
    }
    cur = nxt;
  }
}

// Dense mat-vec for lane-8 formats (IQ*, Q8_0, IQ4_NL): y [M, N] = x [M, K] @ dequant(w)^T, M <= MT <= 4.
// One warp a row (grid-strided), lane l decodes the group of 8 columns 32 sb + l of each super-block once
// for all M rows. x staged fp32 with 4 floats of pad every 4 groups (distinct banks per warp phase).
__device__ __forceinline__ int l8x_pos(int G) { return 8 * G + 4 * (G >> 2); }
template <int TY, int MT>
__global__ void __launch_bounds__(kWarps * 32) l8_mv_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, int K,
    long ldx, long ldy, long rb) {
  extern __shared__ __align__(16) float xs[];
  const int KP = l8x_pos(K / 8);  // floats a staged row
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
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nsb = K / 256;
  for (int r = blockIdx.x * kWarps + warp; r < N; r += gridDim.x * kWarps) {
    const uint8_t* row = w + (long)r * rb;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
      const gguf_iq::L8 q = gguf_iq::lane8_raw<TY>(row + sb * gguf_iq::sb_bytes<TY>(), lane >> 2, lane & 3);
      const int xo = l8x_pos(32 * sb + lane);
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
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const float v = warp_sum(acc[m]);
      if (lane == 0 && m < M) y[m * ldy + r] = __float2half(v);
    }
  }
}

// Same for Q4_K / Q5_K rows of K = 2048 (8 super-blocks, raw GGUF layout; row stride rb).
template <int TY, int MT>
__global__ void __launch_bounds__(kWarps * 32) kq_mv_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, long ldx,
    long ldy, long rb) {
  constexpr int NSB = 8, K = NSB * 256;
  __shared__ __align__(16) float xs[MT * K];
  __shared__ float s16[MT * K / 16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sb = lane >> 2;
  const int stride = gridDim.x * kWarps;
  int r = blockIdx.x * kWarps + warp;
  WideW<TY> cur;
  if (r < N) cur.load(w + (long)r * rb, sb, lane, NSB);
  for (int i = threadIdx.x; i < MT * K / 4; i += kWarps * 32) {
    const int m = i / (K / 4), c = i % (K / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m < M) {
      const uint2 raw = *reinterpret_cast<const uint2*>(x + m * ldx + 4 * c);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<float4*>(xs + m * K + swz<TY>(4 * c)) = v;
  }
  __syncthreads();
  sums16<TY>(xs, s16, MT * K);
  constexpr int kHold = MT <= 2 ? MT : 1;
  WideX<TY> lx[kHold];
  if constexpr (MT <= 2) {
#pragma unroll
    for (int m = 0; m < MT; ++m) lx[m].load(xs + m * K, s16 + m * (K / 16), sb, lane);
  }
  for (; r < N; r += stride) {
    WideW<TY> nxt;
    const int rn = r + stride;
    if (rn < N) nxt.load(w + (long)rn * rb, sb, lane, NSB);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v;
      if constexpr (MT <= 2) {
        v = sb_dot_wide<TY>(cur, lane, lx[m]);
      } else {
        lx[0].load(xs + m * K, s16 + m * (K / 16), sb, lane);
        v = sb_dot_wide<TY>(cur, lane, lx[0]);
      }
      v = warp_sum(v);
      if (lane == 0 && m < M) y[m * ldy + r] = __float2half(v);
    }
    cur = nxt;
  }
}

template <int TY>
inline void launch_gate_up(int nsb, const __half* x, const uint8_t* w, const int32_t* ids, float* h, int routes,
                           int topk, int I, long eb, int rb, cudaStream_t st) {
  const dim3 grid((I + kWarps - 1) / kWarps, routes);
#define GU(NSB) gate_up_kernel<TY, NSB><<<grid, kWarps * 32, 0, st>>>(x, w, ids, h, topk, I, eb, rb)
  switch (nsb) {
    case 2: GU(2); break;
    case 4: GU(4); break;
    case 8: GU(8); break;
    case 10: GU(10); break;
    default: CHECK_HOST(false) << "gguf_moe_pascal: K must be 512, 1024, 2048 or 2560";
  }
#undef GU
}

template <int TY>
inline void launch_down(int nsb, const float* h, const uint8_t* w, const int32_t* ids, const float* wts, __half* out,
                        int tokens, int topk, int N, long eb, int rb, cudaStream_t st) {
  const dim3 grid((N + kWarps * kDownRows - 1) / (kWarps * kDownRows), tokens);
#define DN(NSB) down_kernel<TY, NSB><<<grid, kWarps * 32, 0, st>>>(h, w, ids, wts, out, topk, N, eb, rb)
  switch (nsb) {
    case 1: DN(1); break;
    case 2: DN(2); break;
    default: CHECK_HOST(false) << "gguf_moe_pascal: I must be 256 or 512";
  }
#undef DN
}

}  // namespace gguf_moe_pascal

// x [T, K] fp16; w1 [E, 2I, K/256*B1] u8; w2 [E, N, I/256*B2] u8; ids [T, topk] i32;
// wts [T, topk] f32; h [T*topk, I] f32 scratch; out [T, N] fp16
inline void gguf_moe_pascal_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView out,
    int64_t type1,
    int64_t type2) {
  using namespace host;
  using namespace gguf_moe_pascal;
  auto device = SymbolicDevice{};
  auto T_s = SymbolicSize{"T"}, K_s = SymbolicSize{"K"}, E_s = SymbolicSize{"E"}, E2_s = SymbolicSize{"E2"};
  auto R1_s = SymbolicSize{"2I"}, B1_s = SymbolicSize{"b1"}, N_s = SymbolicSize{"N"}, B2_s = SymbolicSize{"b2"};
  auto TK_s = SymbolicSize{"topk"}, RT_s = SymbolicSize{"routes"}, I_s = SymbolicSize{"I"};
  TensorMatcher({T_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(w1);
  TensorMatcher({E2_s, N_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({T_s, TK_s}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T_s, TK_s}).with_dtype<float>().with_device(device).verify(wts);
  TensorMatcher({RT_s, I_s}).with_dtype<float>().with_device(device).verify(h);
  TensorMatcher({T_s, N_s}).with_dtype<fp16_t>().with_device(device).verify(out);
  const int T = (int)T_s.unwrap(), K = (int)K_s.unwrap(), topk = (int)TK_s.unwrap();
  const int I = (int)I_s.unwrap(), N = (int)N_s.unwrap();
  CHECK_HOST(RT_s.unwrap() == (int64_t)T * topk && R1_s.unwrap() == 2 * I) << "gguf_moe_pascal: shapes";
  const bool flat2 = (I == 160 || I == 640) && (type2 == 20 || type2 == 142 || type2 == 2);
  CHECK_HOST(N == K && K % 256 == 0 && (((I == 512 || I == 256) && topk <= kMaxTopk) || (flat2 && topk <= 16)))
      << "gguf_moe_pascal: K % 256, I == 512 or 256 and topk <= 8, or I == 160 / 640 in blocks of 32 and topk <= 16";
  auto bytes = [](int64_t ty) -> int64_t {
    switch (ty) {
      case 12: return Fmt<12>::kBytes; case 13: return Fmt<13>::kBytes; case 14: return Fmt<14>::kBytes;
      case 8: return Fmt<8>::kBytes; case 20: return Fmt<20>::kBytes; case 16: return Fmt<16>::kBytes;
      case 17: return Fmt<17>::kBytes; case 18: return Fmt<18>::kBytes; case 19: return Fmt<19>::kBytes;
      case 21: return Fmt<21>::kBytes; case 121: return Fmt<121>::kBytes; case 22: return Fmt<22>::kBytes; case 23: return Fmt<23>::kBytes;
      case 29: return Fmt<29>::kBytes; case 2: return Fmt<2>::kBytes; case 142: return Fmt<142>::kBytes; default: return 0;
    }
  };
  // Q6R (114): 210 bytes a super-block rounded up to 16 per row (432 / 224)
  const int64_t b2 = type2 == 114 ? (210 * (I / 256) + 15) / 16 * 16 : I * bytes(type2) / 256;
  CHECK_HOST(bytes(type1) && b2 && type1 != 114) << "gguf_moe_pascal: unsupported expert type";
  CHECK_HOST(!(type2 == 14 && I != 512)) << "gguf_moe_pascal: raw Q6_K down needs I == 512";
  CHECK_HOST(B1_s.unwrap() == K / 256 * bytes(type1) && B2_s.unwrap() == b2)
      << "gguf_moe_pascal: packed row size";
  if (T == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W1 = static_cast<const uint8_t*>(w1.data_ptr());
  const auto* W2 = static_cast<const uint8_t*>(w2.data_ptr());
  const auto* ID = static_cast<const int32_t*>(ids.data_ptr());
  const auto* WT = static_cast<const float*>(wts.data_ptr());
  auto* H = static_cast<float*>(h.data_ptr());
  auto* O = static_cast<__half*>(out.data_ptr());
  const int rb1 = (int)B1_s.unwrap(), rb2 = (int)B2_s.unwrap();
  const long eb1 = (long)R1_s.unwrap() * rb1, eb2 = (long)N * rb2;
  const bool wide1 = (type1 == 12 || type1 == 13) && K == 2048;
  const bool wide2 = type2 == 12 || type2 == 13 || type2 == 114;
  if (wide1) {
    // few tokens: more blocks; more tokens: amortize the x staging over 4 pairs a warp
#define GUW(TY, P) gate_up_wide_kernel<TY, P><<<dim3((I + kWarps * P - 1) / (kWarps * P), T * topk), kWarps * 32, 0, st>>>(X, W1, ID, H, topk, I, eb1, rb1)
    if (T <= 2) { if (type1 == 12) GUW(12, 2); else GUW(13, 2); }
    else { if (type1 == 12) GUW(12, 4); else GUW(13, 4); }
#undef GUW
  } else switch (type1) {
#define GUT(TY) case TY: launch_gate_up<TY>(K / 256, X, W1, ID, H, T * topk, topk, I, eb1, rb1, st); break;
    GUT(12) GUT(13) GUT(14) GUT(2) GUT(8) GUT(20) GUT(16) GUT(17) GUT(18) GUT(19) GUT(21) GUT(121) GUT(22) GUT(23) GUT(29)
#undef GUT
    default: CHECK_HOST(false) << "gguf_moe_pascal: gate/up type";
  }
  if (flat2) {
#define DF(TY)                                                                                                        \
  case TY: {                                                                                                          \
    const dim3 gd((N + kWarps * kDownRows - 1) / (kWarps * kDownRows), T);                                            \
    if (I == 160) down_flat_kernel<TY, 160><<<gd, kWarps * 32, 0, st>>>(H, W2, ID, WT, O, topk, N, eb2, rb2);         \
    else down_flat_kernel<TY, 640><<<gd, kWarps * 32, 0, st>>>(H, W2, ID, WT, O, topk, N, eb2, rb2);                  \
  } break;
    switch (type2) { DF(20) DF(142) DF(2) }
#undef DF
  } else if (wide2) {
#define DW(TY, S)                                                                                      \
  down_wide_kernel<TY, S><<<dim3((N + kWarps * (8 / S) - 1) / (kWarps * (8 / S)), T), kWarps * 32, 0, st>>>( \
      H, W2, ID, WT, O, topk, N, eb2, rb2)
    if (I == 512) { if (type2 == 12) DW(12, 2); else if (type2 == 13) DW(13, 2); else DW(114, 2); }
    else { if (type2 == 12) DW(12, 1); else if (type2 == 13) DW(13, 1); else DW(114, 1); }
#undef DW
  } else switch (type2) {
#define DNT(TY) case TY: launch_down<TY>(I / 256, H, W2, ID, WT, O, T, topk, N, eb2, rb2, st); break;
    DNT(14) DNT(8) DNT(20) DNT(16) DNT(17) DNT(18) DNT(19) DNT(21) DNT(121) DNT(22) DNT(23) DNT(29)
#undef DNT
    default: CHECK_HOST(false) << "gguf_moe_pascal: down type";
  }
  CHECK_CUDA(cudaGetLastError());
}

/// y [M, N] = x [M, 2048] @ dequant(w[:N])^T, w: Q4_K / Q5_K rows; M <= 4.
inline void gguf_kq_mv_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y, int64_t type,
                           int64_t blocks) {
  using namespace host;
  using namespace gguf_moe_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"}, N_s = SymbolicSize{"N"}, W_s = SymbolicSize{"Nw"}, RB = SymbolicSize{"rb"};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"};
  TensorMatcher({M_s, 2048}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({W_s, RB}).with_dtype<uint8_t>().with_device(device).verify(w);
  TensorMatcher({M_s, N_s}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  const int M = (int)M_s.unwrap(), N = (int)N_s.unwrap();
  CHECK_HOST(M >= 1 && M <= 4 && (type == 12 || type == 13) && N <= (int)W_s.unwrap() && w.stride(1) == 1 &&
             (long)RB.unwrap() >= 8L * (type == 12 ? 144 : 176) && w.stride(0) % 16 == 0)
      << "gguf_kq_mv: 1 <= M <= 4, Q4_K / Q5_K, K = 2048, 16-byte rows";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks, (N + kWarps - 1) / kWarps));
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W = static_cast<const uint8_t*>(w.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap(), rb = (long)w.stride(0);
#define KM(T, MM) kq_mv_kernel<T, MM><<<g, kWarps * 32, 0, st>>>(X, W, Y, M, N, ldx, ldy, rb)
#define KT(T) if (M == 1) KM(T, 1); else if (M == 2) KM(T, 2); else KM(T, 4);
  if (type == 12) { KT(12) } else { KT(13) }
#undef KT
#undef KM
  CHECK_CUDA(cudaGetLastError());
}

/// y [M, N] = x [M, K] @ dequant(w[:N])^T for a lane-8 GGUF type; M <= 4, K % 256 == 0.
inline void gguf_l8_mv_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y, int64_t type,
                           int64_t blocks) {
  using namespace host;
  using namespace gguf_moe_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"}, K_s = SymbolicSize{"K"}, N_s = SymbolicSize{"N"}, W_s = SymbolicSize{"Nw"};
  auto RB = SymbolicSize{"rb"}, LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"}, LW = SymbolicSize{"ldw"};  // w may be a slice of wider rows
  TensorMatcher({M_s, K_s}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({W_s, RB}).with_strides({LW, 1}).with_dtype<uint8_t>().with_device(device).verify(w);
  TensorMatcher({M_s, N_s}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), N = (int)N_s.unwrap();
  const int sbb = gguf_iq::sb_bytes_rt((int)type);
  CHECK_HOST(M >= 1 && M <= 4 && K % 256 == 0 && sbb && N <= (int)W_s.unwrap() && w.stride(1) == 1 &&
             (long)RB.unwrap() >= (long)K / 256 * sbb)
      << "gguf_l8_mv: 1 <= M <= 4, K % 256, lane-8 type, shapes";
  const int MT = M == 1 ? 1 : M == 2 ? 2 : 4;
  const size_t smem = (size_t)MT * (8 * (K / 8) + 4 * (K / 32)) * sizeof(float);
  CHECK_HOST(smem <= 48 * 1024) << "gguf_l8_mv: x too large for smem";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks, (N + kWarps - 1) / kWarps));
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W = static_cast<const uint8_t*>(w.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap(), rb = (long)w.stride(0);
#define LM(T, MM) l8_mv_kernel<T, MM><<<g, kWarps * 32, smem, st>>>(X, W, Y, M, N, K, ldx, ldy, rb)
#define LT(T) case T: if (MT == 1) LM(T, 1); else if (MT == 2) LM(T, 2); else LM(T, 4); break;
  switch (type) { LT(8) LT(20) LT(16) LT(17) LT(18) LT(19) LT(21) LT(121) LT(22) LT(23) LT(29) }
#undef LT
#undef LM
  CHECK_CUDA(cudaGetLastError());
}

/// y [M, N] = x [M, 2048] @ dequant(w)^T, w: Q6R dense rows [N, 1680]; M <= 4.
inline void gguf_q6r_mv_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y, int64_t blocks) {
  using namespace host;
  using namespace gguf_moe_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"}, N_s = SymbolicSize{"N"};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"};
  TensorMatcher({M_s, 2048}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({N_s, kQ6RDenseRow}).with_dtype<uint8_t>().with_device(device).verify(w);
  TensorMatcher({M_s, N_s}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  const int M = (int)M_s.unwrap(), N = (int)N_s.unwrap();
  CHECK_HOST(M >= 1 && M <= 4) << "gguf_q6r_mv: 1 <= M <= 4";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks, (N + kWarps - 1) / kWarps));
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W = static_cast<const uint8_t*>(w.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap();
  switch (M) {
    case 1: q6r_mv_kernel<1><<<g, kWarps * 32, 0, st>>>(X, W, Y, M, N, ldx, ldy); break;
    case 2: q6r_mv_kernel<2><<<g, kWarps * 32, 0, st>>>(X, W, Y, M, N, ldx, ldy); break;
    default: q6r_mv_kernel<4><<<g, kWarps * 32, 0, st>>>(X, W, Y, M, N, ldx, ldy); break;
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
