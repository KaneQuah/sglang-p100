// Whole Qwen MoE block for a verify window of 2-16 rows on Pascal, GGUF K-quant experts whose rows are
// split over two cards (256 gate and up rows here, 256-wide down rows). Five launches:
//
//   in      router logits (fp16), this card's shared-expert gate|up rows, the shared expert's gate
//   route   softmax top-8 of each row; the (row, expert) pairs grouped by expert into tiles of up to 4
//   gu, dn  gate|up and down of the routed experts: a weight row is decoded once for its whole tile
//   out     sum of a row's 8 experts + the shared expert's down rows
//
// gguf_moe_block_pascal.cuh is faster for 1-2 rows; past those its per-row work grows faster.
//
// The grouping, gu and dn are Project Neo's window kernels (kqwin.cuh, with helpers of kq.cuh, ls.cuh and
// q8l.cuh), adapted to fp16 activations and to weights stored [expert, gate rows then up rows]:
//
//   MIT License. Copyright (c) 2026 JahadTK
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
//   to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of
//   the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//   THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
//   IN THE SOFTWARE.
#pragma once

#include <cuda_fp16.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

#include "gguf_moe_rows_pascal.cuh"

namespace sglang {
namespace gguf_moe_window {

constexpr int kMaxT = 16, kTopk = 8, kMaxPairs = kMaxT * kTopk;
constexpr int kK = 2048, kNE = 256, kSI = 256;
constexpr int KQ_M = 256;  // rows of an expert's half, and values of a down row
constexpr int KW_C = 4;    // pairs a tile
constexpr int KW_NW = 16, KW_GW = 8, KW_PARTS = 4;  // warps a block of dn and gu; jobs a tile

struct GTile {
  int e, start, cnt;
};

// ---- Neo: loads and decoding of a lane's slice of 64 consecutive values -----------------------------

__device__ __forceinline__ uint4 ld128(const uint8_t* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) {
  unsigned short v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

constexpr int Q4K = 12, Q5K = 13, Q6K = 14;
template <int T> __host__ __device__ constexpr int sb_bytes() { return T == Q4K ? 144 : T == Q5K ? 176 : 210; }
template <int T> __host__ __device__ constexpr int rb_gu() { return 8 * sb_bytes<T>(); }
template <int T> __host__ __device__ constexpr int rb_dn() { return (sb_bytes<T>() + 15) / 16 * 16; }
template <int T> __host__ __device__ constexpr int n_groups() { return T == Q6K ? 4 : 2; }  // scales a slice

template <int T>
struct KqRaw {
  uint4 q[T == Q6K ? 4 : 2];
  uint4 h[T == Q4K ? 1 : 2];  // high bits
  uint4 s;                    // Q4_K, Q5_K: d, dmin, scales; Q6_K: .x the slice's 4 scales, .y d
};
template <int T>
__device__ __forceinline__ void kq_load(const uint8_t* __restrict__ b, int g, KqRaw<T>& r) {
  if constexpr (T == Q6K) {
#pragma unroll
    for (int k = 0; k < 4; ++k) r.q[k] = ld128(b + 64 * (g >> 1) + 16 * k);
#pragma unroll
    for (int k = 0; k < 2; ++k) r.h[k] = ld128(b + 128 + 32 * (g >> 1) + 16 * k);
    r.s.x = ld32(b + 192 + 4 * g);
    r.s.y = ld16(b + 208);
  } else {
    r.s = ld128(b);
    constexpr int Q0 = T == Q4K ? 16 : 48;
#pragma unroll
    for (int k = 0; k < 2; ++k) r.q[k] = ld128(b + Q0 + 32 * g + 16 * k);
    if constexpr (T == Q5K) {
#pragma unroll
      for (int k = 0; k < 2; ++k) r.h[k] = ld128(b + 16 + 16 * k);
    }
  }
}
__device__ __forceinline__ uint32_t kq_w(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

// 32 values (half hf of slice g) as 16 fp16 pairs: a quant v in the low bits of an fp16 is the denormal
// v 2^-24, exactly (Q4_K, hf = 1: v 2^-20), so nothing is converted
template <int T>
__device__ __forceinline__ void kw_h2(const KqRaw<T>& r, int g, int hf, uint32_t (&f)[16]) {
  const int s = ((T == Q5K ? 2 * g + hf : 4 * (g & 1) + 2 * hf) + 28) & 31;  // turns the high bits to bits 4 (and 5)
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    if constexpr (T == Q4K) {
      const uint32_t w = kq_w(r.q[jj / 4], jj % 4), mk = hf ? 0x00f000f0u : 0x000f000fu;
      f[2 * jj] = w & mk;
      f[2 * jj + 1] = (w >> 8) & mk;
    } else {
      const uint32_t w = T == Q5K ? kq_w(r.q[jj / 4], jj % 4) >> (4 * hf) : kq_w(r.q[2 * hf + jj / 4], jj % 4) >> (4 * (g & 1));
      const uint32_t h = kq_w(r.h[jj / 4], jj % 4);
      const uint32_t b = (w & 0x0f0f0f0fu) | (__funnelshift_rc(h, h, s) & (T == Q5K ? 0x10101010u : 0x30303030u));
      f[2 * jj] = __byte_perm(b, 0u, 0x4240);
      f[2 * jj + 1] = __byte_perm(b, 0u, 0x4341);
    }
  }
}
// scales d and mins m of a slice's groups (Q4_K, Q5_K: 2 of 32 values; Q6_K: 4 of 16, m the offset)
template <int T>
__device__ __forceinline__ void kw_scales(const KqRaw<T>& r, int g, float (&d)[n_groups<T>()], float (&m)[n_groups<T>()]) {
  if constexpr (T == Q6K) {
    const float d0 = __half2float(__ushort_as_half((unsigned short)r.s.y));
#pragma unroll
    for (int k = 0; k < 4; ++k) d[k] = d0 * (float)(int8_t)(r.s.x >> (8 * k)), m[k] = 32.f * d[k];
  } else {
    const float da = __half2float(__ushort_as_half((unsigned short)(r.s.x & 0xffff))), dm = __half2float(__ushort_as_half((unsigned short)(r.s.x >> 16)));
    const uint32_t u0 = r.s.y, u1 = r.s.z, u2 = r.s.w;
    const uint32_t sc = g < 2 ? u0 & 0x3f3f3f3fu : (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
    const uint32_t mn = g < 2 ? u1 & 0x3f3f3f3fu : ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
    const int sh = 16 * (g & 1);
    d[0] = da * (float)((sc >> sh) & 63), d[1] = da * (float)((sc >> (sh + 8)) & 63);
    m[0] = dm * (float)((mn >> sh) & 63), m[1] = dm * (float)((mn >> (sh + 8)) & 63);
  }
}
// Where entry i (8 values) of a column lies: the 8 entries a lane reads for its slice are a stride of slices
// apart, so that neighbouring lanes read different banks of shared memory.
template <int NS> __host__ __device__ constexpr int kw_at(int i) { return (i % 8) * (NS / 8) + i / 8; }

// a lane's 64 weights against NC columns: xs[c][8 values each] from entry e on, inverse scales xi[c][e / 32],
// sums of a scale's values sx[c][..]
template <int T, int NC, int KC, int NS, int NX>
__device__ __forceinline__ void kw_slice(const KqRaw<T>& r, int g, int e, const uint4 (&xs)[KC][NS], const float (&xi)[KC][NX],
                                         const float (&sx)[KC][NS / 2], float (&acc)[NC]) {
  using H2 = __half2;
  // Quants minus half their range, and fp16 sums of 16 values at most: summed as they are, 32 at a time, their
  // large sums cancel against the mins and the error is 2.8 times as large.
  constexpr int CEN = T == Q4K ? 8 : T == Q5K ? 16 : 32;
  float d[n_groups<T>()], m[n_groups<T>()];
  kw_scales<T>(r, g, d, m);
#pragma unroll
  for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    uint32_t f[16];
    kw_h2<T>(r, g, hf, f);
    const uint32_t cen = (T == Q4K && hf ? 16 * CEN : CEN) * 0x10001u;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const H2 v = __hsub2(*(const H2*)&f[k], *(const H2*)&cen);  // exact
      f[k] = *(const uint32_t*)&v;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const float s = xi[c][e / 32];
      H2 t[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint4 a = xs[c][(4 * hf + 2 * q) * (NS / 8) + e / 8], b = xs[c][(4 * hf + 2 * q + 1) * (NS / 8) + e / 8];
        const uint32_t x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        t[q] = __hmul2(*(const H2*)&f[8 * q], *(const H2*)&x[0]);
#pragma unroll
        for (int k = 1; k < 8; ++k) t[q] = __hfma2(*(const H2*)&f[8 * q + k], *(const H2*)&x[k], t[q]);
      }
      if constexpr (T == Q6K) {
        acc[c] += (__low2float(t[0]) + __high2float(t[0])) * (d[2 * hf] * s);  // the format's offset is CEN
        acc[c] += (__low2float(t[1]) + __high2float(t[1])) * (d[2 * hf + 1] * s);
      } else {
        const float w = (__low2float(t[1]) + __high2float(t[1])) + (__low2float(t[0]) + __high2float(t[0]));
        acc[c] += w * (d[hf] * (T == Q4K && hf ? s * 0x1p-4f : s)) - (m[hf] - CEN * d[hf]) * sx[c][(e >> 2) + hf];
      }
    }
  }
}

__device__ __forceinline__ void load8(const float* p, float4& a, float4& b) {
  a = __ldcg(reinterpret_cast<const float4*>(p));
  b = __ldcg(reinterpret_cast<const float4*>(p) + 1);
}
__device__ __forceinline__ void load8(const __half* p, float4& a, float4& b) {
  const uint4 r = __ldcg(reinterpret_cast<const uint4*>(p));
  const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x)), v1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y)),
               v2 = __half22float2(*reinterpret_cast<const __half2*>(&r.z)), v3 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
  a = make_float4(v0.x, v0.y, v1.x, v1.y);
  b = make_float4(v2.x, v2.y, v3.x, v3.y);
}

// a warp stages 256 activations as fp16, times a power of two that puts the largest in [2^14, 2^15);
// xi undoes it and the quants' 2^-24; sums of 16 values (Q6_K) or 32
template <int T, int KC, int NS, int NX, typename F>
__device__ __forceinline__ void kw_stage(const F* p, int lane, int c, int h, uint4 (&xs)[KC][NS], float (&xi)[KC][NX], float (&sx)[KC][NS / 2]) {
  float4 a, b;
  load8(p + 8 * lane, a, b);
  float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const int e = mx > 0.f && mx < INFINITY ? min(max(141 - (int)((__float_as_uint(mx) >> 23) & 255), -90), 90) : 0;  // 141 = 127 + 14
  const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
  const __half2 h0 = __floats2half2_rn(a.x * sc, a.z * sc), h1 = __floats2half2_rn(a.y * sc, a.w * sc),
                h2 = __floats2half2_rn(b.x * sc, b.z * sc), h3 = __floats2half2_rn(b.y * sc, b.w * sc);
  xs[c][kw_at<NS>(32 * h + lane)] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
  if (lane == 0) xi[c][h] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
  float s = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  if (T != Q6K) s += __shfl_xor_sync(0xffffffffu, s, 2);
  constexpr int G = T == Q6K ? 2 : 4;  // lanes a sum
  if (lane % G == 0) sx[c][32 / G * h + lane / G] = s;
}

// reduce-scatter over the lanes: each half keeps its half of the G values
template <int H, int O, int G>
__device__ __forceinline__ void rs_stage(float (&w)[G], int lane) {
  if constexpr (H >= 1 && O >= 1) {
    const bool up = lane & O;
#pragma unroll
    for (int i = 0; i < H; ++i) {
      const float send = up ? w[i] : w[i + H], keep = up ? w[i + H] : w[i];
      w[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
    rs_stage<H / 2, O / 2>(w, lane);
  }
}
template <int N> struct KwN { static constexpr int value = N; };
template <class F>
__device__ __forceinline__ void kw_width(int n, F& f) {
  if (n == 1) f(KwN<1>{});
  else if (n == 2) f(KwN<2>{});
  else f(KwN<4>{});
}

// h[pair][256] = silu(gate x) (up x). A job: a quarter of the rows for a tile
template <int T>
__global__ void __launch_bounds__(KW_GW * 32, 1) gu_kernel(const uint8_t* __restrict__ W, const __half* __restrict__ x, const int* __restrict__ order,
                                                           const GTile* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ h) {
  __shared__ uint4 xs[KW_C][256];
  __shared__ float xi[KW_C][8], sx[KW_C][128];
  __shared__ int pr[KW_C];
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = *ntiles * KW_PARTS;
  constexpr int UP = KQ_M / KW_PARTS, NU = UP / KW_GW;  // rows of a job, rounds
  for (int j = blockIdx.x; j < jobs; j += gridDim.x) {
    const GTile tl = tiles[j / KW_PARTS];
    const int u0 = (j % KW_PARTS) * UP + wi;
    const uint32_t bo = (lane >> 2) * sb_bytes<T>();
    KqRaw<T> rw;
    auto fetch = [&](int up, int u) { kq_load<T>(W + ((uint32_t)((2 * tl.e + up) * KQ_M + u) * rb_gu<T>() + bo), lane & 3, rw); };
    fetch(0, u0);
    if (threadIdx.x < tl.cnt) pr[threadIdx.x] = order[tl.start + threadIdx.x];
    __syncthreads();
    for (int q = wi; q < tl.cnt * 8; q += KW_GW) kw_stage<T>(x + (size_t)(pr[q / 8] / 8) * kK + 256 * (q % 8), lane, q / 8, q % 8, xs, xi, sx);
    __syncthreads();
    auto rows = [&](auto w) {
      constexpr int NC = decltype(w)::value;
      for (int i = 0; i < NU; ++i) {
        const int u = u0 + i * KW_GW;
        float ag[NC], au[NC];
        KqRaw<T> cur = rw;
        fetch(1, u);
        kw_slice<T, NC, KW_C>(cur, lane & 3, 8 * lane, xs, xi, sx, ag);
        cur = rw;
        fetch(0, i + 1 < NU ? u + KW_GW : u);
        kw_slice<T, NC, KW_C>(cur, lane & 3, 8 * lane, xs, xi, sx, au);
        rs_stage<NC / 2, 16>(ag, lane);
        rs_stage<NC / 2, 16>(au, lane);
        float vg = ag[0], vu = au[0];
#pragma unroll
        for (int o = 16 / NC; o; o >>= 1) vg += __shfl_xor_sync(0xffffffffu, vg, o), vu += __shfl_xor_sync(0xffffffffu, vu, o);
        const int c = lane / (32 / NC);
        if (lane % (32 / NC) == 0 && c < tl.cnt) h[(size_t)pr[c] * KQ_M + u] = vg / (1.f + __expf(-vg)) * vu;
      }
    };
    kw_width(tl.cnt, rows);
    __syncthreads();
  }
}

// yp[pair][2048] = down h: eight rows a warp, a row's 256 values on four lanes
template <int T>
__global__ void __launch_bounds__(KW_NW * 32, 1) dn_kernel(const uint8_t* __restrict__ Wd, const float* __restrict__ h, const int* __restrict__ order,
                                                           const GTile* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ yp) {
  __shared__ uint4 xs[KW_C][32];
  __shared__ float xi[KW_C][1], sx[KW_C][16];
  __shared__ int pr[KW_C];
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = *ntiles * KW_PARTS;
  constexpr int M = kK, RP = M / KW_PARTS, NU = RP / (8 * KW_NW);
  for (int j = blockIdx.x; j < jobs; j += gridDim.x) {
    const GTile tl = tiles[j / KW_PARTS];
    const int r0 = (j % KW_PARTS) * RP + 8 * wi + (lane >> 2);
    KqRaw<T> rw;
    auto fetch = [&](int r) { kq_load<T>(Wd + (size_t)(uint32_t)(tl.e * M + r) * rb_dn<T>(), lane & 3, rw); };
    fetch(r0);
    if (threadIdx.x < tl.cnt) pr[threadIdx.x] = order[tl.start + threadIdx.x];
    __syncthreads();
    if (wi < tl.cnt) kw_stage<T>(h + (size_t)pr[wi] * KQ_M, lane, wi, 0, xs, xi, sx);
    __syncthreads();
    auto rows = [&](auto w) {
      constexpr int NC = decltype(w)::value;
      for (int i = 0; i < NU; ++i) {
        const int r = r0 + i * 8 * KW_NW;
        float a[NC];
        const KqRaw<T> cur = rw;
        fetch(i + 1 < NU ? r + 8 * KW_NW : r);
        kw_slice<T, NC, KW_C>(cur, lane & 3, 8 * (lane & 3), xs, xi, sx, a);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          float v = a[c];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (!(lane & 3) && c < tl.cnt) yp[(size_t)pr[c] * M + r] = v;
        }
      }
    };
    kw_width(tl.cnt, rows);
    __syncthreads();
  }
}

// ---- the rest of the block ---------------------------------------------------------------------------

struct In {
  const __half *x, *rw, *sgw;  // [T, 2048], [256, 2048], [2048]
  const uint8_t* sgu;          // Q8_0R: shared gate rows 0..255, up 256..511
  long sgu_rb;
  float *lg, *hsh, *sg;        // [T, 256], [T, 256], [T]
  int T;
};

// grid (blocks, T / 4 rounded up): four rows a block
__global__ void __launch_bounds__(256) in_kernel(const In p) {
  using namespace gguf_moe_block;
  constexpr int MT = 4;
  __shared__ __align__(16) float sm[MT * 2048];
  const int t0 = blockIdx.y * MT, lane = threadIdx.x & 31;
  stage_a<MT>(p.x + (long)t0 * 2048, p.T - t0, sm);
  __syncthreads();
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), W = gridDim.x * 8;
  auto of = [&](const float (&a)[MT]) { return lane == 0 ? a[0] : lane == 1 ? a[1] : lane == 2 ? a[2] : a[3]; };
  const bool mine = lane < MT && t0 + lane < p.T;
  for (int task = gw; task < kNE + kSI + 1; task += W) {
    float a[MT];
    if (task < kNE) {
      dot_h16<MT>(p.rw + (long)task * 2048, sm, lane, a);
      warp_sum_n<MT>(a);
      if (mine) p.lg[(t0 + lane) * kNE + task] = __half2float(__float2half(of(a)));  // the separate router's logits are fp16
    } else if (task < kNE + kSI) {
      const int j = task - kNE;
      float u[MT];
      dot_q8r<MT>(p.sgu + (long)j * p.sgu_rb, sm, lane, a);
      dot_q8r<MT>(p.sgu + (long)(kSI + j) * p.sgu_rb, sm, lane, u);
      warp_sum_n<MT>(a);
      warp_sum_n<MT>(u);
      if (mine) {
        const float g = of(a);
        p.hsh[(t0 + lane) * kSI + j] = g / (1.f + __expf(-g)) * of(u);
      }
    } else {
      dot_h16<MT>(p.sgw, sm, lane, a);
      warp_sum_n<MT>(a);
      if (mine) p.sg[t0 + lane] = 1.f / (1.f + __expf(-of(a)));
    }
  }
}

// One block, a warp a row: softmax top-8 of its 256 logits (route_kernel's picks and weights, renormalized).
// Then Neo's k_kw_tiles: order[pos] = pair (t * 8 + k), sorted by expert; tiles {expert, first pos, pairs}.
// Rows from *ntok on are padding: no pairs, weights 0.
// PICKS (gguf_moe_stream_pascal.cuh): no tiles; order[t * 8 + k] is pick k of row t, and a padding row gets sg -1.
template <bool PICKS>
__global__ void route_kernel(const float* __restrict__ lg, const int* __restrict__ ntok, int T, float* __restrict__ wt, int* __restrict__ order,
                             GTile* __restrict__ tiles, int* __restrict__ ntiles, float* __restrict__ sg) {
  __shared__ int id[kMaxPairs], first[kMaxPairs];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, p = threadIdx.x;
  const int tn = ntok ? min(T, *ntok) : T, np = tn * kTopk;
  if (p < kMaxPairs) first[p] = 0;
  if (warp < tn) {
    float v[8], e[8], mx = -INFINITY, sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = __ldcg(lg + warp * kNE + lane + 32 * i);
      v[i] = a != a ? -1e30f : a;
      mx = fmaxf(mx, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += e[i] = __expf(v[i] - mx);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    float selw = 0.f, tot = 0.f;
    int seli = 0;
    for (int k = 0; k < kTopk; ++k) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (v[i] > bv) bv = v[i], bi = lane + 32 * i;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
      }
      float pr = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (lane + 32 * i == bi) pr = e[i] / sum, v[i] = -INFINITY;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) pr += __shfl_xor_sync(0xffffffffu, pr, o);
      tot += pr;
      if (lane == k) selw = pr, seli = bi;
    }
    if (lane < kTopk) {
      wt[warp * kTopk + lane] = selw / (tot > 0.f ? tot : 1.f);
      id[warp * kTopk + lane] = seli;
    }
  } else if (warp < T && lane < kTopk) {
    wt[warp * kTopk + lane] = 0.f;
  }
  __syncthreads();
  if constexpr (PICKS) {
    if (p < T * kTopk) order[p] = p < np ? id[p] : 0;
    if (p >= tn && p < T) sg[p] = -1.f;
    return;
  }
  int at = 0;
  bool head = false;
  int same = 0, rank = 0;
  if (p < np) {
    int less = 0;
    for (int q = 0; q < np; ++q) {
      const int d = id[q] - id[p];
      less += d < 0;
      same += d == 0;
      rank += d == 0 && q < p;
    }
    at = less + rank;
    order[at] = p;
    head = rank % KW_C == 0;
    first[at] = head;
  }
  __syncthreads();
  if (p < np) {
    int n = 0, all = 0;
    for (int q = 0; q < np; ++q) n += first[q] && q < at, all += first[q];
    if (head) tiles[n] = GTile{id[p], at, min(KW_C, same - rank)};
    if (p == 0) *ntiles = all;
  } else if (p == 0) {
    *ntiles = 0;
  }
}

// out[t, n] = sum_k wt[t, k] yp[t, k, n] + sg[t] (shared down row n . hsh[t]); 8 rows a warp, 4 lanes a row
__global__ void __launch_bounds__(256) out_kernel(const uint8_t* __restrict__ sdn, long sdn_rb, const float* __restrict__ yp, const float* __restrict__ wt,
                                                  const float* __restrict__ hsh, const float* __restrict__ sg, const int* __restrict__ ntok, int T,
                                                  __half* __restrict__ out) {
  using gguf_moe_block::s8f_i;
  __shared__ __align__(16) float hs[kMaxT * kSI];
  for (int i = threadIdx.x; i < T * kSI / 4; i += blockDim.x) reinterpret_cast<float4*>(hs)[i] = __ldcg(reinterpret_cast<const float4*>(hsh) + i);
  const int lane = threadIdx.x & 31, il = lane & 3, tn = ntok ? min(T, *ntok) : T;
  const int n = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 8 + (lane >> 2);
  const uint8_t* row = sdn + (long)n * sdn_rb + 64 * il;
  uint4 q[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) q[k] = __ldg(reinterpret_cast<const uint4*>(row) + k);
  const __half* dp = reinterpret_cast<const __half*>(sdn + (long)n * sdn_rb + kSI) + 2 * il;
  const float d[2] = {__half2float(__ldg(dp)), __half2float(__ldg(dp + 1))};
  __syncthreads();
  for (int t = 0; t < T; ++t) {
    float v = 0.f;
    if (t < tn) {
      float a[2] = {0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t w[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float4 xv = *reinterpret_cast<const float4*>(hs + t * kSI + 64 * il + 16 * k + 4 * c);
          float s = a[k >> 1];
          s = fmaf(s8f_i(w[c], 0), xv.x, s);
          s = fmaf(s8f_i(w[c], 1), xv.y, s);
          s = fmaf(s8f_i(w[c], 2), xv.z, s);
          a[k >> 1] = fmaf(s8f_i(w[c], 3), xv.w, s);
        }
      }
      v = __ldcg(sg + t) * fmaf(d[0], a[0], d[1] * a[1]);
#pragma unroll
      for (int k = 2 * il; k < 2 * il + 2; ++k) v = fmaf(__ldcg(wt + t * kTopk + k), __ldcg(yp + (long)(t * kTopk + k) * kK + n), v);
    }
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if (il == 0) out[(long)t * kK + n] = __float2half(v);
  }
}

// scratch layout (4-byte words)
struct Scr {
  static constexpr int lg = 0, hsh = lg + kMaxT * kNE, sg = hsh + kMaxT * kSI, wt = sg + kMaxT, order = wt + kMaxPairs,
                       tiles = order + kMaxPairs, ntiles = tiles + 3 * kMaxPairs, h = ntiles + 16, yp = h + kMaxPairs * KQ_M,
                       total = yp + kMaxPairs * kK;
};

}  // namespace gguf_moe_window

/// words of scratch gguf_moe_window_run needs
inline int64_t gguf_moe_window_scratch() { return gguf_moe_window::Scr::total; }

/// x [T, 2048] fp16, 1 <= T <= 16 -> out [T, 2048] fp16: this rank's partial MoE block output. rw [256, 2048], sgw [2048] fp16;
/// sgu [512, *], sdn [2048, *] Q8_0R; w1 [256, 512, 8 b1], w2 [256, 2048, b2] whole experts' halves; type1 12 / 13, type2 12 / 13 /
/// 114 (Q6_K in rows of 224 bytes); ntok: rows that are not padding (use_ntok = 0: all); blocks: of the in, gu and dn kernels.
inline void gguf_moe_window_run(tvm::ffi::TensorView x, tvm::ffi::TensorView rw, tvm::ffi::TensorView sgw, tvm::ffi::TensorView sgu, tvm::ffi::TensorView sdn,
                                tvm::ffi::TensorView w1, tvm::ffi::TensorView w2, tvm::ffi::TensorView ntok, tvm::ffi::TensorView scr, tvm::ffi::TensorView out,
                                int64_t type1, int64_t type2, int64_t use_ntok, int64_t blocks_in, int64_t blocks) {
  using namespace host;
  using namespace gguf_moe_window;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  const auto u8 = DLDataType{kDLUInt, 8, 1};
  auto T_ = SymbolicSize{"T"}, S = SymbolicSize{"scratch"}, B1 = SymbolicSize{"b1"}, B2 = SymbolicSize{"b2"}, SU = SymbolicSize{"su"}, SD = SymbolicSize{"sd"};
  TensorMatcher({T_, kK}).with_dtype(f16).with_device(device).verify(x);
  TensorMatcher({T_, kK}).with_dtype(f16).with_device(device).verify(out);
  TensorMatcher({kNE, kK}).with_dtype(f16).with_device(device).verify(rw);
  TensorMatcher({kK}).with_dtype(f16).with_device(device).verify(sgw);
  TensorMatcher({2 * kSI, SU}).with_dtype(u8).with_device(device).verify(sgu);
  TensorMatcher({kK, SD}).with_dtype(u8).with_device(device).verify(sdn);
  TensorMatcher({kNE, 2 * KQ_M, B1}).with_dtype(u8).with_device(device).verify(w1);
  TensorMatcher({kNE, kK, B2}).with_dtype(u8).with_device(device).verify(w2);
  TensorMatcher({S}).with_dtype(DLDataType{kDLInt, 32, 1}).with_device(device).verify(scr);
  const int T = (int)T_.unwrap();
  CHECK_HOST(T >= 1 && T <= kMaxT && S.unwrap() >= Scr::total) << "gguf_moe_window: 1-16 rows";
  CHECK_HOST((type1 == 12 && B1.unwrap() == rb_gu<Q4K>()) || (type1 == 13 && B1.unwrap() == rb_gu<Q5K>())) << "gguf_moe_window: gate/up type";
  CHECK_HOST((type2 == 12 && B2.unwrap() == rb_dn<Q4K>()) || (type2 == 13 && B2.unwrap() == rb_dn<Q5K>()) ||
             (type2 == 114 && B2.unwrap() == rb_dn<Q6K>())) << "gguf_moe_window: down type";
  auto* I = static_cast<int*>(scr.data_ptr());
  auto* F = reinterpret_cast<float*>(I);
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int* nt = use_ntok ? static_cast<const int*>(ntok.data_ptr()) : nullptr;
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto *W1 = static_cast<const uint8_t*>(w1.data_ptr()), *W2 = static_cast<const uint8_t*>(w2.data_ptr());
  const In p{X, static_cast<const __half*>(rw.data_ptr()), static_cast<const __half*>(sgw.data_ptr()), static_cast<const uint8_t*>(sgu.data_ptr()),
             (long)sgu.stride(0), F + Scr::lg, F + Scr::hsh, F + Scr::sg, T};
  auto* tiles = reinterpret_cast<GTile*>(I + Scr::tiles);
  int *order = I + Scr::order, *ntiles = I + Scr::ntiles;
  const int nb = (int)blocks;
  in_kernel<<<dim3((int)blocks_in, (T + 3) / 4), 256, 0, st>>>(p);
  route_kernel<false><<<1, max(T, 4) * 32, 0, st>>>(F + Scr::lg, nt, T, F + Scr::wt, order, tiles, ntiles, nullptr);
  if (type1 == 12) gu_kernel<Q4K><<<nb, KW_GW * 32, 0, st>>>(W1, X, order, tiles, ntiles, F + Scr::h);
  else gu_kernel<Q5K><<<nb, KW_GW * 32, 0, st>>>(W1, X, order, tiles, ntiles, F + Scr::h);
  if (type2 == 12) dn_kernel<Q4K><<<nb, KW_NW * 32, 0, st>>>(W2, F + Scr::h, order, tiles, ntiles, F + Scr::yp);
  else if (type2 == 13) dn_kernel<Q5K><<<nb, KW_NW * 32, 0, st>>>(W2, F + Scr::h, order, tiles, ntiles, F + Scr::yp);
  else dn_kernel<Q6K><<<nb, KW_NW * 32, 0, st>>>(W2, F + Scr::h, order, tiles, ntiles, F + Scr::yp);
  out_kernel<<<kK / 64, 256, 0, st>>>(static_cast<const uint8_t*>(sdn.data_ptr()), (long)sdn.stride(0), F + Scr::yp, F + Scr::wt, F + Scr::hsh,
                                      F + Scr::sg, nt, T, static_cast<__half*>(out.data_ptr()));
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
