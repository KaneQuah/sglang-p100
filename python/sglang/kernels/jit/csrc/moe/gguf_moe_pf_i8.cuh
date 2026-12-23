// GGUF routed experts for prefill on Turing (sm_75), int8 tensor cores.
//
// Same tiles and launches as gemm_mma_kernel, but the weights never become fp16: the GGUF integers are
// rescaled to int8 with integer arithmetic (two values an IMAD), staged as bytes (half the shared-memory
// traffic of fp16) and multiplied by mma.m8n8k16 (as many products an instruction as fp16's m16n8k8, so the
// gain is in unpacking and staging, not in the products).
//
// A weight row and an activation row carry one scale a group of G columns. Sums are exact int32 inside a
// group and fp32 across groups.
//
// Unpacking: a value is b * f + c with b a small unsigned integer. With S the group's scale the byte is the
// high half of b * round(256 f / S) + round(256 c / S) + 0x8080, minus 128. Two values share one 32-bit
// multiply-add: each lane's true result is inside 0 .. 65535, so nothing carries between the lanes.
#pragma once

#define SGLANG_MOE_PF_NO_RUN 1
#include "gguf_moe_pf_pascal.cuh"

namespace sglang {
namespace gguf_moe_i8 {
using namespace gguf_moe_pf;

constexpr int QMAX = 127;

__device__ __forceinline__ int iround(float x) { return __float_as_int(x + 12582912.f) - 0x4B400000; }

// ---------------------------------------------------------------- activations
// x [R, K] fp16 -> q [R, K] int8, s [R, K / G]: x ~ s q, s = max |x| over the group / 127
__global__ void quant_kernel(const __half* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, int R, int K, int G) {
  const int ng = K / G, warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  for (long i = warp; i < (long)R * ng; i += (long)gridDim.x * (blockDim.x / 32)) {
    const int r = (int)(i / ng), g = (int)(i % ng);
    const uint2* in = reinterpret_cast<const uint2*>(x + (long)r * K + g * G);
    float m = 0.f;
    for (int k = lane; k < G / 4; k += 32) {
      const float4 v = load4(reinterpret_cast<const __half*>(in + k));
      m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    const float S = m / QMAX, inv = m > 0.f ? QMAX / m : 0.f;
    if (lane == 0) s[(long)r * ng + g] = S;
    uint32_t* o = reinterpret_cast<uint32_t*>(q + (long)r * K + g * G);
    for (int k = lane; k < G / 4; k += 32) {
      const float4 v = load4(reinterpret_cast<const __half*>(in + k));
      o[k] = (iround(v.x * inv) & 255) | ((iround(v.y * inv) & 255) << 8) | ((iround(v.z * inv) & 255) << 16) |
             ((uint32_t)iround(v.w * inv) << 24);
    }
  }
}

// ---------------------------------------------------------------- weights
template <int TY>
constexpr bool is_kq() { return TY == 12 || TY == 13; }
// largest |b * f + c| / f of the types with one scale a 32-column block
template <int TY>
constexpr float flat_max() { return TY == 142 ? 2.f : TY == 2 ? 8.f : TY == 8 ? 128.f : 127.f; }
template <int TY>
constexpr bool is_flat() { return TY == 20 || TY == 142 || TY == 2 || TY == 8; }

// what a thread keeps of its row: the bytes of 16 columns, read a step ahead, and the super-block's header
struct Piece : Raw {
  gguf_iq::L8 l[2];
  uint32_t ix, sg, qh, sc;
  float d;
};
// tables of the grid types, in 32-bit words
template <int TY>
constexpr int grid_words() { return TY == 16 ? 512 : TY == 17 ? 1024 : TY == 18 ? 256 : TY == 21 || TY == 121 ? 512 : TY == 22 ? 2048 : TY == 19 || TY == 29 ? 4096 : 0; }
template <int TY>
__device__ __forceinline__ const uint32_t* grid_src() {
  using namespace gguf_iq;
  if constexpr (TY == 16) return (const uint32_t*)kIQ2XXS;
  else if constexpr (TY == 17) return (const uint32_t*)kIQ2XS;
  else if constexpr (TY == 18) return (const uint32_t*)kIQ3XXS;
  else if constexpr (TY == 22) return (const uint32_t*)kIQ2S;
  else if constexpr (TY == 19 || TY == 29) return (const uint32_t*)kIQ1S;
  else return (const uint32_t*)kIQ3S;
}
__device__ __forceinline__ uint32_t fsr(uint32_t lo, uint32_t hi, int sh) { return __funnelshift_r(lo, hi, sh); }
// n words from a 2-byte aligned address, as one or two 16-byte loads that stay inside the needed bytes' blocks
template <int N>
__device__ __forceinline__ void ld_words(const uint8_t* p, uint32_t (&o)[N]) {
  static_assert(N <= 5);
  const uintptr_t a = (uintptr_t)p;
  const uint4 x = __ldg((const uint4*)(a & ~(uintptr_t)15)), y = __ldg((const uint4*)((a + 4 * N - 1 - (N == 5 ? 2 : 0)) & ~(uintptr_t)15));
  const uint32_t w[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
  const int off = (int)(a & 15), wd = off >> 2, sh = 8 * (off & 3);
  // select words wd .. wd + N by two binary shifts
  uint32_t t[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) t[i] = (wd & 2) ? (i + 2 < 8 ? w[i + 2] : 0u) : w[i];
#pragma unroll
  for (int i = 0; i < 7; ++i) t[i] = (wd & 1) ? t[i + 1] : t[i];
#pragma unroll
  for (int i = 0; i < N; ++i) o[i] = fsr(t[i], t[i + 1], sh);
}
// columns 32 st + 16 h .. + 15 of a row; steps come in order, so what the last one had is not read again
template <int TY>
__device__ __forceinline__ void load16(const uint8_t* __restrict__ row, int st, Piece& r, int NSB, int h, const void* gt) {
  using namespace gguf_iq;
  const int sb = st >> 3, j = st & 7;
  if constexpr (TY == 12 || TY == 13) {
    const uint8_t* b = row + sb * (TY == 12 ? 144 : 176);
    if (j == 0) {
      r.hdr = __ldg((const uint4*)b);
      if constexpr (TY == 13) { r.h = __ldg((const uint4*)(b + 16 + 16 * h)); }
    }
    if ((j & 1) == 0) {
      const uint4* q = (const uint4*)(b + (TY == 12 ? 16 : 48) + 32 * (j >> 1));
      r.q = __ldg(q + h);
    }
  } else if constexpr (TY == 114) {
    const int n = j >> 2, q = j & 3;
    const uint8_t* base = row + 192 * sb;
    if (j == 0) {
      r.hdr = __ldg((const uint4*)(row + 192 * NSB + 16 * sb));
      r.s = __ldg((const unsigned short*)(row + 208 * NSB + 2 * sb));
    }
    if (q == 0) {
      r.h = __ldg((const uint4*)(base + 128 + 32 * n + 16 * h));
    }
    r.q = __ldg((const uint4*)(base + 64 * n + 32 * (q & 1) + 16 * h));
  } else if constexpr (TY == 20 || TY == 2) {  // d + 16 bytes: low nibbles columns 0-15, high 16-31
    uint32_t w[5];
    ld_words<5>(row + 18 * st, w);
    const float d = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF)));
    const uint32_t v[4] = {fsr(w[0], w[1], 16), fsr(w[1], w[2], 16), fsr(w[2], w[3], 16), fsr(w[3], w[4], 16)};
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int g = 2 * h + gi;
      const uint32_t a = (v[2 * (g & 1)] >> (4 * (g >> 1))) & 0x0F0F0F0Fu, b = (v[2 * (g & 1) + 1] >> (4 * (g >> 1))) & 0x0F0F0F0Fu;
      r.l[gi].w0 = TY == 20 ? iq4_lut(a) : a, r.l[gi].w1 = TY == 20 ? iq4_lut(b) : b;
      r.l[gi].s = 0, r.l[gi].f = d, r.l[gi].c = (TY == 20 ? -128.f : -8.f) * d;
    }
  } else if constexpr (TY == 142) {  // d + 8 bytes
    uint32_t w[3];
    ld_words<3>(row + 10 * st, w);
    const float d = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xFFFF)));
    const uint32_t v[2] = {fsr(w[0], w[1], 16), fsr(w[1], w[2], 16)};
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int g = 2 * h + gi;
      const uint32_t q = v[g >> 1] >> (16 * (g & 1)), q0 = q & 255u, q1 = (q >> 8) & 255u;
      r.l[gi].w0 = (q0 | (q0 << 6) | (q0 << 12) | (q0 << 18)) & 0x03030303u, r.l[gi].w1 = (q1 | (q1 << 6) | (q1 << 12) | (q1 << 18)) & 0x03030303u;
      r.l[gi].s = 0, r.l[gi].f = d, r.l[gi].c = -d;
    }
  } else if constexpr (TY == 22) {
    const uint8_t* b = row + 82 * sb;
    r.ix = ld_u16(b + 2 + 4 * j + 2 * h), r.sg = ld_u16(b + 34 + 4 * j + 2 * h);
    r.qh = __ldg(b + 66 + j), r.sc = __ldg(b + 74 + j);
    if (j == 0) r.d = ld_f16(b) * .25f;
  } else if constexpr (TY == 18 || TY == 21) {
    const uint8_t* b = row + sb * sb_bytes<TY>();
    r.ix = ld_u32_2(b + 2 + 8 * j + 4 * h);
    if (j == 0) r.d = ld_f16(b);
    if constexpr (TY == 18) r.sg = ld_u32_2(b + 66 + 4 * j);
    else {
      r.sg = ld_u16(b + 74 + 4 * j + 2 * h);
      r.qh = __ldg(b + 66 + j);
      if ((j & 1) == 0) r.sc = __ldg(b + 106 + (j >> 1));
    }
  } else {
    const uint8_t* b = row + sb * sb_bytes<TY>();
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) r.l[gi] = lane8_raw<TY, (grid_words<TY>() > 0)>(b, j, 2 * h + gi, gt);
  }
}
// the grid types' values: looked up in shared memory while unpacking, so no load waits for another
template <int TY>
__device__ __forceinline__ void look(Piece& r, int j, int h, const uint32_t* gt) {
  if constexpr (TY == 18 || TY == 21 || TY == 22) {
    using namespace gguf_iq;
    const float f = TY == 22 ? r.d * (.5f + i2f((r.sc >> (4 * h)) & 15)) : TY == 18 ? r.d * (.5f + i2f(r.sg >> 28)) * .5f
                             : r.d * i2f(1 + 2 * ((r.sc >> (4 * (j & 1))) & 15));
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int g = 2 * h + gi;
      L8& l = r.l[gi];
      l.c = 0.f, l.f = f;
      if constexpr (TY == 22) {
        const uint2 e = reinterpret_cast<const uint2*>(gt)[((r.ix >> (8 * gi)) & 255u) | ((r.qh << (8 - 2 * g)) & 0x300u)];
        l.w0 = e.x, l.w1 = e.y, l.s = (r.sg >> (8 * gi)) & 255u;
      } else {
        const uint32_t i2 = r.ix >> (16 * gi), a = i2 & 255u, b = (i2 >> 8) & 255u;
        if constexpr (TY == 18) l.w0 = gt[a], l.w1 = gt[b], l.s = ksign8((r.sg >> (7 * g)) & 127u);
        else l.w0 = gt[a | ((r.qh << (8 - 2 * g)) & 256u)], l.w1 = gt[b | ((r.qh << (7 - 2 * g)) & 256u)], l.s = (r.sg >> (8 * gi)) & 255u;
      }
    }
  }
}

// Bound on |w| over steps st .. st + n - 1 (one super-block; r is loaded for st, NSB as in load16)
template <int TY, bool TIGHT>
__device__ __forceinline__ float bound(const Piece& r, const uint8_t* row, int st, int n, int NSB) {
  using namespace gguf_iq;
  const int sb = st >> 3, j0 = st & 7;
  if constexpr (is_flat<TY>()) {
    constexpr int B = sb_bytes<TY>() / 8;
    float m = fabsf(TY == 8 ? ld_f16(row + st * B) : r.l[0].f);
#pragma unroll
    for (int i = 1; i < 8; ++i)
      if (i < n) m = fmaxf(m, fabsf(ld_f16(row + (st + i) * B)));
    return m * flat_max<TY>();
  } else if constexpr (is_kq<TY>()) {
    const float d = __half2float(__ushort_as_half((unsigned short)(r.hdr.x & 0xFFFF)));
    const float dm = __half2float(__ushort_as_half((unsigned short)(r.hdr.x >> 16)));
    float m = 0.f;
    // the real range of each 32-column sub-block: -dm m .. d sc top - dm m
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < j0 || j >= j0 + n) continue;
      const int sh8 = 8 * (j & 3), by = (r.hdr.y >> sh8) & 255, bz = (r.hdr.z >> sh8) & 255, bw = (r.hdr.w >> sh8) & 255;
      const int sc = j < 4 ? (by & 63) : ((bw & 15) | ((by >> 6) << 4));
      const int mn = j < 4 ? (bz & 63) : ((bw >> 4) | ((bz >> 6) << 4));
      const float lo = dm * i2f(mn);
      m = fmaxf(m, fmaxf(fabsf(lo), fabsf(d * i2f(sc) * (TY == 12 ? 15.f : 31.f) - lo)));
    }
    return m;
  } else if constexpr (TY == 114) {
    const uint32_t w[4] = {r.hdr.x, r.hdr.y, r.hdr.z, r.hdr.w};
    int a = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)  // two scales a 32-column block
      if (j >= j0 && j < j0 + n) {
        const uint32_t v = w[j >> 1] >> (16 * (j & 1));
        a = max(a, max(abs((int)(int8_t)(v & 255)), abs((int)(int8_t)((v >> 8) & 255))));
      }
    return 32.f * i2f(a) * fabsf(__half2float(__ushort_as_half((unsigned short)(r.s & 0xFFFF))));
  } else {  // grid types: d * the group's largest scale (TIGHT) or the largest possible one * the largest grid value
    const uint8_t* b = row + (long)sb * sb_bytes<TY>();
    int a = TIGHT ? 0 : TY == 23 ? 32 : TY == 19 || TY == 29 ? 7 : 15;  // largest scale code
#pragma unroll
    for (int i = 0; i < (TIGHT ? 8 : 0); ++i) {
      if (i >= n) break;
      const int j = j0 + i;
      if constexpr (TY == 21 || TY == 121) {  // a byte serves two steps, and groups start at even ones
        if ((i & 1) == 0) {
          const int v = __ldg(b + (TY == 21 ? 106 : 104) + (j >> 1));
          a = max(a, max(v & 15, v >> 4));
        }
      } else if constexpr (TY == 22 || TY == 17) {
        const int v = __ldg(b + (TY == 22 ? 74 : 66) + j);
        a = max(a, max(v & 15, v >> 4));
      } else if constexpr (TY == 18 || TY == 16) {
        a = max(a, (int)(ld_u16(b + (TY == 18 ? 68 + 4 * j : 8 + 8 * j)) >> 12));
      } else if constexpr (TY == 19) {
        a = max(a, (int)((ld_u16(b + 34 + 2 * j) >> 12) & 7));
      } else if constexpr (TY == 29) {  // two 3-bit scales a step, four in each of the words at 48
        const int v = ld_u16(b + 48 + 2 * (j >> 1)) >> (6 * (j & 1));
        a = max(a, max(v & 7, (v >> 3) & 7));
      } else {  // 23: 6 bits - 32
        const int lo = (__ldg(b + 4 + (j >> 1)) >> (4 * (j & 1))) & 15, hi = (ld_u16(b + 2) >> (2 * j)) & 3;
        a = max(a, abs((lo | (hi << 4)) - 32));
      }
    }
    const float s = i2f(a);
    if constexpr (TY == 29) {  // d in the top nibbles of the scale words; grid values are at most 1 + 1/8
      const uint32_t s01 = ld_u32_2(b + 48), s23 = ld_u32_2(b + 52);
      const uint32_t q = ((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) | ((s23 >> 4) & 0xF00u) | ((s23 >> 16) & 0xF000u);
      return fabsf(__half2float(__ushort_as_half((unsigned short)q))) * (2.f * s + 1.f) * 1.125f;
    } else {
      const float top = TY == 21 || TY == 121 ? (2.f * s + 1.f) * 15.f : TY == 19 ? (2.f * s + 1.f) * 1.125f : TY == 23 ? s * 127.f
                        : TY == 18 ? (s + .5f) * .5f * 62.f : (s + .5f) * .25f * 43.f;
      return fabsf(ld_f16(TY == 121 ? b + 108 : b)) * top;
    }
  }
}

// bytes 1 and 3 of a and b: k order a.lo, b.lo, a.hi, b.hi
__device__ __forceinline__ uint32_t pack_hi(uint32_t a, uint32_t b) { return __byte_perm(a, b, 0x7351) ^ 0x80808080u; }
__device__ __forceinline__ uint32_t lanes(uint32_t w, int a, int c) { return (w & 0x00FF00FFu) * (uint32_t)a + (uint32_t)c * 65537u; }

// columns 16 ks .. + 15 as 16 int8 in order; inv = 256 / S
template <int TY>
__device__ __forceinline__ uint4 unpack16b(const Raw& r, int ks, float inv) {
  uint32_t o[4];
  const int j = (ks >> 1) & 7, l1 = ks & 1;
  if constexpr (gguf_iq::is_l8x<TY>()) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const gguf_iq::L8& l = g ? r.b : r.a;
      const int a = iround(l.f * inv);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t w = i ? l.w1 : l.w0;
        if constexpr (gguf_iq::l8_no_c<TY>()) {
          // magnitude then sign: ~t is -t - 1, off by 1 / 256 of a step
          const uint32_t s = l.s >> (4 * i);
          const uint32_t m0 = ((s & 1u) | ((s & 4u) << 14)) * 0xFFFFu, m1 = (((s >> 1) & 1u) | ((s & 8u) << 13)) * 0xFFFFu;
          const uint32_t t0 = (((w & 0x00FF00FFu) * (uint32_t)a) ^ m0), t1 = ((((w >> 8) & 0x00FF00FFu) * (uint32_t)a) ^ m1);
          // the bias must not carry: xor-ed lanes are mod 65536, so add per lane
          o[2 * g + i] = pack_hi(((t0 & 0x7FFF7FFFu) + 0x00800080u) ^ (t0 & 0x80008000u) ^ 0x80008000u,
                                 ((t1 & 0x7FFF7FFFu) + 0x00800080u) ^ (t1 & 0x80008000u) ^ 0x80008000u);
        } else {
          const int c = iround(l.c * inv) + 0x8080;
          o[2 * g + i] = pack_hi(lanes(w, a, c), lanes(w >> 8, a, c));
        }
      }
    }
  } else {
    const uint32_t qw[4] = {r.q.x, r.q.y, r.q.z, r.q.w}, hw[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
    if constexpr (is_kq<TY>()) {
      const float d = __half2float(__ushort_as_half((unsigned short)(r.hdr.x & 0xFFFF)));
      const float dmin = __half2float(__ushort_as_half((unsigned short)(r.hdr.x >> 16)));
      const int sh8 = 8 * (j & 3);
      const int by = (r.hdr.y >> sh8) & 255, bz = (r.hdr.z >> sh8) & 255, bw = (r.hdr.w >> sh8) & 255;
      const int sc = j < 4 ? (by & 63) : ((bw & 15) | ((by >> 6) << 4));
      const int m = j < 4 ? (bz & 63) : ((bw >> 4) | ((bz >> 6) << 4));
      const int a = iround(d * i2f(sc) * inv), c = 0x8080 - iround(dmin * i2f(m) * inv);
      const int sh = 4 * (j & 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t x = (qw[i] >> sh) & 0x0F0F0F0Fu;
        if constexpr (TY == 13) x |= ((hw[i] >> j) & 0x01010101u) << 4;
        o[i] = pack_hi(lanes(x, a, c), lanes(x >> 8, a, c));
      }
    } else {  // 114: Q6R
      const int n = j >> 2, q = j & 3, si = 8 * n + 2 * q + l1;
      const uint32_t sw[4] = {r.hdr.x, r.hdr.y, r.hdr.z, r.hdr.w};
      const float d = __half2float(__ushort_as_half((unsigned short)(r.s & 0xFFFF)));
      const float f = d * (float)(int8_t)((sw[si >> 2] >> (8 * (si & 3))) & 255) * inv;
      const int a = iround(f), c = 0x8080 - iround(32.f * f), shl = 4 * (q >> 1), shh = 2 * q;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t x = ((qw[i] >> shl) & 0x0F0F0F0Fu) | (((hw[i] >> shh) & 0x03030303u) << 4);
        o[i] = pack_hi(lanes(x, a, c), lanes(x >> 8, a, c));
      }
    }
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

__device__ __forceinline__ void mma_i8(int (&c)[2], uint32_t a, uint32_t b) {
  // sm_75 has m8n8k16 for int8 (m16n8k16 starts at sm_80)
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}

constexpr int BIAS = 0x4B400000;  // the fp32 bits of 1.5 * 2^23: BIAS + n is the float 12582912 + n while |n| < 2^22

// A tile of up to 128 tokens x 128 weight rows (MODE 0: 64 gates and the same 64 ups; MODE 1: 128 rows of down).
// A step is 32 columns: all 256 threads unpack 16 of them, two threads a row, then warp w multiplies tokens
// 32 (w / 2) .. + 31 with 64 of the rows. (16 tokens x 128 rows a warp is as many products but reads the weights from
// shared memory twice as often.) G <= 256 keeps the biased int32 sums below 2^22.
template <int TY, int MODE>
__global__ void __launch_bounds__(kThreads, 1) gemm_i8_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ As, const uint8_t* __restrict__ W, long eb, int rb,
    const int32_t* __restrict__ list, const int4* __restrict__ tiles, const int32_t* __restrict__ ntiles,
    const float* __restrict__ wts, __half* __restrict__ out, int ldo, int K, int G, int I, int topk, bool tight) {
  constexpr int TG = 32, QS = TBT / TG / 2, RW = TBN / QS, NM = RW / 8, NA = TG / 8, GW = grid_words<TY>();
  __shared__ __align__(16) uint4 At[TBT][2];
  __shared__ __align__(16) uint4 Ws[TBN][2];
  __shared__ __align__(16) uint32_t Gt[GW ? GW : 1];
  __shared__ float Sa[TBT], Sw[TBN];
  if ((int)blockIdx.x >= ntiles[0]) return;
  const int4 tile = tiles[blockIdx.x];
  if constexpr (GW > 0) {
    for (int i = threadIdx.x; i < GW; i += kThreads) Gt[i] = __ldg(grid_src<TY>() + i);
    __syncthreads();
  }
  const int p0 = tile.y, cnt = tile.z, by = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, mt = w / QS, q = w % QS;
  const int nst = K / 32, gst = G / 32, NSB = K >> 8;
  const int row = tid >> 1, half = tid & 1, o = row % RW;
  // MODE 0: a warp's rows are RW / 2 gates and the same RW / 2 ups
  const int wrow = MODE == 0 ? by * (TBN / 2) + row / RW * (RW / 2) + o % (RW / 2) + (o >= RW / 2 ? I : 0) : by * TBN + row;
  const uint8_t* wr = W + tile.x * eb + (long)wrow * rb;
  Piece pc;
  load16<TY>(wr, 0, pc, NSB, half, Gt);
  const uint4* arow = nullptr;
  const float* asc = nullptr;
  uint4 an = make_uint4(0, 0, 0, 0);
  if (row < cnt) {
    const long t = MODE == 0 ? list[p0 + row] / topk : p0 + row;
    arow = reinterpret_cast<const uint4*>(A + t * K) + half;
    asc = As + t * (K / G);
    an = *arow;
  }
  const bool live = mt * TG < cnt;
  const int g8 = lane >> 2, t2 = 2 * (lane & 3);
  int ic[NA][NM][2];
  float acc[NA][NM][2];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int i = 0; i < NM; ++i) ic[a][i][0] = ic[a][i][1] = BIAS, acc[a][i][0] = acc[a][i][1] = 0.f;
  float inv = 0.f, S = 0.f, sa1 = 0.f;
  for (int st = 0; st < nst; ++st) {
    const bool first = (st & (gst - 1)) == 0;
    if (first) {
      S = (tight ? bound<TY, true>(pc, wr, st, min(gst, nst - st), NSB) : bound<TY, false>(pc, wr, st, min(gst, nst - st), NSB)) * (1.f / QMAX);
      inv = S > 0.f ? 256.f / S : 0.f;
      if (arow && half) sa1 = *asc++;
    }
    look<TY>(pc, st & 7, half, Gt);
    if constexpr (gguf_iq::is_l8x<TY>()) pc.a = pc.l[0], pc.b = pc.l[1];
    const uint4 v = unpack16b<TY>(pc, 2 * st + half, inv), av = an;
    if (st + 1 < nst) {  // in flight during this step
      load16<TY>(wr, st + 1, pc, NSB, half, Gt);
      if (arow) an = arow[2 * st + 2];
    }
    __syncthreads();  // the previous step's reads are done
    Ws[row][half] = v;
    if (arow) At[row][half] = av;
    if (first && half) {
      Sw[row] = S;
      if (arow) Sa[row] = sa1;
    }
    __syncthreads();
    if (!live) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t a[NA];
      ldm4(a, &At[mt * TG + (lane & (TG - 1))][h]);
#pragma unroll
      for (int m = 0; m < NM; m += 4) {
        uint32_t u[4];
        ldm4(u, &Ws[q * RW + 8 * m + lane][h]);  // 32 weight rows, 8 a matrix
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int k = 0; k < NA; ++k) mma_i8(ic[k][m + i], a[k], u[i]);
      }
    }
    if (((st + 1) & (gst - 1)) == 0 || st + 1 == nst) {
      float sa[NA];
#pragma unroll
      for (int k = 0; k < NA; ++k) sa[k] = Sa[mt * TG + 8 * k + g8];
#pragma unroll
      for (int i = 0; i < NM; ++i) {
        const float2 sw = *reinterpret_cast<const float2*>(&Sw[q * RW + 8 * i + t2]);
#pragma unroll
        for (int k = 0; k < NA; ++k) {
          acc[k][i][0] = fmaf(__int_as_float(ic[k][i][0]) - 12582912.f, sa[k] * sw.x, acc[k][i][0]);
          acc[k][i][1] = fmaf(__int_as_float(ic[k][i][1]) - 12582912.f, sa[k] * sw.y, acc[k][i][1]);
          ic[k][i][0] = ic[k][i][1] = BIAS;
        }
      }
    }
  }
  if (!live) return;
#pragma unroll
  for (int k = 0; k < NA; ++k) {
    const int m = mt * TG + 8 * k + g8;
    if (m >= cnt) break;
    half2* o = (half2*)(out + (long)(p0 + m) * ldo + (MODE == 0 ? by * (TBN / 2) + q * (RW / 2) : by * TBN + q * RW) + t2);
    if constexpr (MODE == 0) {
#pragma unroll
      for (int i = 0; i < NM / 2; ++i) {
        const float *g = acc[k][i], *u = acc[k][NM / 2 + i];
        o[4 * i] = __floats2half2_rn(g[0] / (1.f + __expf(-g[0])) * u[0], g[1] / (1.f + __expf(-g[1])) * u[1]);
      }
    } else {
      const float s = wts[list[p0 + m]];
#pragma unroll
      for (int i = 0; i < NM; ++i) o[4 * i] = __floats2half2_rn(s * acc[k][i][0], s * acc[k][i][1]);
    }
  }
}

}  // namespace gguf_moe_i8

// As gguf_moe_pf_run with f16 = 2 (h [S, I], y [S, N] fp16, bt 128), plus
// xq [T, K] i8, xs [T, K / g1] f32, hq [S, I] i8, hs [S, I / g2] f32. g1 / g2: columns a scale covers (64, 128 or 256).
inline void gguf_moe_i8_run(
    tvm::ffi::TensorView x, tvm::ffi::TensorView w1, tvm::ffi::TensorView w2, tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts, tvm::ffi::TensorView list, tvm::ffi::TensorView pos, tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView ntiles, tvm::ffi::TensorView h, tvm::ffi::TensorView y, tvm::ffi::TensorView xq,
    tvm::ffi::TensorView xs, tvm::ffi::TensorView hq, tvm::ffi::TensorView hs, tvm::ffi::TensorView out, int64_t type1,
    int64_t type2, int64_t g1, int64_t g2) {
  using namespace host;
  using namespace gguf_moe_i8;
  auto device = SymbolicDevice{};
  auto T_s = SymbolicSize{"T"}, K_s = SymbolicSize{"K"}, E_s = SymbolicSize{"E"}, R1_s = SymbolicSize{"2I"};
  auto B1_s = SymbolicSize{"b1"}, N_s = SymbolicSize{"N"}, B2_s = SymbolicSize{"b2"}, TK_s = SymbolicSize{"topk"};
  auto S_s = SymbolicSize{"S"}, I_s = SymbolicSize{"I"}, MT_s = SymbolicSize{"maxT"}, G1_s = SymbolicSize{"g1"}, G2_s = SymbolicSize{"g2"};
  TensorMatcher({T_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(w1);
  TensorMatcher({E_s, N_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({T_s, TK_s}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T_s, TK_s}).with_dtype<float>().with_device(device).verify(wts);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(list);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(pos);
  TensorMatcher({MT_s, 4}).with_dtype<int32_t>().with_device(device).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ntiles);
  TensorMatcher({S_s, I_s}).with_dtype<fp16_t>().with_device(device).verify(h);
  TensorMatcher({S_s, N_s}).with_dtype<fp16_t>().with_device(device).verify(y);
  TensorMatcher({T_s, K_s}).with_dtype<int8_t>().with_device(device).verify(xq);
  TensorMatcher({T_s, G1_s}).with_dtype<float>().with_device(device).verify(xs);
  TensorMatcher({S_s, I_s}).with_dtype<int8_t>().with_device(device).verify(hq);
  TensorMatcher({S_s, G2_s}).with_dtype<float>().with_device(device).verify(hs);
  TensorMatcher({T_s, N_s}).with_dtype<fp16_t>().with_device(device).verify(out);
  const int T = (int)T_s.unwrap(), K = (int)K_s.unwrap(), topk = (int)TK_s.unwrap(), E = (int)E_s.unwrap();
  const int I = (int)I_s.unwrap(), N = (int)N_s.unwrap(), S = (int)S_s.unwrap(), GA = (int)g1, GB = (int)g2;
  CHECK_HOST(S == T * topk && R1_s.unwrap() == 2 * I && I % 128 == 0 && N % 128 == 0) << "gguf_moe_i8: shapes";
  CHECK_HOST((GA == 64 || GA == 128 || GA == 256) && (GB == 64 || GB == 128 || GB == 256) && K % GA == 0 && I % GB == 0 && G1_s.unwrap() == K / GA && G2_s.unwrap() == I / GB)
      << "gguf_moe_i8: scale groups";
  CHECK_HOST(MT_s.unwrap() >= (S + 127) / 128 + E) << "gguf_moe_i8: tiles scratch too small";
  if (T == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* ID = static_cast<const int32_t*>(ids.data_ptr());
  const auto* WT = static_cast<const float*>(wts.data_ptr());
  auto* L = static_cast<int32_t*>(list.data_ptr());
  auto* P = static_cast<int32_t*>(pos.data_ptr());
  auto* TL = static_cast<int4*>(tiles.data_ptr());
  auto* NT = static_cast<int32_t*>(ntiles.data_ptr());
  auto* H = static_cast<__half*>(h.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  auto *XQ = static_cast<int8_t*>(xq.data_ptr()), *HQ = static_cast<int8_t*>(hq.data_ptr());
  auto *XS = static_cast<float*>(xs.data_ptr()), *HS = static_cast<float*>(hs.data_ptr());
  const auto* W1 = static_cast<const uint8_t*>(w1.data_ptr());
  const auto* W2 = static_cast<const uint8_t*>(w2.data_ptr());
  const int rb1 = (int)B1_s.unwrap(), rb2 = (int)B2_s.unwrap();
  const long eb1 = (long)R1_s.unwrap() * rb1, eb2 = (long)N * rb2;
  prep_kernel<<<1, 1024, 3 * E * sizeof(int), st>>>(ID, S, E, 128, L, P, TL, NT);
  auto qgrid = [](long n) { return (int)std::min<long>(1024, (n + 7) / 8); };
  quant_kernel<<<qgrid((long)T * (K / GA)), 256, 0, st>>>(static_cast<const __half*>(x.data_ptr()), XQ, XS, T, K, GA);
  const int maxT = (S + 127) / 128 + E;
  const dim3 d1(maxT, I / 64), d2(maxT, N / 128);
#define GO(T_, M, D, A, AS, W, EB, RB, O, LD, KK, G, TI) \
  gemm_i8_kernel<T_, M><<<D, kThreads, 0, st>>>(A, AS, W, EB, RB, L, TL, NT, WT, O, LD, KK, G, I, topk, TI)
  // gate / up scales from the real block scales when down is a grid type too (the error would pass 2e-2); 5-10% slower
  const bool tight = type2 == 16 || type2 == 17 || type2 == 18 || type2 == 21 || type2 == 121 || type2 == 22;
  switch (type1) {
#define G1(T_) case T_: GO(T_, 0, d1, XQ, XS, W1, eb1, rb1, H, I, K, GA, tight); break;
    G1(12) G1(13) G1(121) G1(21) G1(22) G1(23) G1(18) G1(2) G1(16) G1(17) G1(19) G1(29)
#undef G1
    default: CHECK_HOST(false) << "gguf_moe_i8: gate / up type " << type1;
  }
  quant_kernel<<<qgrid((long)S * (I / GB)), 256, 0, st>>>(H, HQ, HS, S, I, GB);
  switch (type2) {
#define G2(T_) case T_: GO(T_, 1, d2, HQ, HS, W2, eb2, rb2, Y, N, I, GB, true); break;
    G2(12) G2(13) G2(114) G2(20) G2(23) G2(142) G2(2) G2(16) G2(17) G2(18) G2(21) G2(121) G2(22)
#undef G2
    default: CHECK_HOST(false) << "gguf_moe_i8: down type " << type2;
  }
#undef GO
  sum_kernel<<<T, 256, 0, st>>>(Y, P, static_cast<__half*>(out.data_ptr()), N, topk);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
