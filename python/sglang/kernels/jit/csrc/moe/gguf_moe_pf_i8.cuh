// GGUF routed experts for prefill on Turing (sm_75), int8 tensor cores.
//
// Same tiles and launches as gemm_mma_kernel, but the weights never become fp16: the GGUF integers are
// rescaled to int8 with integer arithmetic (two values an IMAD), staged as bytes (half the shared-memory
// traffic of fp16) and multiplied by mma.m8n8k16 (as many products an instruction as fp16's m16n8k8, so the
// gain is in unpacking and staging, not in the products).
//
// A weight row and an activation row carry one scale a group of G columns. Sums are exact int32 inside a
// group and fp32 across groups. G = 0: one group, the whole row, so no fp32 accumulators at all.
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
// 32-column blocks a step: one pair of barriers a step
#ifndef SGLANG_I8_SW
#define SGLANG_I8_SW 1
#endif
constexpr int SW = SGLANG_I8_SW;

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

// bound on |w| over 32-column blocks b0 .. b1 - 1 of a packed row
template <int TY>
__device__ __forceinline__ float row_bound(const uint8_t* row, int b0, int b1, int NSB) {
  float m = 0.f;
  if constexpr (is_flat<TY>()) {
    constexpr int B = gguf_iq::sb_bytes<TY>() / 8;
    for (int b = b0; b < b1; ++b) m = fmaxf(m, fabsf(gguf_iq::ld_f16(row + b * B)));
    return m * flat_max<TY>();
  } else {
    for (int sb = b0 >> 3; sb < (b1 + 7) >> 3; ++sb) {
      if constexpr (is_kq<TY>()) {
        const uint8_t* b = row + sb * (TY == 12 ? 144 : 176);
        const uint4 h = __ldg((const uint4*)b);
        const float d = __half2float(__ushort_as_half((unsigned short)(h.x & 0xFFFF)));
        const float dm = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
        // the real range of each 32-column sub-block: -dm m .. d sc top - dm m
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (8 * sb + j < b0 || 8 * sb + j >= b1) continue;
          const int sh8 = 8 * (j & 3), by = (h.y >> sh8) & 255, bz = (h.z >> sh8) & 255, bw = (h.w >> sh8) & 255;
          const int sc = j < 4 ? (by & 63) : ((bw & 15) | ((by >> 6) << 4));
          const int mn = j < 4 ? (bz & 63) : ((bw >> 4) | ((bz >> 6) << 4));
          const float lo = dm * i2f(mn);
          m = fmaxf(m, fmaxf(fabsf(lo), fabsf(d * i2f(sc) * (TY == 12 ? 15.f : 31.f) - lo)));
        }
      } else if constexpr (TY == 114) {
        const uint4 sc = __ldg((const uint4*)(row + 192 * NSB + 16 * sb));
        const uint32_t w[4] = {sc.x, sc.y, sc.z, sc.w};
        int a = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i)  // two scales a 32-column block
          if (8 * sb + (i >> 1) >= b0 && 8 * sb + (i >> 1) < b1) a = max(a, abs((int)(int8_t)((w[i >> 2] >> (8 * (i & 3))) & 255)));
        m = fmaxf(m, 32.f * a * fabsf(gguf_iq::ld_f16(row + 208 * NSB + 2 * sb)));
      } else {  // IQ: d * largest scale * largest grid value
        const uint8_t* b = row + (long)sb * gguf_iq::sb_bytes<TY>();
        constexpr float top = TY == 121 || TY == 21 ? 31.f * 15.f : TY == 18 ? 15.5f * .5f * 62.f : TY == 23 ? 32.f * 127.f : 15.5f * .25f * 43.f;
        m = fmaxf(m, fabsf(gguf_iq::ld_f16(TY == 121 ? b + 108 : b)) * top);
      }
    }
    return m;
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

__device__ __forceinline__ void ldm2(uint32_t (&r)[2], const void* sp) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(sp);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void mma_i8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  // sm_75 has m8n8k16 for int8 (m16n8k16 starts at sm_80): one for token rows 0-7, one for 8-15
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(b));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
               : "+r"(c[2]), "+r"(c[3]) : "r"(a1), "r"(b));
}

// Threads 0-127 stage a token each, 128-255 unpack a weight row each; warp w multiplies tokens 16 w .. + 15
// with all 128 rows. A step is 32 columns: two 16-byte stores a row.
template <int TY, int MODE, bool FOLD>
__global__ void __launch_bounds__(kThreads) gemm_i8_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ As_, const uint8_t* __restrict__ W, long eb, int rb,
    const int32_t* __restrict__ list, const int4* __restrict__ tiles, const int32_t* __restrict__ ntiles,
    const float* __restrict__ wts, __half* __restrict__ out, int ldo, int K, int G, int I, int topk) {
  constexpr int NB = TBN / 16;
  __shared__ __align__(16) uint4 As[TBT][2 * SW];
  __shared__ __align__(16) uint4 Ws[TBN][2 * SW];
  __shared__ float Sa[TBT], Sw[TBN];
  if ((int)blockIdx.x >= ntiles[0]) return;
  const int4 tile = tiles[blockIdx.x];
  const int p0 = tile.y, cnt = tile.z;
  const int tid = threadIdx.x, lane = tid & 31, mt = tid >> 5, row = tid & 127;
  const bool wside = tid >= 128;
  const int nst = K / 32, gst = G / 32, NSB = K >> 8;
  const uint8_t* wr = nullptr;
  const uint4* arow = nullptr;
  const float* asc = nullptr;
  Raw r0, r1;
  float inv = 0.f, S = 0.f;
  if (wside) {
    const int wrow = MODE == 0 ? (int)blockIdx.y * 64 + (row & 63) + (row >= 64 ? I : 0) : (int)blockIdx.y * TBN + row;
    wr = W + tile.x * eb + (long)wrow * rb;
    load_raw<TY>(wr, 0, r0, NSB);
    load_raw<TY>(wr, 1, r1, NSB);
  } else {
#pragma unroll
    for (int h = 0; h < 2 * SW; ++h) As[row][h] = make_uint4(0, 0, 0, 0);
    if (row < cnt) {
      const long ar = MODE == 0 ? list[p0 + row] / topk : p0 + row;
      arow = reinterpret_cast<const uint4*>(A + ar * K);
      asc = As_ + ar * (K / G);
    }
  }
  int ic[2 * NB][4];
  float acc[FOLD ? 2 * NB : 1][4];
#pragma unroll
  for (int i = 0; i < 2 * NB; ++i)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      ic[i][c] = 0;
      if constexpr (FOLD) acc[i][c] = 0.f;
    }
  const bool live = mt * 16 < cnt;
  const int g8 = lane >> 2, t2 = 2 * (lane & 3);
  for (int st = 0; st < nst; st += SW) {
    uint4 v[2 * SW];
    const bool first = st % gst == 0;
    if (wside) {
      if (first) {
        S = row_bound<TY>(wr, st, min(st + gst, nst), NSB) * (1.f / QMAX);
        inv = S > 0.f ? 256.f / S : 0.f;
      }
#pragma unroll
      for (int i = 0; i < SW; ++i) {
        const int b = st + i;
        v[2 * i] = unpack16b<TY>(r0, 2 * b, inv);
        v[2 * i + 1] = unpack16b<TY>(r1, 2 * b + 1, inv);
        if (b + 1 < nst) {
          load_raw<TY>(wr, 2 * b + 2, r0, NSB);
          load_raw<TY>(wr, 2 * b + 3, r1, NSB);
        }
      }
    } else if (arow) {
#pragma unroll
      for (int h = 0; h < 2 * SW; ++h) v[h] = arow[2 * st + h];
    }
    __syncthreads();  // previous step's reads are done
    if (wside) {
#pragma unroll
      for (int h = 0; h < 2 * SW; ++h) Ws[row][h] = v[h];
      if (first) Sw[row] = S;
    } else if (arow) {
#pragma unroll
      for (int h = 0; h < 2 * SW; ++h) As[row][h] = v[h];
      if (first) Sa[row] = asc[st / gst];
    }
    __syncthreads();
    if (!live) continue;
#pragma unroll
    for (int h = 0; h < 2 * SW; ++h) {
      uint32_t a[2];
      ldm2(a, &As[mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)][h]);  // rows 0-7, rows 8-15
#pragma unroll
      for (int b = 0; b < 2 * NB; b += 4) {
        uint32_t w[4];
        ldm4(w, &Ws[8 * b + lane][h]);  // 32 weight rows, 8 a matrix
#pragma unroll
        for (int i = 0; i < 4; ++i) mma_i8(ic[b + i], a[0], a[1], w[i]);
      }
    }
    if constexpr (FOLD) {
      if ((st + SW) % gst == 0 || st + SW >= nst) {
        const float s0 = Sa[mt * 16 + g8], s1 = Sa[mt * 16 + g8 + 8];
#pragma unroll
        for (int i = 0; i < 2 * NB; ++i) {
          const float2 sw = *reinterpret_cast<const float2*>(&Sw[8 * i + t2]);
          acc[i][0] = fmaf((float)ic[i][0], s0 * sw.x, acc[i][0]);
          acc[i][1] = fmaf((float)ic[i][1], s0 * sw.y, acc[i][1]);
          acc[i][2] = fmaf((float)ic[i][2], s1 * sw.x, acc[i][2]);
          acc[i][3] = fmaf((float)ic[i][3], s1 * sw.y, acc[i][3]);
          ic[i][0] = ic[i][1] = ic[i][2] = ic[i][3] = 0;
        }
      }
    }
  }
  if (!live) return;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int m = mt * 16 + g8 + 8 * r;
    if (m >= cnt) break;
    half2* o = (half2*)(out + (long)(p0 + m) * ldo + blockIdx.y * (MODE == 0 ? 64 : TBN) + t2);
    auto val = [&](int i) {
      if constexpr (FOLD) return make_float2(acc[i][2 * r], acc[i][2 * r + 1]);
      const float2 sw = *reinterpret_cast<const float2*>(&Sw[8 * i + t2]);
      return make_float2((float)ic[i][2 * r] * (Sa[m] * sw.x), (float)ic[i][2 * r + 1] * (Sa[m] * sw.y));
    };
    if constexpr (MODE == 0) {
#pragma unroll
      for (int i = 0; i < NB; ++i) {
        const float2 g = val(i), u = val(NB + i);
        o[4 * i] = __floats2half2_rn(g.x / (1.f + __expf(-g.x)) * u.x, g.y / (1.f + __expf(-g.y)) * u.y);
      }
    } else {
      const float s = wts[list[p0 + m]];
#pragma unroll
      for (int i = 0; i < 2 * NB; ++i) {
        const float2 v = val(i);
        o[4 * i] = __floats2half2_rn(s * v.x, s * v.y);
      }
    }
  }
}

}  // namespace gguf_moe_i8

// As gguf_moe_pf_run with f16 = 2 (h [S, I], y [S, N] fp16, bt 128), plus
// xq [T, K] i8, xs [T, K / g1] f32, hq [S, I] i8, hs [S, I / g2] f32. g1 / g2: columns a scale covers (g = the row: no fold).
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
  CHECK_HOST(GA % (32 * gguf_moe_i8::SW) == 0 && GB % (32 * gguf_moe_i8::SW) == 0 && GA > 0 && GB > 0 && K % GA == 0 && I % GB == 0 && G1_s.unwrap() == K / GA && G2_s.unwrap() == I / GB)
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
#define GO(T_, M, D, A, AS, W, EB, RB, O, LD, KK, G)                                                                            \
  if (G == KK) gemm_i8_kernel<T_, M, false><<<D, kThreads, 0, st>>>(A, AS, W, EB, RB, L, TL, NT, WT, O, LD, KK, G, I, topk);  \
  else gemm_i8_kernel<T_, M, true><<<D, kThreads, 0, st>>>(A, AS, W, EB, RB, L, TL, NT, WT, O, LD, KK, G, I, topk)
  switch (type1) {
#define G1(T_) case T_: GO(T_, 0, d1, XQ, XS, W1, eb1, rb1, H, I, K, GA); break;
    G1(12) G1(13) G1(121) G1(21) G1(22) G1(23) G1(18) G1(2)
#undef G1
    default: CHECK_HOST(false) << "gguf_moe_i8: gate / up type " << type1;
  }
  quant_kernel<<<qgrid((long)S * (I / GB)), 256, 0, st>>>(H, HQ, HS, S, I, GB);
  switch (type2) {
#define G2(T_) case T_: GO(T_, 1, d2, HQ, HS, W2, eb2, rb2, Y, N, I, GB); break;
    G2(12) G2(13) G2(114) G2(20) G2(23) G2(142) G2(2)
#undef G2
    default: CHECK_HOST(false) << "gguf_moe_i8: down type " << type2;
  }
#undef GO
  sum_kernel<<<T, 256, 0, st>>>(Y, P, static_cast<__half*>(out.data_ptr()), N, topk);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
