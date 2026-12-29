// GGUF IQ / Q8_0 / IQ4_NL weights, 8 consecutive columns at a time: columns 32 ib + 8 g
// .. + 7 of a 256-column super-block (ib < 8 sub-blocks of 32, g < 4 groups of 8).
// lane8_raw returns the 8 values as unsigned bytes w (w0 = values 0-3, w1 = 4-7), a sign
// mask s (bit k: value k negative) and an affine map: value_k = f * (+-byte_k) + c.
// Shared by the decode mat-vec (gguf_moe_pascal.cuh) and the grouped prefill
// (gguf_moe_pf_tiles.cuh).
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "gguf_iq_grids.cuh"

namespace gguf_iq {

template <int TY>
constexpr bool is_lane8() {
  return TY == 8 || TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 20 || TY == 21 || TY == 121 || TY == 22 ||
         TY == 23 || TY == 29 || TY == 42;
}

// lane-8 decode also of raw Q6_K rows (fused block gate / up and prefill; the per-op decode
// kernels keep their own Q6_K layout)
template <int TY>
constexpr bool is_l8x() {
  return is_lane8<TY>() || TY == 14;
}

// bytes per 256 columns
template <int TY>
constexpr int sb_bytes() {
  return TY == 14 ? 210 : TY == 12 ? 144 : TY == 8 ? 272 : TY == 20 ? 144 : TY == 16 ? 66 : TY == 17 ? 74 : TY == 18 ? 98 : TY == 19 ? 50
       : TY == 21 ? 110 : TY == 121 ? 112 : TY == 22 ? 82 : TY == 23 ? 136 : TY == 29 ? 56 : TY == 42 ? 72 : 0;
}

template <int K>
__device__ __forceinline__ float ubyte_f(uint32_t v) {  // byte K of v as an exact float (2^23 + b - 2^23)
  return __int_as_float((int)__byte_perm(v, 0x4B000000u, 0x7440 | K)) - 8388608.f;
}
__device__ __forceinline__ float ubyte_fi(uint32_t v, int k) {
  return __int_as_float((int)__byte_perm(v, 0x4B000000u, 0x7440 | k)) - 8388608.f;
}

// llama.cpp ksigns: 7 stored sign bits, the 8th makes the count even
__device__ __forceinline__ uint32_t ksign8(uint32_t s7) { return s7 | ((__popc(s7) & 1) << 7); }

// Row bytes are read from global memory, or from shared memory through SmemRow (a row staged by its warp).
struct SmemRow {
  const uint8_t* p;
  __device__ __forceinline__ SmemRow operator+(int i) const { return {p + i}; }
};
template <typename V>
__device__ __forceinline__ V ld_as(const uint8_t* p) { return __ldg(reinterpret_cast<const V*>(p)); }
template <typename V>
__device__ __forceinline__ V ld_as(SmemRow r) { return *reinterpret_cast<const V*>(r.p); }
template <typename P>
__device__ __forceinline__ uint32_t ld_u8(P p) { return ld_as<uint8_t>(p); }
template <typename P>
__device__ __forceinline__ uint32_t ld_u16(P p) { return ld_as<uint16_t>(p); }
template <typename P>
__device__ __forceinline__ uint32_t ld_u32_2(P p) { return ld_u16(p) | (ld_u16(p + 2) << 16); }
template <typename P>
__device__ __forceinline__ float ld_f16(P p) {
  return __half2float(__ushort_as_half((unsigned short)ld_u16(p)));
}

// IQ4_NL values + 128 as bytes, looked up 4 nibbles (one per byte of q, < 16) at a time
__device__ __forceinline__ uint32_t iq4_lut(uint32_t q) {
  // kvalues + 128: 1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
  const uint32_t t0 = 0x3f2d1801u, t1 = 0x766a5d4fu, t2 = 0xa6998d81u, t3 = 0xf1d9c5b5u;
  const uint32_t c = q | (q >> 4);
  const uint32_t sel = (c & 0xffu) | ((c >> 8) & 0xff00u);
  const uint32_t lo = __byte_perm(t0, t1, sel & 0x7777u), hi = __byte_perm(t2, t3, sel & 0x7777u);
  const uint32_t m = ((q >> 3) & 0x01010101u) * 0xffu;
  return (lo & ~m) | (hi & m);
}

// types whose lane8_raw affine term c is always 0 (signed grids): callers skip the x sum
template <int TY>
__device__ __host__ constexpr bool l8_no_c() {
  return TY == 16 || TY == 17 || TY == 18 || TY == 21 || TY == 121 || TY == 22 || TY == 42;
}

// Q2_0: 8 values of 2 bits (0..3, value = d (q - 1)), one a byte of w0 (0-3) and w1 (4-7)
__device__ __forceinline__ uint2 q2_spread(uint32_t q16) {
  uint32_t a = q16 & 0xffu, b = q16 >> 8;
  a |= a << 12, b |= b << 12;
  return make_uint2((a | (a << 6)) & 0x03030303u, (b | (b << 6)) & 0x03030303u);
}
// |q - 1| * 16 in each byte: clear of the smallest fp16 numbers where a byte becomes one (gguf_l8_mv.cuh)
__device__ __forceinline__ uint32_t q2_size(uint32_t q) {
  return ((~q & 0x01010101u) << 4) | ((q & (q >> 1) & 0x01010101u) << 5);
}
// 0x80 in each byte with q = 0, the one negative value
__device__ __forceinline__ uint32_t q2_sign(uint32_t q) { return (~(q | (q >> 1)) & 0x01010101u) << 7; }

struct L8 {
  uint32_t w0, w1, s;
  float f, c;
};

template <int TY, typename P>
__device__ __forceinline__ L8 lane8_raw(P sb, int ib, int g) {
  L8 r;
  r.s = 0;
  r.c = 0.f;
  if constexpr (TY == 12) {  // Q4_K: d, dmin, 6-bit scales and mins [12], nibbles [128]; 64 columns share 32 bytes
    const int j = ib & 3, sh = 4 * (ib & 1);
    const P sc = sb + 4, q = sb + 16 + 32 * (ib >> 1) + 8 * g;
    const uint32_t s0 = ld_u8(sc + j), m0 = ld_u8(sc + 4 + j), hi = ld_u8(sc + 8 + j);
    const uint32_t scale = ib < 4 ? s0 & 63 : (hi & 15) | ((s0 >> 6) << 4);
    const uint32_t min = ib < 4 ? m0 & 63 : (hi >> 4) | ((m0 >> 6) << 4);
    r.w0 = (ld_u32_2(q) >> sh) & 0x0F0F0F0Fu;
    r.w1 = (ld_u32_2(q + 4) >> sh) & 0x0F0F0F0Fu;
    r.f = ld_f16(sb) * (float)scale;
    r.c = -(ld_f16(sb + 2) * (float)min);
  } else if constexpr (TY == 14) {  // Q6_K: ql[128] | qh[64] | scales int8[16] | d; one scale for the 8
    const int h = ib >> 2, qt = ib & 3, l0 = 8 * g;
    const P ql = sb + 64 * h + 32 * (qt & 1) + l0;
    const P qh = sb + 128 + 32 * h + l0;
    const uint32_t ns = 4 * (qt >> 1), hs = 2 * qt;
    r.w0 = ((ld_u32_2(ql) >> ns) & 0x0F0F0F0Fu) | (((ld_u32_2(qh) >> hs) & 0x03030303u) << 4);
    r.w1 = ((ld_u32_2(ql + 4) >> ns) & 0x0F0F0F0Fu) | (((ld_u32_2(qh + 4) >> hs) & 0x03030303u) << 4);
    r.f = ld_f16(sb + 208) * (float)(int8_t)ld_u8(sb + 192 + 8 * h + (g >> 1) + 2 * qt);
    r.c = -32.f * r.f;
  } else if constexpr (TY == 8) {  // Q8_0: int8 -> (v ^ 0x80) = v + 128
    const P b = sb + 34 * ib;
    const P q = b + 2 + 8 * g;
    r.w0 = ld_u32_2(q) ^ 0x80808080u;
    r.w1 = ld_u32_2(q + 4) ^ 0x80808080u;
    r.f = ld_f16(b);
    r.c = -128.f * r.f;
  } else if constexpr (TY == 20 || TY == 23) {  // IQ4_NL / IQ4_XS: nibble -> kvalues + 128
    P q = sb;
    if constexpr (TY == 20) {
      const P b = sb + 18 * ib;
      q = b + 2 + 8 * (g & 1);
      r.f = ld_f16(b);
    } else {
      const uint32_t lo = (ld_u8(sb + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
      const uint32_t hi = (ld_u16(sb + 2) >> (2 * ib)) & 3;
      r.f = ld_f16(sb) * (float)((int)(lo | (hi << 4)) - 32);
      q = sb + 8 + 16 * ib + 8 * (g & 1);
    }
    const uint32_t sh = 4 * (g >> 1);
    r.w0 = iq4_lut((ld_u32_2(q) >> sh) & 0x0F0F0F0Fu);
    r.w1 = iq4_lut((ld_u32_2(q + 4) >> sh) & 0x0F0F0F0Fu);
    r.c = -128.f * r.f;
  } else if constexpr (TY == 42) {  // Q2_0: blocks of 64 columns, d and 2 bits a value
    const P b = sb + 18 * (ib >> 1);
    const uint2 q = q2_spread(ld_u16(b + 2 + 8 * (ib & 1) + 2 * g));
    r.w0 = q2_size(q.x);
    r.w1 = q2_size(q.y);
    // the sign bytes' top bits, gathered into 4 bits each
    r.s = ((q2_sign(q.x) >> 7) * 0x01020408u >> 24) | (((q2_sign(q.y) >> 7) * 0x01020408u >> 24) << 4);
    r.f = ld_f16(b) * 0.0625f;
  } else if constexpr (TY == 16) {  // IQ2_XXS
    const P b = sb + 2 + 8 * ib;
    const uint32_t aux = ld_u32_2(b + 4);
    const uint2 gr = __ldg(&kIQ2XXS[ld_u8(b + g)]);
    r.w0 = gr.x; r.w1 = gr.y;
    r.s = ksign8((aux >> (7 * g)) & 127);
    r.f = ld_f16(sb) * (0.5f + (float)(aux >> 28)) * 0.25f;
  } else if constexpr (TY == 17) {  // IQ2_XS
    const uint32_t q16 = ld_u16(sb + 2 + 2 * (4 * ib + g));
    const uint32_t sc = (ld_u8(sb + 66 + ib) >> (4 * (g >> 1))) & 15;
    const uint2 gr = __ldg(&kIQ2XS[q16 & 511]);
    r.w0 = gr.x; r.w1 = gr.y;
    r.s = ksign8(q16 >> 9);
    r.f = ld_f16(sb) * (0.5f + (float)sc) * 0.25f;
  } else if constexpr (TY == 22) {  // IQ2_S
    const uint32_t idx = ld_u8(sb + 2 + 4 * ib + g) | ((ld_u8(sb + 66 + ib) << (8 - 2 * g)) & 0x300u);
    const uint32_t sc = (ld_u8(sb + 74 + ib) >> (4 * (g >> 1))) & 15;
    const uint2 gr = __ldg(&kIQ2S[idx]);
    r.w0 = gr.x; r.w1 = gr.y;
    r.s = ld_u8(sb + 34 + 4 * ib + g);
    r.f = ld_f16(sb) * (0.5f + (float)sc) * 0.25f;
  } else if constexpr (TY == 18) {  // IQ3_XXS
    const uint32_t i2 = ld_u16(sb + 2 + 8 * ib + 2 * g);
    const uint32_t aux = ld_u32_2(sb + 66 + 4 * ib);
    r.w0 = __ldg(&kIQ3XXS[i2 & 255]);
    r.w1 = __ldg(&kIQ3XXS[i2 >> 8]);
    r.s = ksign8((aux >> (7 * g)) & 127);
    r.f = ld_f16(sb) * (0.5f + (float)(aux >> 28)) * 0.5f;
  } else if constexpr (TY == 121) {  // IQ3_S repacked (repack_iq3s): 3 wide loads, CSE'd over ib
    // [i2 u16 x 8 for lane g at 16g][signs x 8 for lane g at 64 + 8g][qh x 8 | scales x 4 | d]
    const uint4 iv = ld_as<uint4>(sb + 16 * g);
    const uint2 sv = ld_as<uint2>(sb + 64 + 8 * g);
    const uint4 hv = ld_as<uint4>(sb + 96);
    const uint32_t iw = (ib & 4) ? ((ib & 2) ? iv.w : iv.z) : ((ib & 2) ? iv.y : iv.x);
    const uint32_t i2 = (iw >> (16 * (ib & 1))) & 0xFFFFu;
    const uint32_t qh = (((ib & 4) ? hv.y : hv.x) >> (8 * (ib & 3))) & 255u;
    const uint32_t sc = (hv.z >> (4 * ib)) & 15u;
    r.w0 = __ldg(&kIQ3S[(i2 & 255) | ((qh << (8 - 2 * g)) & 256u)]);
    r.w1 = __ldg(&kIQ3S[(i2 >> 8) | ((qh << (7 - 2 * g)) & 256u)]);
    r.s = (((ib & 4) ? sv.y : sv.x) >> (8 * (ib & 3))) & 255u;
    r.f = __half2float(__ushort_as_half((unsigned short)(hv.w & 0xFFFFu))) * (float)(1 + 2 * sc);
  } else if constexpr (TY == 21) {  // IQ3_S
    const uint32_t i2 = ld_u16(sb + 2 + 8 * ib + 2 * g);
    const uint32_t qh = ld_u8(sb + 66 + ib);
    const uint32_t sc = (ld_u8(sb + 106 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
    r.w0 = __ldg(&kIQ3S[(i2 & 255) | ((qh << (8 - 2 * g)) & 256u)]);
    r.w1 = __ldg(&kIQ3S[(i2 >> 8) | ((qh << (7 - 2 * g)) & 256u)]);
    r.s = ld_u8(sb + 74 + 4 * ib + g);
    r.f = ld_f16(sb) * (float)(1 + 2 * sc);
  } else if constexpr (TY == 19) {  // IQ1_S: grid stored + 1
    const uint32_t qh = ld_u16(sb + 34 + 2 * ib);
    const uint2 gr = __ldg(&kIQ1S[ld_u8(sb + 2 + 4 * ib + g) | (((qh >> (3 * g)) & 7) << 8)]);
    r.w0 = gr.x; r.w1 = gr.y;
    r.f = ld_f16(sb) * (float)(2 * ((qh >> 12) & 7) + 1);
    r.c = r.f * (((qh & 0x8000u) ? -0.125f : 0.125f) - 1.f);
  } else {  // IQ1_M (29): grid stored + 1
    const int g8 = 4 * ib + g;
    const uint32_t nib = (ld_u8(sb + 32 + (g8 >> 1)) >> (4 * (g8 & 1))) & 15;
    const uint2 gr = __ldg(&kIQ1S[ld_u8(sb + g8) | ((nib & 7) << 8)]);
    r.w0 = gr.x; r.w1 = gr.y;
    const uint32_t s01 = ld_u32_2(sb + 48), s23 = ld_u32_2(sb + 52);  // scales u16[4], d in the top nibbles
    const uint32_t dbits = ((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) | ((s23 >> 4) & 0xF00u) | ((s23 >> 16) & 0xF000u);
    const float d = __half2float(__ushort_as_half((unsigned short)dbits));
    const int si = 2 * ib + (g >> 1);  // scale index (16 weights each)
    const uint32_t sw = (si >> 2) < 2 ? ((si >> 2) ? (s01 >> 16) : s01) : ((si >> 2) == 3 ? (s23 >> 16) : s23);
    r.f = d * (float)(2 * ((sw >> (3 * (si & 3))) & 7) + 1);
    r.c = r.f * (((nib & 8u) ? -0.125f : 0.125f) - 1.f);
  }
  return r;
}

// value k (< 8) of a lane8_raw result
__device__ __forceinline__ float l8_val(const L8& r, int k) {
  const float b = ubyte_fi(k < 4 ? r.w0 : r.w1, k & 3);
  return fmaf(r.f, (r.s >> k) & 1 ? -b : b, r.c);
}

}  // namespace gguf_iq

namespace gguf_iq {

// runtime-typed versions (one kernel for every lane-8 type; the switch is warp-uniform)
__host__ __device__ __forceinline__ int sb_bytes_rt(int ty) {
  return ty == 14 ? 210 : ty == 8 ? 272 : ty == 20 ? 144 : ty == 16 ? 66 : ty == 17 ? 74 : ty == 18 ? 98 : ty == 19 ? 50
       : ty == 21 ? 110 : ty == 121 ? 112 : ty == 22 ? 82 : ty == 23 ? 136 : ty == 29 ? 56 : ty == 42 ? 72 : 0;
}

__device__ __forceinline__ L8 lane8_raw_rt(int ty, const uint8_t* __restrict__ sb, int ib, int g) {
  switch (ty) {
    case 14: return lane8_raw<14>(sb, ib, g);
    case 8: return lane8_raw<8>(sb, ib, g);
    case 20: return lane8_raw<20>(sb, ib, g);
    case 16: return lane8_raw<16>(sb, ib, g);
    case 17: return lane8_raw<17>(sb, ib, g);
    case 18: return lane8_raw<18>(sb, ib, g);
    case 19: return lane8_raw<19>(sb, ib, g);
    case 22: return lane8_raw<22>(sb, ib, g);
    case 23: return lane8_raw<23>(sb, ib, g);
    case 29: return lane8_raw<29>(sb, ib, g);
    case 121: return lane8_raw<121>(sb, ib, g);
    default: return lane8_raw<21>(sb, ib, g);
  }
}

}  // namespace gguf_iq
