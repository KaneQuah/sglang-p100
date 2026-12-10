// Whole Qwen MoE block for 1-4 decode rows on Pascal (sm_60), GGUF experts, EP:
//
//   out[t] = sum_k w[t,k] * down_e(silu(gate_e x) * up_e x)  (this rank's experts)
//          + sigmoid(sg . x) * shared_down(silu(shared_gate x) * shared_up x)
//
// router logits (fp16 weights) + softmax top-k + routed experts + shared expert
// (Q8_0R, TP-split) in one launch of three phases separated by grid barriers
// (or three launches, SGLANG_PASCAL_MOE_BLOCK_FUSED=0):
//   A: router logits, shared gate|up rows, shared-expert gate      -> scratch
//   B: every block routes the rows (same picks as route_kernel), builds this
//      rank's unique expert list; warps take (expert, gate|up row pair) items:
//      an expert's rows are read once for all rows that picked it    -> h
//   C: warps take 4 output rows each: every unique expert's down rows (read
//      once, dotted with each picking row's h), the shared down row, combine.
// The super-block decoders are gguf_moe_pascal.cuh's (fp32 dequant + FMA).
// Grid barriers need the whole grid resident: the host sizes it from the
// occupancy calculator; a monotonic 64-bit counter makes them reusable.
#pragma once

#include "gguf_moe_pascal.cuh"

namespace sglang {
namespace gguf_moe_block {

using namespace gguf_moe_pascal;

constexpr int kNW = 8;          // warps a block
constexpr int kK = 2048;        // hidden
constexpr int kI = 512;         // expert intermediate
constexpr int kNE = 256;        // routed experts (global)
constexpr int kTopk = 8;
constexpr int kSI = 256;        // shared intermediate on this rank (TP 2)
constexpr int kSdRow = 272;     // Q8_0R shared down row: 256 int8 | 8 fp16
constexpr int kHCh = 8;         // h vectors staged at once in phase C

// scratch layout (floats)
template <int MT>
struct Scr {
  static constexpr int logits = 0;                    // [MT][256]
  static constexpr int hsh = logits + MT * kNE;       // [MT][256]
  static constexpr int sg = hsh + MT * kSI;           // [MT] (sigmoid applied)
  static constexpr int h = sg + 16;                   // [MT*8][512] by pick
  static constexpr int total = h + MT * kTopk * kI;
};

struct Params {
  const __half* x;        // [T, 2048]
  const __half* rw;       // [256, 2048] router
  const __half* sgw;      // [2048] shared-expert gate
  const uint8_t* sgu;     // [512, >= 2176] Q8_0R: shared gate rows 0..255, up 256..511
  long sgu_rb;
  const uint8_t* sdn;     // [2048, 272] Q8_0R shared down
  long sdn_rb;
  const uint8_t* w1;      // [E, 1024, rb1]
  const uint8_t* w2;      // [E, 2048, rb2]
  long eb1, eb2;
  int rb1, rb2;
  int e0, nloc;           // this rank's experts: global e0 .. e0 + nloc - 1
  int ty1, ty2;           // GGUF types (the lane-8 kernel, kL8, decodes them at run time)
  const int* ntok;        // rows not padded (may be null)
  float* scr;
  unsigned long long* ctr;
  __half* out;            // [T, 2048]
  int T;
};

__device__ __forceinline__ void grid_sync(unsigned long long* ctr) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned long long nb = gridDim.x;
    __threadfence();
    const unsigned long long old = atomicAdd(ctr, 1ull);
    const unsigned long long target = (old / nb + 1) * nb;
    while (*reinterpret_cast<volatile unsigned long long*>(ctr) < target) {
    }
    __threadfence();
  }
  __syncthreads();
}

// int8 byte b of v -> float exactly: bits 0x4B0000uu = 2^23 + u, u = q + 128
__device__ __forceinline__ float s8f_i(uint32_t v, int b) {
  return __int_as_float((int)__byte_perm(v ^ 0x80808080u, 0x4B000000u, 0x7640 | b)) - 8388736.f;
}

// smem layouts of phase A: x of row t, column 8 * lane + 256 * c + j at
// t * 2048 + (8 * c + j) * 32 + lane (conflict-free scalar reads)
template <int MT>
__device__ __forceinline__ void stage_a(const __half* __restrict__ x, int T, float* xs) {
  for (int i = threadIdx.x; i < MT * kK / 8; i += blockDim.x) {
    const int t = i / (kK / 8), g = i % (kK / 8);  // 8 columns 8g .. 8g + 7
    float v[8];
    if (t < T) {
      const uint4 raw = *reinterpret_cast<const uint4*>(x + (long)t * kK + 8 * g);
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
    for (int j = 0; j < 8; ++j) xs[t * kK + (8 * c + j) * 32 + lane] = v[j];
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
        a = fmaf(f.x, xs[t * kK + (8 * c + 2 * q) * 32 + lane], a);
        a = fmaf(f.y, xs[t * kK + (8 * c + 2 * q + 1) * 32 + lane], a);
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
    dr[c] = __ldg(reinterpret_cast<const unsigned short*>(row + kK + 2 * ((lane >> 2) + 8 * c)));
  }
#pragma unroll 1
  for (int t = 0; t < MT; ++t) {
    float acc_t = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        a = fmaf(s8f_i(w[c].x, b), xs[t * kK + (8 * c + b) * 32 + lane], a);
        a = fmaf(s8f_i(w[c].y, b), xs[t * kK + (8 * c + 4 + b) * 32 + lane], a);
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
  for (int t = 0; t < MT; ++t) a[t] = warp_sum(a[t]);
}

template <int MT>
__device__ void phase_a(const Params& p, float* sm) {
  stage_a<MT>(p.x, p.T, sm);
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * kNW + (threadIdx.x >> 5), W = gridDim.x * kNW;
  float* scr = p.scr;
  for (int task = gw; task < kNE + kSI + 1; task += W) {
    float a[MT];
    if (task < kNE) {
      dot_h16<MT>(p.rw + (long)task * kK, sm, lane, a);
      warp_sum_n<MT>(a);
      if (lane < MT) {
        float v = a[0];
#pragma unroll
        for (int t = 1; t < MT; ++t) v = lane == t ? a[t] : v;
        // the separate router's logits are fp16
        scr[Scr<MT>::logits + lane * kNE + task] = __half2float(__float2half(v));
      }
    } else if (task < kNE + kSI) {
      const int j = task - kNE;
      float u[MT];
      dot_q8r<MT>(p.sgu + (long)j * p.sgu_rb, sm, lane, a);
      dot_q8r<MT>(p.sgu + (long)(kSI + j) * p.sgu_rb, sm, lane, u);
      warp_sum_n<MT>(a);
      warp_sum_n<MT>(u);
      if (lane < MT) {
        float g = a[0], uu = u[0];
#pragma unroll
        for (int t = 1; t < MT; ++t) {
          g = lane == t ? a[t] : g;
          uu = lane == t ? u[t] : uu;
        }
        scr[Scr<MT>::hsh + lane * kSI + j] = g / (1.f + __expf(-g)) * uu;
      }
    } else {
      dot_h16<MT>(p.sgw, sm, lane, a);
      warp_sum_n<MT>(a);
      if (lane < MT) {
        float v = a[0];
#pragma unroll
        for (int t = 1; t < MT; ++t) v = lane == t ? a[t] : v;
        scr[Scr<MT>::sg + lane] = 1.f / (1.f + __expf(-v));
      }
    }
  }
}

// routing state of a block (smem)
template <int MT>
struct Route {
  int sel[MT * kTopk];       // global expert of pick t * 8 + k
  float wt[MT * kTopk];
  int nu;                    // unique local experts
  int uexp[MT * kTopk];      // local expert index
  int umask[MT * kTopk];     // rows that picked it
  int upick[MT * kTopk][MT]; // pick index of each row
  int np;                    // (u, row) pairs, in u order
  int pu[MT * kTopk], pt[MT * kTopk];
};

// softmax top-8 of a row's 256 logits, one warp (route_kernel's picks and weights, renormalized)
template <int MT>
__device__ void route_rows(const Params& p, Route<MT>& r, int tn) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (warp < MT && warp < tn) {
    const float* lg = p.scr + Scr<MT>::logits + warp * kNE;
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float a = __ldcg(lg + lane + 32 * i);
      if (a != a) a = -1e30f;
      v[i] = a;
      mx = fmaxf(mx, a);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float e[8], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      e[i] = __expf(v[i] - mx);
      sum += e[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    float selw = 0.f, tot = 0.f;
    int seli = 0;
    for (int k = 0; k < kTopk; ++k) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (v[i] > bv) {
          bv = v[i];
          bi = lane + 32 * i;
        }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      float pr = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (lane + 32 * i == bi) {
          pr = e[i] / sum;
          v[i] = -INFINITY;
        }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) pr += __shfl_xor_sync(0xffffffffu, pr, o);
      tot += pr;
      if (lane == k) {
        selw = pr;
        seli = bi;
      }
    }
    if (lane < kTopk) {
      r.wt[warp * kTopk + lane] = selw / (tot > 0.f ? tot : 1.f);
      r.sel[warp * kTopk + lane] = seli;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int nu = 0;
    for (int pk = 0; pk < tn * kTopk; ++pk) {
      const int e = r.sel[pk] - p.e0;
      if (e < 0 || e >= p.nloc) continue;
      const int t = pk / kTopk;
      int u = 0;
      while (u < nu && r.uexp[u] != e) ++u;
      if (u == nu) {
        r.uexp[nu] = e;
        r.umask[nu] = 0;
        ++nu;
      }
      r.umask[u] |= 1 << t;
      r.upick[u][t] = pk;
    }
    r.nu = nu;
    int np = 0;
    for (int u = 0; u < nu; ++u)
      for (int t = 0; t < MT; ++t)
        if (r.umask[u] >> t & 1) {
          r.pu[np] = u;
          r.pt[np] = t;
          ++np;
        }
    r.np = np;
  }
  __syncthreads();
}

// ---- fp16x2 (HFMA2) dot products: weights decoded once to exact small integers in half2, then one HFMA2
// per 2 weights per row; x staged as half (scaled by kXS) with each group of 4 stored as (x0, x2, x1, x3).
// Partial sums in half over 16 weights, then fp32.
constexpr float kXS = 1.f / 32.f;

// 4 values of chunk -> staged order (x0, x2, x1, x3), scaled
__device__ __forceinline__ uint2 pack_h4(float a, float b, float c, float d) {
  const __half2 lo = __floats2half2_rn(a * kXS, c * kXS), hi = __floats2half2_rn(b * kXS, d * kXS);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

// sums of 16 columns from the half staging (undoing kXS)
template <int TY>
__device__ __forceinline__ void sums16h(const __half* __restrict__ xs, float* __restrict__ s16, int n) {
  for (int i = threadIdx.x; i < n / 16; i += blockDim.x) {
    float a = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 v = *reinterpret_cast<const uint2*>(xs + swz<TY>(16 * i + 4 * c));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      a += (f0.x + f0.y) + (f1.x + f1.y);
    }
    s16[i] = a * (1.f / kXS);
  }
  __syncthreads();
}

template <int TY>
struct HX {
  __half2 lo[16], hi[16];
  float sl0, sl1, sh0, sh1;
  __device__ __forceinline__ void load(const __half* __restrict__ xs, const float* __restrict__ s16, int sb, int lane) {
    const int q = lane & 3;
    const int f = q | ((sb & 1) << 2);
    const __half* base = xs + 256 * sb;
    const int clo = TY == 114 ? 32 * (q >> 1) + 8 * (q & 1) : 16 * q;
    const int chi = TY == 114 ? clo + 16 : clo + 8;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint2 a = *reinterpret_cast<const uint2*>(base + 4 * ((clo + c) ^ f));
      const uint2 b = *reinterpret_cast<const uint2*>(base + 4 * ((chi + c) ^ f));
      lo[2 * c] = *reinterpret_cast<const __half2*>(&a.x);
      lo[2 * c + 1] = *reinterpret_cast<const __half2*>(&a.y);
      hi[2 * c] = *reinterpret_cast<const __half2*>(&b.x);
      hi[2 * c + 1] = *reinterpret_cast<const __half2*>(&b.y);
    }
    const float* sp = s16 + 16 * sb;
    sl0 = sp[clo >> 2];
    sl1 = sp[(clo >> 2) + 1];
    sh0 = sp[chi >> 2];
    sh1 = sp[(chi >> 2) + 1];
  }
};

// bytes b0..b3 of v (each < 256) -> (b0, b2), (b1, b3) as exact half integers minus off
__device__ __forceinline__ void bytes_h2(uint32_t v, __half2 off, __half2& a, __half2& b) {
  const uint32_t x = __byte_perm(v, 0x64646464u, 0x4240u), y = __byte_perm(v, 0x64646464u, 0x4341u);
  a = __hsub2(*reinterpret_cast<const __half2*>(&x), off);
  b = __hsub2(*reinterpret_cast<const __half2*>(&y), off);
}

// one lane's 64 weights of a super-block as integers (Q6: v - 32) + group coefficients:
// dot = sum_g c[g] * (sum over group g of w * x) - mlo * sum(x lo) - mhi * sum(x hi)
template <int TY>
struct HW {
  __half2 lo[16], hi[16];
  float c[4], mlo, mhi;
  __device__ __forceinline__ void decode(const WideW<TY>& wv, int lane) {
    const int q = lane & 3;
    const uint32_t qw[8] = {wv.q0.x, wv.q0.y, wv.q0.z, wv.q0.w, wv.q1.x, wv.q1.y, wv.q1.z, wv.q1.w};
    if constexpr (TY == 114) {
      const int n = q >> 1, p = q & 1;
      const uint32_t hw[8] = {wv.h0.x, wv.h0.y, wv.h0.z, wv.h0.w, wv.h1.x, wv.h1.y, wv.h1.z, wv.h1.w};
      const __half2 off = __float2half2_rn(1056.f);
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t hb = hw[w] >> (2 * p);
        const uint32_t l = (qw[w] & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4);
        const uint32_t h = ((qw[w] >> 4) & 0x0F0F0F0Fu) | (((hb >> 4) & 0x03030303u) << 4);
        bytes_h2(l, off, lo[2 * w], lo[2 * w + 1]);
        bytes_h2(h, off, hi[2 * w], hi[2 * w + 1]);
      }
      const uint32_t wl = n ? wv.hdr.z : wv.hdr.x, wh = n ? wv.hdr.w : wv.hdr.y;
      const int sh = 16 * p;
      const float d = __half2float(__ushort_as_half((unsigned short)wv.dbits)) * (1.f / kXS);
      c[0] = d * (float)((int)(wl << (24 - sh)) >> 24);
      c[1] = d * (float)((int)(wl << (16 - sh)) >> 24);
      c[2] = d * (float)((int)(wh << (24 - sh)) >> 24);
      c[3] = d * (float)((int)(wh << (16 - sh)) >> 24);
      mlo = mhi = 0.f;
    } else {
      const __half2 off = __float2half2_rn(1024.f);
      uint32_t hw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (TY == 13) {
        hw[0] = wv.h0.x; hw[1] = wv.h0.y; hw[2] = wv.h0.z; hw[3] = wv.h0.w;
        hw[4] = wv.h1.x; hw[5] = wv.h1.y; hw[6] = wv.h1.z; hw[7] = wv.h1.w;
      }
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        uint32_t l = qw[w] & 0x0F0F0F0Fu, h = (qw[w] >> 4) & 0x0F0F0F0Fu;
        if constexpr (TY == 13) {
          const uint32_t b = hw[w] >> (2 * q);
          l |= (b & 0x01010101u) << 4;
          h |= (b & 0x02020202u) << 3;
        }
        bytes_h2(l, off, lo[2 * w], lo[2 * w + 1]);
        bytes_h2(h, off, hi[2 * w], hi[2 * w + 1]);
      }
      const __half2 dd = *reinterpret_cast<const __half2*>(&wv.hdr.x);
      const float d = __low2float(dd), dmin = __high2float(dd);
      const uint32_t y = wv.hdr.y, z = wv.hdr.z, ww = wv.hdr.w;
      const bool first = q < 2;
      const uint32_t scw = first ? (y & 0x3F3F3F3Fu) : ((ww & 0x0F0F0F0Fu) | ((y >> 2) & 0x30303030u));
      const uint32_t mw = first ? (z & 0x3F3F3F3Fu) : (((ww >> 4) & 0x0F0F0F0Fu) | ((z >> 2) & 0x30303030u));
      const int s0 = 8 * ((2 * q) & 3);
      c[0] = c[1] = d * (1.f / kXS) * (float)((scw >> s0) & 0xFF);
      c[2] = c[3] = d * (1.f / kXS) * (float)((scw >> (s0 + 8)) & 0xFF);
      mlo = dmin * (float)((mw >> s0) & 0xFF);
      mhi = dmin * (float)((mw >> (s0 + 8)) & 0xFF);
    }
  }
};

__device__ __forceinline__ float h2sum16(const __half2* w, const __half2* x) {
  __half2 a = __hmul2(w[0], x[0]);
#pragma unroll
  for (int i = 1; i < 8; ++i) a = __hfma2(w[i], x[i], a);
  return __low2float(a) + __high2float(a);
}

template <int TY>
__device__ __forceinline__ float sb_dot_h2(const HW<TY>& w, const HX<TY>& x) {
  float r = w.c[0] * h2sum16(w.lo, x.lo);
  r = fmaf(w.c[1], h2sum16(w.lo + 8, x.lo + 8), r);
  r = fmaf(w.c[2], h2sum16(w.hi, x.hi), r);
  r = fmaf(w.c[3], h2sum16(w.hi + 8, x.hi + 8), r);
  if constexpr (TY != 114) r -= w.mlo * (x.sl0 + x.sl1) + w.mhi * (x.sh0 + x.sh1);
  return r;
}

template <int TY1, int MT, int NSB2>
__device__ void phase_b_h2(const Params& p, const Route<MT>& r, float* sm) {
  constexpr int KI = 256 * NSB2;  // expert intermediate on this rank
  __half* xs = reinterpret_cast<__half*>(sm);  // [MT][2048] swizzled half (x kXS, permuted)
  float* s16 = sm + MT * kK / 2;               // [MT][128]
  for (int i = threadIdx.x; i < MT * kK / 4; i += blockDim.x) {
    const int t = i / (kK / 4);
    uint2 v = make_uint2(0u, 0u);
    if (t < p.T) {
      const uint2 raw = reinterpret_cast<const uint2*>(p.x)[i];
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = pack_h4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<uint2*>(xs + t * kK + swz<TY1>(4 * (i % (kK / 4)))) = v;
  }
  __syncthreads();
  sums16h<TY1>(xs, s16, MT * kK);
  const int lane = threadIdx.x & 31, sb = lane >> 2;
  const int gw = blockIdx.x * kNW + (threadIdx.x >> 5), W = gridDim.x * kNW;
  const int items = r.nu * KI;
  float* H = p.scr + Scr<MT>::h;
  const long up_off = (long)KI * p.rb1;
  for (int it = gw; it < items; it += W) {
    const int u = it / KI, j = it % KI;
    const uint8_t* pg = p.w1 + r.uexp[u] * p.eb1 + (long)j * p.rb1;
    WideW<TY1> wg, wu;
    wg.load(pg, sb, lane);
    wu.load(pg + up_off, sb, lane);
    const int m = r.umask[u];
    HW<TY1> hw;
    hw.decode(wg, lane);
    float gv[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      gv[t] = 0.f;
      if (!(m >> t & 1)) continue;
      HX<TY1> lx;
      lx.load(xs + t * kK, s16 + t * (kK / 16), sb, lane);
      gv[t] = warp_sum(sb_dot_h2<TY1>(hw, lx));
    }
    hw.decode(wu, lane);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      if (!(m >> t & 1)) continue;
      HX<TY1> lx;
      lx.load(xs + t * kK, s16 + t * (kK / 16), sb, lane);
      const float uu = warp_sum(sb_dot_h2<TY1>(hw, lx));
      if (lane == 0) H[(long)r.upick[u][t] * KI + j] = gv[t] / (1.f + __expf(-gv[t])) * uu;
    }
  }
}

template <int TY1, int MT, int NSB2>
__device__ void phase_b(const Params& p, const Route<MT>& r, float* sm) {
  constexpr int KI = 256 * NSB2;  // expert intermediate on this rank
  float* xs = sm;                 // [MT][2048] swizzled
  float* s16 = sm + MT * kK;      // [MT][128]
  for (int i = threadIdx.x; i < MT * kK / 4; i += blockDim.x) {
    const int t = i / (kK / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < p.T) {
      const uint2 raw = reinterpret_cast<const uint2*>(p.x)[i];
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<float4*>(xs + t * kK + swz<TY1>(4 * (i % (kK / 4)))) = v;
  }
  __syncthreads();
  sums16<TY1>(xs, s16, MT * kK);
  const int lane = threadIdx.x & 31, sb = lane >> 2;
  const int gw = blockIdx.x * kNW + (threadIdx.x >> 5), W = gridDim.x * kNW;
  const int items = r.nu * KI;
  float* H = p.scr + Scr<MT>::h;
  const long up_off = (long)KI * p.rb1;
  for (int it = gw; it < items; it += W) {
    const int u = it / KI, j = it % KI;
    const uint8_t* pg = p.w1 + r.uexp[u] * p.eb1 + (long)j * p.rb1;
    WideW<TY1> wg, wu;
    wg.load(pg, sb, lane);
    wu.load(pg + up_off, sb, lane);
    const int m = r.umask[u];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      if (!(m >> t & 1)) continue;
      WideX<TY1> lx;
      lx.load(xs + t * kK, s16 + t * (kK / 16), sb, lane);
      const float g = warp_sum(sb_dot_wide<TY1>(wg, lane, lx));
      const float uu = warp_sum(sb_dot_wide<TY1>(wu, lane, lx));
      if (lane == 0) H[(long)r.upick[u][t] * KI + j] = g / (1.f + __expf(-g)) * uu;
    }
  }
}

template <int TY2, int MT, int NSB2>
__device__ void phase_c(const Params& p, const Route<MT>& r, float* sm) {
  // KI = expert intermediate on this rank (NSB2 super-blocks a down row); a warp covers RPW down
  // rows, LPR lanes each; the shared down rows use the same mapping (CPL columns a lane)
  constexpr int KI = 256 * NSB2, LPR = 4 * NSB2, RPW = 32 / LPR, CPL = kSI / LPR;
  float* hs = sm;                          // [kHCh][512] swizzled
  float* s16 = sm + kHCh * kI;             // [kHCh][KI / 16]
  float* hsh = s16 + kHCh * 32;            // [MT][256]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int W = gridDim.x * kNW;
  constexpr int kGroups = kK / RPW;        // RPW output rows a warp
  constexpr int kTW = 2;                   // groups a warp (W >= 256)
  const int tn = p.ntok ? min(p.T, *p.ntok) : p.T;
  for (int i = threadIdx.x; i < MT * kSI; i += blockDim.x) hsh[i] = __ldcg(p.scr + Scr<MT>::hsh + i);
  float acc[kTW][MT];
#pragma unroll
  for (int g = 0; g < kTW; ++g)
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[g][t] = 0.f;
  const int sbh = NSB2 == 2 ? (lane >> 2) & 1 : 0;
  const float* H = p.scr + Scr<MT>::h;
  for (int c0 = 0; c0 < r.np; c0 += kHCh) {
    const int nc = min(kHCh, r.np - c0);
    __syncthreads();
    for (int i = threadIdx.x; i < nc * (KI / 4); i += blockDim.x) {
      const int c = i / (KI / 4), q = i % (KI / 4);
      const int pk = r.upick[r.pu[c0 + c]][r.pt[c0 + c]];
      const float4 v = __ldcg(reinterpret_cast<const float4*>(H + (long)pk * KI) + q);
      *reinterpret_cast<float4*>(hs + c * kI + swz<TY2>(4 * q)) = v;
    }
    __syncthreads();
    sums16<TY2>(hs, s16, nc * kI);
#pragma unroll
    for (int g = 0; g < kTW; ++g) {
      const int grp = blockIdx.x * kNW + warp + g * W;
      if (grp >= kGroups) break;
      const int n = grp * RPW + lane / LPR;
      WideW<TY2> wv;
      int cu = -1;
      for (int c = 0; c < nc; ++c) {
        const int u = r.pu[c0 + c], t = r.pt[c0 + c];
        if (u != cu) {
          wv.load(p.w2 + r.uexp[u] * p.eb2 + (long)n * p.rb2, sbh, lane, NSB2);
          cu = u;
        }
        WideX<TY2> lx;
        lx.load(hs + c * kI, s16 + c * 32, sbh, lane);
        const float v = r.wt[r.upick[u][t]] * sb_dot_wide<TY2>(wv, lane, lx);
#pragma unroll
        for (int tt = 0; tt < MT; ++tt)
          if (tt == t) acc[g][tt] += v;
      }
    }
  }
  __syncthreads();  // hsh staged (when np == 0 there was no barrier above)
  float sg[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) sg[t] = __ldcg(p.scr + Scr<MT>::sg + t);
#pragma unroll
  for (int g = 0; g < kTW; ++g) {
    const int grp = blockIdx.x * kNW + warp + g * W;
    if (grp >= kGroups) break;
    const int n = grp * RPW + lane / LPR, il = lane % LPR;
    // shared down row n: lane il has columns CPL il .. CPL il + CPL - 1 (CPL / 32 Q8_0 blocks)
    const uint8_t* row = p.sdn + (long)n * p.sdn_rb;
    float shd[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) shd[t] = 0.f;
#pragma unroll
    for (int b = 0; b < CPL / 32; ++b) {
      const int c0 = CPL * il + 32 * b;
      const uint4 q0 = __ldcg(reinterpret_cast<const uint4*>(row + c0));
      const uint4 q1 = __ldcg(reinterpret_cast<const uint4*>(row + c0 + 16));
      const float d = __half2float(__ldg(reinterpret_cast<const __half*>(row + kSI + 2 * (c0 / 32))));
      const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
      float sh[MT];
#pragma unroll
      for (int t = 0; t < MT; ++t) sh[t] = 0.f;
      // straightforward order (bank conflicts are cheap at this size)
#pragma unroll
      for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const float4 xv = *reinterpret_cast<const float4*>(hsh + t * kSI + c0 + 4 * w);
          float a = sh[t];
          a = fmaf(s8f_i(qw[w], 0), xv.x, a);
          a = fmaf(s8f_i(qw[w], 1), xv.y, a);
          a = fmaf(s8f_i(qw[w], 2), xv.z, a);
          a = fmaf(s8f_i(qw[w], 3), xv.w, a);
          sh[t] = a;
        }
      }
#pragma unroll
      for (int t = 0; t < MT; ++t) shd[t] = fmaf(d, sh[t], shd[t]);
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float v = fmaf(sg[t], shd[t], acc[g][t]);
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (il == 0 && t < p.T) p.out[(long)t * kK + n] = __float2half(t < tn ? v : 0.f);
    }
  }
}

// ---- lane-8 formats (IQ*, Q8_0, IQ4_NL; gguf_iq_lane.cuh), types read at run time: a lane
// decodes groups of 8 columns (fp32). x rows staged with a 4-float pad a super-block and h
// with 4 floats every 4 groups, so the float4 reads of a warp phase hit distinct banks.
constexpr int kL8 = 1000;     // template type of the lane-8 kernel
constexpr int kXL8 = 8 * 260; // floats of a staged x row
constexpr int kHL8 = 576;     // floats of a staged h vector (up to 512 columns)
__device__ __forceinline__ int xl8_pos(int q) {  // float4 chunk q of a 2048 row -> float index
  const int G = q >> 1;
  return 260 * (G >> 5) + 8 * (G & 31) + 4 * (q & 1);
}
__device__ __forceinline__ int hl8_pos(int q) {  // float4 chunk q of an h vector -> float index
  const int G = q >> 1;
  return 8 * G + 4 * (G >> 2) + 4 * (q & 1);
}
template <int TY>
__device__ __forceinline__ float l8_dot(const gguf_iq::L8& w, const float4& a0, const float4& a1) {
  const float x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
  float a = dot4s(w.w0, w.s, x0, 0.f);
  a = dot4s(w.w1, w.s >> 4, x1, a);
  if constexpr (gguf_iq::l8_no_c<TY>()) return w.f * a;  // 0 * xsum is not folded under IEEE
  const float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
  return fmaf(w.f, a, w.c * xsum);
}

template <int TY, int MT, int NSB2>
__device__ void phase_b_l8t(const Params& p, const Route<MT>& r, float* sm) {
  constexpr int KI = 256 * NSB2;  // expert intermediate on this rank
  float* xs = sm;                 // [MT][kXL8]
  for (int i = threadIdx.x; i < MT * kK / 4; i += blockDim.x) {
    const int t = i / (kK / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < p.T) {
      const uint2 raw = reinterpret_cast<const uint2*>(p.x)[i];
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<float4*>(xs + t * kXL8 + xl8_pos(i % (kK / 4))) = v;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, sb = lane >> 2, g4 = lane & 3;
  const int sbb = gguf_iq::sb_bytes<TY>();
  const int gw = blockIdx.x * kNW + (threadIdx.x >> 5), W = gridDim.x * kNW;
  const int items = r.nu * KI;
  float* H = p.scr + Scr<MT>::h;
  const long up_off = (long)KI * p.rb1;
  for (int it = gw; it < items; it += W) {
    const int u = it / KI, j = it % KI;
    const uint8_t* pg = p.w1 + r.uexp[u] * p.eb1 + (long)j * p.rb1 + sb * sbb;
    const int m = r.umask[u];
    float g[MT], uu[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) g[t] = uu[t] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {  // sub-block k of super-block sb, group g4
      const gguf_iq::L8 wg = gguf_iq::lane8_raw<TY>(pg, k, g4);
      const gguf_iq::L8 wu = gguf_iq::lane8_raw<TY>(pg + up_off, k, g4);
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        if (!(m >> t & 1)) continue;
        const float* xp = xs + t * kXL8 + xl8_pos(2 * (32 * sb + 4 * k + g4));
        const float4 a0 = *reinterpret_cast<const float4*>(xp);
        const float4 a1 = *reinterpret_cast<const float4*>(xp + 4);
        g[t] += l8_dot<TY>(wg, a0, a1);
        uu[t] += l8_dot<TY>(wu, a0, a1);
      }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      if (!(m >> t & 1)) continue;
      const float gs = warp_sum(g[t]), us = warp_sum(uu[t]);
      if (lane == 0) H[(long)r.upick[u][t] * KI + j] = gs / (1.f + __expf(-gs)) * us;
    }
  }
}

template <int MT, int NSB2>
__device__ void phase_b_l8(const Params& p, const Route<MT>& r, float* sm) {
  switch (p.ty1) {  // warp-uniform: straight-line code per type
    case 14: phase_b_l8t<14, MT, NSB2>(p, r, sm); break;
    case 8: phase_b_l8t<8, MT, NSB2>(p, r, sm); break;
    case 20: phase_b_l8t<20, MT, NSB2>(p, r, sm); break;
    case 16: phase_b_l8t<16, MT, NSB2>(p, r, sm); break;
    case 17: phase_b_l8t<17, MT, NSB2>(p, r, sm); break;
    case 18: phase_b_l8t<18, MT, NSB2>(p, r, sm); break;
    case 19: phase_b_l8t<19, MT, NSB2>(p, r, sm); break;
    case 22: phase_b_l8t<22, MT, NSB2>(p, r, sm); break;
    case 23: phase_b_l8t<23, MT, NSB2>(p, r, sm); break;
    case 29: phase_b_l8t<29, MT, NSB2>(p, r, sm); break;
    case 121: phase_b_l8t<121, MT, NSB2>(p, r, sm); break;
    default: phase_b_l8t<21, MT, NSB2>(p, r, sm); break;
  }
}

template <int TY, int MT, int NSB2>
__device__ void phase_c_l8t(const Params& p, const Route<MT>& r, float* sm) {
  // KI = expert intermediate on this rank (NSB2 super-blocks a down row); a warp covers RPW down
  // rows, LPR lanes each; the shared down rows use the same mapping (CPL columns a lane)
  constexpr int KI = 256 * NSB2, LPR = 4 * NSB2, RPW = 32 / LPR, CPL = kSI / LPR;
  float* hs = sm;                          // [kHCh][kHL8] (hl8_pos)
  float* hsh = sm + kHCh * kHL8;           // [MT][256]
  const int sbb = gguf_iq::sb_bytes<TY>();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int W = gridDim.x * kNW;
  constexpr int kGroups = kK / RPW;        // RPW output rows a warp
  constexpr int kTW = 2;                   // groups a warp (W >= 256)
  const int tn = p.ntok ? min(p.T, *p.ntok) : p.T;
  for (int i = threadIdx.x; i < MT * kSI; i += blockDim.x) hsh[i] = __ldcg(p.scr + Scr<MT>::hsh + i);
  float acc[kTW][MT];
#pragma unroll
  for (int g = 0; g < kTW; ++g)
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[g][t] = 0.f;
  const float* H = p.scr + Scr<MT>::h;
  for (int c0 = 0; c0 < r.np; c0 += kHCh) {
    const int nc = min(kHCh, r.np - c0);
    __syncthreads();
    for (int i = threadIdx.x; i < nc * (KI / 4); i += blockDim.x) {
      const int c = i / (KI / 4), q = i % (KI / 4);
      const int pk = r.upick[r.pu[c0 + c]][r.pt[c0 + c]];
      const float4 v = __ldcg(reinterpret_cast<const float4*>(H + (long)pk * KI) + q);
      *reinterpret_cast<float4*>(hs + c * kHL8 + hl8_pos(q)) = v;
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < kTW; ++g) {
      const int grp = blockIdx.x * kNW + warp + g * W;
      if (grp >= kGroups) break;
      const int n = grp * RPW + lane / LPR, il = lane % LPR;
      gguf_iq::L8 wl[8];
      int cu = -1;
      for (int c = 0; c < nc; ++c) {
        const int u = r.pu[c0 + c], t = r.pt[c0 + c];
        if (u != cu) {
          const uint8_t* row = p.w2 + r.uexp[u] * p.eb2 + (long)n * p.rb2;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int gi = il + LPR * k;  // group of 8 columns
            wl[k] = gguf_iq::lane8_raw<TY>(row + (gi >> 5) * sbb, (gi >> 2) & 7, gi & 3);
          }
          cu = u;
        }
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int gi = il + LPR * k;
          const float* xp = hs + c * kHL8 + hl8_pos(2 * gi);
          const float4 a0 = *reinterpret_cast<const float4*>(xp);
          const float4 a1 = *reinterpret_cast<const float4*>(xp + 4);
          dot += l8_dot<TY>(wl[k], a0, a1);
        }
        const float v = r.wt[r.upick[u][t]] * dot;
#pragma unroll
        for (int tt = 0; tt < MT; ++tt)
          if (tt == t) acc[g][tt] += v;
      }
    }
  }
  __syncthreads();  // hsh staged (when np == 0 there was no barrier above)
  float sg[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) sg[t] = __ldcg(p.scr + Scr<MT>::sg + t);
#pragma unroll
  for (int g = 0; g < kTW; ++g) {
    const int grp = blockIdx.x * kNW + warp + g * W;
    if (grp >= kGroups) break;
    const int n = grp * RPW + lane / LPR, il = lane % LPR;
    // shared down row n: lane il has columns CPL il .. CPL il + CPL - 1 (CPL / 32 Q8_0 blocks)
    const uint8_t* row = p.sdn + (long)n * p.sdn_rb;
    float shd[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) shd[t] = 0.f;
#pragma unroll
    for (int b = 0; b < CPL / 32; ++b) {
      const int c0 = CPL * il + 32 * b;
      const uint4 q0 = __ldcg(reinterpret_cast<const uint4*>(row + c0));
      const uint4 q1 = __ldcg(reinterpret_cast<const uint4*>(row + c0 + 16));
      const float d = __half2float(__ldg(reinterpret_cast<const __half*>(row + kSI + 2 * (c0 / 32))));
      const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
      float sh[MT];
#pragma unroll
      for (int t = 0; t < MT; ++t) sh[t] = 0.f;
      // straightforward order (bank conflicts are cheap at this size)
#pragma unroll
      for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const float4 xv = *reinterpret_cast<const float4*>(hsh + t * kSI + c0 + 4 * w);
          float a = sh[t];
          a = fmaf(s8f_i(qw[w], 0), xv.x, a);
          a = fmaf(s8f_i(qw[w], 1), xv.y, a);
          a = fmaf(s8f_i(qw[w], 2), xv.z, a);
          a = fmaf(s8f_i(qw[w], 3), xv.w, a);
          sh[t] = a;
        }
      }
#pragma unroll
      for (int t = 0; t < MT; ++t) shd[t] = fmaf(d, sh[t], shd[t]);
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float v = fmaf(sg[t], shd[t], acc[g][t]);
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (il == 0 && t < p.T) p.out[(long)t * kK + n] = __float2half(t < tn ? v : 0.f);
    }
  }
}

template <int MT, int NSB2>
__device__ void phase_c_l8(const Params& p, const Route<MT>& r, float* sm) {
  switch (p.ty2) {  // warp-uniform: straight-line code per type
    case 14: phase_c_l8t<14, MT, NSB2>(p, r, sm); break;
    case 8: phase_c_l8t<8, MT, NSB2>(p, r, sm); break;
    case 20: phase_c_l8t<20, MT, NSB2>(p, r, sm); break;
    case 16: phase_c_l8t<16, MT, NSB2>(p, r, sm); break;
    case 17: phase_c_l8t<17, MT, NSB2>(p, r, sm); break;
    case 18: phase_c_l8t<18, MT, NSB2>(p, r, sm); break;
    case 19: phase_c_l8t<19, MT, NSB2>(p, r, sm); break;
    case 22: phase_c_l8t<22, MT, NSB2>(p, r, sm); break;
    case 23: phase_c_l8t<23, MT, NSB2>(p, r, sm); break;
    case 29: phase_c_l8t<29, MT, NSB2>(p, r, sm); break;
    case 121: phase_c_l8t<121, MT, NSB2>(p, r, sm); break;
    default: phase_c_l8t<21, MT, NSB2>(p, r, sm); break;
  }
}

template <int TY2, int MT, int NSB2>
__device__ void phase_c_h2(const Params& p, const Route<MT>& r, float* sm) {
  // KI = expert intermediate on this rank (NSB2 super-blocks a down row); a warp covers RPW down
  // rows, LPR lanes each; the shared down rows use the same mapping (CPL columns a lane)
  constexpr int KI = 256 * NSB2, LPR = 4 * NSB2, RPW = 32 / LPR, CPL = kSI / LPR;
  __half* hs = reinterpret_cast<__half*>(sm);  // [kHCh][512] swizzled half
  float* s16 = sm + kHCh * kI / 2;             // [kHCh][KI / 16]
  float* hsh = s16 + kHCh * 32;            // [MT][256]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int W = gridDim.x * kNW;
  constexpr int kGroups = kK / RPW;        // RPW output rows a warp
  constexpr int kTW = 2;                   // groups a warp (W >= 256)
  const int tn = p.ntok ? min(p.T, *p.ntok) : p.T;
  for (int i = threadIdx.x; i < MT * kSI; i += blockDim.x) hsh[i] = __ldcg(p.scr + Scr<MT>::hsh + i);
  float acc[kTW][MT];
#pragma unroll
  for (int g = 0; g < kTW; ++g)
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[g][t] = 0.f;
  const int sbh = NSB2 == 2 ? (lane >> 2) & 1 : 0;
  const float* H = p.scr + Scr<MT>::h;
  for (int c0 = 0; c0 < r.np; c0 += kHCh) {
    const int nc = min(kHCh, r.np - c0);
    __syncthreads();
    for (int i = threadIdx.x; i < nc * (KI / 4); i += blockDim.x) {
      const int c = i / (KI / 4), q = i % (KI / 4);
      const int pk = r.upick[r.pu[c0 + c]][r.pt[c0 + c]];
      const float4 v = __ldcg(reinterpret_cast<const float4*>(H + (long)pk * KI) + q);
      *reinterpret_cast<uint2*>(hs + c * kI + swz<TY2>(4 * q)) = pack_h4(v.x, v.y, v.z, v.w);
    }
    __syncthreads();
    sums16h<TY2>(hs, s16, nc * kI);
#pragma unroll
    for (int g = 0; g < kTW; ++g) {
      const int grp = blockIdx.x * kNW + warp + g * W;
      if (grp >= kGroups) break;
      const int n = grp * RPW + lane / LPR;
      WideW<TY2> wv;
      HW<TY2> hw;
      int cu = -1;
      for (int c = 0; c < nc; ++c) {
        const int u = r.pu[c0 + c], t = r.pt[c0 + c];
        if (u != cu) {
          wv.load(p.w2 + r.uexp[u] * p.eb2 + (long)n * p.rb2, sbh, lane, NSB2);
          hw.decode(wv, lane);
          cu = u;
        }
        HX<TY2> lx;
        lx.load(hs + c * kI, s16 + c * 32, sbh, lane);
        const float v = r.wt[r.upick[u][t]] * sb_dot_h2<TY2>(hw, lx);
#pragma unroll
        for (int tt = 0; tt < MT; ++tt)
          if (tt == t) acc[g][tt] += v;
      }
    }
  }
  __syncthreads();  // hsh staged (when np == 0 there was no barrier above)
  float sg[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) sg[t] = __ldcg(p.scr + Scr<MT>::sg + t);
#pragma unroll
  for (int g = 0; g < kTW; ++g) {
    const int grp = blockIdx.x * kNW + warp + g * W;
    if (grp >= kGroups) break;
    const int n = grp * RPW + lane / LPR, il = lane % LPR;
    // shared down row n: lane il has columns CPL il .. CPL il + CPL - 1 (CPL / 32 Q8_0 blocks)
    const uint8_t* row = p.sdn + (long)n * p.sdn_rb;
    float shd[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) shd[t] = 0.f;
#pragma unroll
    for (int b = 0; b < CPL / 32; ++b) {
      const int c0 = CPL * il + 32 * b;
      const uint4 q0 = __ldcg(reinterpret_cast<const uint4*>(row + c0));
      const uint4 q1 = __ldcg(reinterpret_cast<const uint4*>(row + c0 + 16));
      const float d = __half2float(__ldg(reinterpret_cast<const __half*>(row + kSI + 2 * (c0 / 32))));
      const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
      float sh[MT];
#pragma unroll
      for (int t = 0; t < MT; ++t) sh[t] = 0.f;
      // straightforward order (bank conflicts are cheap at this size)
#pragma unroll
      for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const float4 xv = *reinterpret_cast<const float4*>(hsh + t * kSI + c0 + 4 * w);
          float a = sh[t];
          a = fmaf(s8f_i(qw[w], 0), xv.x, a);
          a = fmaf(s8f_i(qw[w], 1), xv.y, a);
          a = fmaf(s8f_i(qw[w], 2), xv.z, a);
          a = fmaf(s8f_i(qw[w], 3), xv.w, a);
          sh[t] = a;
        }
      }
#pragma unroll
      for (int t = 0; t < MT; ++t) shd[t] = fmaf(d, sh[t], shd[t]);
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float v = fmaf(sg[t], shd[t], acc[g][t]);
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (il == 0 && t < p.T) p.out[(long)t * kK + n] = __float2half(t < tn ? v : 0.f);
    }
  }
}

template <int MT>
constexpr int smem_floats() {
  constexpr int a = MT * kK;
  constexpr int b = MT * kK + MT * (kK / 16);
  constexpr int c0 = kHCh * kI + kHCh * 32 + MT * kSI;
  constexpr int c = c0 > kHCh * kHL8 + MT * kSI ? c0 : kHCh * kHL8 + MT * kSI;
  constexpr int ab = a > b ? a : b;
  constexpr int ab8 = ab > MT * kXL8 ? ab : MT * kXL8;
  return ab8 > c ? ab8 : c;
}

// PH: -1 = all phases (grid barriers), 0 / 1 / 2 = one phase (separate launches)
template <int TY1, int TY2, int MT, int PH, bool H2, int NSB2>
__global__ void __launch_bounds__(kNW * 32, 2) moe_block_kernel(Params p) {
  __shared__ __align__(16) float sm[smem_floats<MT>()];
  __shared__ Route<MT> r;
  const int tn = p.ntok ? min(p.T, *p.ntok) : p.T;
  if constexpr (PH < 0 || PH == 0) phase_a<MT>(p, sm);
  if constexpr (PH < 0) grid_sync(p.ctr);
  if constexpr (PH < 0 || PH >= 1) {
    __syncthreads();
    route_rows<MT>(p, r, tn);
  }
  if constexpr (PH < 0 || PH == 1) {
    if constexpr (TY1 == kL8) phase_b_l8<MT, NSB2>(p, r, sm);
    else if constexpr (H2) phase_b_h2<TY1, MT, NSB2>(p, r, sm);
    else phase_b<TY1, MT, NSB2>(p, r, sm);
  }
  if constexpr (PH < 0) grid_sync(p.ctr);
  if constexpr (PH < 0 || PH == 2) {
    __syncthreads();
    if constexpr (TY2 == kL8) phase_c_l8<MT, NSB2>(p, r, sm);
    else if constexpr (H2) phase_c_h2<TY2, MT, NSB2>(p, r, sm);
    else phase_c<TY2, MT, NSB2>(p, r, sm);
  }
}

}  // namespace gguf_moe_block

// x [T, 2048] fp16 (T <= 4); rw [256, 2048] fp16; sgw [2048] fp16; sgu [512, >=2176] u8 (Q8_0R);
// sdn [2048, >=272] u8 (Q8_0R); w1 [E, 1024, 8*B1]; w2 [E, 2048, rb2]; ntok int32 [1] (ignored if
// use_ntok == 0); scr f32 [>= Scr<4>::total]; ctr int64 [1]; out [T, 2048] fp16.
// grid: blocks (all resident when fused); fused: 1 launch with grid barriers, 0: 3 launches,
// 2 / 3 / 4: only phase 0 / 1 / 2 (timing).
inline void gguf_moe_block_pascal_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView rw,
    tvm::ffi::TensorView sgw,
    tvm::ffi::TensorView sgu,
    tvm::ffi::TensorView sdn,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ntok,
    tvm::ffi::TensorView scr,
    tvm::ffi::TensorView ctr,
    tvm::ffi::TensorView out,
    int64_t type1,
    int64_t type2,
    int64_t e0,
    int64_t use_ntok,
    int64_t grid,
    int64_t fused) {
  using namespace host;
  using namespace gguf_moe_block;
  auto device = SymbolicDevice{};
  auto T_s = SymbolicSize{"T"}, E_s = SymbolicSize{"E"}, E2_s = SymbolicSize{"E2"};
  auto B1_s = SymbolicSize{"b1"}, B2_s = SymbolicSize{"b2"}, SGU_s = SymbolicSize{"sgu_rb"}, SDN_s = SymbolicSize{"sdn_rb"};
  auto S_s = SymbolicSize{"scr"}, N1_s = SymbolicSize{"n1"}, C_s = SymbolicSize{"c"}, SG_s = SymbolicSize{"sg"};
  TensorMatcher({T_s, kK}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({kNE, kK}).with_dtype<fp16_t>().with_device(device).verify(rw);
  TensorMatcher({SG_s}).with_dtype<fp16_t>().with_device(device).verify(sgw);
  TensorMatcher({2 * kSI, SGU_s}).with_dtype<uint8_t>().with_device(device).verify(sgu);
  TensorMatcher({kK, SDN_s}).with_dtype<uint8_t>().with_device(device).verify(sdn);
  auto R1_s = SymbolicSize{"2I"};
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(w1);
  TensorMatcher({E2_s, kK, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({N1_s}).with_dtype<int32_t>().with_device(device).verify(ntok);
  TensorMatcher({S_s}).with_dtype<float>().with_device(device).verify(scr);
  TensorMatcher({C_s}).with_dtype<int64_t>().with_device(device).verify(ctr);
  TensorMatcher({T_s, kK}).with_dtype<fp16_t>().with_device(device).verify(out);
  const int T = (int)T_s.unwrap();
  CHECK_HOST(T >= 1 && T <= 4) << "gguf_moe_block: 1 <= T <= 4";
  CHECK_HOST(SG_s.unwrap() == kK && SGU_s.unwrap() >= kK + 2 * (kK / 32) && SDN_s.unwrap() >= kSdRow)
      << "gguf_moe_block: shared expert shapes";
  CHECK_HOST(S_s.unwrap() >= Scr<4>::total) << "gguf_moe_block: scratch";
  // experts whole on this rank (I = 512, 2 super-blocks a down row) or split across 2 ranks (I = 256)
  CHECK_HOST(R1_s.unwrap() == 1024 || R1_s.unwrap() == 512) << "gguf_moe_block: expert I 512 or 256 on this rank";
  const int nsb2 = (int)R1_s.unwrap() / 512;
  // lane-8 decoded types (IQ*, Q8_0, IQ4_NL, raw Q6_K): template kL8, type read at run time
  const bool l81 = type1 != 12 && type1 != 13 && gguf_iq::sb_bytes_rt((int)type1);
  const bool l82 = type2 != 12 && type2 != 13 && type2 != 114 && gguf_iq::sb_bytes_rt((int)type2);
  const bool l8 = l81 || l82;
  auto bytes = [&](int64_t ty) {
    return ty == 12 ? 144 : ty == 13 ? 176 : ty == 114 ? (nsb2 == 2 ? 216 : 224) : gguf_iq::sb_bytes_rt((int)ty);
  };
  CHECK_HOST((l81 || type1 == 12 || type1 == 13) && (l82 || type2 == 12 || type2 == 13 || type2 == 114))
      << "gguf_moe_block: types";
  CHECK_HOST(B1_s.unwrap() == 8 * bytes(type1) && B2_s.unwrap() == (type2 == 114 ? (nsb2 == 2 ? 432 : 224) : nsb2 * bytes(type2))) << "gguf_moe_block: row size";
  CHECK_HOST(grid >= 32) << "gguf_moe_block: grid >= 32 (phase C: 2 row groups a warp)";
  Params p;
  p.x = static_cast<const __half*>(x.data_ptr());
  p.rw = static_cast<const __half*>(rw.data_ptr());
  p.sgw = static_cast<const __half*>(sgw.data_ptr());
  p.sgu = static_cast<const uint8_t*>(sgu.data_ptr());
  p.sgu_rb = (long)sgu.stride(0);
  p.sdn = static_cast<const uint8_t*>(sdn.data_ptr());
  p.sdn_rb = (long)sdn.stride(0);
  p.w1 = static_cast<const uint8_t*>(w1.data_ptr());
  p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
  p.rb1 = (int)B1_s.unwrap();
  p.rb2 = (int)B2_s.unwrap();
  p.eb1 = (long)R1_s.unwrap() * p.rb1;
  p.eb2 = (long)kK * p.rb2;
  p.e0 = (int)e0;
  p.ty1 = (int)type1;
  p.ty2 = (int)type2;
  p.nloc = (int)E_s.unwrap();
  p.ntok = use_ntok ? static_cast<const int*>(ntok.data_ptr()) : nullptr;
  p.scr = static_cast<float*>(scr.data_ptr());
  p.ctr = static_cast<unsigned long long*>(ctr.data_ptr());
  p.out = static_cast<__half*>(out.data_ptr());
  p.T = T;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const bool h2 = (fused >> 4) & 1;
  fused &= 15;
#define MB(A, B, M)                                                 \
  do {                                                              \
    if (h2) {                                                       \
      if (nsb2 == 2) MBH(A, B, M, true, 2); else MBH(A, B, M, true, 1);   \
    } else {                                                        \
      if (nsb2 == 2) MBH(A, B, M, false, 2); else MBH(A, B, M, false, 1); \
    }                                                               \
  } while (0)
#define MBH(A, B, M, H, S)                                                \
  do {                                                                \
    if (fused == 1) {                                                 \
      moe_block_kernel<A, B, M, -1, H, S><<<(int)grid, kNW * 32, 0, st>>>(p); \
    } else {                                                          \
      if (fused != 3 && fused != 4)                                   \
        moe_block_kernel<A, B, M, 0, H, S><<<(int)grid, kNW * 32, 0, st>>>(p); \
      if (fused != 2 && fused != 4)                                   \
        moe_block_kernel<A, B, M, 1, H, S><<<(int)grid, kNW * 32, 0, st>>>(p); \
      if (fused != 2 && fused != 3)                                   \
        moe_block_kernel<A, B, M, 2, H, S><<<(int)grid, kNW * 32, 0, st>>>(p); \
    }                                                                 \
  } while (0)
#define MB2(A, B) \
  do {             \
    if (T <= 2)    \
      MB(A, B, 2); \
    else           \
      MB(A, B, 4); \
  } while (0)
#define ML(A, B)                                                                                     \
  do {                                                                                               \
    if (T <= 2) { if (nsb2 == 2) MBH(A, B, 2, false, 2); else MBH(A, B, 2, false, 1); }              \
    else { if (nsb2 == 2) MBH(A, B, 4, false, 2); else MBH(A, B, 4, false, 1); }                     \
  } while (0)
  if (l8) {  // fp32 phases only
    if (l81 && l82) ML(kL8, kL8);
    else if (l81) { if (type2 == 12) ML(kL8, 12); else if (type2 == 13) ML(kL8, 13); else ML(kL8, 114); }
    else { if (type1 == 12) ML(12, kL8); else ML(13, kL8); }
  } else if (type1 == 12 && type2 == 13) MB2(12, 13);
  else if (type1 == 12 && type2 == 114) MB2(12, 114);
  else if (type1 == 13 && type2 == 114) MB2(13, 114);
  else if (type1 == 13 && type2 == 13) MB2(13, 13);
  else if (type1 == 12 && type2 == 12) MB2(12, 12);
  else CHECK_HOST(false) << "gguf_moe_block: type pair";
#undef ML
#undef MB2
#undef MB
#undef MBH
  CHECK_CUDA(cudaGetLastError());
}

/// blocks a SM the fused kernel can keep resident (for the grid)
inline int64_t gguf_moe_block_pascal_occupancy(int64_t type1, int64_t type2, int64_t mt) {
  using namespace gguf_moe_block;
  int n = 0;
  auto occ = [&](auto k) { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, kNW * 32, 0); };
  // mt: rows bucket | h2 << 4 | (experts split across 2 ranks) << 5
  const bool h2 = (mt >> 4) & 1, split = (mt >> 5) & 1;
  mt &= 15;
#define OCS(A, B, S)                                                                                            \
  (h2 ? (mt <= 2 ? occ(moe_block_kernel<A, B, 2, -1, true, S>) : occ(moe_block_kernel<A, B, 4, -1, true, S>)) \
      : (mt <= 2 ? occ(moe_block_kernel<A, B, 2, -1, false, S>) : occ(moe_block_kernel<A, B, 4, -1, false, S>)))
#define OC(A, B) (split ? OCS(A, B, 1) : OCS(A, B, 2))
  const bool l81 = type1 != 12 && type1 != 13 && gguf_iq::sb_bytes_rt((int)type1);
  const bool l82 = type2 != 12 && type2 != 13 && type2 != 114 && gguf_iq::sb_bytes_rt((int)type2);
#define OL(A, B)                                                                                                    \
  (split ? (mt <= 2 ? occ(moe_block_kernel<A, B, 2, -1, false, 1>) : occ(moe_block_kernel<A, B, 4, -1, false, 1>)) \
         : (mt <= 2 ? occ(moe_block_kernel<A, B, 2, -1, false, 2>) : occ(moe_block_kernel<A, B, 4, -1, false, 2>)))
  if (l81 || l82) {
    if (l81 && l82) OL(kL8, kL8);
    else if (l81) { if (type2 == 12) OL(kL8, 12); else if (type2 == 13) OL(kL8, 13); else OL(kL8, 114); }
    else { if (type1 == 12) OL(12, kL8); else OL(13, kL8); }
  } else if (type1 == 12 && type2 == 13) OC(12, 13);
  else if (type1 == 12 && type2 == 114) OC(12, 114);
  else if (type1 == 13 && type2 == 114) OC(13, 114);
  else if (type1 == 13 && type2 == 13) OC(13, 13);
  else OC(12, 12);
#undef OL
#undef OC
#undef OCS
  return n;
}

}  // namespace sglang
