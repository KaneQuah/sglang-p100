// Whole Qwen MoE block for 1-4 decode rows on Pascal (sm_60), GGUF experts, EP:
//
//   out[t] = sum_k w[t,k] * down_e(silu(gate_e x) * up_e x)  (this rank's experts)
//          + sigmoid(sg . x) * shared_down(silu(shared_gate x) * shared_up x)
//
// router logits (fp16 weights) + softmax top-k + routed experts + shared expert
// (Q8_0R, TP-split) in one launch of three phases separated by grid barriers
// (or three launches, SGLANG_PASCAL_MOE_BLOCK_FUSED=0):
//   A: router logits, shared-expert gate                           -> scratch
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
#ifndef MB_MINB
#define MB_MINB 2
#endif
#ifndef MB_MINB
#define MB_MINB 2
#endif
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

// x of the rows staged once, swizzled as gguf_moe_pascal's wide kernels read it
// (swz<TY1>), with the 16-column sums. Used by all three phases' x reads.
template <int TY, int MT>
__device__ __forceinline__ void stage_x(const Params& p, float* xs, float* s16) {
  for (int i = threadIdx.x; i < MT * kK / 4; i += blockDim.x) {
    const int t = i / (kK / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < p.T) {
      const uint2 raw = reinterpret_cast<const uint2*>(p.x)[i];
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<float4*>(xs + t * kK + swz<TY>(4 * (i % (kK / 4)))) = v;
  }
  __syncthreads();
  sums16<TY>(xs, s16, MT * kK);
}

// columns 8 lane + 256 c .. + 7 of row t of the swizzled x
template <int TY>
__device__ __forceinline__ void x8(const float* xs, int lane, int c, float (&v)[8]) {
  const int col = 8 * lane + 256 * c;
  const float4 a = *reinterpret_cast<const float4*>(xs + swz<TY>(col));
  const float4 b = *reinterpret_cast<const float4*>(xs + swz<TY>(col + 4));
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// fp16 row (K = 2048) . x for MT rows
template <int TY, int MT>
__device__ __forceinline__ void dot_h16(const __half* __restrict__ row, const float* xs, int lane, float (&acc)[MT]) {
  uint4 w[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) w[c] = __ldg(reinterpret_cast<const uint4*>(row + 8 * lane + 256 * c));
#pragma unroll 1
  for (int t = 0; t < MT; ++t) {
    float a = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float v[8];
      x8<TY>(xs + t * kK, lane, c, v);
      const uint32_t r[4] = {w[c].x, w[c].y, w[c].z, w[c].w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r[q]));
        a = fmaf(f.x, v[2 * q], a);
        a = fmaf(f.y, v[2 * q + 1], a);
      }
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = i == t ? a : acc[i];
  }
}

// Q8_0R row (K = 2048): this lane's 8 x 8 weights
struct Q8Row {
  uint2 w[8];
  uint32_t d[8];
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int lane) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      w[c] = __ldcg(reinterpret_cast<const uint2*>(row + 8 * lane + 256 * c));
      d[c] = __ldg(reinterpret_cast<const unsigned short*>(row + kK + 2 * ((lane >> 2) + 8 * c)));
    }
  }
  template <int TY>
  __device__ __forceinline__ float dot(const float* xs, int lane) const {
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float v[8];
      x8<TY>(xs, lane, c, v);
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        a = fmaf(s8f_i(w[c].x, b), v[b], a);
        a = fmaf(s8f_i(w[c].y, b), v[4 + b], a);
      }
      acc = fmaf(__half2float(__ushort_as_half((unsigned short)d[c])), a, acc);
    }
    return acc;
  }
};

template <int MT>
__device__ __forceinline__ void warp_sum_n(float (&a)[MT]) {
#pragma unroll
  for (int t = 0; t < MT; ++t) a[t] = warp_sum(a[t]);
}

// a lane's x slice of a super-block in the swizzled smem vector, read on use
// (WideX's columns without holding 64 floats in registers)
template <int TY>
struct SX {
  const float* lo;
  const float* hi;
  int f;
  float sl0, sl1, sh0, sh1;
  __device__ __forceinline__ void init(const float* xs, const float* s16, int sb, int lane) {
    const int q = lane & 3;
    f = q | ((sb & 1) << 2);
    const float* base = xs + 256 * sb;
    const int clo = TY == 114 ? 32 * (q >> 1) + 8 * (q & 1) : 16 * q;
    const int chi = TY == 114 ? clo + 16 : clo + 8;
    lo = base + 4 * clo;
    hi = base + 4 * chi;
    const float* sp = s16 + 16 * sb;
    sl0 = sp[clo >> 2];
    sl1 = sp[(clo >> 2) + 1];
    sh0 = sp[chi >> 2];
    sh1 = sp[(chi >> 2) + 1];
  }
  __device__ __forceinline__ float4 l(int w) const { return *reinterpret_cast<const float4*>(lo + 4 * (w ^ f)); }
  __device__ __forceinline__ float4 h(int w) const { return *reinterpret_cast<const float4*>(hi + 4 * (w ^ f)); }
};

__device__ __forceinline__ float dot4v(uint32_t v, float4 x, float a) {
  a = fmaf(byte_f<0>(v), x.x, a);
  a = fmaf(byte_f<1>(v), x.y, a);
  a = fmaf(byte_f<2>(v), x.z, a);
  return fmaf(byte_f<3>(v), x.w, a);
}

// sb_dot_wide / sb_dot_q6r with x from smem
template <int TY>
__device__ __forceinline__ float sdot(const WideW<TY>& wv, int lane, const SX<TY>& x) {
  const uint32_t qw[8] = {wv.q0.x, wv.q0.y, wv.q0.z, wv.q0.w, wv.q1.x, wv.q1.y, wv.q1.z, wv.q1.w};
  const int q = lane & 3;
  if constexpr (TY == 114) {
    const int n = q >> 1, p = q & 1;
    const uint32_t hw[8] = {wv.h0.x, wv.h0.y, wv.h0.z, wv.h0.w, wv.h1.x, wv.h1.y, wv.h1.z, wv.h1.w};
    float fl[2] = {0.f, 0.f}, fh[2] = {0.f, 0.f};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t hb = hw[w] >> (2 * p);
      const uint32_t lo = (qw[w] & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4);
      const uint32_t hi = ((qw[w] >> 4) & 0x0F0F0F0Fu) | (((hb >> 4) & 0x03030303u) << 4);
      fl[w >> 2] = dot4v(lo, x.l(w), fl[w >> 2]);
      fh[w >> 2] = dot4v(hi, x.h(w), fh[w >> 2]);
    }
    const uint4 sc = wv.hdr;
    const uint32_t wl = n ? sc.z : sc.x, wh = n ? sc.w : sc.y;
    const int sh = 16 * p;
    const float l0 = (float)((int)(wl << (24 - sh)) >> 24), l1 = (float)((int)(wl << (16 - sh)) >> 24);
    const float h0 = (float)((int)(wh << (24 - sh)) >> 24), h1 = (float)((int)(wh << (16 - sh)) >> 24);
    const float d = __half2float(__ushort_as_half((unsigned short)wv.dbits));
    float acc = l0 * (256.f * fl[0] - 160.f * x.sl0);
    acc = fmaf(l1, 256.f * fl[1] - 160.f * x.sl1, acc);
    acc = fmaf(h0, 256.f * fh[0] - 160.f * x.sh0, acc);
    acc = fmaf(h1, 256.f * fh[1] - 160.f * x.sh1, acc);
    return d * acc;
  } else {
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
      flo = dot4v(lo, x.l(w), flo);
      fhi = dot4v(hi, x.h(w), fhi);
    }
    const __half2 dd = *reinterpret_cast<const __half2*>(&wv.hdr.x);
    const float d = __low2float(dd), dmin = __high2float(dd);
    const uint32_t y = wv.hdr.y, z = wv.hdr.z, ww = wv.hdr.w;
    const bool first = q < 2;
    const uint32_t scw = first ? (y & 0x3F3F3F3Fu) : ((ww & 0x0F0F0F0Fu) | ((y >> 2) & 0x30303030u));
    const uint32_t mw = first ? (z & 0x3F3F3F3Fu) : (((ww >> 4) & 0x0F0F0F0Fu) | ((z >> 2) & 0x30303030u));
    const uint32_t sel0 = 0x7044u | ((uint32_t)((2 * q) & 3) << 8), sel1 = sel0 + 0x100u;
    const float fs0 = __int_as_float((int)__byte_perm(scw, 0x3F000000u, sel0));
    const float fs1 = __int_as_float((int)__byte_perm(scw, 0x3F000000u, sel1));
    const float fm0 = __int_as_float((int)__byte_perm(mw, 0x3F000000u, sel0));
    const float fm1 = __int_as_float((int)__byte_perm(mw, 0x3F000000u, sel1));
    const float d256 = 256.f * d, m256 = 256.f * dmin;
    const float a0 = fmaf(d256, fs0, -128.f * d), a1 = fmaf(d256, fs1, -128.f * d);
    const float b0 = fmaf(m256, fm0, -128.f * dmin), b1 = fmaf(m256, fm1, -128.f * dmin);
    return 256.f * (a0 * flo + a1 * fhi) - (128.f * a0 + b0) * (x.sl0 + x.sl1) - (128.f * a1 + b1) * (x.sh0 + x.sh1);
  }
}

// phase A: router logits (fp16 rows) and the shared-expert gate
template <int TY1, int MT>
__device__ void phase_a(const Params& p, const float* xs) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * kNW + (threadIdx.x >> 5), W = gridDim.x * kNW;
  for (int task = gw; task < kNE + 1; task += W) {
    float a[MT];
    dot_h16<TY1, MT>(task < kNE ? p.rw + (long)task * kK : p.sgw, xs, lane, a);
    warp_sum_n<MT>(a);
    if (lane < MT) {
      float v = a[0];
#pragma unroll
      for (int t = 1; t < MT; ++t) v = lane == t ? a[t] : v;
      if (task < kNE)
        p.scr[Scr<MT>::logits + lane * kNE + task] = __half2float(__float2half(v));  // the router's logits are fp16
      else
        p.scr[Scr<MT>::sg + lane] = 1.f / (1.f + __expf(-v));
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
  int pu[MT * kTopk], pt[MT * kTopk], pk[MT * kTopk];
  int pnext[MT * kTopk];     // next pair of another expert
};

// softmax top-8 of a row's 256 logits, one warp a row (route_kernel's picks and
// weights, renormalized); then warp 0 lists this rank's unique experts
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
      pr = __shfl_sync(0xffffffffu, pr, bi & 31);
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
  if (warp == 0) {
    // lane = pick (t * 8 + k); MT * 8 <= 32
    int e = -1;
    if (lane < tn * kTopk) {
      e = r.sel[lane] - p.e0;
      if (e < 0 || e >= p.nloc) e = -1;
    }
    int first = lane, u_lo = 0;  // first lane of my expert; picks of experts listed before mine
    for (int q = 0; q < 32; ++q) {
      const int eq = __shfl_sync(0xffffffffu, e, q);
      if (q < lane && eq == e && first == lane) first = q;
    }
    const bool lead = e >= 0 && first == lane;
    const unsigned lm = __ballot_sync(0xffffffffu, lead);
    const int u = __shfl_sync(0xffffffffu, __popc(lm & ((1u << lane) - 1)), first);
    const unsigned valid = __ballot_sync(0xffffffffu, e >= 0);
    // pair index: valid picks of lower u, or same u and lower lane
    int idx = 0;
    for (int q = 0; q < 32; ++q) {
      const int uq = __shfl_sync(0xffffffffu, u, q);
      if ((valid >> q & 1) && (uq < u || (uq == u && q < lane))) ++idx;
    }
    const int t = lane / kTopk;
    if (lead) {
      r.uexp[u] = e;
    }
    // umask: OR of the rows of the picks of each expert
    int m = 0;
    for (int q = 0; q < 32; ++q) {
      const int uq = __shfl_sync(0xffffffffu, u, q);
      if ((valid >> q & 1) && uq == u) m |= 1 << (q / kTopk);
    }
    if (e >= 0) {
      if (lead) r.umask[u] = m;
      r.upick[u][t] = lane;
      r.pu[idx] = u;
      r.pt[idx] = t;
      r.pk[idx] = lane;
    }
    if (lane == 0) {
      r.nu = __popc(lm);
      r.np = __popc(valid);
    }
    __syncwarp();
    const int np = __popc(valid);
    if (lane < np) {
      int nx = lane + 1;
      while (nx < np && r.pu[nx] == r.pu[lane]) ++nx;
      r.pnext[lane] = nx;
    }
  }
  __syncthreads();
}

// phase B: (expert, gate|up row pair) items, dotted with each row that picked
// the expert; then the shared expert's gate|up pairs
template <int TY1, int MT>
__device__ void phase_b(const Params& p, const Route<MT>& r, const float* xs, const float* s16) {
  const int lane = threadIdx.x & 31, sb = lane >> 2;
  const int gw = blockIdx.x * kNW + (threadIdx.x >> 5), W = gridDim.x * kNW;
  const int items = r.nu * kI;
  float* H = p.scr + Scr<MT>::h;
  const long up_off = (long)kI * p.rb1;
  for (int it = gw; it < items; it += W) {
    const int u = it / kI, j = it % kI;
    WideW<TY1> wg, wu;
    const uint8_t* pg = p.w1 + r.uexp[u] * p.eb1 + (long)j * p.rb1;
    wg.load(pg, sb, lane);
    wu.load(pg + up_off, sb, lane);
    const int m = r.umask[u];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      if (!(m >> t & 1)) continue;
      SX<TY1> sx;
      sx.init(xs + t * kK, s16 + t * (kK / 16), sb, lane);
      const float g = warp_sum(sdot<TY1>(wg, lane, sx));
      const float uu = warp_sum(sdot<TY1>(wu, lane, sx));
      if (lane == 0) H[(long)r.upick[u][t] * kI + j] = g / (1.f + __expf(-g)) * uu;
    }
  }
  // shared expert gate|up: warps from the top of the grid
  for (int j = W - 1 - gw; j < kSI; j += W) {
    float a[MT];
    {
      Q8Row g;
      g.load(p.sgu + (long)j * p.sgu_rb, lane);
#pragma unroll 1
      for (int t = 0; t < MT; ++t) {
        const float v = warp_sum(g.dot<TY1>(xs + t * kK, lane));
#pragma unroll
        for (int i = 0; i < MT; ++i) a[i] = i == t ? v : a[i];
      }
    }
    Q8Row u;
    u.load(p.sgu + (long)(kSI + j) * p.sgu_rb, lane);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const float b = warp_sum(u.dot<TY1>(xs + t * kK, lane));
      if (lane == 0 && t < p.T) p.scr[Scr<MT>::hsh + t * kSI + j] = a[t] / (1.f + __expf(-a[t])) * b;
    }
  }
}

// phase C: 4 output rows a warp; per (expert, row) pair of this rank the h vector
// staged in smem (kHCh at a time), each expert's down rows read once (the next
// expert's loaded while the current one is dotted); then the shared down row and
// the combine
template <int TY2, int MT>
__device__ void phase_c(const Params& p, const Route<MT>& r, float* sm) {
  float* hs = sm;                          // [kHCh][512] swizzled
  float* s16 = sm + kHCh * kI;             // [kHCh][32]
  float* hsh = s16 + kHCh * 32;            // [MT][256]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int W = gridDim.x * kNW;
  constexpr int kGroups = kK / 4;
  const int tn = p.ntok ? min(p.T, *p.ntok) : p.T;
  const int sbh = (lane >> 2) & 1;
  const float* H = p.scr + Scr<MT>::h;
  const int np = r.np;
  float sg[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) sg[t] = __ldcg(p.scr + Scr<MT>::sg + t);
  for (int i = threadIdx.x; i < MT * kSI; i += blockDim.x) hsh[i] = __ldcg(p.scr + Scr<MT>::hsh + i);
  // group loop uniform over the block (barriers inside)
  for (int g0 = blockIdx.x * kNW; g0 < kGroups; g0 += W) {
    const int grp = g0 + warp;
    const bool act = grp < kGroups;
    const int n = min(grp, kGroups - 1) * 4 + (lane >> 3);
    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.f;
    WideW<TY2> cur, nxt;
    if (act && np > 0) {
      cur.load(p.w2 + r.uexp[r.pu[0]] * p.eb2 + (long)n * p.rb2, sbh, lane);
      if (r.pnext[0] < np) nxt.load(p.w2 + r.uexp[r.pu[r.pnext[0]]] * p.eb2 + (long)n * p.rb2, sbh, lane);
    }
    for (int c0 = 0; c0 < np; c0 += kHCh) {
      const int nc = min(kHCh, np - c0);
      __syncthreads();
      for (int i = threadIdx.x; i < nc * (kI / 4); i += blockDim.x) {
        const int c = i / (kI / 4), q = i % (kI / 4);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(H + (long)r.pk[c0 + c] * kI) + q);
        *reinterpret_cast<float4*>(hs + c * kI + swz<TY2>(4 * q)) = v;
      }
      __syncthreads();
      sums16<TY2>(hs, s16, nc * kI);
      if (act) {
        for (int c = 0; c < nc; ++c) {
          const int pc = c0 + c;
          if (pc > 0 && r.pu[pc] != r.pu[pc - 1]) {
            cur = nxt;
            const int nn = r.pnext[pc];
            if (nn < np) nxt.load(p.w2 + r.uexp[r.pu[nn]] * p.eb2 + (long)n * p.rb2, sbh, lane);
          }
          SX<TY2> sx;
          sx.init(hs + c * kI, s16 + c * 32, sbh, lane);
          const float v = r.wt[r.pk[pc]] * sdot<TY2>(cur, lane, sx);
          const int t = r.pt[pc];
#pragma unroll
          for (int tt = 0; tt < MT; ++tt)
            if (tt == t) acc[tt] += v;
        }
      }
    }
    __syncthreads();  // hsh staged
    if (act) {
      const int i8 = lane & 7;
      const uint8_t* row = p.sdn + (long)n * p.sdn_rb;
      const uint4 q0 = __ldcg(reinterpret_cast<const uint4*>(row + 32 * i8));
      const uint4 q1 = __ldcg(reinterpret_cast<const uint4*>(row + 32 * i8 + 16));
      const float d = __half2float(__ldg(reinterpret_cast<const __half*>(row + kSI + 2 * i8)));
      const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        float a = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const float4 xv = *reinterpret_cast<const float4*>(hsh + t * kSI + 32 * i8 + 4 * w);
          a = fmaf(s8f_i(qw[w], 0), xv.x, a);
          a = fmaf(s8f_i(qw[w], 1), xv.y, a);
          a = fmaf(s8f_i(qw[w], 2), xv.z, a);
          a = fmaf(s8f_i(qw[w], 3), xv.w, a);
        }
        float v = fmaf(sg[t] * d, a, acc[t]);
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (i8 == 0 && t < p.T) p.out[(long)t * kK + n] = __float2half(t < tn ? v : 0.f);
      }
    }
  }
}

template <int MT>
constexpr int smem_floats() {
  constexpr int b = MT * kK + MT * (kK / 16);
  constexpr int c = kHCh * kI + kHCh * 32 + MT * kSI;
  return b > c ? b : c;
}

// PH: -1 = all phases (grid barriers), 0 / 1 / 2 = one phase (separate launches)
template <int TY1, int TY2, int MT, int PH>
__global__ void __launch_bounds__(kNW * 32, MB_MINB) moe_block_kernel(Params p) {
  __shared__ __align__(16) float sm[smem_floats<MT>()];
  __shared__ Route<MT> r;
  const int tn = p.ntok ? min(p.T, *p.ntok) : p.T;
  float* xs = sm;
  float* s16 = sm + MT * kK;
  if constexpr (PH <= 1) stage_x<TY1, MT>(p, xs, s16);
  if constexpr (PH < 0 || PH == 0) phase_a<TY1, MT>(p, xs);
  if constexpr (PH < 0) grid_sync(p.ctr);
  if constexpr (PH < 0 || PH >= 1) {
    __syncthreads();
    route_rows<MT>(p, r, tn);
  }
  if constexpr (PH < 0 || PH == 1) phase_b<TY1, MT>(p, r, xs, s16);
  if constexpr (PH < 0) grid_sync(p.ctr);
  if constexpr (PH < 0 || PH == 2) {
    __syncthreads();
    phase_c<TY2, MT>(p, r, sm);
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
  TensorMatcher({E_s, 2 * kI, B1_s}).with_dtype<uint8_t>().with_device(device).verify(w1);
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
  auto bytes = [](int64_t ty) { return ty == 12 ? 144 : ty == 13 ? 176 : ty == 114 ? 216 : 0; };
  CHECK_HOST((type1 == 12 || type1 == 13) && (type2 == 12 || type2 == 13 || type2 == 114)) << "gguf_moe_block: types";
  CHECK_HOST(B1_s.unwrap() == 8 * bytes(type1) && B2_s.unwrap() == 2 * bytes(type2)) << "gguf_moe_block: row size";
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
  p.eb1 = (long)2 * kI * p.rb1;
  p.eb2 = (long)kK * p.rb2;
  p.e0 = (int)e0;
  p.nloc = (int)E_s.unwrap();
  p.ntok = use_ntok ? static_cast<const int*>(ntok.data_ptr()) : nullptr;
  p.scr = static_cast<float*>(scr.data_ptr());
  p.ctr = static_cast<unsigned long long*>(ctr.data_ptr());
  p.out = static_cast<__half*>(out.data_ptr());
  p.T = T;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
#define MB(A, B, M)                                                   \
  do {                                                                \
    if (fused == 1) {                                                 \
      moe_block_kernel<A, B, M, -1><<<(int)grid, kNW * 32, 0, st>>>(p); \
    } else {                                                          \
      if (fused != 3 && fused != 4)                                   \
        moe_block_kernel<A, B, M, 0><<<(int)grid, kNW * 32, 0, st>>>(p); \
      if (fused != 2 && fused != 4)                                   \
        moe_block_kernel<A, B, M, 1><<<(int)grid, kNW * 32, 0, st>>>(p); \
      if (fused != 2 && fused != 3)                                   \
        moe_block_kernel<A, B, M, 2><<<(int)grid, kNW * 32, 0, st>>>(p); \
    }                                                                 \
  } while (0)
#define MB2(A, B) \
  do {             \
    if (T <= 2)    \
      MB(A, B, 2); \
    else           \
      MB(A, B, 4); \
  } while (0)
  if (type1 == 12 && type2 == 13) MB2(12, 13);
  else if (type1 == 12 && type2 == 114) MB2(12, 114);
  else if (type1 == 13 && type2 == 114) MB2(13, 114);
  else if (type1 == 13 && type2 == 13) MB2(13, 13);
  else if (type1 == 12 && type2 == 12) MB2(12, 12);
  else CHECK_HOST(false) << "gguf_moe_block: type pair";
#undef MB2
#undef MB
  CHECK_CUDA(cudaGetLastError());
}

/// blocks a SM the fused kernel can keep resident (for the grid)
inline int64_t gguf_moe_block_pascal_occupancy(int64_t type1, int64_t type2, int64_t mt) {
  using namespace gguf_moe_block;
  int n = 0;
  auto occ = [&](auto k) { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, kNW * 32, 0); };
#define OC(A, B) (mt <= 2 ? occ(moe_block_kernel<A, B, 2, -1>) : occ(moe_block_kernel<A, B, 4, -1>))
  if (type1 == 12 && type2 == 13) OC(12, 13);
  else if (type1 == 12 && type2 == 114) OC(12, 114);
  else if (type1 == 13 && type2 == 114) OC(13, 114);
  else if (type1 == 13 && type2 == 13) OC(13, 13);
  else OC(12, 12);
#undef OC
  return n;
}

}  // namespace sglang
