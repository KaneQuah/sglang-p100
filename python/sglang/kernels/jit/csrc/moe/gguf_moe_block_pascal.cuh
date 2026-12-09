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

template <int TY1, int MT>
__device__ void phase_b(const Params& p, const Route<MT>& r, float* sm) {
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
  const int items = r.nu * kI;
  float* H = p.scr + Scr<MT>::h;
  const long up_off = (long)kI * p.rb1;
  for (int it = gw; it < items; it += W) {
    const int u = it / kI, j = it % kI;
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
      if (lane == 0) H[(long)r.upick[u][t] * kI + j] = g / (1.f + __expf(-g)) * uu;
    }
  }
}

template <int TY2, int MT>
__device__ void phase_c(const Params& p, const Route<MT>& r, float* sm) {
  float* hs = sm;                          // [kHCh][512] swizzled
  float* s16 = sm + kHCh * kI;             // [kHCh][32]
  float* hsh = s16 + kHCh * 32;            // [MT][256]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int W = gridDim.x * kNW;
  constexpr int kGroups = kK / 4;          // 4 output rows a warp
  constexpr int kTW = 2;                   // groups a warp (W >= 256)
  const int tn = p.ntok ? min(p.T, *p.ntok) : p.T;
  for (int i = threadIdx.x; i < MT * kSI; i += blockDim.x) hsh[i] = __ldcg(p.scr + Scr<MT>::hsh + i);
  float acc[kTW][MT];
#pragma unroll
  for (int g = 0; g < kTW; ++g)
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[g][t] = 0.f;
  const int sbh = (lane >> 2) & 1;
  const float* H = p.scr + Scr<MT>::h;
  for (int c0 = 0; c0 < r.np; c0 += kHCh) {
    const int nc = min(kHCh, r.np - c0);
    __syncthreads();
    for (int i = threadIdx.x; i < nc * (kI / 4); i += blockDim.x) {
      const int c = i / (kI / 4), q = i % (kI / 4);
      const int pk = r.upick[r.pu[c0 + c]][r.pt[c0 + c]];
      const float4 v = __ldcg(reinterpret_cast<const float4*>(H + (long)pk * kI) + q);
      *reinterpret_cast<float4*>(hs + c * kI + swz<TY2>(4 * q)) = v;
    }
    __syncthreads();
    sums16<TY2>(hs, s16, nc * kI);
#pragma unroll
    for (int g = 0; g < kTW; ++g) {
      const int grp = blockIdx.x * kNW + warp + g * W;
      if (grp >= kGroups) break;
      const int n = grp * 4 + (lane >> 3);
      WideW<TY2> wv;
      int cu = -1;
      for (int c = 0; c < nc; ++c) {
        const int u = r.pu[c0 + c], t = r.pt[c0 + c];
        if (u != cu) {
          wv.load(p.w2 + r.uexp[u] * p.eb2 + (long)n * p.rb2, sbh, lane);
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
    const int n = grp * 4 + (lane >> 3), i8 = lane & 7;
    // shared down row n: lane i8 has columns 32 i8 .. 32 i8 + 31 (one Q8_0 block)
    const uint8_t* row = p.sdn + (long)n * p.sdn_rb;
    const uint4 q0 = __ldcg(reinterpret_cast<const uint4*>(row + 32 * i8));
    const uint4 q1 = __ldcg(reinterpret_cast<const uint4*>(row + 32 * i8 + 16));
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(row + kSI + 2 * i8)));
    const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float sh[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) sh[t] = 0.f;
    // straightforward order (bank conflicts are cheap at this size)
#pragma unroll
    for (int w = 0; w < 8; ++w) {
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const float4 xv = *reinterpret_cast<const float4*>(hsh + t * kSI + 32 * i8 + 4 * w);
        float a = sh[t];
        a = fmaf(s8f_i(qw[w], 0), xv.x, a);
        a = fmaf(s8f_i(qw[w], 1), xv.y, a);
        a = fmaf(s8f_i(qw[w], 2), xv.z, a);
        a = fmaf(s8f_i(qw[w], 3), xv.w, a);
        sh[t] = a;
      }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float v = fmaf(sg[t] * d, sh[t], acc[g][t]);
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (i8 == 0 && t < p.T) p.out[(long)t * kK + n] = __float2half(t < tn ? v : 0.f);
    }
  }
}

template <int MT>
constexpr int smem_floats() {
  constexpr int a = MT * kK;
  constexpr int b = MT * kK + MT * (kK / 16);
  constexpr int c = kHCh * kI + kHCh * 32 + MT * kSI;
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}

// PH: -1 = all phases (grid barriers), 0 / 1 / 2 = one phase (separate launches)
template <int TY1, int TY2, int MT, int PH>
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
  if constexpr (PH < 0 || PH == 1) phase_b<TY1, MT>(p, r, sm);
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
