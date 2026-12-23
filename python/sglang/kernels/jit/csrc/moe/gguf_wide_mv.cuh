#pragma once

// Dense mat-vec y [M, N] = x [M, K] @ dequant(w)^T for Q6R (114), Q4_K (12) and Q5_K (13) rows of any even number
// of super-blocks (K % 512 == 0), for the small M of a decode step. gguf_moe_pascal.cuh has the K = 2048 versions.
//
// Rows repacked at load (kernels/ops/gemm/gguf_wide_mv.py), same bits in another order:
//   114 Q6R:    [ql | qh of each super-block (192)] [scales (16)] [d (2)] [pad to 32 bytes]
//   123 IQ4_XS: [qs of each super-block (128)] [d, scales_h, scales_l (8)]
//   120 IQ4_NL: [qs of each block (16)] [d (2)] [pad to 16 bytes]; K % 64 == 0. Both on tensor cores only.
// Four lanes take a super-block, each 64 weights of it (WideW), so every load is 16 bytes and used in full.

#include "gguf_moe_pascal.cuh"
#include "gguf_moe_pf_pascal.cuh"

namespace sglang {
namespace gguf_wide {
using gguf_moe_pascal::sb_dot_wide;
using gguf_moe_pascal::WideW;
using gguf_moe_pascal::WideX;

// first column of a lane's low-nibble weights in the super-block, and the distance to its high-nibble ones
template <int TY>
__device__ __forceinline__ int lo_col(int q) { return TY == 114 ? 128 * (q >> 1) + 32 * (q & 1) : 64 * q; }
template <int TY>
constexpr int hi_off() { return TY == 114 ? 64 : 32; }
template <int TY>
constexpr bool is_iq4() { return TY == 120 || TY == 123; }

// ---- M <= 2: fp32 FMA. Warp p of a block keeps the x of super-blocks S p .. S p + S - 1 in registers and walks the
// rows, 8 / S of them at a time (grid-strided); the block's warps add their parts through shared memory.
constexpr int kIt = 16;  // row groups between two reductions
template <int TY, int MT, int S, bool PF>
__global__ void __launch_bounds__(192) regs_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, int K,
    long ldx, long ldy, long rb) {
  constexpr int R = 8 / S;
  extern __shared__ float part[];  // [kIt][P][R][MT]
  const int lane = threadIdx.x & 31, role = threadIdx.x >> 5, P = blockDim.x >> 5, nsb = K >> 8;
  const int sb = S * role + ((lane >> 2) & (S - 1)), rr = lane / (4 * S), q = lane & 3;
  WideX<TY> lx[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const __half* xr = x + (m < M ? m : 0) * ldx + 256 * sb + lo_col<TY>(q);
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int o = (i & 3) * 8 + (i >> 2) * hi_off<TY>();
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(xr + o));
      const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
      float* d = (i >> 2 ? lx[m].hi : lx[m].lo) + (i & 3) * 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&uw[j]));
        d[2 * j] = f.x;
        d[2 * j + 1] = f.y;
        s[i >> 1] += f.x + f.y;
      }
    }
    lx[m].sl0 = s[0], lx[m].sl1 = s[1], lx[m].sh0 = s[2], lx[m].sh1 = s[3];
  }
  const int step = gridDim.x;
  int g = blockIdx.x;  // row group
  auto row = [&](int gg) { return w + (long)min(R * gg + rr, N - 1) * rb; };
  WideW<TY> cur;
  if constexpr (PF)
    if (R * g < N) cur.load(row(g), sb, lane, nsb);
  while (R * g < N) {
    const int g0 = g;
    int n = 0;
    for (; n < kIt && R * g < N; ++n, g += step) {
      WideW<TY> nxt;
      if constexpr (PF) {
        if (R * (g + step) < N) nxt.load(row(g + step), sb, lane, nsb);
      } else {
        cur.load(row(g), sb, lane, nsb);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float v = sb_dot_wide<TY>(cur, lane, lx[m]);
#pragma unroll
        for (int o = 2 * S; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((lane & (4 * S - 1)) == 0) part[((n * P + role) * R + rr) * MT + m] = v;
      }
      if constexpr (PF) cur = nxt;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < n * R * MT; t += blockDim.x) {
      const int it = t / (R * MT), r = (t / MT) % R, m = t % MT, o = R * (g0 + it * step) + r;
      if (o >= N || m >= M) continue;
      float v = 0.f;
      for (int p = 0; p < P; ++p) v += part[((it * P + p) * R + r) * MT + m];
      y[m * ldy + o] = __float2half(v);
    }
    __syncthreads();
  }
}

#ifdef SGLANG_MOE_PF_MMA
// ---- M <= 8: fp16 tensor cores, fp32 sums. A block takes 16 rows; its warps share the super-blocks. Fragment layout
// of mma.m16n8k8 as in mv_tc_turing.cuh: lane l holds rows l / 4 and l / 4 + 8 of w and row l / 4 of x.
template <int TY>
struct WideT : WideW<TY> {};
template <>
struct WideT<120> {
  uint4 q0, q1;
  uint32_t d2;  // the two blocks' scales
};
template <>
struct WideT<123> {
  uint4 q0, q1;
  uint2 hdr;  // d, scales_h, scales_l[4]
};
// slot: group of 64 columns, nslot of them in a row
template <int TY>
__device__ __forceinline__ void ldw(const uint8_t* row, int slot, int nslot, WideT<TY>& r) {
  if constexpr (is_iq4<TY>()) {
    r.q0 = __ldcg(reinterpret_cast<const uint4*>(row + 32 * slot));
    r.q1 = __ldcg(reinterpret_cast<const uint4*>(row + 32 * slot + 16));
    if constexpr (TY == 120) r.d2 = __ldg(reinterpret_cast<const uint32_t*>(row + 32 * nslot + 4 * slot));
    else r.hdr = __ldg(reinterpret_cast<const uint2*>(row + 32 * nslot + 8 * (slot >> 2)));
  } else {
    r.load(row, slot >> 2, slot & 3, nslot >> 2);
  }
}
template <int TY>
struct Dec {  // what one lane needs besides the bits: scales as fp16 pairs, [hi][16-column piece]
  half2 a[2][2], c[2];
};
template <int TY>
__device__ __forceinline__ void scales(const WideT<TY>& r, int q, Dec<TY>& s) {
  using namespace gguf_moe_pf;
  if constexpr (TY == 114) {
    const float d = __half2float(__ushort_as_half((unsigned short)r.dbits));
    const uint32_t lo = q >> 1 ? r.hdr.z : r.hdr.x, hi = q >> 1 ? r.hdr.w : r.hdr.y;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        s.a[h][i] = dup_h2(d * (float)((int)((h ? hi : lo) << (24 - 16 * (q & 1) - 8 * i)) >> 24));
  } else if constexpr (TY == 120) {
    const half2 dd = as_h2(r.d2);
    s.a[0][0] = s.a[1][0] = __low2half2(dd);
    s.a[0][1] = s.a[1][1] = __high2half2(dd);
  } else if constexpr (TY == 123) {
    const float d = __half2float(__ushort_as_half((unsigned short)(r.hdr.x & 0xFFFF)));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = 2 * q + i;
      const int ls = ((r.hdr.y >> (4 * j)) & 15) | (((r.hdr.x >> (16 + 2 * j)) & 3) << 4);
      s.a[0][i] = s.a[1][i] = dup_h2(d * (i2f(ls) - 32.f));
    }
  } else {  // a q - c = a (q - mid) + (mid a - c): the second term is small, so its fp16 rounding is too
    constexpr float mid = TY == 12 ? 8.f : 16.f;
    const half2 dd = as_h2(r.hdr.x);
    const float d = __low2float(dd), dmin = __high2float(dd);
    const uint32_t y = r.hdr.y, z = r.hdr.z, ww = r.hdr.w;
    const uint32_t scw = q < 2 ? (y & 0x3F3F3F3Fu) : ((ww & 0x0F0F0F0Fu) | ((y >> 2) & 0x30303030u));
    const uint32_t mw = q < 2 ? (z & 0x3F3F3F3Fu) : (((ww >> 4) & 0x0F0F0F0Fu) | ((z >> 2) & 0x30303030u));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int sh = 8 * ((2 * q + h) & 3);
      const float a = d * i2f((scw >> sh) & 255);
      s.a[h][0] = s.a[h][1] = dup_h2(a);
      s.c[h] = dup_h2(fmaf(mid, a, -dmin * i2f((mw >> sh) & 255)));
    }
  }
}
// weights b = 16 i .. 16 i + 15 of the lane's low (hi = 0) or high (1) nibbles, pairs (0, 2) (1, 3) (4, 6) ...
template <int TY>
__device__ __forceinline__ void unpack(const WideT<TY>& r, const Dec<TY>& s, int q, int hi, int i, uint32_t (&o)[8]) {
  using namespace gguf_moe_pf;
  const uint4 qv = i ? r.q1 : r.q0;
  const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
  if constexpr (is_iq4<TY>()) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t v = gguf_iq::iq4_lut((qw[j] >> (4 * hi)) & 0x0F0F0F0Fu);
      o[2 * j] = as_u32(__hmul2(u2h2(v & 0x00FF00FFu, dup_h2(-1152.f)), s.a[hi][i]));
      o[2 * j + 1] = as_u32(__hmul2(u2h2((v >> 8) & 0x00FF00FFu, dup_h2(-1152.f)), s.a[hi][i]));
    }
  } else {
  uint32_t hw[4] = {0, 0, 0, 0};
  if constexpr (TY == 13 || TY == 114) {
    const uint4 hv = i ? r.h1 : r.h0;
    hw[0] = hv.x, hw[1] = hv.y, hw[2] = hv.z, hw[3] = hv.w;
  }
  const half2 bias = dup_h2(TY == 114 ? -1056.f : TY == 12 ? -1032.f : -1040.f);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int s8 = 8 * (j & 1);
    uint32_t v = (qw[j >> 1] >> (4 * hi + s8)) & 0x000F000Fu;
    if constexpr (TY == 114) v |= ((hw[j >> 1] >> (2 * (q & 1) + 4 * hi + s8)) & 0x00030003u) << 4;
    if constexpr (TY == 13) v |= ((hw[j >> 1] >> (2 * q + hi + s8)) & 0x00010001u) << 4;
    const half2 f = u2h2(v, bias);
    o[j] = as_u32(TY == 114 ? __hmul2(f, s.a[hi][i]) : __hfma2(f, s.a[hi][i], s.c[hi]));
  }
  }
}

template <int TY, bool PF>
__global__ void __launch_bounds__(192) tc_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, int K,
    long ldx, long ldy, long rb) {
  extern __shared__ float part[];  // [P - 1][32][4]
  const int lane = threadIdx.x & 31, role = threadIdx.x >> 5, P = blockDim.x >> 5, ns = K >> 6, nsb = (ns + 3) >> 2;
  const int row = lane >> 2, q = lane & 3, r0 = blockIdx.x * 16 + row;
  const uint8_t* wa = w + (long)min(r0, N - 1) * rb;
  const uint8_t* wb = w + (long)min(r0 + 8, N - 1) * rb;
  const bool lx = row < M;
  const __half* xr = x + (lx ? row : 0) * ldx;
  auto slot = [&](int sb) { return min(4 * sb + q, ns - 1); };  // K = 640: the last lanes of a row have none
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  WideT<TY> a, b;
  if constexpr (PF) {
    ldw<TY>(wa, slot(role), ns, a);
    ldw<TY>(wb, slot(role), ns, b);
  }
#pragma unroll 1
  for (int sb = role; sb < nsb; sb += P) {
    WideT<TY> na, nb;
    if constexpr (PF) {
      if (sb + P < nsb) {
        ldw<TY>(wa, slot(sb + P), ns, na);
        ldw<TY>(wb, slot(sb + P), ns, nb);
      }
    } else {
      ldw<TY>(wa, slot(sb), ns, a);
      ldw<TY>(wb, slot(sb), ns, b);
    }
    const bool on = lx && 4 * sb + q < ns;
    const __half* xc = xr + (is_iq4<TY>() ? 64 * slot(sb) : 256 * sb + lo_col<TY>(q));
    constexpr int hi = is_iq4<TY>() ? 16 : hi_off<TY>(), pc = is_iq4<TY>() ? 32 : 16;  // columns to the high nibbles / the second piece
    uint4 xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      xv[i] = __ldg(reinterpret_cast<const uint4*>(xc + (i >> 2) * hi + ((i >> 1) & 1) * pc + 8 * (i & 1)));
    Dec<TY> sa, sc;
    scales<TY>(a, q, sa);
    scales<TY>(b, q, sc);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      uint32_t ua[8], ub[8];
      unpack<TY>(a, sa, q, g >> 1, g & 1, ua);
      unpack<TY>(b, sc, q, g >> 1, g & 1, ub);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 v = xv[2 * g + h];
        const uint32_t p[4] = {__byte_perm(v.x, v.y, 0x5410), __byte_perm(v.x, v.y, 0x7632),
                               __byte_perm(v.z, v.w, 0x5410), __byte_perm(v.z, v.w, 0x7632)};
#pragma unroll
        for (int j = 0; j < 4; ++j) gguf_moe_pf::mma1688(acc, ua[4 * h + j], ub[4 * h + j], on ? p[j] : 0u);
      }
    }
    if constexpr (PF) a = na, b = nb;
  }
  if (P > 1) {
    if (role)
#pragma unroll
      for (int i = 0; i < 4; ++i) part[((role - 1) * 4 + i) * 32 + lane] = acc[i];
    __syncthreads();
    if (role) return;
    for (int p = 0; p < P - 1; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += part[(p * 4 + i) * 32 + lane];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + 8 * (i >> 1), m = 2 * q + (i & 1);
    if (r < N && m < M) y[m * ldy + r] = __float2half(acc[i]);
  }
}

#endif  // SGLANG_MOE_PF_MMA

// bench only: read n bytes of w with full lines
__global__ void read_kernel(const uint8_t* __restrict__ w, long n, __half* y) {
  uint32_t s = 0;
  const long step = (long)gridDim.x * blockDim.x * 16;
  uint4 v[4];
  for (long o = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 16; o < n; o += 4 * step) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = o + i * step + 16 <= n ? __ldcg(reinterpret_cast<const uint4*>(w + o + i * step)) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) s ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
  }
  if (s == 0x12345678u) y[0] = __ushort_as_half(1);
}
}  // namespace gguf_wide

/// mode 0: x in registers (M <= 2); 2: tensor cores (M <= 8); 9: read w only.
/// p: blocks (mode 0, 1) or warps a block (mode 2); pf: load the next weights early.
inline void gguf_wide_mv_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y, int64_t ty,
                             int64_t mode, int64_t p, int64_t pf) {
  using namespace host;
  using namespace gguf_wide;
  auto device = SymbolicDevice{};
  auto M_ = SymbolicSize{"M"}, K_ = SymbolicSize{"K"}, N_ = SymbolicSize{"N"}, B_ = SymbolicSize{"row bytes"};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"}, LW = SymbolicSize{"ldw"};
  TensorMatcher({M_, K_}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({N_, B_}).with_strides({LW, 1}).with_dtype<uint8_t>().with_device(device).verify(w);
  TensorMatcher({M_, N_}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  const int M = (int)M_.unwrap(), K = (int)K_.unwrap(), N = (int)N_.unwrap(), nsb = K >> 8;
  const long ldx = M > 1 ? (long)LX.unwrap() : 0, ldy = M > 1 ? (long)LY.unwrap() : 0, rb = N > 1 ? (long)LW.unwrap() : 0;
  const bool iq = ty == 120 || ty == 123;
  CHECK_HOST(ty == 114 || ty == 12 || ty == 13 || iq) << "gguf_wide_mv type";
  CHECK_HOST(M >= 1 && M <= (mode == 0 ? 2 : 8) && K % (mode == 0 ? 512 : ty == 120 ? 64 : 256) == 0 && !(mode == 0 && iq) && ldx % 8 == 0 && rb % 16 == 0 &&
             B_.unwrap() >= (ty == 120 ? K / 64 * 36 : nsb * (ty == 114 ? 210 : ty == 12 ? 144 : ty == 13 ? 176 : 136))) << "gguf_wide_mv shapes";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W = static_cast<const uint8_t*>(w.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  if (mode == 9) {
    read_kernel<<<(int)p, 256, 0, st>>>(W, (long)N * rb, Y);
  } else if (mode == 0) {
    const int S = nsb % 4 ? 2 : 4, P = nsb / S, R = 8 / S, g = std::min((int)p, (N + R - 1) / R);
    CHECK_HOST(P <= 6);
#define RK(T, MM, SS) \
  if (pf) regs_kernel<T, MM, SS, true><<<g, 32 * P, kIt * P * R * MM * 4, st>>>(X, W, Y, M, N, K, ldx, ldy, rb); \
  else regs_kernel<T, MM, SS, false><<<g, 32 * P, kIt * P * R * MM * 4, st>>>(X, W, Y, M, N, K, ldx, ldy, rb);
#define RT(T) if (M == 1) { if (S == 2) { RK(T, 1, 2) } else { RK(T, 1, 4) } } else if (S == 2) { RK(T, 2, 2) } else { RK(T, 2, 4) }
    if (ty == 114) { RT(114) } else if (ty == 12) { RT(12) } else { RT(13) }
#undef RT
#undef RK
#ifdef SGLANG_MOE_PF_MMA
  } else {
    const int P = std::min((int)p, (K + 255) / 256), g = (N + 15) / 16;
    CHECK_HOST(P >= 1 && P <= 6);
#define TK(T) if (pf) tc_kernel<T, true><<<g, 32 * P, (P - 1) * 512 + 16, st>>>(X, W, Y, M, N, K, ldx, ldy, rb); \
  else tc_kernel<T, false><<<g, 32 * P, (P - 1) * 512 + 16, st>>>(X, W, Y, M, N, K, ldx, ldy, rb);
    if (ty == 114) { TK(114) } else if (ty == 12) { TK(12) } else if (ty == 13) { TK(13) } else if (ty == 120) { TK(120) } else { TK(123) }
#undef TK
#endif
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
