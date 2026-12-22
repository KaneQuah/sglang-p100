#pragma once

// Dense mat-vec for 3-8 rows of x on tensor cores (sm_75): y [M, N] = x [M, K] @ dequant(w)^T.
// One warp takes 16 weight rows x 8 rows of x: lane l decodes the 16 columns 16 (4 u + l % 4) of weight rows
// l / 4 and l / 4 + 8 and reads the same columns of x row l / 4, which is the fragment layout of mma.m16n8k8 with
// k permuted alike on both sides. fp16 operands, fp32 sums. TY 0: Q8_0R rows (K int8, K / 32 fp16 scales);
// Q6R (114) has its own kernel below.

#include "gguf_moe_pf_pascal.cuh"

namespace sglang {
namespace mv_tc {
using namespace gguf_moe_pf;

struct Q8 {
  uint4 q;
  uint32_t s;
};
template <int TY> struct RawOf { using T = Raw; };
template <> struct RawOf<0> { using T = Q8; };

template <int TY>
__device__ __forceinline__ void ld(const uint8_t* row, int ks, typename RawOf<TY>::T& r, int K) {
  if constexpr (TY == 0) {
    r.q = __ldg(reinterpret_cast<const uint4*>(row + 16 * ks));
    r.s = __ldg(reinterpret_cast<const unsigned short*>(row + K) + (ks >> 1));
  } else {
    load_raw<TY>(row, ks, r, K >> 8);
  }
}
template <int TY>
__device__ __forceinline__ void un(const typename RawOf<TY>::T& r, int ks, uint32_t (&o)[8]) {
  if constexpr (TY == 0) {
    const half2 s = __halves2half2(__ushort_as_half((unsigned short)r.s), __ushort_as_half((unsigned short)r.s));
    const half2 bias = dup_h2(-1152.f);
    const uint32_t q[4] = {r.q.x ^ 0x80808080u, r.q.y ^ 0x80808080u, r.q.z ^ 0x80808080u, r.q.w ^ 0x80808080u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o[2 * i] = as_u32(__hmul2(u2h2(q[i] & 0x00FF00FFu, bias), s));
      o[2 * i + 1] = as_u32(__hmul2(u2h2((q[i] >> 8) & 0x00FF00FFu, bias), s));
    }
  } else {
    unpack16h<TY>(r, ks, o);
  }
}

// U: 16-column steps a lane has in flight
template <int TY, int U>
__global__ void __launch_bounds__(128) mv_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, int K,
    long ldx, long ldy, long rb) {
  const int lane = threadIdx.x & 31, row = lane >> 2, t = lane & 3;
  const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16 + row;
  if (r0 - row >= N) return;
  // rows past N repeat the last one; their results are not stored
  const uint8_t* wr[2] = {w + (long)min(r0, N - 1) * rb, w + (long)min(r0 + 8, N - 1) * rb};
  const bool lx = row < M;
  const __half* xr = x + (lx ? row : 0) * ldx;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int n = K / 64;
  typename RawOf<TY>::T raw[U][2];
  uint4 xv[U][2];
  auto load = [&](int i, int u) {
    const int ks = 4 * u + t;
    ld<TY>(wr[0], ks, raw[i][0], K);
    ld<TY>(wr[1], ks, raw[i][1], K);
    xv[i][0] = __ldg(reinterpret_cast<const uint4*>(xr + 16 * ks));
    xv[i][1] = __ldg(reinterpret_cast<const uint4*>(xr + 16 * ks + 8));
  };
#pragma unroll
  for (int i = 0; i < U; ++i) load(i, i);
#pragma unroll 1
  for (int u0 = 0; u0 < n; u0 += U) {
#pragma unroll
    for (int i = 0; i < U; ++i) {
      const int ks = 4 * (u0 + i) + t;
      uint32_t a[8], b[8], p[8];
      un<TY>(raw[i][0], ks, a);
      un<TY>(raw[i][1], ks, b);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 v = xv[i][h];
        p[4 * h] = lx ? __byte_perm(v.x, v.y, 0x5410) : 0u;
        p[4 * h + 1] = lx ? __byte_perm(v.x, v.y, 0x7632) : 0u;
        p[4 * h + 2] = lx ? __byte_perm(v.z, v.w, 0x5410) : 0u;
        p[4 * h + 3] = lx ? __byte_perm(v.z, v.w, 0x7632) : 0u;
      }
      if (u0 + U < n) load(i, u0 + U + i);
#pragma unroll
      for (int j = 0; j < 8; ++j) mma1688(acc, a[j], b[j], p[j]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + 8 * (i >> 1), m = 2 * t + (i & 1);
    if (r < N && m < M) y[m * ldy + r] = __float2half(acc[i]);
  }
}

// Q6R (type 114): lane t of a weight row takes the 64 weights that share its 32 ql and 32 qh bytes, columns
// 128 (t / 2) + 32 (t % 2) + b (low nibbles) and + 64 (high nibbles) of each super-block, so ql is read once.
struct Q6 {
  uint4 q[2], h[2], sc;
  uint32_t d;
};
__device__ __forceinline__ void ld6(const uint8_t* row, int sb, int t, int nsb, Q6& r) {
  const uint8_t* a = row + 192 * sb;
  const int n = t >> 1, p = t & 1;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    r.q[i] = __ldcg(reinterpret_cast<const uint4*>(a + 64 * n + 32 * p + 16 * i));
    r.h[i] = __ldcg(reinterpret_cast<const uint4*>(a + 128 + 32 * n + 16 * i));
  }
  r.sc = __ldg(reinterpret_cast<const uint4*>(row + 192 * nsb + 16 * sb));
  r.d = __ldg(reinterpret_cast<const unsigned short*>(row + 208 * nsb + 2 * sb));
}
// 16 weights: nibble half hi, 16-byte piece i
__device__ __forceinline__ void un6(const Q6& r, int t, int hi, int i, uint32_t (&o)[8]) {
  const int si = 8 * (t >> 1) + 2 * (t & 1) + 4 * hi + i;
  const uint32_t sw[4] = {r.sc.x, r.sc.y, r.sc.z, r.sc.w};
  const uint32_t q[4] = {r.q[i].x, r.q[i].y, r.q[i].z, r.q[i].w}, h[4] = {r.h[i].x, r.h[i].y, r.h[i].z, r.h[i].w};
  const float d = __half2float(__ushort_as_half((unsigned short)r.d));
  const half2 a = dup_h2(d * (float)(int8_t)((sw[si >> 2] >> (8 * (si & 3))) & 255)), bias = dup_h2(-1056.f);
  const int shh = 2 * (t & 1) + 4 * hi;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int s8 = 8 * (j & 1);
    const uint32_t x = ((q[j >> 1] >> (4 * hi + s8)) & 0x000F000Fu) | (((h[j >> 1] >> (shh + s8)) & 0x00030003u) << 4);
    o[j] = as_u32(__hmul2(u2h2(x, bias), a));
  }
}

__global__ void __launch_bounds__(128) q6_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, int K,
    long ldx, long ldy, long rb) {
  const int lane = threadIdx.x & 31, row = lane >> 2, t = lane & 3, nsb = K >> 8;
  const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16 + row;
  if (r0 - row >= N) return;
  const uint8_t* wa = w + (long)min(r0, N - 1) * rb;
  const uint8_t* wb = w + (long)min(r0 + 8, N - 1) * rb;
  const bool lx = row < M;
  const __half* xr = x + (lx ? row : 0) * ldx + 128 * (t >> 1) + 32 * (t & 1);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  Q6 a, b;
  ld6(wa, 0, t, nsb, a);
  ld6(wb, 0, t, nsb, b);
#pragma unroll 1
  for (int sb = 0; sb < nsb; ++sb) {
    Q6 na = a, nb = b;
    if (sb + 1 < nsb) {  // in flight during this step
      ld6(wa, sb + 1, t, nsb, na);
      ld6(wb, sb + 1, t, nsb, nb);
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int hi = g >> 1, i = g & 1;
      uint32_t ua[8], ub[8];
      un6(a, t, hi, i, ua);
      un6(b, t, hi, i, ub);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + 256 * sb + 64 * hi + 16 * i + 8 * h));
        const uint32_t p[4] = {__byte_perm(v.x, v.y, 0x5410), __byte_perm(v.x, v.y, 0x7632),
                               __byte_perm(v.z, v.w, 0x5410), __byte_perm(v.z, v.w, 0x7632)};
#pragma unroll
        for (int j = 0; j < 4; ++j) mma1688(acc, ua[4 * h + j], ub[4 * h + j], lx ? p[j] : 0u);
      }
    }
    a = na;
    b = nb;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + 8 * (i >> 1), m = 2 * t + (i & 1);
    if (r < N && m < M) y[m * ldy + r] = __float2half(acc[i]);
  }
}

}  // namespace mv_tc

/// x [M, K] fp16 (M <= 8, K % 256 == 0), w [N, row bytes], y [M, N] fp16; ty 0 (Q8_0R) or 114 (Q6R).
inline void mv_tc_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y, int64_t ty) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"}, LW = SymbolicSize{"ldw"};
  auto M_ = SymbolicSize{"M"}, K_ = SymbolicSize{"K"}, N_ = SymbolicSize{"N"}, B_ = SymbolicSize{"row bytes"};
  TensorMatcher({M_, K_}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({N_, B_}).with_strides({LW, 1}).with_dtype<uint8_t>().with_device(device).verify(w);
  TensorMatcher({M_, N_}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  const int M = (int)M_.unwrap(), K = (int)K_.unwrap(), N = (int)N_.unwrap();
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap(), rb = (long)LW.unwrap();
  CHECK_HOST(M >= 1 && M <= 8 && K % 256 == 0 && ldx % 8 == 0 && rb % 16 == 0 && N >= 1) << "mv_tc shapes";
  CHECK_HOST(B_.unwrap() >= (ty == 0 ? K + K / 16 : K / 256 * 210)) << "mv_tc row bytes";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W = static_cast<const uint8_t*>(w.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const dim3 g((N + 63) / 64);
  if (ty == 0) mv_tc::mv_kernel<0, 4><<<g, 128, 0, st>>>(X, W, Y, M, N, K, ldx, ldy, rb);
  else if (ty == 114) mv_tc::q6_kernel<<<g, 128, 0, st>>>(X, W, Y, M, N, K, ldx, ldy, rb);
  else CHECK_HOST(false) << "mv_tc type";
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
