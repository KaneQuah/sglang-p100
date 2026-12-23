#pragma once

// Q8_0R mat-vec for up to 16 rows of x in one read of the weight, on tensor cores (sm_75):
// y [M, N] = x [M, K] @ dequant(w)^T. Fragment layout as in mv_tc_turing.cuh (a warp: 16 weight rows, lane l
// takes 16-column pieces of rows l / 4 and l / 4 + 8); each decoded weight meets one or two groups of 8 rows of x.
// The 8 warps of a block share the columns of one group of 16 weight rows: short chains, whole rows read at once,
// and small weights still reach every SM.

#include "mv_tc_turing.cuh"

namespace sglang {
namespace mv_tc {

// MT 8 or 16 rows of x; U 16-column steps a lane has in flight
template <int MT, int U>
__global__ void __launch_bounds__(256) mv16_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ w, __half* __restrict__ y, int M, int N, int K,
    long ldx, long ldy, long rb) {
  constexpr int S = 8, G = MT / 8, C = 4 * G;
  __shared__ float red[S][32][C];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * 16 + row;
  const uint8_t* wr[2] = {w + (long)min(r0, N - 1) * rb, w + (long)min(r0 + 8, N - 1) * rb};
  bool lx[G];
  const __half* xr[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    lx[g] = row + 8 * g < M;
    xr[g] = x + (lx[g] ? row + 8 * g : 0) * ldx;
  }
  float acc[C];
#pragma unroll
  for (int i = 0; i < C; ++i) acc[i] = 0.f;
  const int n = K / 64 / S, first = warp * n;
  Q8 raw[U][2];
  uint4 xv[U][G][2];
  auto load = [&](int i, int u) {
    const int ks = 4 * (first + u) + t;
    ld<0>(wr[0], ks, raw[i][0], K);
    ld<0>(wr[1], ks, raw[i][1], K);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      xv[i][g][0] = __ldg(reinterpret_cast<const uint4*>(xr[g] + 16 * ks));
      xv[i][g][1] = __ldg(reinterpret_cast<const uint4*>(xr[g] + 16 * ks + 8));
    }
  };
#pragma unroll
  for (int i = 0; i < U; ++i) load(i, i);
#pragma unroll 1
  for (int u0 = 0; u0 < n; u0 += U) {
#pragma unroll
    for (int i = 0; i < U; ++i) {
      uint32_t a[8], b[8];
      un<0>(raw[i][0], 0, a);
      un<0>(raw[i][1], 0, b);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float(&c)[4] = *reinterpret_cast<float(*)[4]>(&acc[4 * g]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 v = xv[i][g][h];
          const uint32_t p[4] = {__byte_perm(v.x, v.y, 0x5410), __byte_perm(v.x, v.y, 0x7632),
                                 __byte_perm(v.z, v.w, 0x5410), __byte_perm(v.z, v.w, 0x7632)};
#pragma unroll
          for (int j = 0; j < 4; ++j) mma1688(c, a[4 * h + j], b[4 * h + j], lx[g] ? p[j] : 0u);
        }
      }
      if (u0 + U < n) load(i, u0 + U + i);
    }
  }
#pragma unroll
  for (int i = 0; i < C; ++i) red[warp][lane][i] = acc[i];
  __syncthreads();
  if (warp) return;
#pragma unroll
  for (int s = 1; s < S; ++s)
#pragma unroll
    for (int i = 0; i < C; ++i) acc[i] += red[s][lane][i];
#pragma unroll
  for (int i = 0; i < C; ++i) {
    const int r = r0 + 8 * ((i >> 1) & 1), m = 8 * (i >> 2) + 2 * t + (i & 1);
    if (r < N && m < M) y[m * ldy + r] = __float2half(acc[i]);
  }
}

}  // namespace mv_tc

/// x [M, K] fp16 (M <= 16, K % 2048 == 0), w [N, K + K / 16] uint8 (Q8_0R), y [M, N] fp16.
inline void mv_tc16_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"}, LW = SymbolicSize{"ldw"};
  auto M_ = SymbolicSize{"M"}, K_ = SymbolicSize{"K"}, N_ = SymbolicSize{"N"}, B_ = SymbolicSize{"row bytes"};
  TensorMatcher({M_, K_}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({N_, B_}).with_strides({LW, 1}).with_dtype<uint8_t>().with_device(device).verify(w);
  TensorMatcher({M_, N_}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  const int M = (int)M_.unwrap(), K = (int)K_.unwrap(), N = (int)N_.unwrap();
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap(), rb = (long)LW.unwrap();
  CHECK_HOST(M >= 1 && M <= 16 && K % 2048 == 0 && ldx % 8 == 0 && rb % 16 == 0 && N >= 1) << "mv_tc16 shapes";
  CHECK_HOST(B_.unwrap() >= K + K / 16) << "mv_tc16 row bytes";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W = static_cast<const uint8_t*>(w.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const dim3 g((N + 15) / 16);
  // large weights: twice the reads in flight; with 16 rows of x that costs too many registers
  if (M > 8) mv_tc::mv16_kernel<16, 2><<<g, 256, 0, st>>>(X, W, Y, M, N, K, ldx, ldy, rb);
  else if (N < 4096) mv_tc::mv16_kernel<8, 2><<<g, 256, 0, st>>>(X, W, Y, M, N, K, ldx, ldy, rb);
  else mv_tc::mv16_kernel<8, 4><<<g, 256, 0, st>>>(X, W, Y, M, N, K, ldx, ldy, rb);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
