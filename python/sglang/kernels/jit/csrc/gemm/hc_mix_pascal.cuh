#pragma once

// Hyper-connection mix for a few rows on GPUs without tensor cores (Pascal).
//
//   d[m, r]     = silu(dot(x[m], down[r]) / hc)                         r < kR
//   g[m, c*H+j] = sigmoid(dot(d[m], up[c*H+j]))
//   out[m, j]   = mean_c(g[m, c*H+j] * x[m, c*H+j])
//
// x is the per-branch normed residual [M, hc*H]; down [kR, hc*H] and up
// [hc*H, kR] are fp16. Qwen4: hc 4, H 2048, kR 256, so each call reads 8 MB of
// weights; the eager chain (two cuBLAS gemvs at ~100 GB/s plus 5 elementwise
// kernels) costs ~63 us at M=1 and ~105 us for M >= 2 on a P100.
//
// down: split-K. CTA = 8 warps x kRowsDown rows of down, one kSliceK slice of
//       K, with the x slice for all M rows in shared memory; each weight is
//       read once. Partial sums go to part[slice, m, r] (fp32). The last CTA of
//       each row group (atomic ticket, reset for the next call) adds the slices
//       and writes d = silu(sum / hc).
// up:   CTA = kJ output columns x hc branches = hc*kJ rows of up. d [kR][M] is
//       staged in shared memory; 4 lanes share one row (64 values each) and
//       each lane group handles 2 rows, so a d read feeds 2 rows and a row
//       needs 2 shuffles per input row. sigmoid * x and the mean over branches
//       are applied in place.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include <cstdint>

namespace sglang {
namespace hc_mix_pascal {

constexpr int kR = 256;          // low rank
constexpr int kWarps = 8;
// down rows per warp (register budget: 4 x kCols accumulators)
template <int kCols>
constexpr int rows_down() { return 4; }
constexpr int kMaxRowGroups = 256 / (kWarps * 2);
// K per down CTA: x slice for all columns staged as fp32 in 32 KB of smem
template <int kCols>
constexpr int slice_k() { return kCols <= 8 ? 1024 : 512; }
constexpr int kJ = 32;           // output columns per up CTA
constexpr int kLanesRow = 4;     // lanes per up row
constexpr int kRowsGroup = 2;    // up rows per lane group

__device__ __forceinline__ void load8(const __half* p, float (&f)[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

template <int kCols>
__global__ void __launch_bounds__(kWarps * 32) hc_down_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ down,
    float* __restrict__ part,
    float* __restrict__ d,
    unsigned* __restrict__ tickets,
    int M,
    int K,
    float inv_hc) {
  constexpr int kSliceK = slice_k<kCols>();
  constexpr int kRowsDown = rows_down<kCols>();
  constexpr int kRowsCta = kWarps * kRowsDown;
  __shared__ __align__(16) float xs[kCols * kSliceK];
  __shared__ bool last;
  const int k0 = blockIdx.y * kSliceK;
#pragma unroll
  for (int i0 = 0; i0 < kCols * kSliceK / 8; i0 += kWarps * 32) {
    const int i = i0 + threadIdx.x;
    if (kCols * kSliceK / 8 % (kWarps * 32) != 0 && i >= kCols * kSliceK / 8) break;
    const int m = i / (kSliceK / 8), kk = (i % (kSliceK / 8)) * 8;
    float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (m < M) load8(x + (int64_t)m * K + k0 + kk, f);
    *reinterpret_cast<float4*>(xs + m * kSliceK + kk) = make_float4(f[0], f[1], f[2], f[3]);
    *reinterpret_cast<float4*>(xs + m * kSliceK + kk + 4) = make_float4(f[4], f[5], f[6], f[7]);
  }
  __syncthreads();

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int r0 = blockIdx.x * kRowsCta + warp * kRowsDown;
  float acc[kRowsDown][kCols];
#pragma unroll
  for (int q = 0; q < kRowsDown; ++q)
#pragma unroll
    for (int c = 0; c < kCols; ++c) acc[q][c] = 0.f;
#pragma unroll
  for (int it = 0; it < kSliceK / 256; ++it) {
    const int kk = it * 256 + lane * 8;
    float wf[kRowsDown][8];
#pragma unroll
    for (int q = 0; q < kRowsDown; ++q) load8(down + (int64_t)(r0 + q) * K + k0 + kk, wf[q]);
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (c < M) {
        const float4 a = *reinterpret_cast<const float4*>(xs + c * kSliceK + kk);
        const float4 b = *reinterpret_cast<const float4*>(xs + c * kSliceK + kk + 4);
        const float xf[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int q = 0; q < kRowsDown; ++q)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[q][c] = fmaf(wf[q][i], xf[i], acc[q][c]);
      }
    }
  }
#pragma unroll
  for (int q = 0; q < kRowsDown; ++q)
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (c < M) {
        float s = acc[q][c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) part[((int64_t)blockIdx.y * M + c) * kR + r0 + q] = s;
      }
    }

  // last CTA of this row group reduces the slices
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned t = atomicAdd(&tickets[blockIdx.x], 1u);
    last = (t == gridDim.y - 1);
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  constexpr int kMaxSlices = 8192 / kSliceK;
  for (int i = threadIdx.x; i < M * kRowsCta; i += blockDim.x) {
    const int m = i / kRowsCta, r = blockIdx.x * kRowsCta + i % kRowsCta;
    float v[kMaxSlices];
#pragma unroll
    for (int sl = 0; sl < kMaxSlices; ++sl)
      v[sl] = sl < (int)gridDim.y ? __ldcg(part + ((int64_t)sl * M + m) * kR + r) : 0.f;
    float s = 0.f;
#pragma unroll
    for (int sl = 0; sl < kMaxSlices; ++sl) s += v[sl];
    s *= inv_hc;
    d[(int64_t)m * kR + r] = s / (1.f + __expf(-s));  // d is [kCols][kR]
  }
  if (threadIdx.x == 0) tickets[blockIdx.x] = 0;
}

template <int kCols>
__global__ void __launch_bounds__(kWarps * 32) hc_up_mix_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ up,
    const float* __restrict__ d,
    __half* __restrict__ out,
    int M,
    int hc,
    int H,
    float inv_hc) {
  __shared__ __align__(16) float ds[kR * kCols];
  __shared__ float gx[4][kJ][kCols + 1];
  for (int i = threadIdx.x; i < kR * kCols; i += blockDim.x) ds[i] = __ldcg(d + i);
  __syncthreads();

  const int lane = threadIdx.x % 32;
  const int sub = lane % kLanesRow;
  const int group = threadIdx.x / kLanesRow;  // 64 groups per CTA
  const int j0 = blockIdx.x * kJ;
  const int K = hc * H;
  const int rows = hc * kJ;
  for (int rb = group * kRowsGroup; rb < rows; rb += (kWarps * 32 / kLanesRow) * kRowsGroup) {
    float acc[kRowsGroup][kCols];
    const __half* w[kRowsGroup];
#pragma unroll
    for (int q = 0; q < kRowsGroup; ++q) {
      const int row = rb + q, c = row / kJ, jj = row % kJ;
      w[q] = up + ((int64_t)c * H + j0 + jj) * kR;
#pragma unroll
      for (int m = 0; m < kCols; ++m) acc[q][m] = 0.f;
    }
#pragma unroll 2
    for (int it = 0; it < kR / (kLanesRow * 8); ++it) {
      const int r = (it * kLanesRow + sub) * 8;
      float wf[kRowsGroup][8];
#pragma unroll
      for (int q = 0; q < kRowsGroup; ++q) load8(w[q] + r, wf[q]);
#pragma unroll
      for (int m = 0; m < kCols; ++m) {
        const float4 a = *reinterpret_cast<const float4*>(ds + m * kR + r);
        const float4 b = *reinterpret_cast<const float4*>(ds + m * kR + r + 4);
#pragma unroll
        for (int q = 0; q < kRowsGroup; ++q) {
          float t = acc[q][m];
          t = fmaf(wf[q][0], a.x, t);
          t = fmaf(wf[q][1], a.y, t);
          t = fmaf(wf[q][2], a.z, t);
          t = fmaf(wf[q][3], a.w, t);
          t = fmaf(wf[q][4], b.x, t);
          t = fmaf(wf[q][5], b.y, t);
          t = fmaf(wf[q][6], b.z, t);
          acc[q][m] = fmaf(wf[q][7], b.w, t);
        }
      }
    }
#pragma unroll
    for (int q = 0; q < kRowsGroup; ++q) {
      const int row = rb + q, c = row / kJ, jj = row % kJ;
#pragma unroll
      for (int m = 0; m < kCols; ++m) {
        float s = acc[q][m];
#pragma unroll
        for (int o = kLanesRow / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (sub == 0 && m < M) {
          const float g = 1.f / (1.f + __expf(-s));
          gx[c][jj][m] = g * __half2float(x[(int64_t)m * K + (int64_t)c * H + j0 + jj]);
        }
      }
    }
  }
  __syncthreads();
  for (int t = threadIdx.x; t < M * kJ; t += blockDim.x) {
    const int m = t / kJ, jj = t % kJ;
    float s = 0.f;
    for (int c = 0; c < hc; ++c) s += gx[c][jj][m];
    out[(int64_t)m * H + j0 + jj] = __float2half(s * inv_hc);
  }
}

}  // namespace hc_mix_pascal

/// x [M, hc*H] fp16, down [256, hc*H], up [hc*H, 256]; part [K/slice, M, 256]
/// (slice 1024 for cols <= 8, else 512) and d [cols, 256] fp32 scratch;
/// tickets [16] int32, zero before the first
/// call (the kernel leaves it zeroed); out [M, H] fp16. M <= cols <= 16, hc <= 4.
inline void hc_mix_pascal_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView d,
    tvm::ffi::TensorView tickets,
    tvm::ffi::TensorView out,
    int64_t hc) {
  using namespace host;
  using namespace hc_mix_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"};
  auto K_s = SymbolicSize{"K"};
  auto H_s = SymbolicSize{"H"};
  auto S_s = SymbolicSize{"slices"};
  auto C_s = SymbolicSize{"cols"};
  TensorMatcher({M_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({kR, K_s}).with_dtype<fp16_t>().with_device(device).verify(down);
  TensorMatcher({K_s, kR}).with_dtype<fp16_t>().with_device(device).verify(up);
  TensorMatcher({S_s, M_s, kR}).with_dtype<float>().with_device(device).verify(part);
  TensorMatcher({C_s, kR}).with_dtype<float>().with_device(device).verify(d);
  TensorMatcher({kMaxRowGroups}).with_dtype<int32_t>().with_device(device).verify(tickets);
  TensorMatcher({M_s, H_s}).with_dtype<fp16_t>().with_device(device).verify(out);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), H = (int)H_s.unwrap(), S = (int)S_s.unwrap();
  const int cols = (int)C_s.unwrap();
  CHECK_HOST(M >= 1 && M <= cols && (cols == 1 || cols == 2 || cols == 4 || cols == 8 || cols == 16))
      << "M must be <= cols in {1, 2, 4, 8, 16}";
  CHECK_HOST(hc >= 1 && hc <= 4 && (int64_t)H * hc == K) << "K must equal hc * H, hc <= 4";
  const int slice = cols <= 8 ? slice_k<8>() : slice_k<16>();
  CHECK_HOST(K % slice == 0 && S == K / slice && K <= 8192 && H % kJ == 0);
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* D = static_cast<const __half*>(down.data_ptr());
  const auto* U = static_cast<const __half*>(up.data_ptr());
  auto* P = static_cast<float*>(part.data_ptr());
  auto* DD = static_cast<float*>(d.data_ptr());
  auto* T = static_cast<unsigned*>(tickets.data_ptr());
  auto* O = static_cast<__half*>(out.data_ptr());
  const dim3 g2(H / kJ);
  const float inv = 1.f / (float)hc;
#define HC_LAUNCH(C)                                                                          \
  hc_down_kernel<C><<<dim3(kR / (kWarps * rows_down<C>()), S), kWarps * 32, 0, stream>>>(X, D, P, DD, T, M, K, inv);              \
  hc_up_mix_kernel<C><<<g2, kWarps * 32, 0, stream>>>(X, U, DD, O, M, (int)hc, H, inv)
  switch (cols) {
    case 1: HC_LAUNCH(1); break;
    case 2: HC_LAUNCH(2); break;
    case 4: HC_LAUNCH(4); break;
    case 8: HC_LAUNCH(8); break;
    default: HC_LAUNCH(16); break;
  }
#undef HC_LAUNCH
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
