// Dense 8-bit matrices times a prompt chunk in fp16 pairs (HFMA2) on Pascal.
//
// The tile (128 tokens x 64 rows, 8 x 8 sums a thread, 32 columns a step, second-level
// fp16 sums, four blocks an SM) and the weight decode by fp16 bits are from Scream-P100,
// engine-ds4/src/ds4_pf.cuh (tile8, k_gemm8). cuBLAS runs these shapes at 7-8.5 TFLOPS on
// a P100. Here the sums fold every 128 columns, not 512 (a third of the error), and a
// matrix of few rows is split over its columns, so that every SM has blocks.
//
// MIT License
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Megla123 (the Tesla P100 port)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace sglang {
namespace q8_gemm_half {

constexpr int kTok = 128, kRows = 64;    // a block's tokens (and threads) and rows
constexpr int kCols = 32, kFold = 128;   // columns a step, and between two folds of the sums
constexpr int kBlocksPerSm = 4;
constexpr float kScale = 32.f;           // weights are held times this in fp16

__device__ __forceinline__ __half2 h2(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
__device__ __forceinline__ uint32_t u32(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ float scale(const float* p) { return __ldg(p); }
__device__ __forceinline__ float scale(const uint16_t* p) {
  return __half2float(__ushort_as_half(__ldg(p)));
}

/// Per token, the power of two above its largest |x| (as 2^-e, 2^e), so that x 2^-e < 1.
__global__ void __launch_bounds__(256) row_scale_kernel(
    const uint4* __restrict__ x, const int ldx, const int K, float2* __restrict__ xs) {
  const uint4* r = x + (size_t)blockIdx.x * ldx;
  uint32_t mx = 0;
  for (int i = threadIdx.x; i < K / 8; i += 256) {
    const uint4 v = r[i];
    for (uint32_t w : {v.x, v.y, v.z, v.w}) mx = max(mx, max(w & 0x7fffu, (w >> 16) & 0x7fffu));
  }
  __shared__ uint32_t part[256];
  part[threadIdx.x] = mx;
  for (int n = 128; n > 0; n >>= 1) {
    __syncthreads();
    if ((int)threadIdx.x < n) part[threadIdx.x] = max(part[threadIdx.x], part[threadIdx.x + n]);
  }
  if (threadIdx.x == 0) {
    // exponent of the fp16 bits: |x| < 2^(field - 14); fp16 holds 2^-14 .. 2^15 exactly
    const int e = min(14, (int)(part[0] >> 10) - 14);
    xs[blockIdx.x] = make_float2(__uint_as_float((uint32_t)(127 - e) << 23), __uint_as_float((uint32_t)(127 + e) << 23));
  }
}

/// y[t, r] = sum_k q[r, k] s[r, k / 32] x[t, k]; q int8, s fp16 or fp32.
template <typename S>
__global__ void __launch_bounds__(kTok, kBlocksPerSm) gemm_kernel(
    const char* __restrict__ q_base,
    const size_t ldq,
    const char* __restrict__ s_base,
    const size_t lds,
    const uint4* __restrict__ x_base,
    const int ldx,
    const float2* __restrict__ xs,
    const int M,
    const int K,
    __half* __restrict__ y,
    const int ldy,
    float* __restrict__ part) {
  constexpr int kPairs = kCols / 2;
  __shared__ __align__(16) uint32_t ws[kPairs][kRows + 4];
  __shared__ __align__(16) uint32_t xw[kPairs][kTok + 4];
  const int tid = threadIdx.x, t0 = blockIdx.x * kTok, r0 = blockIdx.y * kRows;
  const int r = tid & (kRows - 1), half = tid / kRows;  // 16 weights of one row a thread
  const int steps = K / kCols / gridDim.z, s0 = blockIdx.z * steps;  // this block's share of the columns
  const uint4* qp = reinterpret_cast<const uint4*>(q_base + (size_t)(r0 + r) * ldq) + 2 * s0 + half;
  const S* sp = reinterpret_cast<const S*>(s_base + (size_t)(r0 + r) * lds) + s0;
  const uint4* xp = t0 + tid < M ? x_base + (size_t)(t0 + tid) * ldx + 4 * s0 : nullptr;
  const __half2 norm = __float2half2_rn(xp ? xs[t0 + tid].x : 0.f);
  const __half2 off = h2(0xe480e480u);  // -1152
  const int tg = (tid >> 3) * 8, rg = (tid & 7) * 8;
  const bool act = t0 + tg < M;

  uint4 q, x[4];
  float d;
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = make_uint4(0, 0, 0, 0);
  auto fetch = [&](int s) {
    q = __ldg(qp + 2 * s);
    d = scale(sp + s);
    if (xp)
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j] = __ldg(xp + 4 * s + j);
  };

  __half2 acc[8][8], hi[8][4];  // hi: two rows' folded sums in one register
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = h2(0u);
#pragma unroll
    for (int j = 0; j < 4; ++j) hi[i][j] = h2(0u);
  }
  fetch(0);
  for (int s = 0; s < steps; ++s) {
    __syncthreads();
    {
      // 0x6400 | (q + 128) is 1152 + q in fp16: a weight without an int conversion
      const __half2 e = __float2half2_rn(d * kScale);
      const uint32_t v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t b = v[i] ^ 0x80808080u;
        ws[8 * half + 2 * i][r] = u32(__hmul2(__hadd2(h2(__byte_perm(b, 0x64646464u, 0x4140)), off), e));
        ws[8 * half + 2 * i + 1][r] = u32(__hmul2(__hadd2(h2(__byte_perm(b, 0x64646464u, 0x4342)), off), e));
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        xw[4 * j][tid] = u32(__hmul2(h2(x[j].x), norm));
        xw[4 * j + 1][tid] = u32(__hmul2(h2(x[j].y), norm));
        xw[4 * j + 2][tid] = u32(__hmul2(h2(x[j].z), norm));
        xw[4 * j + 3][tid] = u32(__hmul2(h2(x[j].w), norm));
      }
    }
    __syncthreads();
    if (s + 1 < steps) fetch(s + 1);
    if (!act) continue;
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(&xw[k][tg]), a1 = *reinterpret_cast<const uint4*>(&xw[k][tg + 4]);
      const uint4 b0 = *reinterpret_cast<const uint4*>(&ws[k][rg]), b1 = *reinterpret_cast<const uint4*>(&ws[k][rg + 4]);
      const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const uint32_t b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(h2(a[i]), h2(b[j]), acc[i][j]);
    }
    if (s % (kFold / kCols) == kFold / kCols - 1 || s + 1 == steps)
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 a = acc[i][2 * j], b = acc[i][2 * j + 1];
          hi[i][j] = __hadd2(
              hi[i][j],
              __halves2half2(__hadd(__low2half(a), __high2half(a)), __hadd(__low2half(b), __high2half(b))));
          acc[i][2 * j] = acc[i][2 * j + 1] = h2(0u);
        }
  }
  if (!act) return;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = t0 + tg + i;
    if (t >= M) break;
    const float f = xs[t].y * (1.f / kScale);
    if (part) {
      float* o = part + ((size_t)t * gridDim.y * kRows + r0 + rg) * gridDim.z + blockIdx.z;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(hi[i][j]);
        o[2 * j * gridDim.z] = v.x * f;
        o[(2 * j + 1) * gridDim.z] = v.y * f;
      }
      continue;
    }
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = __half22float2(hi[i][j]);
      o[j] = u32(__floats2half2_rn(v.x * f, v.y * f));
    }
    *reinterpret_cast<uint4*>(y + (size_t)t * ldy + r0 + rg) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

/// y[t, r] = sum over the column shares of part[t, r, share] (4 shares)
__global__ void __launch_bounds__(256) fold_kernel(
    const float4* __restrict__ part, const int n, const int rows, __half* __restrict__ y, const int ldy) {
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float4 a = part[2 * i], b = part[2 * i + 1];
    const int t = 2 * i / rows, r = 2 * i % rows;
    *reinterpret_cast<__half2*>(y + (size_t)t * ldy + r) =
        __floats2half2_rn((a.x + a.y) + (a.z + a.w), (b.x + b.y) + (b.z + b.w));
  }
}

}  // namespace q8_gemm_half

/// y = x @ (q * s).T. x [M, K] and y [M, rows] fp16, xs fp32 [M, 2] scratch; part fp32
/// [M, rows, 4] scratch to split the columns in 4, or empty; q points at int8
/// [rows, K] with rows ldq bytes apart, s at one scale per 32 columns (fp16, or fp32 if
/// fp32_scales) with rows lds bytes apart. rows a multiple of 64, K of 32, every row 16-byte aligned.
inline void q8_gemm_half_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView s,
    tvm::ffi::TensorView xs,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView y,
    int64_t rows,
    int64_t ldq,
    int64_t lds,
    int64_t fp32_scales) {
  using namespace host;
  using namespace q8_gemm_half;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  auto M_ = SymbolicSize{"M"}, K_ = SymbolicSize{"K"}, R_ = SymbolicSize{"rows"};
  TensorMatcher({M_, K_}).with_dtype(f16).with_device(device).with_strides({-1, 1}).verify(x);
  TensorMatcher({M_, R_}).with_dtype(f16).with_device(device).with_strides({-1, 1}).verify(y);
  const int M = (int)M_.unwrap(), K = (int)K_.unwrap();
  const int64_t ldx = x.stride(0), ldy = y.stride(0);
  CHECK_HOST(R_.unwrap() == rows && rows % kRows == 0 && K % kCols == 0);
  CHECK_HOST(xs.numel() >= 2 * M && ldx % 8 == 0 && ldy % 8 == 0 && ldq % 16 == 0);
  if (M == 0) return;
  auto ptr = [](const tvm::ffi::TensorView& t) { return static_cast<char*>(t.data_ptr()) + t.byte_offset(); };
  for (const void* p : {ptr(x), ptr(q), ptr(y)}) CHECK_HOST(reinterpret_cast<uintptr_t>(p) % 16 == 0);
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  auto* scratch = reinterpret_cast<float2*>(ptr(xs));
  const auto* xp = reinterpret_cast<const uint4*>(ptr(x));
  row_scale_kernel<<<M, 256, 0, st>>>(xp, (int)(ldx / 8), K, scratch);
  const bool split = part.numel() > 0;
  CHECK_HOST(!split || (part.numel() >= M * rows * 4 && K % (4 * kCols) == 0));
  auto* parts = split ? reinterpret_cast<float*>(ptr(part)) : nullptr;
  const dim3 grid((M + kTok - 1) / kTok, rows / kRows, split ? 4 : 1);
  auto launch = [&](auto kernel) {
    kernel<<<grid, kTok, 0, st>>>(
        ptr(q), (size_t)ldq, ptr(s), (size_t)lds, xp, (int)(ldx / 8), scratch, M, K, reinterpret_cast<__half*>(ptr(y)), (int)ldy, parts);
  };
  if (fp32_scales) {
    launch(gemm_kernel<float>);
  } else {
    launch(gemm_kernel<uint16_t>);
  }
  if (split) {
    const int n = (int)(M * rows / 2);
    fold_kernel<<<std::min(448, (n + 255) / 256), 256, 0, st>>>(
        reinterpret_cast<const float4*>(parts), n, (int)rows, reinterpret_cast<__half*>(ptr(y)), (int)ldy);
  }
  CHECK_CUDA(cudaGetLastError());
}
}  // namespace sglang
