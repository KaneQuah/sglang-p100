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

// The low rank and the widest hc*H are compile-time: Qwen4 35B 256 and 8192, Qwen3.8 Flash
// Next 320 and 10240 (the Q8_0 pair only; see pascal/hc_mix.py).
#ifndef HC_LOWRANK
#define HC_LOWRANK 256
#endif
#ifndef HC_MAX_K
#define HC_MAX_K 8192
#endif
constexpr int kR = HC_LOWRANK;
constexpr int kMaxK = HC_MAX_K;
static_assert(kR % 64 == 0, "the up kernel reads a row 64 values at a time");
constexpr int kWarps = 8;
// down rows per warp (register budget: 4 x kCols accumulators)
template <int kCols>
constexpr int rows_down() { return 4; }
// Q8_0 down: 2 rows per warp, K slices of 512 (best of a sweep at 1-16 rows)
#ifndef HC_Q8_ROWS
#define HC_Q8_ROWS 2
#endif
#ifndef HC_Q8_SLICE
#define HC_Q8_SLICE 512
#endif
constexpr int kQ8Rows = HC_Q8_ROWS;
constexpr int kQ8Slice = HC_Q8_SLICE;
constexpr int kMaxRowGroups = 64;  // ticket slots (row groups of the down kernel)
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
  constexpr int kMaxSlices = kMaxK / kSliceK;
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

// ---- Q8_0 weights: int8 [rows, K] + fp32 scale per 32 values [rows, K/32] ----
// int8 -> float without I2F: byte_perm(q ^ 0x80, 1.0f) = 1 + (q + 128) / 32768,
// so sum(q x) = 32768 * (sum(f x) - 1.00390625 * sum(x)).
__device__ __forceinline__ float q8f(uint32_t v, int k) {
  return __int_as_float((int)__byte_perm(v, 0x3F800000u, 0x7604 | (k << 4)));
}
// float4 chunk swizzle: lane l reading chunks 4l..4l+3 hits distinct bank groups
__device__ __forceinline__ int swz(int c) { return c ^ ((c >> 2) & 7); }

// 8 int8 weights (words w0, w1) -> floats q * scale; sc = 32768 * scale.
// f - 1.00390625 = q / 32768 exactly, so one rounding: fmaf(f, sc, -1.00390625 sc).
__device__ __forceinline__ void deq8(uint32_t w0, uint32_t w1, float sc, float (&f)[8]) {
  const float off = -1.00390625f * sc;
  w0 ^= 0x80808080u;
  w1 ^= 0x80808080u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    f[k] = fmaf(q8f(w0, k), sc, off);
    f[4 + k] = fmaf(q8f(w1, k), sc, off);
  }
}

__device__ __forceinline__ void lds8(const float* row, int c0, float (&f)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(row + swz(c0) * 4);
  const float4 b = *reinterpret_cast<const float4*>(row + swz(c0 + 1) * 4);
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
  f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

template <int kCols>
__global__ void __launch_bounds__(kWarps * 32) hc_down_q8_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ dq,
    const float* __restrict__ dsc,
    float* __restrict__ part,
    float* __restrict__ d,
    unsigned* __restrict__ tickets,
    const char* __restrict__ pf,
    int64_t pf_bytes,
    int M,
    int K,
    float inv_hc) {
  constexpr int kSliceK = kQ8Slice;
  constexpr int kRowsDown = kQ8Rows;
  constexpr int kRowsCta = kWarps * kRowsDown;
  __shared__ __align__(16) float xs[kCols * kSliceK];
  __shared__ bool last;
  const int k0 = blockIdx.y * kSliceK;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int r0 = blockIdx.x * kRowsCta + warp * kRowsDown;
  // pull the up kernel's weights into L2 while this kernel runs
  {
    const int64_t nthr = (int64_t)gridDim.x * gridDim.y * blockDim.x;
    const int64_t tid = ((int64_t)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t off = tid * 128; off < pf_bytes; off += nthr * 128)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + off));
  }
  // weights first: they do not depend on x
  uint4 wq[kSliceK / 512][kRowsDown];
  float sc[kSliceK / 512][kRowsDown];
#pragma unroll
  for (int it = 0; it < kSliceK / 512; ++it)
#pragma unroll
    for (int q = 0; q < kRowsDown; ++q) {
      const int kk = k0 + it * 512 + lane * 16;
      wq[it][q] = __ldg(reinterpret_cast<const uint4*>(dq + (int64_t)(r0 + q) * K + kk));
      sc[it][q] = __ldg(dsc + (int64_t)(r0 + q) * (K / 32) + kk / 32) * 32768.f;
    }
#pragma unroll
  for (int i0 = 0; i0 < kCols * kSliceK / 8; i0 += kWarps * 32) {
    const int i = i0 + threadIdx.x;
    if (kCols * kSliceK / 8 % (kWarps * 32) != 0 && i >= kCols * kSliceK / 8) break;
    const int m = i / (kSliceK / 8), kk = (i % (kSliceK / 8)) * 8;
    float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (m < M) load8(x + (int64_t)m * K + k0 + kk, f);
    float* row = xs + m * kSliceK;
    *reinterpret_cast<float4*>(row + swz(kk / 4) * 4) = make_float4(f[0], f[1], f[2], f[3]);
    *reinterpret_cast<float4*>(row + swz(kk / 4 + 1) * 4) = make_float4(f[4], f[5], f[6], f[7]);
  }
  __syncthreads();

  float acc[kRowsDown][kCols];
#pragma unroll
  for (int q = 0; q < kRowsDown; ++q)
#pragma unroll
    for (int c = 0; c < kCols; ++c) acc[q][c] = 0.f;
#pragma unroll
  for (int it = 0; it < kSliceK / 512; ++it)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c0 = (it * 512 + lane * 16) / 4 + 2 * h;
      float wf[kRowsDown][8];
#pragma unroll
      for (int q = 0; q < kRowsDown; ++q)
        deq8(h ? wq[it][q].z : wq[it][q].x, h ? wq[it][q].w : wq[it][q].y, sc[it][q], wf[q]);
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (c < M) {
          float xf[8];
          lds8(xs + c * kSliceK, c0, xf);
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

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned t = atomicAdd(&tickets[blockIdx.x], 1u);
    last = (t == gridDim.y - 1);
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  constexpr int kMaxSlices = kMaxK / kSliceK;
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
    d[(int64_t)m * kR + r] = s / (1.f + __expf(-s));
  }
  if (threadIdx.x == 0) tickets[blockIdx.x] = 0;
}

template <int kCols>
__global__ void __launch_bounds__(kWarps * 32) hc_up_mix_q8_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ uq,
    const float* __restrict__ usc,
    const float* __restrict__ d,
    __half* __restrict__ out,
    int M,
    int hc,
    int H,
    float inv_hc) {
  __shared__ __align__(16) float ds[kR * kCols];
  __shared__ float gx[4][kJ][kCols + 1];
  const int lane = threadIdx.x % 32;
  const int sub = lane % kLanesRow;
  const int group = threadIdx.x / kLanesRow;
  const int j0 = blockIdx.x * kJ;
  const int K = hc * H;
  const int rows = hc * kJ;
  constexpr int kStride = (kWarps * 32 / kLanesRow) * kRowsGroup;  // 128 rows per pass
  for (int i = threadIdx.x; i < kR * kCols; i += blockDim.x) {
    const int m = i / kR, r = i % kR;
    ds[m * kR + swz(r / 4) * 4 + r % 4] = __ldcg(d + i);
  }
  __syncthreads();

  for (int rb = group * kRowsGroup; rb < rows; rb += kStride) {
    float acc[kRowsGroup][kCols];
    int64_t wrow[kRowsGroup];
#pragma unroll
    for (int q = 0; q < kRowsGroup; ++q) {
      const int row = rb + q, c = row / kJ, jj = row % kJ;
      wrow[q] = (int64_t)c * H + j0 + jj;
#pragma unroll
      for (int m = 0; m < kCols; ++m) acc[q][m] = 0.f;
    }
    uint4 wq[kR / 64][kRowsGroup];
    float sc[kR / 64][kRowsGroup];
#pragma unroll
    for (int it = 0; it < kR / 64; ++it)
#pragma unroll
      for (int q = 0; q < kRowsGroup; ++q) {
        const int r = it * 64 + sub * 16;
        wq[it][q] = __ldg(reinterpret_cast<const uint4*>(uq + wrow[q] * kR + r));
        sc[it][q] = __ldg(usc + wrow[q] * (kR / 32) + r / 32) * 32768.f;
      }
#pragma unroll
    for (int it = 0; it < kR / 64; ++it)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c0 = (it * 64 + sub * 16) / 4 + 2 * h;
        float wf[kRowsGroup][8];
#pragma unroll
        for (int q = 0; q < kRowsGroup; ++q)
          deq8(h ? wq[it][q].z : wq[it][q].x, h ? wq[it][q].w : wq[it][q].y, sc[it][q], wf[q]);
#pragma unroll
        for (int m = 0; m < kCols; ++m) {
          float xf[8];
          lds8(ds + m * kR, c0, xf);
#pragma unroll
          for (int q = 0; q < kRowsGroup; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[q][m] = fmaf(wf[q][i], xf[i], acc[q][m]);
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


// ---- one launch: norm + down (+ inject rows) + grid barrier + up + mix, Q8_0 ----
// x is the RAW residual [M, hc*H] (no prior norm kernel). Per branch b:
//   rs[b,m] = rsqrt(mean_k x[m,bH+k]^2 + eps), xn = x rs (1 + w)   (GroupedGemmaRMSNorm)
//   d[m,r]  = silu(sum_b rs[b,m] dot(down[r, bH:], x(1+w)) / hc)     r < 256
//   inj[m,i] = dot(inject[i], xn[m])  (rows 256.. of down; the combine's logits)
//   out[m,j] = mean_c sigmoid(dot(d[m], up[cH+j])) xn[m, cH+j]
// Phase 1, CTA (branch b = blockIdx % hc, row group): stage x(1+w) of branch b for up to 4
// columns in shared memory, sum of squares on the way, so rs is local and the partials leave
// already scaled. Grid barrier (cooperative launch: all CTAs co-resident). Phase 2, CTA =
// H / grid output columns: sums the hc partials into silu(d) in shared memory, up rows
// (preloaded into registers at kernel start, in flight during phase 1), sigmoid, mean.
constexpr int kFH = 2048;   // per-branch hidden (Qwen4)
constexpr int kFRows = 10;  // rows per warp (down: per CTA, split over K by warps; up: per warp)
constexpr int kFCC = 2;
#ifndef HC_PRE_CC1
#define HC_PRE_CC1 2  // phase-1 columns per pass when the up rows are preloaded (M=2: 26.3 vs 27.9 us)
#endif
#ifndef HC_PRE_COLS
#define HC_PRE_COLS 4  // M=4: 37.8 vs 39.4 us with HC_PRE_CC1 2
#endif     // columns per pass: kFRows * kFCC + 2 <= 32 values per lane reduce
#ifdef HC_PROF
__device__ unsigned long long hc_ts[1024][6];
#define HC_TS(i)                                                                          \
  if (threadIdx.x == 0) {                                                                 \
    unsigned long long t_;                                                                \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                \
    hc_ts[blockIdx.x][i] = t_;                                                            \
  }
#else
#define HC_TS(i)
#endif

__device__ __forceinline__ void grid_barrier(unsigned* bar) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* gen = bar + 1;
    const unsigned g = *gen;
    __threadfence();
    const unsigned old = atomicInc(bar, gridDim.x - 1);  // wraps to 0: self-resetting
    if (old == gridDim.x - 1) {
      __threadfence();
      atomicAdd(bar + 1, 1u);
    } else {
      while (*gen == g) {
      }
    }
    __threadfence();
  }
  __syncthreads();
}

// 16 values per lane -> lane l holds the sum over its half-warp (16 lanes) of value l % 16
template <int O>
__device__ __forceinline__ void treduce_step(float (&v)[16], int lane) {
  const bool hi = lane & O;
#pragma unroll
  for (int i = 0; i < O; ++i) {
    const float lo_v = v[i], hi_v = v[i + O];
    const float send = hi ? lo_v : hi_v;
    const float keep = hi ? hi_v : lo_v;
    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
  }
}
__device__ __forceinline__ float transpose_reduce16(float (&v)[16], int lane) {
  treduce_step<8>(v, lane);
  treduce_step<4>(v, lane);
  treduce_step<2>(v, lane);
  treduce_step<1>(v, lane);
  return v[0];
}

// acc[r][c] += dot16(W_r, xv[c]); W_r = 16 int8 (uint4) * sc[r] (scale * 32768)
template <int R, int C>
__device__ __forceinline__ void dot16_rows(uint4 (&w)[R], float (&sc)[R], const float (&xv)[C][16], float (&acc)[R][C], int ncols) {
#pragma unroll
  for (int r = 0; r < R; ++r) {
    // opaque: keeps the dequantized rows from being hoisted out of the column loop
    asm volatile("" : "+r"(w[r].x), "+r"(w[r].y), "+r"(w[r].z), "+r"(w[r].w), "+f"(sc[r]));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float wf[8];
      deq8(h ? w[r].z : w[r].x, h ? w[r].w : w[r].y, sc[r], wf);
#pragma unroll
      for (int c = 0; c < C; ++c)
        if (c < ncols)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[r][c] = fmaf(wf[e], xv[c][8 * h + e], acc[r][c]);
    }
  }
}

__device__ __forceinline__ void ld16h(const __half* p, float (&f)[16]) {
  float a[8], b[8];
  load8(p, a);
  load8(p + 8, b);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    f[e] = a[e];
    f[8 + e] = b[e];
  }
}

// x is the RAW residual [M, hc*H] (no norm kernel before). Per branch b:
//   rs[b,m] = rsqrt(mean_k x[m,bH+k]^2 + eps), xn = x rs (1 + w)        (GroupedGemmaRMSNorm)
//   d[m,r]  = silu(sum_b rs[b,m] dot(down[r, bH:], x(1+w)) / hc)          r < 256
//   inj[m,i] = dot(inject[i], xn[m])  (rows 256.. of down; the combine's logits)
//   out[m,j] = mean_c sigmoid(dot(d[m], up[cH+j])) xn[m, cH+j]
// Phase 1: CTA = (branch b = blockIdx % hc, <= 10 rows); warp w = (K slice w % 4 of 512,
// row half w / 4 of 5 rows), lane 16 values (16-byte loads); x straight into registers.
// Lane partials are reduced by a transpose over the warp, then over the 4 K-slice warps in
// shared memory; rs is local to the CTA (sum of squares rides in the same reduce), so the
// partials leave scaled. Grid barrier (cooperative launch). Phase 2: CTA = H / grid output
// columns (4 nj <= 80 up rows), warp = 10 rows as 5 pairs, half-warp per row, lane 16 of
// the 256 low-rank values; d is summed from the hc partials into shared memory.
// Each x / d value read feeds 5 rows (the first layout fed 1-2 and was bound by
// shared-memory loads; 8-byte loads only reached ~250 GB/s).
template <int kCols>
__global__ void __launch_bounds__(kWarps * 32, 2) hc_fused_q8_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ nw,
    const int8_t* __restrict__ dq,
    const float* __restrict__ dsc,
    const int8_t* __restrict__ uq,
    const float* __restrict__ usc,
    float* __restrict__ part,
    float* __restrict__ rs_g,
    unsigned* __restrict__ bar,
    __half* __restrict__ out,
    float* __restrict__ out32,
    float* __restrict__ inj,
    int M,
    int hc,
    float eps) {
  constexpr int H = kFH, R = kFRows / 2, CC = kFCC;
  // small batches: up rows go into registers at kernel start, so both weight streams are in
  // flight together; phase 1 then works one column per pass to free the registers
  constexpr bool kPre = kCols <= HC_PRE_COLS;
  constexpr int CC1 = kPre ? (HC_PRE_CC1 < kCols ? HC_PRE_CC1 : kCols) : CC;
  __shared__ __align__(16) float dsm[kCols * kR];
  __shared__ float red[kWarps][16];
  __shared__ float gx[kWarps * kFRows][kCols + 1];
  __shared__ float rsv[4][kCols < CC ? CC : kCols];
  const int K = hc * H, nrd = kR + hc;
  const int G = gridDim.x, groups = G / hc;
  const int b = blockIdx.x % hc, grp = blockIdx.x / hc;
  const int rbeg = grp * nrd / groups, nr = (grp + 1) * nrd / groups - rbeg;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  HC_TS(0);
  const int jb = blockIdx.x * H / G, nj = (blockIdx.x + 1) * H / G - jb;
  // phase 2 mapping: warp rows warp*10 + 2p + (lane / 16), K = (lane % 16) * 16
  const int half = lane / 16, ul = lane % 16;
  uint4 uw[R];
  float us[R];
  auto load_up = [&]() {
#pragma unroll
    for (int p = 0; p < R; ++p) {
      const int s = warp * kFRows + 2 * p + half;
      if (s < hc * nj) {
        const int64_t row = (int64_t)(s / nj) * H + jb + s % nj;
        uw[p] = __ldg(reinterpret_cast<const uint4*>(uq + row * kR + ul * 16));
        us[p] = __ldg(usc + row * (kR / 32) + ul / 2) * 32768.f;
      } else {
        uw[p] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        us[p] = 0.f;
      }
    }
  };
  if (kPre) load_up();
#ifndef HC_NO_PF
  if (!kPre && ul < R && warp * kFRows + 2 * ul + half < hc * nj) {
    const int s = warp * kFRows + 2 * ul + half;
    const int64_t row = (int64_t)(s / nj) * H + jb + s % nj;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(uq + row * kR));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(uq + row * kR + 128));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(usc + row * (kR / 32)));
  }
#endif

  // ---- phase 1: down + inject rows over branch b ----
  {
    const int ks = warp % 4, rh = warp / 4;
    const int kk = b * H + ks * 512 + lane * 16;
    uint4 wq[R];
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int rr = rh * R + r;
      if (rr < nr) {
        wq[r] = __ldg(reinterpret_cast<const uint4*>(dq + (int64_t)(rbeg + rr) * K + kk));
        sc[r] = __ldg(dsc + (int64_t)(rbeg + rr) * (K / 32) + kk / 32) * 32768.f;
      } else {
        wq[r] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        sc[r] = 0.f;
      }
    }
    for (int cc = 0; cc < M; cc += CC1) {
      const int ncols = min(CC1, M - cc);
      float xv[CC1][16];
      float v[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.f;
#pragma unroll
      for (int c = 0; c < CC1; ++c) {
        if (c < ncols) {
          ld16h(x + (int64_t)(cc + c) * K + kk, xv[c]);
          float t = 0.f;
#pragma unroll
          for (int e = 0; e < 16; e += 4) {
            const float4 w4 = __ldg(reinterpret_cast<const float4*>(nw + kk + e));
            t = fmaf(xv[c][e], xv[c][e], t);
            t = fmaf(xv[c][e + 1], xv[c][e + 1], t);
            t = fmaf(xv[c][e + 2], xv[c][e + 2], t);
            t = fmaf(xv[c][e + 3], xv[c][e + 3], t);
            xv[c][e] *= w4.x;
            xv[c][e + 1] *= w4.y;
            xv[c][e + 2] *= w4.z;
            xv[c][e + 3] *= w4.w;
          }
          v[R * CC1 + c] = rh == 0 ? t : 0.f;
        } else {
#pragma unroll
          for (int e = 0; e < 16; ++e) xv[c][e] = 0.f;
        }
      }
      float acc[R][CC1];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < CC1; ++c) acc[r][c] = 0.f;
      dot16_rows<R, CC1>(wq, sc, xv, acc, ncols);
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < CC1; ++c) v[r * CC1 + c] = acc[r][c];
      float s = transpose_reduce16(v, lane);
      s += __shfl_xor_sync(0xffffffffu, s, 16);
      __syncthreads();  // red / rsv free (previous pass)
      if (lane < 16) red[warp][lane] = s;
      __syncthreads();
      // thread t < 32: row half t / 16, value t % 16
      float tot = 0.f;
      if (threadIdx.x < 32) {
        const int h2 = threadIdx.x / 16, vi = threadIdx.x % 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) tot += red[h2 * 4 + w][vi];
        if (h2 == 0 && vi >= R * CC1 && vi < R * CC1 + CC1) {
          const int c = vi - R * CC1;
          const float r = rsqrtf(tot / H + eps);
          rsv[0][c] = r;
          if (grp == 0 && c < ncols) rs_g[b * M + cc + c] = r;
        }
      }
      __syncthreads();
      if (threadIdx.x < 32) {
        const int h2 = threadIdx.x / 16, vi = threadIdx.x % 16;
        const int rr = h2 * R + vi / CC1, c = vi % CC1;
        if (vi < R * CC1 && rr < nr && c < ncols) part[((int64_t)b * M + cc + c) * nrd + rbeg + rr] = tot * rsv[0][c];
      }
    }
  }
  HC_TS(1);

  grid_barrier(bar);
  HC_TS(2);

  // ---- phase 2 ----
  if (!kPre) load_up();
  const float inv_hc = 1.f / (float)hc;
  for (int i0 = threadIdx.x; i0 < M * kR; i0 += 4 * kWarps * 32) {
    float pv[4][4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = i0 + u * kWarps * 32;
      const int m = i / kR, r = i % kR;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        pv[u][c] = (i < M * kR && c < hc) ? __ldcg(part + ((int64_t)c * M + m) * nrd + r) : 0.f;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = i0 + u * kWarps * 32;
      if (i < M * kR) {
        const float s = (pv[u][0] + pv[u][1] + pv[u][2] + pv[u][3]) * inv_hc;
        dsm[i] = s / (1.f + __expf(-s));
      }
    }
  }
  if (threadIdx.x < hc * M) {
    const int c = threadIdx.x / M, m = threadIdx.x % M;
    rsv[c][m] = __ldcg(rs_g + c * M + m);
    if (blockIdx.x == 0) {
      float s = 0.f;
      for (int c2 = 0; c2 < hc; ++c2) s += __ldcg(part + ((int64_t)c2 * M + m) * nrd + kR + c);
      inj[m * hc + c] = s;
    }
  }
  __syncthreads();
  HC_TS(3);
  for (int cc = 0; cc < M; cc += CC) {
    const int ncols = min(CC, M - cc);
    float dv[CC][16];
#pragma unroll
    for (int c = 0; c < CC; ++c) {
#pragma unroll
      for (int e = 0; e < 16; e += 4) {
        const float4 a = c < ncols ? *reinterpret_cast<const float4*>(dsm + (cc + c) * kR + ul * 16 + e)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
        dv[c][e] = a.x; dv[c][e + 1] = a.y; dv[c][e + 2] = a.z; dv[c][e + 3] = a.w;
      }
    }
    float acc[R][CC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int c = 0; c < CC; ++c) acc[r][c] = 0.f;
    dot16_rows<R, CC>(uw, us, dv, acc, ncols);
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int c = 0; c < CC; ++c) v[r * CC + c] = acc[r][c];
    const float s = transpose_reduce16(v, lane);
    if (ul < R * CC) {
      const int p = ul / CC, c = ul % CC, slot = warp * kFRows + 2 * p + half;
      if (slot < hc * nj && c < ncols) {
        const int br = slot / nj, m = cc + c;
        const int64_t kx = (int64_t)br * H + jb + slot % nj;
        const float xn = __half2float(x[(int64_t)m * K + kx]) * rsv[br][m] * __ldg(nw + kx);
        gx[slot][m] = xn / (1.f + __expf(-s));
      }
    }
  }
  HC_TS(4);
  __syncthreads();
  for (int t = threadIdx.x; t < M * nj; t += blockDim.x) {
    const int m = t / nj, jj = t % nj;
    float s = 0.f;
    for (int c = 0; c < hc; ++c) s += gx[c * nj + jj][m];
    out[(int64_t)m * H + jb + jj] = __float2half(s * inv_hc);
    out32[(int64_t)m * H + jb + jj] = s * inv_hc;
  }
  HC_TS(5);
}

// combine with the fused mix's inject logits: out[m, cH+i] = res + 2 sigmoid(inj[m,c] / hc) y[m, i]
template <typename Y>
__global__ void hc_combine_inj_kernel(
    const Y* __restrict__ y,
    const __half* __restrict__ res,
    const float* __restrict__ inj,
    __half* __restrict__ out,
    int hc,
    int H,
    int parts = 1) {
  const int m = blockIdx.y;
  const int K = hc * H;
  const int i8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i8 >= K) return;
  const int c = i8 / H, i = i8 % H;
  const float a = 2.f / (1.f + __expf(-inj[m * hc + c] / (float)hc));
  __align__(16) float fy[8];
  float fr[8];
  if constexpr (sizeof(Y) == 2) {
    load8(y + (int64_t)m * H + i, fy);
  } else {
#pragma unroll
    for (int e = 0; e < 2; ++e) *reinterpret_cast<float4*>(fy + 4 * e) = *reinterpret_cast<const float4*>(y + (int64_t)m * H + i + 4 * e);
    for (int p = 1; p < parts; ++p) {  // split-K sums of the projection (pascal/neo.py parts_out)
      const float4* a = reinterpret_cast<const float4*>(y + ((int64_t)p * gridDim.y + m) * H + i);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float4 v = a[e];
        fy[4 * e] += v.x;
        fy[4 * e + 1] += v.y;
        fy[4 * e + 2] += v.z;
        fy[4 * e + 3] += v.w;
      }
    }
  }
  load8(res + (int64_t)m * K + i8, fr);
  uint4 o;
  __half2* oh = reinterpret_cast<__half2*>(&o);
#pragma unroll
  for (int e = 0; e < 4; ++e) oh[e] = __floats2half2_rn(fmaf(a, fy[2 * e], fr[2 * e]), fmaf(a, fy[2 * e + 1], fr[2 * e + 1]));
  *reinterpret_cast<uint4*>(out + (int64_t)m * K + i8) = o;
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
  CHECK_HOST(K % slice == 0 && S == K / slice && K <= kMaxK && H % kJ == 0);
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

/// Q8_0 variant (R = HC_LOWRANK): down_q [R, K] int8 + down_d [R, K/32] fp32,
/// up_q [K, R] int8 + up_d [K, R/32] fp32; other arguments as hc_mix_pascal_run.
inline void hc_mix_pascal_q8_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView down_q,
    tvm::ffi::TensorView down_d,
    tvm::ffi::TensorView up_q,
    tvm::ffi::TensorView up_d,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView d,
    tvm::ffi::TensorView tickets,
    tvm::ffi::TensorView out,
    int64_t hc,
    int64_t pf_up) {
  using namespace host;
  using namespace hc_mix_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"};
  auto K_s = SymbolicSize{"K"};
  auto KB_s = SymbolicSize{"K/32"};
  auto H_s = SymbolicSize{"H"};
  auto S_s = SymbolicSize{"slices"};
  auto C_s = SymbolicSize{"cols"};
  TensorMatcher({M_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({kR, K_s}).with_dtype<int8_t>().with_device(device).verify(down_q);
  TensorMatcher({kR, KB_s}).with_dtype<float>().with_device(device).verify(down_d);
  TensorMatcher({K_s, kR}).with_dtype<int8_t>().with_device(device).verify(up_q);
  TensorMatcher({K_s, kR / 32}).with_dtype<float>().with_device(device).verify(up_d);
  TensorMatcher({S_s, M_s, kR}).with_dtype<float>().with_device(device).verify(part);
  TensorMatcher({C_s, kR}).with_dtype<float>().with_device(device).verify(d);
  TensorMatcher({kMaxRowGroups}).with_dtype<int32_t>().with_device(device).verify(tickets);
  TensorMatcher({M_s, H_s}).with_dtype<fp16_t>().with_device(device).verify(out);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), H = (int)H_s.unwrap(), S = (int)S_s.unwrap();
  const int cols = (int)C_s.unwrap();
  CHECK_HOST(M >= 1 && M <= cols && (cols == 1 || cols == 2 || cols == 4 || cols == 8 || cols == 16))
      << "M must be <= cols in {1, 2, 4, 8, 16}";
  CHECK_HOST(hc >= 1 && hc <= 4 && (int64_t)H * hc == K && KB_s.unwrap() * 32 == K) << "K must equal hc * H, hc <= 4";
  CHECK_HOST(K % kQ8Slice == 0 && S == K / kQ8Slice && K <= kMaxK && H % kJ == 0);
  CHECK_HOST(kR / (kWarps * kQ8Rows) <= kMaxRowGroups);
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* DQ = static_cast<const int8_t*>(down_q.data_ptr());
  const auto* DS = static_cast<const float*>(down_d.data_ptr());
  const auto* UQ = static_cast<const int8_t*>(up_q.data_ptr());
  const auto* US = static_cast<const float*>(up_d.data_ptr());
  auto* P = static_cast<float*>(part.data_ptr());
  auto* DD = static_cast<float*>(d.data_ptr());
  auto* T = static_cast<unsigned*>(tickets.data_ptr());
  auto* O = static_cast<__half*>(out.data_ptr());
  const dim3 g2(H / kJ);
  const float inv = 1.f / (float)hc;
  const int64_t PFB = pf_up ? (int64_t)K * kR : 0;
#define HC_LAUNCH(C)                                                                                         \
  hc_down_q8_kernel<C><<<dim3(kR / (kWarps * kQ8Rows), S), kWarps * 32, 0, stream>>>(X, DQ, DS, P, DD, T, (const char*)UQ, PFB, M, K, inv); \
  hc_up_mix_q8_kernel<C><<<g2, kWarps * 32, 0, stream>>>(X, UQ, US, DD, O, M, (int)hc, H, inv)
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

namespace sglang {

/// One-launch fused mix (cooperative): x [M, hc*2048] fp16 raw residual, nw [hc*2048] fp32
/// (1 + norm weight), down_q [256+hc, K] int8 + down_d [256+hc, K/32] (rows 256.. = inject),
/// up_q [K, 256] + up_d [K, 8]; part [hc*M*(256+hc)], rs [hc*M] fp32 scratch; bar [2] int32
/// zeroed once (self-resetting); out [M, 2048] fp16 and out32 the same in fp32; inj [M, hc] fp32 (raw inject logits).
inline void hc_fused_pascal_q8_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView nw,
    tvm::ffi::TensorView down_q,
    tvm::ffi::TensorView down_d,
    tvm::ffi::TensorView up_q,
    tvm::ffi::TensorView up_d,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView rs,
    tvm::ffi::TensorView bar,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView out32,
    tvm::ffi::TensorView inj,
    int64_t hc,
    double eps,
    int64_t grid) {
  using namespace host;
  using namespace hc_mix_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"};
  auto K_s = SymbolicSize{"K"};
  auto KB_s = SymbolicSize{"K/32"};
  auto RD_s = SymbolicSize{"256+hc"};
  TensorMatcher({M_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({K_s}).with_dtype<float>().with_device(device).verify(nw);
  TensorMatcher({RD_s, K_s}).with_dtype<int8_t>().with_device(device).verify(down_q);
  TensorMatcher({RD_s, KB_s}).with_dtype<float>().with_device(device).verify(down_d);
  TensorMatcher({K_s, kR}).with_dtype<int8_t>().with_device(device).verify(up_q);
  TensorMatcher({K_s, kR / 32}).with_dtype<float>().with_device(device).verify(up_d);
  TensorMatcher({M_s, kFH}).with_dtype<fp16_t>().with_device(device).verify(out);
  TensorMatcher({M_s, kFH}).with_dtype<float>().with_device(device).verify(out32);
  TensorMatcher({M_s, hc}).with_dtype<float>().with_device(device).verify(inj);
  TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(bar);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), G = (int)grid;
  CHECK_HOST(M >= 1 && M <= 16) << "M must be in 1..16";
  CHECK_HOST(hc >= 1 && hc <= 4 && K == hc * kFH && KB_s.unwrap() * 32 == K && RD_s.unwrap() == kR + hc);
  CHECK_HOST(G % hc == 0 && (kR + hc + G / hc - 1) / (G / hc) <= kFRows && hc * ((kFH + G - 1) / G) <= kWarps * kFRows)
      << "bad grid " << G;
  CHECK_HOST(part.numel() >= hc * M * (kR + hc) && rs.numel() >= hc * M);
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const __half* X = static_cast<const __half*>(x.data_ptr());
  const float* NW = static_cast<const float*>(nw.data_ptr());
  const int8_t* DQ = static_cast<const int8_t*>(down_q.data_ptr());
  const float* DS = static_cast<const float*>(down_d.data_ptr());
  const int8_t* UQ = static_cast<const int8_t*>(up_q.data_ptr());
  const float* US = static_cast<const float*>(up_d.data_ptr());
  float* P = static_cast<float*>(part.data_ptr());
  float* RS = static_cast<float*>(rs.data_ptr());
  unsigned* B = static_cast<unsigned*>(bar.data_ptr());
  __half* O = static_cast<__half*>(out.data_ptr());
  float* O32 = static_cast<float*>(out32.data_ptr());
  float* I = static_cast<float*>(inj.data_ptr());
  int Mi = M, hci = (int)hc;
  float epsf = (float)eps;
  void* args[] = {&X, &NW, &DQ, &DS, &UQ, &US, &P, &RS, &B, &O, &O32, &I, &Mi, &hci, &epsf};
  const int cols = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : M <= 8 ? 8 : 16;
  const void* fn = cols == 1   ? (const void*)hc_fused_q8_kernel<1>
                   : cols == 2 ? (const void*)hc_fused_q8_kernel<2>
                   : cols == 4 ? (const void*)hc_fused_q8_kernel<4>
                   : cols == 8 ? (const void*)hc_fused_q8_kernel<8>
                               : (const void*)hc_fused_q8_kernel<16>;
  CHECK_CUDA(cudaLaunchCooperativeKernel(fn, dim3(G), dim3(kWarps * 32), args, 0, stream));
}

/// out [M, hc*H] = res + 2 sigmoid(inj / hc) y, y [M, H] fp16 or fp32 (or [P, M, H] fp32, added over P), inj [M, hc] fp32.
inline void hc_combine_inj_pascal_run(
    tvm::ffi::TensorView y, tvm::ffi::TensorView res, tvm::ffi::TensorView inj, tvm::ffi::TensorView out, int64_t hc) {
  using namespace host;
  using namespace hc_mix_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"};
  auto H_s = SymbolicSize{"H"};
  auto K_s = SymbolicSize{"K"};
  const bool y32 = y.dtype().bits == 32;
  const int parts = y.dim() == 3 ? (int)y.size(0) : 1;
  if (y.dim() == 3) TensorMatcher({parts, M_s, H_s}).with_dtype<float>().template with_device<kDLGPU>(device).verify(y);
  else if (y32) TensorMatcher({M_s, H_s}).with_dtype<float>().template with_device<kDLGPU>(device).verify(y);
  else TensorMatcher({M_s, H_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(y);
  TensorMatcher({M_s, K_s}).with_dtype<fp16_t>().with_device(device).verify(res);
  TensorMatcher({M_s, K_s}).with_dtype<fp16_t>().with_device(device).verify(out);
  TensorMatcher({M_s, hc}).with_dtype<float>().with_device(device).verify(inj);
  const int M = (int)M_s.unwrap(), H = (int)H_s.unwrap(), K = (int)K_s.unwrap();
  CHECK_HOST(K == hc * H && H % 8 == 0);
  if (M == 0) return;
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const dim3 grid((K / 8 + 255) / 256, M);
  const __half* R = static_cast<const __half*>(res.data_ptr());
  const float* I = static_cast<const float*>(inj.data_ptr());
  __half* O = static_cast<__half*>(out.data_ptr());
  if (y32) hc_combine_inj_kernel<float><<<grid, 256, 0, stream>>>(static_cast<const float*>(y.data_ptr()), R, I, O, (int)hc, H, parts);
  else hc_combine_inj_kernel<__half><<<grid, 256, 0, stream>>>(static_cast<const __half*>(y.data_ptr()), R, I, O, (int)hc, H, 1);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
