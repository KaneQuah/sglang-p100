"""CUDA batched GEMV for Q8_0R weights on Pascal (sm_60): y[M, rows] = x[M, N] @ W.T, M <= 16.

Q8_0R rows are [N int8 | N/32 fp16 scales] (see _gguf_kernels.repack_q8_0).
Block = 4 warps x 4 rows. Lanes read 4 consecutive int8 (char4) so a warp
reads 128 contiguous bytes per row per step; activations are staged in shared
memory in 1024-column chunks (512 at M=16) (fp32, padded to M_T rows) and each float4 read
is reused for 4 weight rows. fp32 accumulation, warp-shuffle reduction.
Compiled on first use with torch's cpp_extension for the visible arch.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

# q8r_win below is ported from Project Neo 0.9.0 (engine/src/matvec.cu), whose licence is:
#
# MIT License
#
# Copyright (c) 2026 JahadTK
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

constexpr int WARPS = 4;
constexpr int ROWS_PER_WARP = 4;
constexpr int ROWS_PER_BLOCK = WARPS * ROWS_PER_WARP;

template <int MT>
__global__ void __launch_bounds__(WARPS * 32)
q8r_gemv_kernel(const uint8_t* __restrict__ w, const __half* __restrict__ x,
                __half* __restrict__ y, int M, int rows, int N,
                long row_bytes, long stride_x, long stride_y) {
  // <= 32 KB of the 48 KB Pascal allows per block
  constexpr int KCHUNK = MT > 8 ? 512 : 1024;
  __shared__ float4 xs[MT][KCHUNK / 4];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row0 = blockIdx.x * ROWS_PER_BLOCK + warp * ROWS_PER_WARP;

  float acc[ROWS_PER_WARP][MT];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

  const uint8_t* wrow[ROWS_PER_WARP];
  const __half* srow[ROWS_PER_WARP];
  bool rvalid[ROWS_PER_WARP];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    int row = row0 + r;
    rvalid[r] = row < rows;
    int rr = rvalid[r] ? row : 0;
    wrow[r] = w + (long)rr * row_bytes;
    srow[r] = reinterpret_cast<const __half*>(w + (long)rr * row_bytes + N);
  }

  for (int k0 = 0; k0 < N; k0 += KCHUNK) {
    const int kn = min(KCHUNK, N - k0);
    __syncthreads();
    // stage x[:, k0:k0+kn] as fp32 (rows >= M are zero)
    for (int i = threadIdx.x; i < MT * (KCHUNK / 4); i += WARPS * 32) {
      int m = i / (KCHUNK / 4), c = (i % (KCHUNK / 4)) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (m < M && c < kn) {
        const __half2* p = reinterpret_cast<const __half2*>(x + (long)m * stride_x + k0 + c);
        float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
        v = make_float4(a.x, a.y, b.x, b.y);
      }
      xs[m][c / 4] = v;
    }
    __syncthreads();
    // each lane: 16 consecutive int8 (one uint4 load) of one Q8_0 half-block per row
    for (int c = lane * 16; c < kn; c += 512) {
      const int k = k0 + c;
      float wv[ROWS_PER_WARP][16];
#pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        uint4 raw = *reinterpret_cast<const uint4*>(wrow[r] + k);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        float d = __half2float(srow[r][k >> 5]);
#pragma unroll
        for (int j = 0; j < 16; ++j) wv[r][j] = d * (float)q[j];
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int j4 = 0; j4 < 4; ++j4) {
          float4 xv = xs[m][c / 4 + j4];
#pragma unroll
          for (int r = 0; r < ROWS_PER_WARP; ++r)
            acc[r][m] += wv[r][4 * j4] * xv.x + wv[r][4 * j4 + 1] * xv.y + wv[r][4 * j4 + 2] * xv.z + wv[r][4 * j4 + 3] * xv.w;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      acc[r][m] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r)
      if (rvalid[r])
#pragma unroll
        for (int m = 0; m < MT; ++m)
          if (m < M) y[(long)m * stride_y + row0 + r] = __float2half(acc[r][m]);
  }
}

template <int MT>
static void launch(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& y, int M, int rows, int N) {
  dim3 grid((rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
  q8r_gemv_kernel<MT><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      w.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(y.data_ptr<at::Half>()), M, rows, N, w.stride(0), x.stride(0), y.stride(0));
}


// ---- M <= 2 mat-vec: thread t owns 16 columns (one uint4 of a row) for rows
// t / TPR + RPP * p; its x slice stays in registers. int8 -> float through a
// byte permute: bytes [0x3F][0x80][q ^ 0x80][0] = 1 + (q + 128) / 32768.
// Up to 4 weights of the same x (segments) in one launch: block b works on the
// segment whose block range holds b.
struct MvSeg { const uint8_t* w; __half* y; long row_bytes; long stride_y; int rows; };
struct MvSegs { MvSeg s[4]; int bstart[4]; int n; };

// How the threads of a block share a row of K columns. Rows of more than 32 chunks take whole warps:
// threads past the last chunk multiply by zero.
template <int K>
struct MvShape {
  static_assert(K % 32 == 0, "K");
  static constexpr int N = K / 16;                                           // 16-col chunks a row
  static constexpr int CPR = N <= 32 ? N : N <= 256 ? (N + 31) / 32 * 32 : (N + 255) / 256 * 256;  // with the empty ones
  static_assert(CPR > 32 || (CPR & (CPR - 1)) == 0, "one warp sums a power of two");
  static constexpr int TPR = CPR < 256 ? CPR : 256;                          // threads a row
  static constexpr int RPP = 256 / TPR;                                      // rows a pass
  static constexpr int CPT = CPR / TPR;                                      // chunks a thread a row
  static constexpr int THREADS = TPR * RPP;
  static constexpr bool FULL = CPR == N;
};

template <int K, int RB, int MT>
__global__ void __launch_bounds__(256) q8r_mv_small(const MvSegs segs, const __half* __restrict__ x, int M,
                                                    long stride_x) {
  int si = 0;
#pragma unroll
  for (int t = 1; t < 4; ++t) si += (t < segs.n && (int)blockIdx.x >= segs.bstart[t]);
  const uint8_t* __restrict__ w = segs.s[si].w;
  __half* __restrict__ y = segs.s[si].y;
  const long row_bytes = segs.s[si].row_bytes, stride_y = segs.s[si].stride_y;
  const int rows = segs.s[si].rows;
  using S = MvShape<K>;
  constexpr int TPR = S::TPR, RPP = S::RPP, CPT = S::CPT;
  constexpr int PASSES = RB / RPP;
  static_assert(RB % RPP == 0, "RB");
  const int t = threadIdx.x;
  const int rl = t / TPR, ci = t % TPR;
  const int row0 = (blockIdx.x - segs.bstart[si]) * RB;
  // weight loads first
  uint4 qv[PASSES][CPT];
  uint32_t sv[PASSES][CPT];
#pragma unroll
  for (int p = 0; p < PASSES; ++p) {
    const int row = min(row0 + rl + RPP * p, rows - 1);
    const uint8_t* wr = w + (long)row * row_bytes;
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      int col = (ci + c * TPR) * 16;
      if (!S::FULL && col >= K) col = 0;
      qv[p][c] = __ldcg(reinterpret_cast<const uint4*>(wr + col));
      sv[p][c] = __ldg(reinterpret_cast<const unsigned short*>(wr + K + (col >> 5) * 2));
    }
  }
  float xv[MT][CPT][16], init[MT][CPT];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      const int col = (ci + c * TPR) * 16;
      const bool used = m < M && (S::FULL || col < K);
      const uint4 raw = used ? *reinterpret_cast<const uint4*>(x + m * stride_x + col) : make_uint4(0, 0, 0, 0);
      const uint4 raw2 = used ? *reinterpret_cast<const uint4*>(x + m * stride_x + col + 8) : make_uint4(0, 0, 0, 0);
      const uint32_t rw[8] = {raw.x, raw.y, raw.z, raw.w, raw2.x, raw2.y, raw2.z, raw2.w};
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&rw[i]));
        xv[m][c][2 * i] = f.x;
        xv[m][c][2 * i + 1] = f.y;
        s += f.x + f.y;
      }
      init[m][c] = -s * 1.00390625f;  // sum (1 + (q+128)/32768) x - (1 + 128/32768) sum x = sum q x / 32768
    }
  float acc[PASSES][MT];
#pragma unroll
  for (int p = 0; p < PASSES; ++p) {
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[p][m] = 0.f;
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      const float d = 32768.f * __half2float(__ushort_as_half((unsigned short)sv[p][c]));
      const uint32_t qw[4] = {qv[p][c].x ^ 0x80808080u, qv[p][c].y ^ 0x80808080u, qv[p][c].z ^ 0x80808080u,
                              qv[p][c].w ^ 0x80808080u};
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float f = init[m][c];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          f = fmaf(__int_as_float((int)__byte_perm(qw[i], 0x3F800000u, 0x7604)), xv[m][c][4 * i], f);
          f = fmaf(__int_as_float((int)__byte_perm(qw[i], 0x3F800000u, 0x7614)), xv[m][c][4 * i + 1], f);
          f = fmaf(__int_as_float((int)__byte_perm(qw[i], 0x3F800000u, 0x7624)), xv[m][c][4 * i + 2], f);
          f = fmaf(__int_as_float((int)__byte_perm(qw[i], 0x3F800000u, 0x7634)), xv[m][c][4 * i + 3], f);
        }
        acc[p][m] = fmaf(d, f, acc[p][m]);
      }
    }
  }
  // reduce over the TPR threads of a row
  __shared__ float red[256 / 32][PASSES * MT];
#pragma unroll
  for (int p = 0; p < PASSES; ++p)
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = acc[p][m];
#pragma unroll
      for (int o = (TPR < 32 ? TPR : 32) / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      acc[p][m] = v;
    }
  if constexpr (TPR <= 32) {
    if (ci == 0)
#pragma unroll
      for (int p = 0; p < PASSES; ++p) {
        const int row = row0 + rl + RPP * p;
#pragma unroll
        for (int m = 0; m < MT; ++m)
          if (row < rows && m < M) y[m * stride_y + row] = __float2half(acc[p][m]);
      }
  } else {
    constexpr int WPR = TPR / 32;  // warps a row
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0)
#pragma unroll
      for (int p = 0; p < PASSES; ++p)
#pragma unroll
        for (int m = 0; m < MT; ++m) red[warp][p * MT + m] = acc[p][m];
    __syncthreads();
    if (t < RPP * PASSES * MT) {
      const int rr = t / MT, m = t % MT;  // rr = p * RPP + local row
      const int p = rr / RPP, r = rr % RPP;
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < WPR; ++i) v += red[r * WPR + i][p * MT + m];
      const int row = row0 + r + RPP * p;
      if (row < rows && m < M) y[m * stride_y + row] = __float2half(v);
    }
  }
}

// ---- 3 <= M <= 8 inputs over many rows: k_q8l_win of Project Neo 0.9.0 (engine/src/matvec.cu, MIT License, Copyright (c) 2026
// JahadTK) for q8_0r rows. One block an SM keeps every input in shared memory as fp16 for its whole life; its warps take a row each
// and load the next one while they multiply. Products are fp16 pairs: inputs times a power of two (exact, per input and 256
// values, the largest in [16, 32)), so 8 products with an int8 stay below fp16's end; then fp32. Changes from Neo: whole rows, so
// no partial sums to add in a second launch; several weights in one launch.
struct WinSegs { MvSeg s[4]; int start[5]; };  // start: first row of a weight, counted over all of them

__device__ __forceinline__ uint4 win_scaled(const uint4 u, float& back) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
  float2 f[4];
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) f[i] = __half22float2(h[i]), mx = fmaxf(mx, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const int e = mx > 0.f && mx < 65536.f ? 131 - (int)(__float_as_uint(mx) >> 23 & 255) : 0;  // 131 = 127 + 4
  const float sc = __uint_as_float((unsigned)(127 + e) << 23);
  back = __uint_as_float((unsigned)(127 - e) << 23);
  uint4 r;
  __half2* o = reinterpret_cast<__half2*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = __floats2half2_rn(f[i].x * sc, f[i].y * sc);
  return r;
}

template <int H, int O, int G>
__device__ __forceinline__ void win_sums(float (&w)[G], int lane) {  // G values over 32 lanes: lane l ends with value l * G / 32
  if constexpr (O > 0) {
    if constexpr (H > 0) {
      const bool up = lane & O;
#pragma unroll
      for (int i = 0; i < H; ++i) {
        const float lo = w[i], hi = w[i + H];
        w[i] = (up ? hi : lo) + __shfl_xor_sync(0xffffffffu, up ? lo : hi, O);
      }
    } else {
      w[0] += __shfl_xor_sync(0xffffffffu, w[0], O);
    }
    win_sums<H / 2, O / 2>(w, lane);
  }
}

template <int K, int NC>
__global__ void __launch_bounds__(512, 1) q8r_win(const WinSegs s, const __half* __restrict__ x, int M, long ldx) {
  constexpr int NW = 16, CH = K / 512;
  __shared__ __align__(16) uint4 xs[NC][CH][2][32];  // [input][512 values][first / second 8 of a lane's 16][lane]
  __shared__ float xi[NC][2 * CH];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rows = s.start[4], step = gridDim.x * NW;
  int g = blockIdx.x * NW + warp;
  uint4 nq[CH];
  unsigned short nd[CH];
  auto load = [&](int row) {
    const int i = (row >= s.start[1]) + (row >= s.start[2]) + (row >= s.start[3]);
    const uint8_t* w = s.s[i].w + (row - s.start[i]) * s.s[i].row_bytes;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      nq[c] = __ldg(reinterpret_cast<const uint4*>(w + 512 * c) + lane);
      nd[c] = __ldg(reinterpret_cast<const unsigned short*>(w + K) + 16 * c + (lane >> 1));
    }
  };
  if (g < rows) load(g);
  for (int u = warp; u < NC * 2 * CH; u += NW) {  // a warp takes 256 values of an input
    const int c = u / (2 * CH), part = u % (2 * CH);
    float back;
    const uint4 v = win_scaled(__ldg(reinterpret_cast<const uint4*>(x + min(c, M - 1) * ldx + 256 * part) + lane), back);
    xs[c][part >> 1][lane & 1][16 * (part & 1) + (lane >> 1)] = v;
    if (lane == 0) xi[c][part] = back;
  }
  __syncthreads();
  float si[NC][CH];
#pragma unroll
  for (int c = 0; c < NC; ++c)
#pragma unroll
    for (int k = 0; k < CH; ++k) si[c][k] = xi[c][2 * k + (lane >> 4)];
  while (g < rows) {
    uint4 q[CH];
    float d[CH], acc[NC];
#pragma unroll
    for (int k = 0; k < CH; ++k) q[k] = nq[k], d[k] = __half2float(__ushort_as_half(nd[k]));
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    const int row = g;
    g += step;
    if (g < rows) load(g);
#pragma unroll
    for (int k = 0; k < CH; ++k) {
      const unsigned v[4] = {q[k].x ^ 0x80808080u, q[k].y ^ 0x80808080u, q[k].z ^ 0x80808080u, q[k].w ^ 0x80808080u}, one = 0x64806480u;
      __half2 f[8];  // int8 as fp16: 1024 + byte (0x64 is 1024's high byte) less 1152
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned b = __byte_perm(v[i >> 1], 0x64646464u, i & 1 ? 0x4342 : 0x4140);
        f[i] = __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&one));
      }
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        const uint4 a = xs[c][k][0][lane], b = xs[c][k][1][lane];
        const unsigned xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        __half2 t = __hmul2(f[0], *reinterpret_cast<const __half2*>(&xv[0]));
#pragma unroll
        for (int i = 1; i < 8; ++i) t = __hfma2(f[i], *reinterpret_cast<const __half2*>(&xv[i]), t);
        acc[c] = fmaf(__low2float(t) + __high2float(t), d[k] * si[c][k], acc[c]);
      }
    }
    win_sums<NC / 2, 16>(acc, lane);
    const int c = lane / (32 / NC);
    if (lane % (32 / NC) == 0 && c < M) {
      const int i = (row >= s.start[1]) + (row >= s.start[2]) + (row >= s.start[3]);
      s.s[i].y[c * s.s[i].stride_y + row - s.start[i]] = __float2half(acc[0]);
    }
  }
}

// rows from which one block an SM beats the blocks of 8 rows above
constexpr int WIN_ROWS = 1024;

template <int K, int NC>
static void launch_win(const MvSegs& segs, const torch::Tensor& x, int M) {
  WinSegs win{};
  int rows = 0;
  for (int i = 0; i < 4; ++i) {
    win.start[i] = rows;
    if (i < segs.n) win.s[i] = segs.s[i], rows += segs.s[i].rows;
  }
  win.start[4] = rows;
  q8r_win<K, NC><<<std::min(56, (rows + 15) / 16), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      win, reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), M, x.stride(0));
}

static bool q8r_tune() {
  static const int v = [] { const char* e = getenv("SGLANG_PASCAL_Q8R_TUNE"); return (e && e[0] == '0') ? 0 : 1; }();
  return v;
}

template <int K, int MT>
static void launch_small(MvSegs segs, const torch::Tensor& x, int M) {
  constexpr int RPP = MvShape<K>::RPP, CPT = MvShape<K>::CPT;
  int maxrows = 0;
  for (int i = 0; i < segs.n; ++i) maxrows = std::max(maxrows, segs.s[i].rows);
  const int blocks1 = (maxrows + RPP - 1) / RPP;
  // passes (rows a thread): P100 standalone, K=2048: M=1 best at 2 passes from 1024 rows (6144 rows
  // 26.3 us vs 32.3 at 8), M=2 at 4 passes from 4096 rows (28.6 vs 34.9 at 8) and 2 from 512;
  // 8 passes take 110 registers at M=2 (2 blocks an SM). Loads a thread: passes x CPT.
  int passes;
  if (q8r_tune()) {
    const int loads = (MT == 1 ? (blocks1 >= 512 ? 2 : 1) : (blocks1 >= 2048 ? 4 : blocks1 >= 256 ? 2 : 1));
    passes = std::max(1, loads / CPT);
  } else {
    passes = blocks1 >= 8 * 224 ? 8 : blocks1 >= 4 * 224 ? 4 : blocks1 >= 2 * 224 ? 2 : 1;
  }
  auto go = [&](auto rb) {
    constexpr int RB = decltype(rb)::value;
    int nb = 0;
    for (int i = 0; i < segs.n; ++i) {
      segs.bstart[i] = nb;
      nb += (segs.s[i].rows + RB - 1) / RB;
    }
    for (int i = segs.n; i < 4; ++i) segs.bstart[i] = nb;
    q8r_mv_small<K, RB, MT><<<nb, MvShape<K>::THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        segs, reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), M, x.stride(0));
  };
  if (passes >= 8) go(std::integral_constant<int, RPP * 8>{});
  else if (passes >= 4) go(std::integral_constant<int, RPP * 4>{});
  else if (passes >= 2) go(std::integral_constant<int, RPP * 2>{});
  else go(std::integral_constant<int, RPP>{});
}

// y_i[M, rows_i] = x[M, N] @ W_i[:rows_i].T for up to 4 Q8_0R weights in one launch; false: not applicable
bool q8r_mvg(torch::Tensor x, std::vector<torch::Tensor> ws, std::vector<torch::Tensor> ys) {
  const int M = x.size(0), N = x.size(1), n = ws.size();
  if (M < 1 || M > 8 || n < 1 || n > 4 || (int)ys.size() != n) return false;
  if (x.stride(1) != 1 || x.stride(0) % 8 || reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) return false;
  MvSegs segs{};
  segs.n = n;
  for (int i = 0; i < n; ++i) {
    const auto& w = ws[i];
    const auto& y = ys[i];
    const int rows = y.size(1);
    if (w.stride(1) != 1 || w.stride(0) % 16 || reinterpret_cast<uintptr_t>(w.data_ptr()) % 16) return false;
    if (w.size(1) < N + N / 16 || w.size(0) < rows || rows < 1 || y.size(0) != M || y.stride(1) != 1) return false;
    segs.s[i] = MvSeg{w.data_ptr<uint8_t>(), reinterpret_cast<__half*>(y.data_ptr<at::Half>()), w.stride(0), y.stride(0), rows};
  }
  int total = 0;
  for (int i = 0; i < n; ++i) total += segs.s[i].rows;
  if (N == 2048 && M >= 3 && total >= WIN_ROWS) {
    if (M <= 4) launch_win<2048, 4>(segs, x, M);
    else launch_win<2048, 8>(segs, x, M);
    return true;
  }
  auto run = [&](auto k) {
    constexpr int K = decltype(k)::value;
    if (M == 1) launch_small<K, 1>(segs, x, M);
    else if (M == 2) launch_small<K, 2>(segs, x, M);
    else if (M <= 4) launch_small<K, 4>(segs, x, M);
    else launch_small<K, 8>(segs, x, M);
  };
  switch (N) {
    case 256: run(std::integral_constant<int, 256>{}); return true;
    case 512: run(std::integral_constant<int, 512>{}); return true;
    case 1024: run(std::integral_constant<int, 1024>{}); return true;
    case 1056: run(std::integral_constant<int, 1056>{}); return true;  // Gemma 4 26B down_proj on one of two cards
    case 2048: run(std::integral_constant<int, 2048>{}); return true;
    case 2560: run(std::integral_constant<int, 2560>{}); return true;  // Gemma 4 E4B
    case 2816: run(std::integral_constant<int, 2816>{}); return true;  // Gemma 4 26B
    case 4096: run(std::integral_constant<int, 4096>{}); return true;
    // Few rows (the 96-row gates of Qwen3.8 27B): q8r_gemv's blocks of 16 rows would leave most SMs idle.
    // With many rows its blocks share x between rows, here each row reads it again.
    case 5120: if (M > 2 || total > 512) return false; run(std::integral_constant<int, 5120>{}); return true;
    case 6656: if (M > 2 || total > 512) return false; run(std::integral_constant<int, 6656>{}); return true;
    default: return false;
  }
}

bool q8r_mv(torch::Tensor w, torch::Tensor x, torch::Tensor y) { return q8r_mvg(x, {w}, {y}); }

void q8r_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor y) {
  const int M = x.size(0), N = x.size(1), rows = y.size(1);
  TORCH_CHECK(M <= 16 && M > 0, "q8r_gemv: 1 <= M <= 16");
  TORCH_CHECK(N % 32 == 0 && w.stride(0) % 16 == 0, "q8r_gemv: N % 32 == 0, 16-byte aligned rows");
  TORCH_CHECK(x.stride(1) == 1 && y.stride(1) == 1 && w.stride(1) == 1, "contiguous last dim");
  TORCH_CHECK(x.stride(0) % 2 == 0, "x row stride must be even (half2 loads)");
  if (M == 1) launch<1>(w, x, y, M, rows, N);
  else if (M == 2) launch<2>(w, x, y, M, rows, N);
  else if (M <= 4) launch<4>(w, x, y, M, rows, N);
  else if (M <= 8) launch<8>(w, x, y, M, rows, N);
  else launch<16>(w, x, y, M, rows, N);
}

// ---- 3 <= M <= 16 (lever 11): each weight decoded once, used for every row of x.
// int8 -> float without I2F (quarter rate on sm_60): byte u = q ^ 0x80 under exponent
// 0x4B is 2^23 + u, so q = that - (2^23 + 128) exactly (PRMT + FADD). x staged fp32, float4 chunks swizzled (i ^ (i >> 2 & 7))
// so the 8 lanes of a 128-bit phase (16 columns apart) hit distinct banks.
__device__ __forceinline__ int bmv_swz(int i) { return i ^ ((i >> 2) & 7); }
template <int K>
__device__ __forceinline__ float bmv_bf(uint32_t v) {
  return __int_as_float((int)__byte_perm(v, 0x4B000000u, 0x7440 | K)) - 8388736.f;
}

template <int MT, int R>
__global__ void __launch_bounds__(128)
q8r_bmv_kernel(const uint8_t* __restrict__ w, const __half* __restrict__ x,
               __half* __restrict__ y, int M, int rows, int N,
               long row_bytes, long stride_x, long stride_y) {
  constexpr int KC = MT > 4 ? 512 : 1024;  // <= 17 KB at MT <= 8: 3 blocks an SM
  __shared__ float4 xs[MT][KC / 4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row0 = blockIdx.x * (4 * R) + warp * R;
  float acc[R][MT];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
  const uint8_t* wrow[R];
#pragma unroll
  for (int r = 0; r < R; ++r) wrow[r] = w + (long)min(row0 + r, rows - 1) * row_bytes;
  for (int k0 = 0; k0 < N; k0 += KC) {
    const int kn = min(KC, N - k0);
    __syncthreads();
    for (int i = threadIdx.x; i < MT * (KC / 4); i += 128) {
      const int m = i / (KC / 4), c4 = i % (KC / 4);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (m < M && 4 * c4 < kn) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + (long)m * stride_x + k0 + 4 * c4);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(a.x, a.y, b.x, b.y);
      }
      xs[m][bmv_swz(c4)] = v;
    }
    __syncthreads();
    for (int c = lane * 16; c < kn; c += 512) {
      const int k = k0 + c;
      float f[R][16], dq[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(wrow[r] + k));
        dq[r] = __half2float(__ldg(reinterpret_cast<const __half*>(wrow[r] + N) + (k >> 5)));
        const uint32_t v[4] = {raw.x ^ 0x80808080u, raw.y ^ 0x80808080u, raw.z ^ 0x80808080u, raw.w ^ 0x80808080u};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          f[r][4 * j] = bmv_bf<0>(v[j]);
          f[r][4 * j + 1] = bmv_bf<1>(v[j]);
          f[r][4 * j + 2] = bmv_bf<2>(v[j]);
          f[r][4 * j + 3] = bmv_bf<3>(v[j]);
        }
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m >= M) break;
        float p[R];
#pragma unroll
        for (int r = 0; r < R; ++r) p[r] = 0.f;
#pragma unroll
        for (int j4 = 0; j4 < 4; ++j4) {
          const float4 xv = xs[m][bmv_swz((c >> 2) + j4)];
#pragma unroll
          for (int r = 0; r < R; ++r) {
            p[r] = fmaf(f[r][4 * j4], xv.x, p[r]);
            p[r] = fmaf(f[r][4 * j4 + 1], xv.y, p[r]);
            p[r] = fmaf(f[r][4 * j4 + 2], xv.z, p[r]);
            p[r] = fmaf(f[r][4 * j4 + 3], xv.w, p[r]);
          }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r][m] = fmaf(dq[r], p[r], acc[r][m]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      acc[r][m] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (row0 + r < rows)
#pragma unroll
        for (int m = 0; m < MT; ++m)
          if (m < M) y[(long)m * stride_y + row0 + r] = __float2half(acc[r][m]);
  }
}

template <int MT, int R>
static void launch_bmv(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& y, int M, int rows, int N) {
  dim3 grid((rows + 4 * R - 1) / (4 * R));
  q8r_bmv_kernel<MT, R><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      w.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(y.data_ptr<at::Half>()), M, rows, N, w.stride(0), x.stride(0), y.stride(0));
}

void q8r_bmv(torch::Tensor w, torch::Tensor x, torch::Tensor y) {
  const int M = x.size(0), N = x.size(1), rows = y.size(1);
  TORCH_CHECK(M <= 16 && M > 0 && N % 32 == 0 && w.stride(0) % 16 == 0, "q8r_bmv: 1 <= M <= 16, N % 32 == 0, 16-byte aligned rows");
  TORCH_CHECK(x.stride(1) == 1 && y.stride(1) == 1 && w.stride(1) == 1 && x.stride(0) % 4 == 0, "q8r_bmv: layout");
  if (M <= 4) launch_bmv<4, 4>(w, x, y, M, rows, N);
  else if (M <= 8) launch_bmv<8, 4>(w, x, y, M, rows, N);
  else launch_bmv<16, 2>(w, x, y, M, rows, N);  // slower than q8r_gemv<16>: gemv() keeps M > 8 there
}
"""

_CPP = (
    "void q8r_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor y);\n"
    "bool q8r_mv(torch::Tensor w, torch::Tensor x, torch::Tensor y);\n"
    "bool q8r_mvg(torch::Tensor x, std::vector<torch::Tensor> ws, std::vector<torch::Tensor> ys);\n"
    "void q8r_bmv(torch::Tensor w, torch::Tensor x, torch::Tensor y);"
)

_mod = None
_failed = False


def _load():
    global _mod, _failed
    if _mod is not None or _failed:
        return _mod
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        _mod = load_inline(
            name=f"sglang_pascal_q8r_gemv_v12_sm{major}{minor}",
            cpp_sources=_CPP,
            cuda_sources=_SRC,
            functions=["q8r_gemv", "q8r_mv", "q8r_mvg", "q8r_bmv"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as e:  # fall back to Triton
        _failed = True
        logger.warning("Pascal q8r CUDA GEMV unavailable, using Triton: %s", e)
    return _mod


_MV_ROWS = int(os.environ.get("SGLANG_PASCAL_Q8R_MV_ROWS", "16"))
_MV_SMALL = os.environ.get("SGLANG_PASCAL_Q8R_MV", "1") != "0"
# 3..16 rows: decode-once kernel (q8r_bmv); SGLANG_PASCAL_Q8R_BATCH=0 -> q8r_gemv
_BMV = os.environ.get("SGLANG_PASCAL_Q8R_BATCH", "1") != "0"


def gemv_multi(x: torch.Tensor, weights, rows):
    """[x @ W_i[:rows_i].T] for up to 4 Q8_0R weights sharing x (M <= 16), one launch for 8 rows; None if not applicable."""
    M = x.shape[0]
    if not (_MV_SMALL and 1 <= M <= _MV_ROWS and x.dtype == torch.float16 and 1 <= len(weights) <= 4):
        return None
    mod = _load()
    if mod is None:
        return None
    ys = [torch.empty((M, r), dtype=x.dtype, device=x.device) for r in rows]
    return ys if _mvg(mod, x, list(weights), ys) else None


def _mvg(mod, x: torch.Tensor, weights, ys) -> bool:
    """The products into ``ys``; 9-16 rows of x as two launches of at most 8."""
    if x.shape[0] <= 8:
        return mod.q8r_mvg(x, weights, ys)
    return all(
        mod.q8r_mvg(x[part], weights, [y[part] for y in ys])
        for part in (slice(0, 8), slice(8, None))
    )


def gemv(weight: torch.Tensor, x: torch.Tensor, rows: int):
    """Returns y or None when the CUDA kernel does not apply."""
    M, N = x.shape
    if M <= _MV_ROWS and _MV_SMALL and x.dtype == torch.float16:
        mod = _load()
        if mod is not None:
            y = torch.empty((M, rows), dtype=x.dtype, device=x.device)
            if _mvg(mod, x, [weight], [y]):
                return y
    if not (1 <= M <= 16) or N % 32 or weight.stride(0) % 16 or x.dtype != torch.float16 or x.stride(-1) != 1 or x.stride(0) % 2:
        return None
    mod = _load()
    if mod is None:
        return None
    y = torch.empty((M, rows), dtype=x.dtype, device=x.device)
    if _BMV and 3 <= M <= 8 and x.stride(0) % 4 == 0:
        mod.q8r_bmv(weight, x, y)
    else:
        mod.q8r_gemv(weight, x, y)
    return y
