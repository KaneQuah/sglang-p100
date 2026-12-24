"""Small decode kernels for Pascal (sm_60), compiled on first use.

hmv: fp16 mat-vec for 1-2 rows (router logits, indexer / PLE projections).
    cuBLAS gemv on sm_60 reads these 0.5-32 MB fp16 weights at 60-350 GB/s
    with one or two blocks for the small ones; here a thread owns 16 columns
    of RB rows, its x slice stays in registers and every weight load is in
    flight before the first FMA.
route_softmax_topk: softmax router top-k, one warp per token (the Triton
    kernel takes ~20 us for 256 experts on P100). Same contract as
    ``_router_triton_kernel`` for softmax scoring without bias, groups,
    padding or fused shared experts: lowest expert id wins ties, outputs in
    selection order.
"""

from __future__ import annotations

import logging
import math
import os

import torch

from sglang.srt.pascal import has_tensor_cores

logger = logging.getLogger(__name__)
# Rows up to which hmv beats cuBLAS. sm_75: cuBLAS runs on tensor cores and wins from 3 rows on
# (12288 x 4096, 1 / 2 / 4 / 8 rows: hmv 301 / 335 / 390 / 592 us, cuBLAS 315 / 329 / 330 / 332).
HMV_ROWS = 2 if has_tensor_cores() else 8

_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

template <int K, int RB, int MT>
__global__ void __launch_bounds__(256) hmv_kernel(const __half* __restrict__ w, const __half* __restrict__ x,
                                                  __half* __restrict__ y, int M, int rows, long stride_w,
                                                  long stride_x, long stride_y) {
  constexpr int CPR = K / 16;
  constexpr int TPR = CPR < 256 ? CPR : 256;
  constexpr int RPP = 256 / TPR;
  constexpr int CPT = CPR / TPR;
  constexpr int PASSES = RB / RPP;
  const int t = threadIdx.x;
  const int rl = t / TPR, ci = t % TPR;
  const int row0 = blockIdx.x * RB;
  uint4 wv[PASSES][CPT][2];
#pragma unroll
  for (int p = 0; p < PASSES; ++p) {
    const int row = min(row0 + rl + RPP * p, rows - 1);
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      const uint4* src = reinterpret_cast<const uint4*>(w + (long)row * stride_w + (ci + c * TPR) * 16);
      wv[p][c][0] = __ldcg(src);
      wv[p][c][1] = __ldcg(src + 1);
    }
  }
  float xv[MT][CPT][16];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      const int col = (ci + c * TPR) * 16;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint4 raw = m < M ? *reinterpret_cast<const uint4*>(x + m * stride_x + col + 8 * hh) : make_uint4(0, 0, 0, 0);
        const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&rw[i]));
          xv[m][c][8 * hh + 2 * i] = f.x;
          xv[m][c][8 * hh + 2 * i + 1] = f.y;
        }
      }
    }
  float acc[PASSES][MT];
#pragma unroll
  for (int p = 0; p < PASSES; ++p) {
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[p][m] = 0.f;
#pragma unroll
    for (int c = 0; c < CPT; ++c)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t ww[4] = {wv[p][c][hh].x, wv[p][c][hh].y, wv[p][c][hh].z, wv[p][c][hh].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ww[i]));
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            acc[p][m] = fmaf(f.x, xv[m][c][8 * hh + 2 * i], acc[p][m]);
            acc[p][m] = fmaf(f.y, xv[m][c][8 * hh + 2 * i + 1], acc[p][m]);
          }
        }
      }
  }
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
    __shared__ float red[8][PASSES * MT];
    constexpr int WPR = TPR / 32;
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0)
#pragma unroll
      for (int p = 0; p < PASSES; ++p)
#pragma unroll
        for (int m = 0; m < MT; ++m) red[warp][p * MT + m] = acc[p][m];
    __syncthreads();
    if (t < RPP * PASSES * MT) {
      const int rr = t / MT, m = t % MT;
      const int p = rr / RPP, r = rr % RPP;
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < WPR; ++i) v += red[r * WPR + i][p * MT + m];
      const int row = row0 + r + RPP * p;
      if (row < rows && m < M) y[m * stride_y + row] = __float2half(v);
    }
  }
}

template <int K, int MT>
static void hmv_launch(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& y, int M, int rows) {
  constexpr int TPR = (K / 16) < 256 ? (K / 16) : 256;
  constexpr int RPP = 256 / TPR;
  auto go = [&](auto rb) {
    constexpr int RB = decltype(rb)::value;
    hmv_kernel<K, RB, MT><<<(rows + RB - 1) / RB, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(w.data_ptr<at::Half>()), reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), M, rows, w.stride(0), x.stride(0), y.stride(0));
  };
  const int blocks1 = (rows + RPP - 1) / RPP;
  if (blocks1 >= 4 * 224) go(std::integral_constant<int, RPP * 4>{});
  else if (blocks1 >= 2 * 224) go(std::integral_constant<int, RPP * 2>{});
  else go(std::integral_constant<int, RPP>{});
}

bool hmv(torch::Tensor w, torch::Tensor x, torch::Tensor y) {
  const int M = x.size(0), N = x.size(1), rows = w.size(0);
  if (M < 1 || M > 8 || w.size(1) != N || y.size(1) != rows) return false;
  if (x.stride(1) != 1 || y.stride(1) != 1 || w.stride(1) != 1) return false;
  if (x.stride(0) % 8 || w.stride(0) % 8 || reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 ||
      reinterpret_cast<uintptr_t>(w.data_ptr()) % 16)
    return false;
  auto run = [&](auto k) {
    constexpr int K = decltype(k)::value;
    if (M == 1) hmv_launch<K, 1>(w, x, y, M, rows);
    else if (M == 2) hmv_launch<K, 2>(w, x, y, M, rows);
    else if (M <= 4) hmv_launch<K, 4>(w, x, y, M, rows);
    else hmv_launch<K, 8>(w, x, y, M, rows);
  };
  switch (N) {
    case 256: run(std::integral_constant<int, 256>{}); return true;
    case 512: run(std::integral_constant<int, 512>{}); return true;
    case 1024: run(std::integral_constant<int, 1024>{}); return true;
    case 2048: run(std::integral_constant<int, 2048>{}); return true;
    case 4096: run(std::integral_constant<int, 4096>{}); return true;
    default: return false;
  }
}

__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f(float v) { return v; }

// one warp a token; NPL logits a lane (lane l holds experts l + 32 i)
template <typename T, int NPL>
__global__ void route_kernel(const T* __restrict__ s, long stride_s, int M, int K, bool renorm, float scale,
                             float* __restrict__ wo, int32_t* __restrict__ io) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= M) return;
  float v[NPL];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < NPL; ++i) {
    float a = to_f(s[warp * stride_s + lane + 32 * i]);
    if (a != a) a = -1e30f;
    v[i] = a;
    mx = fmaxf(mx, a);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < NPL; ++i) sum += __expf(v[i] - mx);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  float selw = 0.f, tot = 0.f;
  int seli = 0;
  for (int k = 0; k < K; ++k) {
    // lane best: highest value, lowest id on ties (ids grow with i)
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < NPL; ++i)
      if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
    float top = bv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    const unsigned at = __ballot_sync(0xffffffffu, bv == top);
    if (at & (at - 1)) {  // several lanes hold it: the lowest id
      if (bv != top) bi = 0x7fffffff;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) bi = min(bi, __shfl_xor_sync(0xffffffffu, bi, o));
    } else {
      bi = __shfl_sync(0xffffffffu, bi, __ffs(at) - 1);
    }
#pragma unroll
    for (int i = 0; i < NPL; ++i)
      if (lane + 32 * i == bi) v[i] = -INFINITY;
    const float p = __expf(top - mx) / sum;
    tot += p;
    if (lane == k) { selw = p; seli = bi; }
  }
  if (lane < K) {
    float wgt = selw;
    if (renorm) wgt = wgt / (tot > 0.f ? tot : 1.f);
    wo[warp * K + lane] = wgt * scale;
    io[warp * K + lane] = seli;
  }
}

bool route_softmax_topk(torch::Tensor s, torch::Tensor wo, torch::Tensor io, int64_t K, bool renorm, double scale) {
  const int M = s.size(0), N = s.size(1);
  if (s.stride(1) != 1 || K < 1 || K > 32 || N % 32 || N > 512 || N / 32 < 1) return false;
  if (M == 0) return true;
  const int threads = 128, blocks = (M * 32 + threads - 1) / threads;
  auto st = at::cuda::getCurrentCUDAStream();
#define RK(T, NPL) route_kernel<T, NPL><<<blocks, threads, 0, st>>>(reinterpret_cast<const T*>(s.data_ptr()), s.stride(0), M, (int)K, renorm, (float)scale, wo.data_ptr<float>(), io.data_ptr<int32_t>())
  const int npl = N / 32;
  if (s.scalar_type() == at::kHalf) {
    if (npl == 8) RK(__half, 8); else if (npl == 4) RK(__half, 4); else if (npl == 16) RK(__half, 16); else return false;
  } else if (s.scalar_type() == at::kFloat) {
    if (npl == 8) RK(float, 8); else if (npl == 4) RK(float, 4); else if (npl == 16) RK(float, 16); else return false;
  } else return false;
#undef RK
  return true;
}
// QSA indexer decode scores: out[r, n] = scale * sum_h relu(q[r, h] . k[n]) for
// compressed key n < len[r] (keys paged: page_table[r, n / PS], slot n % PS).
// Rows with len <= min_scored are skipped and nothing past len is written (the
// top-k selects every block of such rows and never reads past len). One thread
// per key; q staged in shared memory as fp32. D = 128.
template <int H, typename L>
__global__ void __launch_bounds__(128) qsa_dec_kernel(const __half* __restrict__ q, long qs0, long qs1,
    const __half* __restrict__ kc, long ks0, long ks1, const int* __restrict__ pt, long pts0,
    const L* __restrict__ lens, float* __restrict__ out, long ldo, int PS, int min_scored, float scale) {
  constexpr int D = 128;
  const int r = blockIdx.y;
  const int len = (int)lens[r];
  if (len <= min_scored) return;
  const int n0 = blockIdx.x * 128;
  if (n0 >= len) return;
  __shared__ __align__(16) float qsm[H * D];
  for (int i = threadIdx.x; i < H * D; i += 128)
    qsm[i] = __half2float(q[r * qs0 + (i / D) * qs1 + i % D]);
  __syncthreads();
  const int n = n0 + threadIdx.x;
  if (n >= len) return;
  const int page = pt[r * pts0 + n / PS];
  const uint4* k = reinterpret_cast<const uint4*>(kc + page * ks0 + (long)(n % PS) * ks1);
  float part[H];
#pragma unroll
  for (int h = 0; h < H; ++h) part[h] = 0.f;
#pragma unroll 4
  for (int c = 0; c < D / 8; ++c) {
    const uint4 u = __ldg(k + c);
    const __half2* hp = reinterpret_cast<const __half2*>(&u);
    float kf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 t = __half22float2(hp[i]);
      kf[2 * i] = t.x;
      kf[2 * i + 1] = t.y;
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float4 a = *reinterpret_cast<const float4*>(qsm + h * D + 8 * c);
      const float4 b = *reinterpret_cast<const float4*>(qsm + h * D + 8 * c + 4);
      float t = part[h];
      t = fmaf(a.x, kf[0], t); t = fmaf(a.y, kf[1], t); t = fmaf(a.z, kf[2], t); t = fmaf(a.w, kf[3], t);
      t = fmaf(b.x, kf[4], t); t = fmaf(b.y, kf[5], t); t = fmaf(b.z, kf[6], t); t = fmaf(b.w, kf[7], t);
      part[h] = t;
    }
  }
  float acc = 0.f;
#pragma unroll
  for (int h = 0; h < H; ++h) acc += fmaxf(part[h], 0.f);
  out[r * ldo + n] = acc * scale;
}

bool qsa_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor pt, torch::Tensor lens, torch::Tensor out,
                int64_t min_scored, double scale) {
  // q [R, H, 128] fp16; kc [pages, PS, 1, 128] fp16; pt [R, MP] int32; lens [R]; out [R, >= MP * PS] fp32
  if (q.scalar_type() != at::kHalf || kc.scalar_type() != at::kHalf || pt.scalar_type() != at::kInt) return false;
  if (q.dim() != 3 || q.size(2) != 128 || q.stride(2) != 1 || kc.dim() != 4 || kc.size(3) != 128 || kc.stride(3) != 1)
    return false;
  if (kc.stride(1) % 8 || kc.stride(0) % 8 || pt.stride(1) != 1 || out.stride(1) != 1) return false;
  const int R = q.size(0), H = q.size(1), PS = kc.size(1), MP = pt.size(1);
  if (R == 0 || MP == 0) return true;
  if (out.size(1) < (long)MP * PS) return false;
  const dim3 grid((MP * PS + 127) / 128, R);
  auto st = at::cuda::getCurrentCUDAStream();
#define QD(HH, LT) qsa_dec_kernel<HH, LT><<<grid, 128, 0, st>>>(reinterpret_cast<const __half*>(q.data_ptr()), q.stride(0), q.stride(1), \
    reinterpret_cast<const __half*>(kc.data_ptr()), kc.stride(0), kc.stride(1), pt.data_ptr<int>(), pt.stride(0), \
    lens.data_ptr<LT>(), out.data_ptr<float>(), out.stride(0), PS, (int)min_scored, (float)scale)
  if (lens.scalar_type() == at::kLong) {
    if (H == 4) QD(4, int64_t); else if (H == 8) QD(8, int64_t); else return false;
  } else if (lens.scalar_type() == at::kInt) {
    if (H == 4) QD(4, int); else if (H == 8) QD(8, int); else return false;
  } else return false;
#undef QD
  return true;
}
// Sparse-attention decode over packed K/V (flash decoding). Row r attends to
// keys cu_k[r] .. cu_k[r] + n[r] - 1 of k/v [*, 1, D]; q [R, H, D] (H query heads
// share the one KV head). Grid (splits, R): a CTA takes kChunk keys, writes its
// (max, sum, unnormalized acc) per head; the last CTA of a row (ticket) merges.
template <int H, int D, int kChunk, int kMaxSplits = 128>
__global__ void __launch_bounds__(256) sdec_kernel(const __half* __restrict__ q, long qs0, const __half* __restrict__ k,
    const __half* __restrict__ v, long ks0, long vs0, const int* __restrict__ cu_k, const int* __restrict__ nk,
    float* __restrict__ part, float* __restrict__ ml, unsigned* __restrict__ tickets, __half* __restrict__ out, long os0,
    float scale_log2) {
  const int r = blockIdx.y, s = blockIdx.x, S = gridDim.x;
  const int n = nk[r];
  const int splits = (n + kChunk - 1) / kChunk;
  if (s >= splits) return;
  const int t0 = s * kChunk, cnt = min(kChunk, n - t0);
  const long base = (long)cu_k[r] + t0;
  __shared__ __align__(16) float qsm[H * D];
  __shared__ float sc[H][kChunk];
  __shared__ bool last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  static_assert(D == 256 && H == 8 && kChunk % 8 == 0, "one thread per V dim, one warp per head");
  // issue every K and V load first: warp w scores keys w, w + 8, ...; thread tid
  // owns V dim tid of all keys
  constexpr int KPW = kChunk / 8;
  uint4 kraw[KPW];
#pragma unroll
  for (int c = 0; c < KPW; ++c) {
    const int t = warp + 8 * c;
    kraw[c] = t < cnt ? __ldg(reinterpret_cast<const uint4*>(k + (base + t) * ks0) + lane) : make_uint4(0, 0, 0, 0);
  }
  __half vraw[kChunk];
#pragma unroll
  for (int t = 0; t < kChunk; ++t) vraw[t] = t < cnt ? v[(base + t) * vs0 + tid] : __float2half(0.f);
  for (int i = tid; i < H * D; i += 256) qsm[i] = __half2float(q[r * qs0 + i]) * scale_log2;
  __syncthreads();
  // all (key, head) partial dots first, then one interleaved butterfly
  float a[KPW][H];
#pragma unroll
  for (int c = 0; c < KPW; ++c) {
    const __half2* hp = reinterpret_cast<const __half2*>(&kraw[c]);
    float kf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(hp[i]);
      kf[2 * i] = f.x; kf[2 * i + 1] = f.y;
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float4 qa = *reinterpret_cast<const float4*>(qsm + h * D + lane * 8);
      const float4 qb = *reinterpret_cast<const float4*>(qsm + h * D + lane * 8 + 4);
      float x = qa.x * kf[0];
      x = fmaf(qa.y, kf[1], x); x = fmaf(qa.z, kf[2], x); x = fmaf(qa.w, kf[3], x);
      x = fmaf(qb.x, kf[4], x); x = fmaf(qb.y, kf[5], x); x = fmaf(qb.z, kf[6], x); x = fmaf(qb.w, kf[7], x);
      a[c][h] = x;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int c = 0; c < KPW; ++c)
#pragma unroll
      for (int h = 0; h < H; ++h) a[c][h] += __shfl_xor_sync(0xffffffffu, a[c][h], o);
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < KPW; ++c) {
      const int t = warp + 8 * c;
#pragma unroll
      for (int h = 0; h < H; ++h) sc[h][t] = t < cnt ? a[c][h] : -INFINITY;
    }
  }
  __syncthreads();
  // per-head max and exp (base 2): warp h handles head h (H == 8)
  for (int h = warp; h < H; h += 8) {
    float m = -INFINITY;
    for (int t = lane; t < kChunk; t += 32) m = fmaxf(m, sc[h][t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.f;
    for (int t = lane; t < kChunk; t += 32) {
      const float p = t < cnt ? exp2f(sc[h][t] - m) : 0.f;
      sc[h][t] = p;
      l += p;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane == 0) {
      ml[(((long)r * S + s) * H + h) * 2] = m;
      ml[(((long)r * S + s) * H + h) * 2 + 1] = l;
    }
  }
  __syncthreads();
  // P V: thread tid owns V dim tid
  {
    float acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h) acc[h] = 0.f;
#pragma unroll
    for (int t = 0; t < kChunk; ++t) {
      const float vv = __half2float(vraw[t]);
#pragma unroll
      for (int h = 0; h < H; ++h) acc[h] = fmaf(sc[h][t], vv, acc[h]);
    }
    if (splits == 1) {  // whole row in this CTA: normalize and write
#pragma unroll
      for (int h = 0; h < H; ++h) {
        float l = 0.f;
        for (int t = 0; t < kChunk; ++t) l += sc[h][t];
        out[r * os0 + h * D + tid] = __float2half(acc[h] / l);
      }
      return;
    }
#pragma unroll
    for (int h = 0; h < H; ++h) part[(((long)r * S + s) * H + h) * D + tid] = acc[h];
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&tickets[r], 1u) == (unsigned)splits - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  // merge: normalized split weights per head (warp h, lanes over splits), then
  // each thread sums its outputs' partials with independent loads
  __shared__ float wsm[H][kMaxSplits];
  for (int h = warp; h < H; h += 8) {
    float m[kMaxSplits / 32], M = -INFINITY;
#pragma unroll
    for (int c = 0; c < kMaxSplits / 32; ++c) {
      const int j = lane + 32 * c;
      m[c] = j < splits ? __ldcg(ml + (((long)r * S + j) * H + h) * 2) : -INFINITY;
      M = fmaxf(M, m[c]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    float den = 0.f, w[kMaxSplits / 32];
#pragma unroll
    for (int c = 0; c < kMaxSplits / 32; ++c) {
      const int j = lane + 32 * c;
      w[c] = j < splits ? exp2f(m[c] - M) : 0.f;
      den = fmaf(w[c], j < splits ? __ldcg(ml + (((long)r * S + j) * H + h) * 2 + 1) : 0.f, den);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
    const float inv = den > 0.f ? 1.f / den : 0.f;
#pragma unroll
    for (int c = 0; c < kMaxSplits / 32; ++c) wsm[h][lane + 32 * c] = w[c] * inv;
  }
  __syncthreads();
  {
    float num[H];
#pragma unroll
    for (int h = 0; h < H; ++h) num[h] = 0.f;
    const float* pp = part + (long)r * S * H * D + tid;
#pragma unroll 4
    for (int j = 0; j < splits; ++j) {
#pragma unroll
      for (int h = 0; h < H; ++h) num[h] = fmaf(wsm[h][j], __ldcg(pp + ((long)j * H + h) * D), num[h]);
    }
#pragma unroll
    for (int h = 0; h < H; ++h) out[r * os0 + h * D + tid] = __float2half(num[h]);
  }
  if (tid == 0) tickets[r] = 0;
}

bool sparse_decode(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor cu_k, torch::Tensor nk,
                   torch::Tensor part, torch::Tensor ml, torch::Tensor tickets, torch::Tensor out, double scale) {
  // q [R, 8, 256] fp16 (contiguous rows); k, v [*, 1, 256] fp16; cu_k, nk int32 [>= R]
  if (q.scalar_type() != at::kHalf || k.scalar_type() != at::kHalf || v.scalar_type() != at::kHalf) return false;
  if (q.dim() != 3 || q.size(1) != 8 || q.size(2) != 256 || q.stride(2) != 1 || q.stride(1) != 256) return false;
  if (k.dim() != 3 || k.size(1) != 1 || k.size(2) != 256 || k.stride(2) != 1 || v.stride(2) != 1) return false;
  if (cu_k.scalar_type() != at::kInt || nk.scalar_type() != at::kInt) return false;
  if (out.stride(2) != 1 || out.stride(1) != 256) return false;
  const int R = q.size(0), S = part.size(1);
  if (R == 0) return true;
  if (S > 128) return false;
  auto st = at::cuda::getCurrentCUDAStream();
  sdec_kernel<8, 256, 32><<<dim3(S, R), 256, 0, st>>>(reinterpret_cast<const __half*>(q.data_ptr()), q.stride(0),
      reinterpret_cast<const __half*>(k.data_ptr()), reinterpret_cast<const __half*>(v.data_ptr()), k.stride(0), v.stride(0),
      cu_k.data_ptr<int>(), nk.data_ptr<int>(), part.data_ptr<float>(), ml.data_ptr<float>(),
      reinterpret_cast<unsigned*>(tickets.data_ptr<int>()), reinterpret_cast<__half*>(out.data_ptr()), out.stride(0),
      (float)scale);
  return true;
}
"""

_CPP = """bool hmv(torch::Tensor w, torch::Tensor x, torch::Tensor y);
bool route_softmax_topk(torch::Tensor s, torch::Tensor wo, torch::Tensor io, int64_t K, bool renorm, double scale);
bool qsa_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor pt, torch::Tensor lens, torch::Tensor out, int64_t min_scored, double scale);
bool sparse_decode(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor cu_k, torch::Tensor nk, torch::Tensor part, torch::Tensor ml, torch::Tensor tickets, torch::Tensor out, double scale);"""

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
            name=f"sglang_pascal_small_v9_sm{major}{minor}",
            cpp_sources=_CPP,
            cuda_sources=_SRC,
            functions=["hmv", "route_softmax_topk", "qsa_decode", "sparse_decode"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as e:
        _failed = True
        logger.warning("Pascal small kernels unavailable: %s", e)
    return _mod


ENABLED = os.environ.get("SGLANG_PASCAL_SMALL", "1") != "0"


def hmv(x: torch.Tensor, w: torch.Tensor):
    """x [M<=8, K] @ w[R, K].T in fp16, or None."""
    if not ENABLED or x.dtype != torch.float16 or w.dtype != torch.float16 or x.dim() != 2 or x.shape[0] > HMV_ROWS:
        return None
    mod = _load()
    if mod is None:
        return None
    y = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    return y if mod.hmv(w, x, y) else None


def route_softmax_topk(scores: torch.Tensor, topk: int, renormalize: bool, scale: float):
    if not ENABLED:
        return None
    mod = _load()
    if mod is None:
        return None
    M = scores.shape[0]
    w = torch.empty((M, topk), dtype=torch.float32, device=scores.device)
    i = torch.empty((M, topk), dtype=torch.int32, device=scores.device)
    return (w, i) if mod.route_softmax_topk(scores, w, i, topk, renormalize, scale) else None


def qsa_mqa_decode(q, k_cache, page_table, context_lens, max_model_len, score_scale=None, min_scored_len=0):
    """QSA indexer decode scores [R, max_model_len] fp32, or None if unsupported.
    Same contract as ``tilelang_qsa_mqa_decode`` (min_scored_len > 0: rows at or
    below it unscored, nothing past a row's length written)."""
    if not ENABLED:
        return None
    m = _load()
    if m is None:
        return None
    total = page_table.shape[1] * k_cache.shape[1]
    if total > max_model_len:
        return None
    R = q.shape[0]
    if min_scored_len > 0:
        out = torch.empty((R, max_model_len), dtype=torch.float32, device=q.device)
    else:
        out = torch.full((R, max_model_len), -float("inf"), dtype=torch.float32, device=q.device)
    scale = score_scale if score_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    if not m.qsa_decode(q, k_cache, page_table, context_lens, out, int(min_scored_len), float(scale)):
        return None
    return out


_SDEC_CHUNK = 32
_sdec_tickets: dict = {}


def sparse_decode(q, k, v, cu_k, n_valid, scale, max_keys):
    """Sparse-attention decode over packed K/V: row r attends keys
    cu_k[r] .. cu_k[r] + n_valid[r] - 1. q [R, 8 * G, 256] fp16, k/v [*, G, 256]:
    one launch per KV head G (two cards: 1 each; one card: 2).
    Split-K, 32 keys per CTA. Returns q's shape or None if unsupported."""
    if not ENABLED:
        return None
    m = _load()
    if m is None:
        return None
    if q.dim() == 3 and k.dim() == 3 and q.shape[2] == 256:
        from sglang.srt.pascal.q8heads import by8, needs_split

        if needs_split(q.shape[1], k.shape[1]):
            return by8(lambda p: sparse_decode(p, k, v, cu_k, n_valid, scale, max_keys), q, k.shape[1])
    R = q.shape[0]
    dev = q.device
    S = max(1, (max_keys + _SDEC_CHUNK - 1) // _SDEC_CHUNK)
    t = _sdec_tickets.get(dev)
    if t is None or t.numel() < R:
        t = _sdec_tickets[dev] = torch.zeros(max(R, 256), dtype=torch.int32, device=dev)
    part = torch.empty((R, S, 8, 256), dtype=torch.float32, device=dev)
    ml = torch.empty((R, S, 8, 2), dtype=torch.float32, device=dev)
    out = torch.empty_like(q)
    if cu_k.dtype != torch.int32:
        cu_k = cu_k.to(torch.int32)
    if n_valid.dtype != torch.int32:
        n_valid = n_valid.to(torch.int32)
    if q.dim() != 3 or k.dim() != 3 or q.shape[1] != 8 * k.shape[1]:
        return None
    for g in range(k.shape[1]):
        h = slice(8 * g, 8 * g + 8)
        if not m.sparse_decode(
            q[:, h], k[:, g : g + 1], v[:, g : g + 1], cu_k, n_valid, part, ml, t, out[:, h],
            float(scale) * 1.4426950408889634,
        ):
            return None
    return out
