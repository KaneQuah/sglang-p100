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
import os

import torch

logger = logging.getLogger(__name__)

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
  if (M < 1 || M > 2 || w.size(1) != N || y.size(1) != rows) return false;
  if (x.stride(1) != 1 || y.stride(1) != 1 || w.stride(1) != 1) return false;
  if (x.stride(0) % 8 || w.stride(0) % 8 || reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 ||
      reinterpret_cast<uintptr_t>(w.data_ptr()) % 16)
    return false;
  auto run = [&](auto k) {
    constexpr int K = decltype(k)::value;
    if (M == 1) hmv_launch<K, 1>(w, x, y, M, rows);
    else hmv_launch<K, 2>(w, x, y, M, rows);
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
  float e[NPL], sum = 0.f;
#pragma unroll
  for (int i = 0; i < NPL; ++i) {
    e[i] = __expf(v[i] - mx);
    sum += e[i];
  }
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
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    // winner's probability
    float p = 0.f;
#pragma unroll
    for (int i = 0; i < NPL; ++i)
      if (lane + 32 * i == bi) { p = e[i] / sum; v[i] = -INFINITY; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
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
"""

_CPP = """bool hmv(torch::Tensor w, torch::Tensor x, torch::Tensor y);
bool route_softmax_topk(torch::Tensor s, torch::Tensor wo, torch::Tensor io, int64_t K, bool renorm, double scale);"""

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
            name=f"sglang_pascal_small_v1_sm{major}{minor}",
            cpp_sources=_CPP,
            cuda_sources=_SRC,
            functions=["hmv", "route_softmax_topk"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as e:
        _failed = True
        logger.warning("Pascal small kernels unavailable: %s", e)
    return _mod


ENABLED = os.environ.get("SGLANG_PASCAL_SMALL", "1") != "0"


def hmv(x: torch.Tensor, w: torch.Tensor):
    """x [M<=2, K] @ w[R, K].T in fp16, or None."""
    if not ENABLED or x.dtype != torch.float16 or w.dtype != torch.float16 or x.dim() != 2 or x.shape[0] > 2:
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
