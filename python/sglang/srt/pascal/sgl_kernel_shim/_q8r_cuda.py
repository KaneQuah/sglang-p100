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
template <int K, int RB, int MT>
__global__ void __launch_bounds__(256) q8r_mv_small(const uint8_t* __restrict__ w, const __half* __restrict__ x,
                                                    __half* __restrict__ y, int M, int rows, long row_bytes,
                                                    long stride_x, long stride_y) {
  constexpr int CPR = K / 16;                 // 16-col chunks a row
  constexpr int TPR = CPR < 256 ? CPR : 256;  // threads a row
  constexpr int RPP = 256 / TPR;              // rows a pass
  constexpr int CPT = CPR / TPR;              // chunks a thread a row
  constexpr int PASSES = RB / RPP;
  static_assert(RB % RPP == 0, "RB");
  const int t = threadIdx.x;
  const int rl = t / TPR, ci = t % TPR;
  const int row0 = blockIdx.x * RB;
  // weight loads first
  uint4 qv[PASSES][CPT];
  uint32_t sv[PASSES][CPT];
#pragma unroll
  for (int p = 0; p < PASSES; ++p) {
    const int row = min(row0 + rl + RPP * p, rows - 1);
    const uint8_t* wr = w + (long)row * row_bytes;
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      const int col = (ci + c * TPR) * 16;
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
      const uint4 raw = m < M ? *reinterpret_cast<const uint4*>(x + m * stride_x + col) : make_uint4(0, 0, 0, 0);
      const uint4 raw2 = m < M ? *reinterpret_cast<const uint4*>(x + m * stride_x + col + 8) : make_uint4(0, 0, 0, 0);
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

template <int K, int MT>
static void launch_small(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& y, int M, int rows) {
  // rows a block: enough blocks to fill 56 SMs a few times over, at most 8 passes
  constexpr int TPR = (K / 16) < 256 ? (K / 16) : 256;
  constexpr int RPP = 256 / TPR;
  auto go = [&](auto rb) {
    constexpr int RB = decltype(rb)::value;
    dim3 grid((rows + RB - 1) / RB);
    q8r_mv_small<K, RB, MT><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        w.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), M, rows, w.stride(0), x.stride(0), y.stride(0));
  };
  const int blocks1 = (rows + RPP - 1) / RPP;
  if (blocks1 >= 8 * 224) go(std::integral_constant<int, RPP * 8>{});
  else if (blocks1 >= 4 * 224) go(std::integral_constant<int, RPP * 4>{});
  else if (blocks1 >= 2 * 224) go(std::integral_constant<int, RPP * 2>{});
  else go(std::integral_constant<int, RPP>{});
}

bool q8r_mv(torch::Tensor w, torch::Tensor x, torch::Tensor y) {
  const int M = x.size(0), N = x.size(1), rows = y.size(1);
  if (M < 1 || M > 2 || x.stride(1) != 1 || y.stride(1) != 1 || w.stride(1) != 1 || x.stride(0) % 8) return false;
  if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 || w.stride(0) % 16) return false;
  auto run = [&](auto k) {
    constexpr int K = decltype(k)::value;
    if (M == 1) launch_small<K, 1>(w, x, y, M, rows);
    else launch_small<K, 2>(w, x, y, M, rows);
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

void q8r_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor y) {
  const int M = x.size(0), N = x.size(1), rows = y.size(1);
  TORCH_CHECK(M <= 16 && M > 0, "q8r_gemv: 1 <= M <= 16");
  TORCH_CHECK(N % 512 == 0, "q8r_gemv: N % 512 == 0");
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
  TORCH_CHECK(M <= 16 && M > 0 && N % 512 == 0, "q8r_bmv: 1 <= M <= 16, N % 512 == 0");
  TORCH_CHECK(x.stride(1) == 1 && y.stride(1) == 1 && w.stride(1) == 1 && x.stride(0) % 4 == 0, "q8r_bmv: layout");
  if (M <= 4) launch_bmv<4, 4>(w, x, y, M, rows, N);
  else if (M <= 8) launch_bmv<8, 4>(w, x, y, M, rows, N);
  else launch_bmv<16, 2>(w, x, y, M, rows, N);  // slower than q8r_gemv<16>: gemv() keeps M > 8 there
}
"""

_CPP = (
    "void q8r_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor y);\n"
    "bool q8r_mv(torch::Tensor w, torch::Tensor x, torch::Tensor y);\n"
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
            name=f"sglang_pascal_q8r_gemv_v6_sm{major}{minor}",
            cpp_sources=_CPP,
            cuda_sources=_SRC,
            functions=["q8r_gemv", "q8r_mv", "q8r_bmv"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as e:  # fall back to Triton
        _failed = True
        logger.warning("Pascal q8r CUDA GEMV unavailable, using Triton: %s", e)
    return _mod


_MV_SMALL = os.environ.get("SGLANG_PASCAL_Q8R_MV", "1") != "0"
# 3..16 rows: decode-once kernel (q8r_bmv); SGLANG_PASCAL_Q8R_BATCH=0 -> q8r_gemv
_BMV = os.environ.get("SGLANG_PASCAL_Q8R_BATCH", "1") != "0"


def gemv(weight: torch.Tensor, x: torch.Tensor, rows: int):
    """Returns y or None when the CUDA kernel does not apply."""
    M, N = x.shape
    if M <= 2 and _MV_SMALL and x.dtype == torch.float16:
        mod = _load()
        if mod is not None:
            y = torch.empty((M, rows), dtype=x.dtype, device=x.device)
            if mod.q8r_mv(weight, x, y):
                return y
    if not (1 <= M <= 16) or N % 512 or x.dtype != torch.float16 or x.stride(-1) != 1 or x.stride(0) % 2:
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
