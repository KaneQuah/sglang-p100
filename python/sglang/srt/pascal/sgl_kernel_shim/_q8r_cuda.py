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
"""

_CPP = "void q8r_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor y);"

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
            name=f"sglang_pascal_q8r_gemv_v3_sm{major}{minor}",
            cpp_sources=_CPP,
            cuda_sources=_SRC,
            functions=["q8r_gemv"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as e:  # fall back to Triton
        _failed = True
        logger.warning("Pascal q8r CUDA GEMV unavailable, using Triton: %s", e)
    return _mod


def gemv(weight: torch.Tensor, x: torch.Tensor, rows: int):
    """Returns y or None when the CUDA kernel does not apply."""
    M, N = x.shape
    if not (1 <= M <= 16) or N % 512 or x.dtype != torch.float16 or x.stride(-1) != 1 or x.stride(0) % 2:
        return None
    mod = _load()
    if mod is None:
        return None
    y = torch.empty((M, rows), dtype=x.dtype, device=x.device)
    mod.q8r_gemv(weight, x, y)
    return y
