"""QSA block selection for prompts on tensor cores (Turing), compiled on first use.

Each prompt row scores every compressed key of its request (one per 4 tokens), ``sum over 4 heads of relu(q . k)``, and
keeps the 512 best. In plain torch (fp32 gemm, relu, masks, torch.topk, sort) this grew with the context until it was the
largest part of a long prompt: Qwen4 on two T10s, 4,096-token chunk, 154 ms at 16k and about 1,100 of 2,684 ms at 128k.

``qss_score``: m16n8k8 fp16 products with fp32 sums, so the scores are as exact as the fp32 gemm's. A block takes 8 rows and
2,048 keys, a warp 16 keys at a time against the 32 queries it keeps in registers. Blocks of the same keys run together, so
most key reads hit the L2 cache. ``qss_topk``: exact, one row a block. Three counting passes over the bits of the scores find
the 512th largest, one more writes the indices in ascending order. Of equal scores (0.0 when all heads are negative) the
lower index wins, so the selection does not change from run to run.

``SGLANG_PASCAL_QSA_SELECT=0`` keeps the torch operators.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.pascal import has_tensor_cores

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_PASCAL_QSA_SELECT", "1") != "0"
BUDGET = 32 << 20  # bytes of scores held at a time (a long prompt leaves about 300 MB free)
HEADS, DIM, TOPK = 4, 128, 512

_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

constexpr int GR = 8, SEG = 2048, D = 128, H = 4, K = 512;

__device__ __forceinline__ void mma(float (&c)[4], unsigned a0, unsigned a1, unsigned b) {
#if __CUDA_ARCH__ >= 750
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}
__device__ __forceinline__ unsigned w4(const uint4& u, int i) { return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w; }

// out[r, j] = sum_h relu(q[r, h] . k[starts[r] + j]) for j < ends[r] - starts[r]; the rest of a row is not written.
// A dot product may take its dims in any order: lane (g, t) holds dims 32 t .. + 31 of keys g and g + 8 and of query g.
__global__ void __launch_bounds__(128, 3) qss_score(const uint4* __restrict__ q, const uint4* __restrict__ k,
    const int* __restrict__ starts, const int* __restrict__ ends, int R, int width, float* __restrict__ out) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, a = blockIdx.x * GR;
  constexpr int NU = D / 8;  // uint4 a vector
  int S[GR], N[GR], top = 0;
#pragma unroll
  for (int i = 0; i < GR; ++i) {
    S[i] = a + i < R ? __ldg(starts + a + i) : -1;
    N[i] = a + i < R ? min(__ldg(ends + a + i) - S[i], width) : 0;
    top = max(top, N[i]);
  }
  const int j0 = blockIdx.y * SEG;
  if (j0 >= top) return;
  uint4 qr[4][4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int row = min(a + 2 * s + (g >> 2), R - 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[s][i] = __ldg(q + ((long)row * H + (g & 3)) * NU + 4 * t + i);
  }
  int cur = -1;
  while (true) {  // rows of several requests in the block: one pass a request, over its own keys
    int next = 0x7fffffff, n = 0;
#pragma unroll
    for (int i = 0; i < GR; ++i)
      if (S[i] > cur && N[i] > j0) next = min(next, S[i]);
    if (next == 0x7fffffff) break;
    cur = next;
#pragma unroll
    for (int i = 0; i < GR; ++i)
      if (S[i] == cur) n = max(n, N[i]);
    const int j1 = min(j0 + SEG, n);
    struct Pair { uint4 a[4], b[4]; } raw;
    auto load = [&](int j, Pair& r) {
      const uint4* pa = k + (long)(cur + min(j + g, n - 1)) * NU + 4 * t;
      const uint4* pb = k + (long)(cur + min(j + g + 8, n - 1)) * NU + 4 * t;
#pragma unroll
      for (int i = 0; i < 4; ++i) r.a[i] = __ldg(pa + i), r.b[i] = __ldg(pb + i);
    };
    load(j0 + 16 * warp, raw);
    for (int j = j0 + 16 * warp; j < j1; j += 64) {
      const Pair c = raw;
      load(j + 64, raw);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float f[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 16; ++i) mma(f, w4(c.a[i >> 2], i & 3), w4(c.b[i >> 2], i & 3), w4(qr[s][i >> 2], i & 3));
        // t even: heads 0, 1 of a row, t odd: heads 2, 3; the even lane ends with key g, the odd one with key g + 8
        const float u = fmaxf(f[0], 0.f) + fmaxf(f[1], 0.f), v = fmaxf(f[2], 0.f) + fmaxf(f[3], 0.f);
        const bool odd = t & 1;
        const float x = (odd ? v : u) + __shfl_xor_sync(0xffffffffu, odd ? u : v, 1);
        const int i = 2 * s + (t >> 1), col = j + g + (odd ? 8 : 0);
        const int si = t >> 1 ? S[2 * s + 1] : S[2 * s], ni = t >> 1 ? N[2 * s + 1] : N[2 * s];
        if (si == cur && col < ni) out[(long)(a + i) * width + col] = x;
      }
    }
  }
}

// the 512 largest of each row, ascending, -1 after the last; ties go to the lower index
__global__ void __launch_bounds__(256, 4) qss_topk(const unsigned* __restrict__ sc, const int* __restrict__ starts,
    const int* __restrict__ ends, int width, int* __restrict__ out) {
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = max(0, min(__ldg(ends + row) - __ldg(starts + row), width));
  int* o = out + (long)row * K;
  if (n <= K) {
    for (int i = tid; i < K; i += 256) o[i] = i < n ? i : -1;
    return;
  }
  const unsigned* p = sc + (long)row * width;
  __shared__ unsigned hist[2048], part[256], res[2];
  __shared__ unsigned W[32][2];
  // scores are >= 0, so their bits order like integers; below 2^20 they are subnormal and count as 0
  auto key = [&](int i) { const unsigned x = __ldg(p + i) & 0x7fffffffu; return x < (1u << 20) ? 0u : x; };
  unsigned prefix = 0, need = K;
  for (int lev = 0; lev < 3; ++lev) {
    const int sh = lev == 0 ? 20 : lev == 1 ? 10 : 0, nb = lev == 0 ? 2048 : 1024;
    for (int i = tid; i < nb; i += 256) hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) {
      unsigned x[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) x[u] = i + 256 * u < n ? key(i + 256 * u) : 0u;
#pragma unroll
      for (int u = 0; u < 4; ++u)  // zeros are not counted: they are what is left when the other bins do not fill the 512
        if (x[u] && (lev == 0 || (x[u] >> (sh + 10)) == prefix)) atomicAdd(&hist[(x[u] >> sh) & (nb - 1)], 1u);
    }
    __syncthreads();
    unsigned s = 0;
    for (int i = 0; i < nb / 256; ++i) s += hist[tid * (nb / 256) + i];
    part[tid] = s;
    __syncthreads();
    if (tid == 0) {
      unsigned c = 0;
      int b = 255;
      while (b > 0 && c + part[b] < need) c += part[b--];
      int e = (b + 1) * (nb / 256) - 1;
      while (e > 0 && c + hist[e] < need) c += hist[e--];
      res[0] = e, res[1] = need - c;
    }
    __syncthreads();
    prefix = lev == 0 ? res[0] : (prefix << 10) | res[0];
    need = res[1];
    if (prefix == 0) break;
    __syncthreads();
  }
  unsigned cg = 0, ce = 0;  // larger than / equal to the 512th so far
  for (int i0 = 0; i0 < n; i0 += 1024) {
    bool gt[4], eq[4];
    unsigned x[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = i0 + 32 * (4 * warp + u) + lane;
      x[u] = i < n ? key(i) : 0u;
      gt[u] = x[u] > prefix;
      eq[u] = i < n && x[u] == prefix;
    }
    unsigned mg[4], me[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      mg[u] = __ballot_sync(0xffffffffu, gt[u]), me[u] = __ballot_sync(0xffffffffu, eq[u]);
      if (lane == 0) W[4 * warp + u][0] = __popc(mg[u]), W[4 * warp + u][1] = __popc(me[u]);
    }
    __syncthreads();
    unsigned bg = 0, be = 0, tg = 0, te = 0;
#pragma unroll 4
    for (int w = 0; w < 32; ++w) {
      if (w == 4 * warp) bg = tg, be = te;
      tg += W[w][0], te += W[w][1];
    }
    const unsigned below = (1u << lane) - 1u;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const unsigned rg = cg + bg + __popc(mg[u] & below), re = ce + be + __popc(me[u] & below);
      if (gt[u] || (eq[u] && re < need)) o[rg + min(re, need)] = i0 + 32 * (4 * warp + u) + lane;
      bg += __popc(mg[u]), be += __popc(me[u]);
    }
    cg += tg, ce += te;
    __syncthreads();
  }
}

// q [R, 4, 128], k [keys, 128] fp16, contiguous; starts, ends [R] int32; scores: scratch of rows a tile x width floats
void select_blocks(torch::Tensor q, torch::Tensor k, torch::Tensor starts, torch::Tensor ends, int64_t width,
                   torch::Tensor scores, torch::Tensor out) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(1) == H && q.size(2) == D && q.is_contiguous());
  TORCH_CHECK(k.scalar_type() == at::kHalf && k.dim() == 2 && k.size(1) == D && k.is_contiguous());
  TORCH_CHECK(starts.scalar_type() == at::kInt && ends.scalar_type() == at::kInt && starts.is_contiguous() && ends.is_contiguous());
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(k.data_ptr())) & 15) == 0);
  TORCH_CHECK(scores.scalar_type() == at::kFloat && out.scalar_type() == at::kInt && out.is_contiguous() && out.size(1) == K);
  const int R = q.size(0), step = scores.numel() / width / GR * GR;
  TORCH_CHECK(step > 0 && width > 0 && starts.numel() == R && ends.numel() == R && out.size(0) == R);
  auto st = at::cuda::getCurrentCUDAStream();
  float* sc = scores.data_ptr<float>();
  for (int r = 0; r < R; r += step) {
    const int n = std::min(step, R - r);
    const int *s = starts.data_ptr<int>() + r, *e = ends.data_ptr<int>() + r;
    const dim3 grid((n + GR - 1) / GR, (width + SEG - 1) / SEG);
    qss_score<<<grid, 128, 0, st>>>(reinterpret_cast<const uint4*>(q.data_ptr()) + (long)r * H * D / 8,
                                    reinterpret_cast<const uint4*>(k.data_ptr()), s, e, n, (int)width, sc);
    qss_topk<<<n, 256, 0, st>>>(reinterpret_cast<const unsigned*>(sc), s, e, (int)width, out.data_ptr<int>() + (long)r * K);
  }
}
"""

_CPP = """void select_blocks(torch::Tensor q, torch::Tensor k, torch::Tensor starts, torch::Tensor ends, int64_t width,
                   torch::Tensor scores, torch::Tensor out);"""

_mod = None
_failed = False


def _load():
    global _mod, _failed
    if _mod is None and not _failed:
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
            _mod = load_inline(
                name=f"sglang_pascal_qsa_select_v1_sm{major}{minor}", cpp_sources=_CPP, cuda_sources=_SRC,
                functions=["select_blocks"], extra_cuda_cflags=["-O3"],
            )
        except Exception as e:
            _failed = True
            logger.warning("QSA selection kernel unavailable, using torch: %s", e)
    return _mod


def select_blocks(q, k, row_starts, row_ends, width: int, topk: int):
    """Block indices [rows, 512] int32 relative to each row's start, ascending, -1 last; None if the inputs do not fit.
    ``q`` [rows, 4, 128], ``k`` [keys, 1, 128] fp16; ``width`` >= the longest ``row_ends - row_starts``."""
    if not ENABLED or topk != TOPK or q.dtype != torch.float16 or k.dtype != torch.float16 or not q.is_cuda:
        return None
    if tuple(q.shape[1:]) != (HEADS, DIM) or tuple(k.shape[1:]) != (1, DIM) or not has_tensor_cores():
        return None
    m = _load()
    if m is None:
        return None
    rows, width = q.shape[0], max(1, min(int(width), k.shape[0]))
    tile = min((rows + 7) // 8 * 8, max(8, BUDGET // 4 // width // 8 * 8))
    scores = torch.empty(tile * width, dtype=torch.float32, device=q.device)
    out = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
    i32 = torch.int32
    m.select_blocks(
        q.contiguous(), k[:, 0].contiguous(), row_starts.to(i32).contiguous(), row_ends.to(i32).contiguous(), width, scores, out
    )
    return out
