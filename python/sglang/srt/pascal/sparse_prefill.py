"""QSA sparse-attention prefill for Pascal (sm_60), compiled on first use.

Replaces the Triton ``_sparse_gqa_prefill`` / ``_sparse_gqa_chunk_prefill``
kernels for the Qwen4 shape on a TP rank (8 q heads, 1 KV head, head dim 256).
On sm_60 ``tl.dot`` has no tensor cores, the 8-head group is padded to a
16-row tile and 2 stages do not fit in 48 KB, so the Triton kernel reaches
~1.7 TF/s. Here one CTA (256 threads) takes one query row and all 8 heads:
lane = key of a 32-key tile, warp = 32-dim slice for Q.K (fp32 FMA, q in
shared memory), thread = output dim for P.V; the next tile's K and V rows are
loaded into registers while the current tile is used. The CTA finds its
request by binary search on ``cu_q``, so no host sync for ``max_q``.

``SGLANG_PASCAL_SPARSE_PREFILL=0`` keeps the Triton kernels.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_PASCAL_SPARSE_PREFILL", "1") != "0"

_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float2 h2f(unsigned u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

__device__ __forceinline__ float i8(unsigned w, int i) { return (float)((int)(w << (24 - 8 * i)) >> 24); }

// one query row (all 8 heads of its KV head) a CTA. Q8: k / v are q8_0 rows, 256 int8 with a scale per 32 in ksc / vsc
template <bool Q8>
__global__ void __launch_bounds__(256, 2) spf_kernel(
    const __half* __restrict__ q, long qs0, const __half* __restrict__ k, const __half* __restrict__ v,
    long ks0, long vs0, const int* __restrict__ idx, long is0, long is1, const int* __restrict__ cu_q,
    const int* __restrict__ cu_k, const int* __restrict__ kv_lens, int nb, int topk, __half* __restrict__ out,
    long os0, float scale, const __half* __restrict__ ksc, const __half* __restrict__ vsc) {
  constexpr int TK = 32, H = 8, D = 256;
  const int row = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  int lo = 0, hi = nb - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (__ldg(cu_q + mid) <= row) lo = mid; else hi = mid - 1;
  }
  const int qb = __ldg(cu_q + lo), qe = __ldg(cu_q + lo + 1);
  if (row >= qe) return;
  const long kb = cu_k ? (long)__ldg(cu_k + lo) : 0L;
  const int visible = row - qb + __ldg(kv_lens + lo) - (qe - qb) + 1;
  const int rtk = min(topk, visible);
  const int lim = min(topk, ((rtk + 15) / 16) * 16);

  __shared__ __align__(16) float qs[H][D];
  __shared__ __align__(16) float sb[TK * D / 2];  // ps [8 slices][8 heads][33], then V tile as half [32][256]
  __shared__ __align__(16) float es[TK][H];
  __shared__ float fos[H], lsum[H];
  float (*ps)[H][33] = reinterpret_cast<float (*)[H][33]>(sb);
  __half (*vsh)[D] = reinterpret_cast<__half (*)[D]>(sb);

  {  // q: thread tid loads 8 halves of head tid/32
    const uint4 u = *reinterpret_cast<const uint4*>(q + (long)row * qs0 + w * D + lane * 8);
    const unsigned* p = reinterpret_cast<const unsigned*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = h2f(p[i]);
      qs[w][lane * 8 + 2 * i] = f.x * scale;
      qs[w][lane * 8 + 2 * i + 1] = f.y * scale;
    }
  }
  const int* irow = idx + (long)row * is0;
  const int vkey = tid >> 3, vch = (tid & 7) * 32;  // V loader: key, first dim
  uint4 kr[4], vr[4];
  int tok, vtok;
  float kz = 1.f, vz = 1.f;
  auto load = [&](int j0) {
    tok = j0 + lane < lim ? __ldg(irow + (long)(j0 + lane) * is1) : -1;
    vtok = j0 + vkey < lim ? __ldg(irow + (long)(j0 + vkey) * is1) : -1;
    const uint4 z = make_uint4(0, 0, 0, 0);
    if (Q8) {
      const uint4* kp = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(k) + (kb + tok) * D + 32 * w);
      const uint4* vp = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(v) + (kb + vtok) * D + vch);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        kr[u] = tok >= 0 ? __ldg(kp + u) : z;
        vr[u] = vtok >= 0 ? __ldg(vp + u) : z;
      }
      kz = tok >= 0 ? __half2float(ksc[(kb + tok) * 8 + w]) : 0.f;
      vz = vtok >= 0 ? __half2float(vsc[(kb + vtok) * 8 + (tid & 7)]) : 0.f;
      return;
    }
    const uint4* kp = reinterpret_cast<const uint4*>(k + (kb + tok) * ks0 + 32 * w);
    const uint4* vp = reinterpret_cast<const uint4*>(v + (kb + vtok) * vs0 + vch);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      kr[u] = tok >= 0 ? __ldg(kp + u) : z;
      vr[u] = vtok >= 0 ? __ldg(vp + u) : z;
    }
  };
  float m = -INFINITY, l = 0.f, acc[H];
#pragma unroll
  for (int h = 0; h < H; ++h) acc[h] = 0.f;
  if (lim > 0) load(0);
  __syncthreads();
  for (int j0 = 0; j0 < lim; j0 += TK) {
    const uint4 kc[4] = {kr[0], kr[1], kr[2], kr[3]};
    const uint4 vc[4] = {vr[0], vr[1], vr[2], vr[3]};
    const int ctok = tok;
    const float ckz = kz, cvz = vz;
    if (j0 + TK < lim) load(j0 + TK);
    float sp[H];
#pragma unroll
    for (int h = 0; h < H; ++h) sp[h] = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const unsigned* p = reinterpret_cast<const unsigned*>(&kc[Q8 ? u >> 1 : u]);
      float kf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (Q8) {
          const unsigned b = p[2 * (u & 1) + (i >> 1)];
          kf[2 * i] = i8(b, 2 * (i & 1));
          kf[2 * i + 1] = i8(b, 2 * (i & 1) + 1);
        } else {
          const float2 f = h2f(p[i]);
          kf[2 * i] = f.x;
          kf[2 * i + 1] = f.y;
        }
      }
#pragma unroll
      for (int h = 0; h < H; ++h) {
        const float4 a = *reinterpret_cast<const float4*>(&qs[h][32 * w + 8 * u]);
        const float4 b = *reinterpret_cast<const float4*>(&qs[h][32 * w + 8 * u + 4]);
        sp[h] = fmaf(a.x, kf[0], sp[h]);
        sp[h] = fmaf(a.y, kf[1], sp[h]);
        sp[h] = fmaf(a.z, kf[2], sp[h]);
        sp[h] = fmaf(a.w, kf[3], sp[h]);
        sp[h] = fmaf(b.x, kf[4], sp[h]);
        sp[h] = fmaf(b.y, kf[5], sp[h]);
        sp[h] = fmaf(b.z, kf[6], sp[h]);
        sp[h] = fmaf(b.w, kf[7], sp[h]);
      }
    }
    __syncthreads();  // previous tile's V (aliases ps) is read
#pragma unroll
    for (int h = 0; h < H; ++h) ps[w][h][lane] = Q8 ? sp[h] * ckz : sp[h];
    __syncthreads();
    {  // warp w: head w's scores and online softmax
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s += ps[i][w][lane];
      s = ctok >= 0 ? s : -INFINITY;
      float mt = s;
#pragma unroll
      for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
      const float nm = fmaxf(m, mt);
      const float ev = ctok >= 0 ? exp2f(s - nm) : 0.f;
      const float fo = nm == -INFINITY ? 1.f : exp2f(m - nm);
      float lt = ev;
#pragma unroll
      for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
      l = l * fo + lt;
      m = nm;
      es[lane][w] = ev;
      if (lane == 0) fos[w] = fo;
    }
    __syncthreads();  // ps is read
    {
      uint4* vd = reinterpret_cast<uint4*>(&vsh[vkey][vch]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (Q8) {
          const unsigned* p = reinterpret_cast<const unsigned*>(&vc[u >> 1]) + 2 * (u & 1);
          __half2* d = reinterpret_cast<__half2*>(vd + u);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            d[i] = __floats2half2_rn(i8(p[i >> 1], 2 * (i & 1)) * cvz, i8(p[i >> 1], 2 * (i & 1) + 1) * cvz);
        } else {
          vd[u] = vc[u];
        }
      }
    }
    __syncthreads();
    {
      const float4 f0 = *reinterpret_cast<const float4*>(&fos[0]), f1 = *reinterpret_cast<const float4*>(&fos[4]);
      acc[0] *= f0.x; acc[1] *= f0.y; acc[2] *= f0.z; acc[3] *= f0.w;
      acc[4] *= f1.x; acc[5] *= f1.y; acc[6] *= f1.z; acc[7] *= f1.w;
#pragma unroll 8
      for (int j = 0; j < TK; ++j) {
        const float x = __half2float(vsh[j][tid]);
        const float4 e0 = *reinterpret_cast<const float4*>(&es[j][0]), e1 = *reinterpret_cast<const float4*>(&es[j][4]);
        acc[0] = fmaf(e0.x, x, acc[0]); acc[1] = fmaf(e0.y, x, acc[1]);
        acc[2] = fmaf(e0.z, x, acc[2]); acc[3] = fmaf(e0.w, x, acc[3]);
        acc[4] = fmaf(e1.x, x, acc[4]); acc[5] = fmaf(e1.y, x, acc[5]);
        acc[6] = fmaf(e1.z, x, acc[6]); acc[7] = fmaf(e1.w, x, acc[7]);
      }
    }
  }
  if (lane == 0) lsum[w] = l;
  __syncthreads();
#pragma unroll
  for (int h = 0; h < H; ++h) {
    const float L = lsum[h];
    out[(long)row * os0 + h * D + tid] = __float2half(L > 0.f ? acc[h] / L : 0.f);
  }
}

bool sparse_prefill(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor idx, torch::Tensor cu_q,
                    torch::Tensor cu_k, bool has_cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale) {
  // q [R, 8, 256], k/v [*, 1, 256] fp16; idx [R, (1,) topk] int32; cu_q [B+1], cu_k [B], kv_lens [B] int32
  if (q.scalar_type() != at::kHalf || k.scalar_type() != at::kHalf || v.scalar_type() != at::kHalf) return false;
  if (q.dim() != 3 || q.size(1) != 8 || q.size(2) != 256 || q.stride(2) != 1 || q.stride(1) != 256) return false;
  if (k.dim() != 3 || k.size(1) != 1 || k.size(2) != 256 || k.stride(2) != 1 || v.stride(2) != 1) return false;
  if (q.stride(0) % 8 || k.stride(0) % 8 || v.stride(0) % 8) return false;
  if ((reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(k.data_ptr()) |
       reinterpret_cast<uintptr_t>(v.data_ptr())) & 15) return false;
  if (idx.scalar_type() != at::kInt || cu_q.scalar_type() != at::kInt || kv_lens.scalar_type() != at::kInt) return false;
  if (has_cu_k && cu_k.scalar_type() != at::kInt) return false;
  if (idx.dim() == 3 && idx.size(1) != 1) return false;
  if (out.stride(2) != 1 || out.stride(1) != 256) return false;
  const int R = q.size(0), nb = cu_q.size(0) - 1, topk = idx.size(-1);
  if (R == 0) return true;
  if (nb < 1) return false;
  auto st = at::cuda::getCurrentCUDAStream();
  spf_kernel<false><<<R, 256, 0, st>>>(reinterpret_cast<const __half*>(q.data_ptr()), q.stride(0),
      reinterpret_cast<const __half*>(k.data_ptr()), reinterpret_cast<const __half*>(v.data_ptr()), k.stride(0), v.stride(0),
      idx.data_ptr<int>(), idx.stride(0), idx.stride(-1), cu_q.data_ptr<int>(), has_cu_k ? cu_k.data_ptr<int>() : nullptr,
      kv_lens.data_ptr<int>(), nb, topk, reinterpret_cast<__half*>(out.data_ptr()), out.stride(0), (float)scale, nullptr, nullptr);
  return true;
}

// pack: K [total, 256] int8, V, K scales [total, 8] fp16, V scales (kernels/jit/csrc/attention/hot_attn_pascal.cuh)
void sparse_prefill_q8(torch::Tensor q, torch::Tensor pack, int64_t total, torch::Tensor idx, torch::Tensor cu_q,
                       torch::Tensor cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(1) == 8 && q.size(2) == 256 && q.stride(2) == 1 && q.stride(1) == 256);
  TORCH_CHECK(q.stride(0) % 8 == 0 && idx.scalar_type() == at::kInt && cu_q.scalar_type() == at::kInt && cu_k.scalar_type() == at::kInt);
  TORCH_CHECK(kv_lens.scalar_type() == at::kInt && pack.numel() >= total * 544 && out.stride(2) == 1 && out.stride(1) == 256);
  const int R = q.size(0);
  if (R == 0) return;
  auto st = at::cuda::getCurrentCUDAStream();
  char* p = reinterpret_cast<char*>(pack.data_ptr());
  spf_kernel<true><<<R, 256, 0, st>>>(reinterpret_cast<const __half*>(q.data_ptr()), q.stride(0),
      reinterpret_cast<const __half*>(p), reinterpret_cast<const __half*>(p + total * 256), 0, 0,
      idx.data_ptr<int>(), idx.stride(0), idx.stride(-1), cu_q.data_ptr<int>(), cu_k.data_ptr<int>(),
      kv_lens.data_ptr<int>(), (int)cu_q.size(0) - 1, (int)idx.size(-1), reinterpret_cast<__half*>(out.data_ptr()), out.stride(0),
      (float)scale, reinterpret_cast<const __half*>(p + total * 512), reinterpret_cast<const __half*>(p + total * 528));
}
"""

_CPP = """bool sparse_prefill(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor idx, torch::Tensor cu_q, torch::Tensor cu_k, bool has_cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale);
void sparse_prefill_q8(torch::Tensor q, torch::Tensor pack, int64_t total, torch::Tensor idx, torch::Tensor cu_q, torch::Tensor cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale);"""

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
            name=f"sglang_pascal_sparse_prefill_v2_sm{major}{minor}",
            cpp_sources=_CPP,
            cuda_sources=_SRC,
            functions=["sparse_prefill", "sparse_prefill_q8"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-Xptxas", "-v"] if os.environ.get("SPF_VERBOSE") else ["-O3", "--use_fast_math"],
            verbose=bool(os.environ.get("SPF_VERBOSE")),
        )
    except Exception as e:
        _failed = True
        logger.warning("Pascal sparse prefill kernel unavailable: %s", e)
    return _mod


def sparse_prefill(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    """Same contract as ``sparse_gqa_fwd_interface_triton_ck`` (``cu_k`` may be
    None: indices are rows of ``k``/``v`` relative to 0). Returns None when the
    shape is not the supported one."""
    if not ENABLED or q.dtype != torch.float16:
        return None
    if q.dim() != 3 or k.dim() != 3 or q.shape[1] != 8 * k.shape[1] or q.shape[2] != 256:
        return None
    m = _load()
    if m is None:
        return None
    q = q.contiguous()
    if k.dtype != torch.float16:
        return None
    if indices.dtype != torch.int32:
        indices = indices.to(torch.int32)
    out = torch.empty_like(q)
    cu_q = cu_q.to(torch.int32)
    kv_lens = kv_lens.to(torch.int32)
    has_cu_k = cu_k is not None
    cu_k_t = cu_k.to(torch.int32) if has_cu_k else kv_lens
    for g in range(k.shape[1]):  # one launch per KV head (one card: 2) and its 8 query heads
        h, kv = slice(8 * g, 8 * g + 8), slice(g, g + 1)
        if not m.sparse_prefill(
            q[:, h], k[:, kv], v[:, kv], indices, cu_q, cu_k_t, has_cu_k, kv_lens, out[:, h],
            float(scale) * 1.4426950408889634,
        ):
            return None
    return out


def sparse_prefill_q8(q, pack, total, indices, cu_q, cu_k, kv_lens, scale, out):
    """One KV head and its 8 query heads over the q8_0 rows of kv_hot.HotKVCache.pack."""
    i32 = torch.int32
    _load().sparse_prefill_q8(
        q, pack, total, indices.to(i32), cu_q.to(i32), cu_k.to(i32), kv_lens.to(i32), out, float(scale) * 1.4426950408889634
    )
