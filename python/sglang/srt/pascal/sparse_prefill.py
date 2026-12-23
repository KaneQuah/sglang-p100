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

Over 112 rows a port of Project Neo's ``k_qsa_attend_c`` (``spc_kernel``) runs
instead, about 30% faster: 1,024 rows x 2,051 keys of one KV head take 3.5 ms
against 5.2-5.6 ms. ``SGLANG_PASCAL_SPARSE_PREFILL_NEO=0`` turns it off.

``SGLANG_PASCAL_SPARSE_PREFILL=0`` keeps the Triton kernels.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.pascal import has_tensor_cores

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_PASCAL_SPARSE_PREFILL", "1") != "0"
NEO = os.environ.get("SGLANG_PASCAL_SPARSE_PREFILL_NEO", "1") != "0"
# Turing: stc_kernel (tensor cores) while the packed K/V hold at most this many keys, 0 = never. No limit by default.
# It was 24,576 from a test with random keys, where every row reads other keys and VRAM is the limit from about 30k on.
# Neighbouring rows of a real prompt select many of the same keys and find them in the L2 cache. T10, 4,096 rows of a real
# prompt (Qwen4), old -> new ms: fp16 20k 23.6 -> 14.0, 36k 24.8 -> 15.3, 70k 26.1 -> 17.1, 131k 26.0 -> 18.6,
# 254k 27.0 -> 18.9; q8_0 20k 17.7 -> 8.6, 36k 18.6 -> 9.0, 70k 19.5 -> 9.5, 131k 20.0 -> 9.0
TC_MAX_KEYS = int(os.environ.get("SGLANG_PASCAL_SPARSE_PREFILL_TC", str(1 << 30)))

# spc_kernel below is ported from Project Neo (engine/src/attnc.cu), whose licence is:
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

// spc_kernel is k_qsa_attend_c of Project Neo 0.9.0 (engine/src/attnc.cu, MIT License, Copyright (c) 2026 JahadTK) for this file's
// layouts: one query row and the 8 heads of its KV head in 64 threads, four blocks an SM. Keys go in groups of SC: first all
// their scores (thread = 4 heads x 2 keys x 32 dims, q in registers, the 8 partial dots of a score added by recursive halving),
// then one softmax update, then p.v (thread = 8 heads x 4 dims). fp32 sums. Changes from Neo: rows without a cell table (K and V
// int8 or fp16, scales apart), exp2, the output written here instead of by a combine kernel.
// buf + S are 16 KB: four blocks use all 64 KB of an SM, another shared variable would leave three.
__device__ __forceinline__ float sel(bool c, float a, float b) { return c ? a : b; }

template <bool Q8>
__global__ void __launch_bounds__(64, 4) spc_kernel(
    const __half* __restrict__ q, long qs0, const __half* __restrict__ k, const __half* __restrict__ v,
    long ks0, long vs0, const int* __restrict__ idx, long is0, long is1, const int* __restrict__ cu_q,
    const int* __restrict__ cu_k, const int* __restrict__ kv_lens, int nb, int topk, __half* __restrict__ out,
    long os0, float scale, const __half* __restrict__ ksc, const __half* __restrict__ vsc) {
  constexpr int D = 256, SC = 256, NW = Q8 ? 2 : 4;  // NW: 16-byte loads of 32 values
  const int qrow = blockIdx.x, tid = threadIdx.x;
  int lo = 0, hi = nb - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (__ldg(cu_q + mid) <= qrow) lo = mid; else hi = mid - 1;
  }
  const int qb = __ldg(cu_q + lo), qe = __ldg(cu_q + lo + 1);
  if (qrow >= qe) return;
  const long kb = cu_k ? (long)__ldg(cu_k + lo) : 0L;
  const int* irow = idx + (long)qrow * is0;
  int n = max(0, min(topk, qrow - qb + __ldg(kv_lens + lo) - (qe - qb) + 1));
  if (n > 0 && __ldg(irow + (long)(n - 1) * is1) < 0) {  // valid indices come before the -1 padding: count them
    int a = 0, b = n - 1;  // a entries are known valid, entry b is not
    while (a < b) {
      const int mid = (a + b) >> 1;
      if (__ldg(irow + (long)mid * is1) >= 0) a = mid + 1; else b = mid;
    }
    n = a;
  }
  __shared__ __align__(16) float buf[8][D];  // a tile of 8 K or V rows; block b of 32 values rotated by 4 b values
  __shared__ __align__(16) float S[SC][8];   // scores, then weights, [key][head]
  const int hh = tid >> 5, kp = (tid >> 3) & 3, ds = tid & 7, r = tid >> 3;
  float acc[8][4], M[4], L[4];  // M, L: running max and sum of heads 4 hh .. + 3
#pragma unroll
  for (int h = 0; h < 8; ++h)
#pragma unroll
    for (int d = 0; d < 4; ++d) acc[h][d] = 0.f;
#pragma unroll
  for (int h = 0; h < 4; ++h) M[h] = -INFINITY, L[h] = 0.f;

  if (n > 0) {
    float4 qr[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(q + (long)qrow * qs0 + (4 * hh + h) * D + ds * 32) + i);
        const float2 a = h2f(u.x), b = h2f(u.y), c = h2f(u.z), d = h2f(u.w);
        qr[h][2 * i] = make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
        qr[h][2 * i + 1] = make_float4(c.x * scale, c.y * scale, d.x * scale, d.y * scale);
      }
    unsigned rot[8];  // byte offset in a row of buf of values 4 i .. of block ds
#pragma unroll
    for (int i = 0; i < 8; ++i) rot[i] = (ds * 32 + ((4 * i + 4 * ds) & 31)) * 4;
    struct Raw {
      uint4 w[NW];
      unsigned d;
    };
    auto cell = [&](int j) { return kb + __ldg(irow + (long)min(j + r, n - 1) * is1); };  // past the end: scores unused
    auto load = [&](long p, int val, Raw& x) {
      const uint4* s;
      if (Q8) {
        s = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(val ? v : k) + p * D + 32 * ds);
        x.d = __ldg(reinterpret_cast<const unsigned short*>(val ? vsc : ksc) + p * 8 + ds);
      } else {
        s = reinterpret_cast<const uint4*>((val ? v : k) + p * (val ? vs0 : ks0) + 32 * ds);
      }
#pragma unroll
      for (int i = 0; i < NW; ++i) x.w[i] = __ldg(s + i);
    };
    auto store = [&](const Raw& x) {
      char* bp = reinterpret_cast<char*>(buf[r]);
      if (Q8) {
        // int8 times its scale without a conversion, exact: (32768 + u) d - (32768 + 128) d with u = value + 128
        const float d = __half2float(__ushort_as_half((unsigned short)x.d)), e = d * -32896.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint4& w = x.w[i >> 2 & (NW - 1)];
          const unsigned u = ((i & 3) == 0 ? w.x : (i & 3) == 1 ? w.y : (i & 3) == 2 ? w.z : w.w) ^ 0x80808080u;
          *reinterpret_cast<float4*>(bp + rot[i]) =
              make_float4(fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7404)), d, e),
                          fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7414)), d, e),
                          fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7424)), d, e),
                          fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7434)), d, e));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint4& w = x.w[i >> 1 & (NW - 1)];
          const float2 a = h2f(i & 1 ? w.z : w.x), b = h2f(i & 1 ? w.w : w.y);
          *reinterpret_cast<float4*>(bp + rot[i]) = make_float4(a.x, a.y, b.x, b.y);
        }
      }
    };
    for (int s0 = 0; s0 < n; s0 += SC) {
      const int ns = min(SC, n - s0);
#pragma unroll 1
      for (int val = 0; val < 2; ++val) {  // K: scores and the softmax update; V: the sums
        Raw raw;
        long c1 = cell(s0 + 8);
        load(cell(s0), val, raw);
        const int od = r * 32 + ((4 * ds + 4 * r) & 31);  // values: this thread's 4 of a row
        int j0 = 0;
        do {
          __syncthreads();
          store(raw);
          __syncthreads();
          // straight-line code up to the next store: the compiler waits for outstanding loads at a branch
          load(c1, val, raw);
          c1 = cell(s0 + j0 + 16);
          if (val == 0) {
            const char *a = reinterpret_cast<const char*>(buf[2 * kp]), *b = a + D * 4;
            float sc[2][4];  // [key][head]
#pragma unroll
            for (int h = 0; h < 4; ++h) sc[0][h] = sc[1][h] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const float4 x = *reinterpret_cast<const float4*>(a + rot[i]), y = *reinterpret_cast<const float4*>(b + rot[i]);
#pragma unroll
              for (int h = 0; h < 4; ++h) {
                const float4 w = qr[h][i];
                sc[0][h] = fmaf(w.w, x.w, fmaf(w.z, x.z, fmaf(w.y, x.y, fmaf(w.x, x.x, sc[0][h]))));
                sc[1][h] = fmaf(w.w, y.w, fmaf(w.z, y.z, fmaf(w.y, y.y, fmaf(w.x, y.x, sc[1][h]))));
              }
            }
            const bool b0 = ds & 1, b1 = ds & 2, b2 = ds & 4;  // recursive halving over the 8 blocks
            float e[4], f[2];
#pragma unroll
            for (int h = 0; h < 4; ++h)
              e[h] = sel(b0, sc[1][h], sc[0][h]) + __shfl_xor_sync(0xffffffffu, sel(b0, sc[0][h], sc[1][h]), 1);
#pragma unroll
            for (int h = 0; h < 2; ++h)
              f[h] = sel(b1, e[2 + h], e[h]) + __shfl_xor_sync(0xffffffffu, sel(b1, e[h], e[2 + h]), 2);
            const float s = sel(b2, f[1], f[0]) + __shfl_xor_sync(0xffffffffu, sel(b2, f[0], f[1]), 4);
            const int j = j0 + 2 * kp + b0;
            S[j][4 * hh + 2 * b1 + b2] = j < ns ? s : -INFINITY;
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float4 x = *reinterpret_cast<const float4*>(&buf[j][od]);
              const float4 pa = *reinterpret_cast<const float4*>(&S[j0 + j][0]), pb = *reinterpret_cast<const float4*>(&S[j0 + j][4]);
              const float p[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
#pragma unroll
              for (int h = 0; h < 8; ++h) {
                acc[h][0] = fmaf(p[h], x.x, acc[h][0]);
                acc[h][1] = fmaf(p[h], x.y, acc[h][1]);
                acc[h][2] = fmaf(p[h], x.z, acc[h][2]);
                acc[h][3] = fmaf(p[h], x.w, acc[h][3]);
              }
            }
          }
          j0 += 8;
        } while (j0 < ns);
        __syncthreads();
        if (val == 0) {  // softmax update: warp hh does heads 4 hh .. + 3, lane l the keys l, l + 32, ..
          const int lane = tid & 31, nr = (ns + 7) & ~7;
          float mx[4], ps[4], mn[4], cr[4];
#pragma unroll
          for (int h = 0; h < 4; ++h) mx[h] = -INFINITY, ps[h] = 0.f;
          for (int j = lane; j < nr; j += 32) {
            const float4 x = *reinterpret_cast<const float4*>(&S[j][4 * hh]);
            mx[0] = fmaxf(mx[0], x.x), mx[1] = fmaxf(mx[1], x.y), mx[2] = fmaxf(mx[2], x.z), mx[3] = fmaxf(mx[3], x.w);
          }
#pragma unroll
          for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], o));
            mn[h] = fmaxf(M[h], mx[h]);
          }
          for (int j = lane; j < nr; j += 32) {
            float4 x = *reinterpret_cast<const float4*>(&S[j][4 * hh]);
            x.x = exp2f(x.x - mn[0]), x.y = exp2f(x.y - mn[1]), x.z = exp2f(x.z - mn[2]), x.w = exp2f(x.w - mn[3]);
            *reinterpret_cast<float4*>(&S[j][4 * hh]) = x;
            ps[0] += x.x, ps[1] += x.y, ps[2] += x.z, ps[3] += x.w;
          }
#pragma unroll
          for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps[h] += __shfl_xor_sync(0xffffffffu, ps[h], o);
            cr[h] = exp2f(M[h] - mn[h]);
            L[h] = L[h] * cr[h] + ps[h];
            M[h] = mn[h];
          }
          if (lane == 0) *reinterpret_cast<float4*>(&buf[0][4 * hh]) = make_float4(cr[0], cr[1], cr[2], cr[3]);
          __syncthreads();
          const float4 ca = *reinterpret_cast<const float4*>(&buf[0][0]), cb = *reinterpret_cast<const float4*>(&buf[0][4]);
          const float cc[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
#pragma unroll
          for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[h][d] *= cc[h];
        }
      }
    }
  }
  if ((tid & 31) == 0) *reinterpret_cast<float4*>(&buf[0][4 * hh]) = make_float4(L[0], L[1], L[2], L[3]);
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const float l = buf[0][h], il = l > 0.f ? 1.f / l : 0.f;
    __half2* o = reinterpret_cast<__half2*>(out + (long)qrow * os0 + h * D + 4 * tid);
    o[0] = __floats2half2_rn(acc[h][0] * il, acc[h][1] * il);
    o[1] = __floats2half2_rn(acc[h][2] * il, acc[h][3] * il);
  }
}

#ifdef SPF_TC
// Turing: fp16 tensor cores (m16n8k8, fp32 sums), K and V fp16 or q8_0 (int8 times its scale, rounded to fp16). One query row and its 8 heads a block; each of the 4 warps
// takes every 4th group of 64 keys alone with its own running softmax, and the warps are merged at the end.
// Q.K: A = 16 keys x 8 dims, B = 8 dims x 8 heads. A dot product may take its dims in any order, so lane (g, t) holds dims
// 64 t .. + 63 of keys g and g + 8 (contiguous 16-byte loads straight into the fragment, no shared memory).
// P.V: A = 16 dims x 8 keys (lane (g, t): dims 32 g .. + 31 of keys 2 t, 2 t + 1), B = weights.
__device__ __forceinline__ void stc_mma(float (&c)[4], unsigned a0, unsigned a1, unsigned b) {
#if __CUDA_ARCH__ >= 750
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}
__device__ __forceinline__ unsigned w4(const uint4& u, int i) { return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w; }
// 32 values of one row; q8_0 rows also have the scale of these 32
template <bool Q8>
struct Vals {
  uint4 u[Q8 ? 2 : 4];
  half2 d;
  __device__ __forceinline__ unsigned pair(int i) const {  // values 2 i, 2 i + 1 as fp16
    if (!Q8) return w4(u[(i >> 2) & (Q8 ? 1 : 3)], i & 3);
    // int8 -> fp16 without a conversion: the bits 0x6400 + b are the number 1024 + b, b = value + 128
    const unsigned b = __byte_perm(w4(u[i >> 3], (i >> 1) & 3) ^ 0x80808080u, 0x64u, i & 1 ? 0x4342 : 0x4140);
    const half2 x = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&b), __floats2half2_rn(-1152.f, -1152.f)), d);
    return *reinterpret_cast<const unsigned*>(&x);
  }
};

template <bool Q8>
__global__ void __launch_bounds__(128, 2) stc_kernel(
    const __half* __restrict__ q, long qs0, const __half* __restrict__ k, const __half* __restrict__ v,
    long ks0, long vs0, const int* __restrict__ idx, long is0, long is1, const int* __restrict__ cu_q,
    const int* __restrict__ cu_k, const int* __restrict__ kv_lens, int nb, int topk, __half* __restrict__ out,
    long os0, float scale, const __half* __restrict__ ksc, const __half* __restrict__ vsc) {
  constexpr int D = 256, SC = 64;
  constexpr float kLow = -1e30f;
  const int qrow = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  int lo = 0, hi = nb - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (__ldg(cu_q + mid) <= qrow) lo = mid; else hi = mid - 1;
  }
  const int qb = __ldg(cu_q + lo), qe = __ldg(cu_q + lo + 1);
  if (qrow >= qe) return;
  const long kb = cu_k ? (long)__ldg(cu_k + lo) : 0L;
  const int* irow = idx + (long)qrow * is0;
  int n = max(0, min(topk, qrow - qb + __ldg(kv_lens + lo) - (qe - qb) + 1));
  if (n > 0 && __ldg(irow + (long)(n - 1) * is1) < 0) {  // valid indices come before the -1 padding: count them
    int a = 0, b = n - 1;
    while (a < b) {
      const int mid = (a + b) >> 1;
      if (__ldg(irow + (long)mid * is1) >= 0) a = mid + 1; else b = mid;
    }
    n = a;
  }
  __shared__ __align__(16) __half P[4][8][8][8];  // [warp][8-key group][head][key]
  __shared__ __align__(16) float R[8][D];         // merged output
  __shared__ float Ms[4][8], Ls[4][8];
  float acc[16][4], M[2] = {kLow, kLow}, L[2] = {0.f, 0.f};  // heads 2 t, 2 t + 1
#pragma unroll
  for (int i = 0; i < 16; ++i)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[i][c] = 0.f;
  unsigned qr[32];  // B of Q.K: head g, dims 64 t + 2 b, + 1
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(q + (long)qrow * qs0 + g * D + 64 * t) + i);
    qr[4 * i] = u.x, qr[4 * i + 1] = u.y, qr[4 * i + 2] = u.z, qr[4 * i + 3] = u.w;
  }
  auto cell = [&](int j) { return kb + __ldg(irow + (long)min(j, n - 1) * is1); };
  // The next loads are issued before the products of the current ones (at long contexts the memory is the limit), in
  // straight-line code: the compiler waits for outstanding loads at a branch.
  struct Pair {
    Vals<Q8> a, b;
  };
  auto row32 = [&](const __half* m, const __half* sc, long stride, long c, int b, Vals<Q8>& r) {  // values 32 b .. of row c
    const uint4* p = Q8 ? reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(m) + c * D + 32 * b)
                        : reinterpret_cast<const uint4*>(m + c * stride + 32 * b);
#pragma unroll
    for (int i = 0; i < (Q8 ? 2 : 4); ++i) r.u[i] = __ldg(p + i);
    if (Q8) {
      const unsigned d = __ldg(reinterpret_cast<const unsigned short*>(sc) + c * 8 + b) * 0x10001u;
      r.d = *reinterpret_cast<const half2*>(&d);
    }
  };
  auto loadk = [&](int j, int h, Pair& r) {  // dims 64 t + 32 h .. of keys j + g, j + g + 8
    row32(k, ksc, ks0, cell(j + g), 2 * t + h, r.a), row32(k, ksc, ks0, cell(j + g + 8), 2 * t + h, r.b);
  };
  auto loadv = [&](int j, Pair& r) {  // dims 32 g .. of keys j + 2 t, j + 2 t + 1
    row32(v, vsc, vs0, cell(j + 2 * t), g, r.a), row32(v, vsc, vs0, cell(j + 2 * t + 1), g, r.b);
  };
  Pair raw;
  if (warp * SC < n) loadk(warp * SC, 0, raw);
  for (int s0 = warp * SC; s0 < n; s0 += 4 * SC) {
    float s[4][4];  // [16-key tile]: keys g, g + 8 x heads 2 t, 2 t + 1
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      const int j = s0 + 16 * kt + g;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const Pair cur = raw;
        if (kt == 3 && h == 1) loadv(s0, raw); else loadk(s0 + 16 * (kt + h), h ^ 1, raw);
#pragma unroll
        for (int i = 0; i < 16; ++i) stc_mma(c, cur.a.pair(i), cur.b.pair(i), qr[16 * h + i]);
      }
      s[kt][0] = j < n ? c[0] * scale : kLow, s[kt][1] = j < n ? c[1] * scale : kLow;
      s[kt][2] = j + 8 < n ? c[2] * scale : kLow, s[kt][3] = j + 8 < n ? c[3] * scale : kLow;
    }
    float cr[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mx = kLow, ps = 0.f;
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) mx = fmaxf(mx, fmaxf(s[kt][h], s[kt][2 + h]));
#pragma unroll
      for (int o = 16; o >= 4; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float mn = fmaxf(M[h], mx);
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const float pa = exp2f(s[kt][h] - mn), pb = exp2f(s[kt][2 + h] - mn);
        ps += pa + pb;
        P[warp][2 * kt][2 * t + h][g] = __float2half(pa);
        P[warp][2 * kt + 1][2 * t + h][g] = __float2half(pb);
      }
#pragma unroll
      for (int o = 16; o >= 4; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
      cr[h] = exp2f(M[h] - mn);
      L[h] = L[h] * cr[h] + ps;
      M[h] = mn;
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] *= cr[0], acc[i][1] *= cr[1], acc[i][2] *= cr[0], acc[i][3] *= cr[1];
#pragma unroll
    for (int kg = 0; kg < 8; ++kg) {  // keys past the end have weight 0
      const unsigned p = *reinterpret_cast<const unsigned*>(&P[warp][kg][g][2 * t]);
      const Pair cur = raw;
      if (kg == 7) loadk(s0 + 4 * SC, 0, raw); else loadv(s0 + 8 * kg + 8, raw);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const unsigned x = cur.a.pair(i), y = cur.b.pair(i);
        stc_mma(acc[i], __byte_perm(x, y, 0x5410), __byte_perm(x, y, 0x7632), p);
      }
    }
    __syncwarp();  // P is rewritten by the next group
  }
  if (g == 0) Ms[warp][2 * t] = M[0], Ms[warp][2 * t + 1] = M[1], Ls[warp][2 * t] = L[0], Ls[warp][2 * t + 1] = L[1];
  __syncthreads();
  float f[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float mx = kLow, l = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) mx = fmaxf(mx, Ms[w][2 * t + h]);
#pragma unroll
    for (int w = 0; w < 4; ++w) l += Ls[w][2 * t + h] * exp2f(Ms[w][2 * t + h] - mx);
    f[h] = l > 0.f ? exp2f(M[h] - mx) / l : 0.f;
  }
#pragma unroll 1
  for (int r = 0; r < 4; ++r) {  // each warp adds another quarter of its sums
    const int i0 = 4 * ((warp + r) & 3);
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if ((i & 12) == i0) {
        const int d = 32 * g + 2 * i;
        const float2 x = make_float2(acc[i][0] * f[0], acc[i][2] * f[0]), y = make_float2(acc[i][1] * f[1], acc[i][3] * f[1]);
        float2 *ox = reinterpret_cast<float2*>(&R[2 * t][d]), *oy = reinterpret_cast<float2*>(&R[2 * t + 1][d]);
        if (r == 0) *ox = x, *oy = y;
        else ox->x += x.x, ox->y += x.y, oy->x += y.x, oy->y += y.y;
      }
    __syncthreads();
  }
  __half* o = out + (long)qrow * os0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = 4 * (tid + 128 * i);
    const float4 x = *reinterpret_cast<const float4*>(&R[0][0] + e);
    *reinterpret_cast<half2*>(o + e) = __floats2half2_rn(x.x, x.y);
    *reinterpret_cast<half2*>(o + e + 2) = __floats2half2_rn(x.z, x.w);
  }
}
#endif

// up to 112 rows (two blocks on each of 56 SMs) spf_kernel is done in one wave and is faster
template <bool Q8, class... A>
void launch(int neo, int R, cudaStream_t st, A... a) {
#ifdef SPF_TC
  if (neo == 2) {
    stc_kernel<Q8><<<R, 128, 0, st>>>(a...);
    return;
  }
#endif
  if (neo && R > 112) spc_kernel<Q8><<<R, 64, 0, st>>>(a...);
  else spf_kernel<Q8><<<R, 256, 0, st>>>(a...);
}

bool sparse_prefill(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor idx, torch::Tensor cu_q,
                    torch::Tensor cu_k, bool has_cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale, int64_t neo) {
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
  launch<false>((int)neo, R, st, reinterpret_cast<const __half*>(q.data_ptr()), q.stride(0),
      reinterpret_cast<const __half*>(k.data_ptr()), reinterpret_cast<const __half*>(v.data_ptr()), k.stride(0), v.stride(0),
      (const int*)idx.data_ptr<int>(), (long)idx.stride(0), (long)idx.stride(-1), cu_q.data_ptr<int>(), has_cu_k ? cu_k.data_ptr<int>() : nullptr,
      kv_lens.data_ptr<int>(), nb, topk, reinterpret_cast<__half*>(out.data_ptr()), out.stride(0), (float)scale, nullptr, nullptr);
  return true;
}

// pack: K [total, 256] int8, V, K scales [total, 8] fp16, V scales (kernels/jit/csrc/attention/hot_attn_pascal.cuh)
void sparse_prefill_q8(torch::Tensor q, torch::Tensor pack, int64_t total, torch::Tensor idx, torch::Tensor cu_q,
                       torch::Tensor cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale, int64_t neo) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.dim() == 3 && q.size(1) == 8 && q.size(2) == 256 && q.stride(2) == 1 && q.stride(1) == 256);
  TORCH_CHECK(q.stride(0) % 8 == 0 && idx.scalar_type() == at::kInt && cu_q.scalar_type() == at::kInt && cu_k.scalar_type() == at::kInt);
  TORCH_CHECK(kv_lens.scalar_type() == at::kInt && pack.numel() >= total * 544 && out.stride(2) == 1 && out.stride(1) == 256);
  const int R = q.size(0);
  if (R == 0) return;
  auto st = at::cuda::getCurrentCUDAStream();
  char* p = reinterpret_cast<char*>(pack.data_ptr());
  launch<true>((int)neo, R, st, reinterpret_cast<const __half*>(q.data_ptr()), q.stride(0),
      reinterpret_cast<const __half*>(p), reinterpret_cast<const __half*>(p + total * 256), 0, 0,
      (const int*)idx.data_ptr<int>(), (long)idx.stride(0), (long)idx.stride(-1), cu_q.data_ptr<int>(), cu_k.data_ptr<int>(),
      kv_lens.data_ptr<int>(), (int)cu_q.size(0) - 1, (int)idx.size(-1), reinterpret_cast<__half*>(out.data_ptr()), out.stride(0),
      (float)scale, reinterpret_cast<const __half*>(p + total * 512), reinterpret_cast<const __half*>(p + total * 528));
}
"""

_CPP = """bool sparse_prefill(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor idx, torch::Tensor cu_q, torch::Tensor cu_k, bool has_cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale, int64_t neo);
void sparse_prefill_q8(torch::Tensor q, torch::Tensor pack, int64_t total, torch::Tensor idx, torch::Tensor cu_q, torch::Tensor cu_k, torch::Tensor kv_lens, torch::Tensor out, double scale, int64_t neo);"""

_mod = None
_failed = False


def _load():
    global _mod, _failed
    if _mod is not None or _failed:
        return _mod
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        tc = has_tensor_cores()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        _mod = load_inline(
            name=f"sglang_pascal_sparse_prefill_v7_sm{major}{minor}{"_tc" if tc else ""}",
            cpp_sources=_CPP,
            cuda_sources=("#define SPF_TC 1\n" if tc else "") + _SRC,
            functions=["sparse_prefill", "sparse_prefill_q8"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-Xptxas", "-v"] if os.environ.get("SPF_VERBOSE") else ["-O3", "--use_fast_math"],
            verbose=bool(os.environ.get("SPF_VERBOSE")),
        )
    except Exception as e:
        _failed = True
        logger.warning("Pascal sparse prefill kernel unavailable: %s", e)
    return _mod


def _kernel(keys):
    return 2 if keys <= TC_MAX_KEYS and has_tensor_cores() else int(NEO)


def sparse_prefill(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    """Same contract as ``sparse_gqa_fwd_interface_triton_ck`` (``cu_k`` may be
    None: indices are rows of ``k``/``v`` relative to 0). Returns None when the
    shape is not the supported one."""
    if not ENABLED or q.dtype != torch.float16:
        return None
    if q.dim() == 3 and k.dim() == 3 and q.shape[2] == 256:
        from sglang.srt.pascal.q8heads import by8, needs_split

        if needs_split(q.shape[1], k.shape[1]):
            return by8(lambda p: sparse_prefill(p, k, v, indices, cu_q, cu_k, kv_lens, scale), q, k.shape[1])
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
            float(scale) * 1.4426950408889634, _kernel(k.shape[0]),
        ):
            return None
    return out


def sparse_prefill_q8(q, pack, total, indices, cu_q, cu_k, kv_lens, scale, out):
    """One KV head and its 8 query heads over the q8_0 rows of kv_hot.HotKVCache.pack."""
    i32 = torch.int32
    _load().sparse_prefill_q8(
        q, pack, total, indices.to(i32), cu_q.to(i32), cu_k.to(i32), kv_lens.to(i32), out, float(scale) * 1.4426950408889634, _kernel(total)
    )
