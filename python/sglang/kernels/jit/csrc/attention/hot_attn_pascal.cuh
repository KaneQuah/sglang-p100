// Attention of writing steps over K/V cached in VRAM (kv_hot.py), P100: the selected keys are read in place.
//
//   put     the keys written this step (at most 16) go into lines straight from VRAM; a new step starts (clock + 1).
//   look    tag lookup of every selected token: cells[r, t] = its cache line, or ~slot (host row); stamps hits.
//   admit   a miss takes the least recently stamped line of its set (CAS on the stamp: one writer a line, never a
//           line this step reads) and copies the row from the host; a set with no free line leaves ~slot.
//   attend  8 query heads a KV head, kChunk keys a CTA, K / V through cells; the last CTA of a row and KV head merges.
#pragma once
#include <cuda_fp16.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace hot_attn_pascal {
constexpr int WAYS = 8, D = 256, H = 8, kMaxSplits = 64, C = 64 /* keys a CTA */;

__global__ void look_kernel(const int* __restrict__ idx, long is, const int* __restrict__ r2t, long rs, const int* __restrict__ req,
                            const int* __restrict__ nk, const int* __restrict__ tags, int* __restrict__ stamp,
                            const int* __restrict__ clock, int* __restrict__ cells, int topk, int nsets) {
  const int r = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= topk || t >= nk[r]) return;
  const int p = idx[r * is + t];
  const int slot = r2t[(long)req[r] * rs + p], base = (slot % nsets) * WAYS;
  const int4 a = *reinterpret_cast<const int4*>(tags + base), b = *reinterpret_cast<const int4*>(tags + base + 4);
  int w = -1;
  if (a.x == slot) w = 0; if (a.y == slot) w = 1; if (a.z == slot) w = 2; if (a.w == slot) w = 3;
  if (b.x == slot) w = 4; if (b.y == slot) w = 5; if (b.z == slot) w = 6; if (b.w == slot) w = 7;
  if (w >= 0) stamp[base + w] = *clock;
  cells[(long)r * topk + t] = w >= 0 ? base + w : ~slot;
}

// the least recently stamped line of a set that this step does not read, now stamped; -1: none
__device__ __forceinline__ int take_line(int* stamp, int base, int now) {
  for (int tries = 0; tries < 16; ++tries) {
    int best = -1, bs = 0x7fffffff;
    for (int w = 0; w < WAYS; ++w) {
      const int s = reinterpret_cast<volatile int*>(stamp)[base + w];
      if (s != now && s < bs) { bs = s; best = w; }
    }
    if (best < 0) return -1;
    if (atomicCAS(stamp + base + best, bs, now) == bs) return base + best;
  }
  return -1;
}

// one CTA, a warp a token; k, v [n, G, 256]
template <typename Loc>
__global__ void put_kernel(const Loc* __restrict__ locs, const uint4* __restrict__ k, const uint4* __restrict__ v,
                           uint4* __restrict__ ck, uint4* __restrict__ cv, int* __restrict__ tags, int* __restrict__ stamp,
                           int* __restrict__ clock, int n, int nsets, int G) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  if (tid == 0) *clock += 1;
  for (int i = warp; i < n; i += nw) {  // the slots' old rows go first
    const int slot = (int)locs[i];
    if (slot < 0 || lane >= WAYS) continue;
    const int l = slot % nsets * WAYS + lane;
    if (tags[l] == slot) { tags[l] = -1; stamp[l] = 0; }
  }
  __threadfence();
  __syncthreads();
  const int now = *reinterpret_cast<volatile int*>(clock);
  for (int i = warp; i < n; i += nw) {
    const int slot = (int)locs[i];
    if (slot < 0) continue;
    int line = lane == 0 ? take_line(stamp, slot % nsets * WAYS, now) : 0;
    line = __shfl_sync(0xffffffffu, line, 0);
    if (line < 0) continue;  // read from the host
    for (int g = 0; g < G; ++g) {
      ck[((long)line * G + g) * 32 + lane] = k[((long)i * G + g) * 32 + lane];
      cv[((long)line * G + g) * 32 + lane] = v[((long)i * G + g) * 32 + lane];
    }
    if (lane == 0) tags[line] = slot;
  }
}

// a warp a token
__global__ void admit_kernel(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* __restrict__ ck, uint4* __restrict__ cv,
                             const int* __restrict__ nk, int* __restrict__ tags, int* __restrict__ stamp, const int* __restrict__ clock,
                             int* __restrict__ cells, int topk, int nsets, int G) {
  const int r = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int n = min(nk[r], topk), t0 = blockIdx.x * 256;
  int miss[8];  // 32 lanes x 8 = 256 tokens scanned by every warp
  bool any = false;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = t0 + lane + 32 * i;
    miss[i] = t < n ? cells[(long)r * topk + t] : 0;
    any |= miss[i] < 0;
  }
  if (!__any_sync(0xffffffffu, any)) return;
  const int now = *clock;
  for (int i = warp; i < 256; i += nw) {
    const int slot = ~__shfl_sync(0xffffffffu, miss[i >> 5], i & 31);
    if (slot < 0) continue;
    const int base = (slot % nsets) * WAYS;
    int line = lane == 0 ? take_line(stamp, base, now) : 0;
    line = __shfl_sync(0xffffffffu, line, 0);
    if (line < 0) continue;
#pragma unroll 2
    for (int g = 0; g < G; ++g) {
      const uint4 a = k[((long)slot * G + g) * 32 + lane], b = v[((long)slot * G + g) * 32 + lane];
      ck[((long)line * G + g) * 32 + lane] = a;
      cv[((long)line * G + g) * 32 + lane] = b;
    }
    if (lane == 0) {
      tags[line] = slot;
      cells[(long)r * topk + t0 + i] = line;
    }
  }
}

__global__ void __launch_bounds__(256) attend_kernel(
    const __half* __restrict__ q, const __half* __restrict__ ck, const __half* __restrict__ cv, const __half* __restrict__ hk,
    const __half* __restrict__ hv, const int* __restrict__ cells, const int* __restrict__ nk, float* __restrict__ part,
    float* __restrict__ ml, unsigned* __restrict__ tickets, __half* __restrict__ out, int topk, int G, float scale_log2) {
  const int s = blockIdx.x, g = blockIdx.y, r = blockIdx.z, S = gridDim.x, rg = r * G + g;
  const int n = nk[r], splits = (n + C - 1) / C;
  if (s >= splits) return;
  const int t0 = s * C, cnt = min(C, n - t0), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ __align__(16) float qsm[H * D];
  __shared__ uint4 vsm[H * 32];
  __shared__ float sc[H][C];
  __shared__ int cs[C];
  __shared__ bool last;
  for (int i = tid; i < C; i += 256) cs[i] = i < cnt ? cells[(long)r * topk + t0 + i] : 0;
  for (int i = tid; i < H * D; i += 256) qsm[i] = __half2float(q[(long)rg * H * D + i]) * scale_log2;
  __syncthreads();
  constexpr int KPW = C / 8;
  uint4 kraw[KPW];
#pragma unroll
  for (int c = 0; c < KPW; ++c) {
    const int t = warp + 8 * c, e = cs[t];
    const __half* b = e >= 0 ? ck + ((long)e * G + g) * D : hk + ((long)~e * G + g) * D;
    kraw[c] = t < cnt ? __ldg(reinterpret_cast<const uint4*>(b) + lane) : make_uint4(0, 0, 0, 0);
  }
  uint4 vraw[KPW];  // loaded like K, 16 bytes a lane; threads take their own dim through vsm below
#pragma unroll
  for (int c = 0; c < KPW; ++c) {
    const int t = warp + 8 * c, e = cs[t];
    const __half* b = e >= 0 ? cv + ((long)e * G + g) * D : hv + ((long)~e * G + g) * D;
    vraw[c] = t < cnt ? __ldg(reinterpret_cast<const uint4*>(b) + lane) : make_uint4(0, 0, 0, 0);
  }
  float a[KPW][H];
#pragma unroll
  for (int c = 0; c < KPW; ++c) {
    const __half2* hp = reinterpret_cast<const __half2*>(&kraw[c]);
    float kf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(hp[i]); kf[2 * i] = f.x; kf[2 * i + 1] = f.y; }
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float4 qa = *reinterpret_cast<const float4*>(qsm + h * D + lane * 8), qb = *reinterpret_cast<const float4*>(qsm + h * D + lane * 8 + 4);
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
    for (int c = 0; c < KPW; ++c)
#pragma unroll
      for (int h = 0; h < H; ++h) sc[h][warp + 8 * c] = warp + 8 * c < cnt ? a[c][h] : -INFINITY;
  }
  __syncthreads();
  {
    const int h = warp;
    float m = -INFINITY, l = 0.f;
    for (int t = lane; t < C; t += 32) m = fmaxf(m, sc[h][t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    for (int t = lane; t < C; t += 32) { const float p = t < cnt ? exp2f(sc[h][t] - m) : 0.f; sc[h][t] = p; l += p; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane == 0) { float* o = ml + (((long)rg * S + s) * H + h) * 2; o[0] = m; o[1] = l; }
  }
  __syncthreads();
  {
    float acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h) acc[h] = 0.f;
#pragma unroll
    for (int c = 0; c < KPW; ++c) {
      if (c) __syncthreads();
      vsm[warp * 32 + lane] = vraw[c];
      __syncthreads();
      float vv[8];
#pragma unroll
      for (int t = 0; t < 8; ++t) vv[t] = __half2float(reinterpret_cast<const __half*>(vsm)[t * D + tid]);
#pragma unroll
      for (int h = 0; h < H; ++h)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[h] = fmaf(sc[h][8 * c + t], vv[t], acc[h]);
    }
#pragma unroll
    for (int h = 0; h < H; ++h) part[(((long)rg * S + s) * H + h) * D + tid] = acc[h];
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&tickets[rg], 1u) == (unsigned)splits - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  __shared__ float wsm[H][kMaxSplits];
  {
    const int h = warp;
    float m[kMaxSplits / 32], M = -INFINITY, den = 0.f, w[kMaxSplits / 32];
#pragma unroll
    for (int c = 0; c < kMaxSplits / 32; ++c) {
      const int j = lane + 32 * c;
      m[c] = j < splits ? __ldcg(ml + (((long)rg * S + j) * H + h) * 2) : -INFINITY;
      M = fmaxf(M, m[c]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
#pragma unroll
    for (int c = 0; c < kMaxSplits / 32; ++c) {
      const int j = lane + 32 * c;
      w[c] = j < splits ? exp2f(m[c] - M) : 0.f;
      den = fmaf(w[c], j < splits ? __ldcg(ml + (((long)rg * S + j) * H + h) * 2 + 1) : 0.f, den);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
    const float inv = den > 0.f ? 1.f / den : 0.f;
#pragma unroll
    for (int c = 0; c < kMaxSplits / 32; ++c) wsm[h][lane + 32 * c] = w[c] * inv;
  }
  __syncthreads();
  float num[H];
#pragma unroll
  for (int h = 0; h < H; ++h) num[h] = 0.f;
  const float* pp = part + (long)rg * S * H * D + tid;
#pragma unroll 4
  for (int j = 0; j < splits; ++j)
#pragma unroll
    for (int h = 0; h < H; ++h) num[h] = fmaf(wsm[h][j], __ldcg(pp + ((long)j * H + h) * D), num[h]);
#pragma unroll
  for (int h = 0; h < H; ++h) out[((long)rg * H + h) * D + tid] = __float2half(num[h]);
  if (tid == 0) tickets[rg] = 0;
}
}  // namespace hot_attn_pascal

/// idx [R, topk], r2t [*, ctx], req / nk [>= R] int32; k, v the pool (host or VRAM), ck, cv the cache, [*, G, 256] fp16;
/// cells [>= R * topk]; part [>= R * G * ceil(topk / 64) * 2048] and ml [.. * 16] fp32 scratch; tickets [>= R * G], zero
/// before the first call and left zero; q, out [R, 8 G, 256] fp16.
inline void hot_attn_pascal_run(
    tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView ck, tvm::ffi::TensorView cv,
    tvm::ffi::TensorView tags, tvm::ffi::TensorView stamp, tvm::ffi::TensorView clock, tvm::ffi::TensorView idx,
    tvm::ffi::TensorView r2t, tvm::ffi::TensorView req, tvm::ffi::TensorView nk, tvm::ffi::TensorView cells,
    tvm::ffi::TensorView part, tvm::ffi::TensorView ml, tvm::ffi::TensorView tickets, tvm::ffi::TensorView out, double scale) {
  using namespace host;
  using namespace hot_attn_pascal;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  const auto i32 = DLDataType{kDLInt, 32, 1};
  auto R_ = SymbolicSize{"R"}, QH = SymbolicSize{"QH"}, G_ = SymbolicSize{"G"}, N = SymbolicSize{"N"}, L = SymbolicSize{"L"},
       K_ = SymbolicSize{"topk"}, any1 = SymbolicSize{"a"}, any2 = SymbolicSize{"b"}, any3 = SymbolicSize{"c"}, any4 = SymbolicSize{"d"};
  TensorMatcher({R_, QH, 256}).with_dtype(f16).with_device(device).verify(q);
  TensorMatcher({R_, QH, 256}).with_dtype(f16).with_device(device).verify(out);
  TensorMatcher({N, G_, 256}).with_dtype(f16).verify(k);
  TensorMatcher({N, G_, 256}).with_dtype(f16).verify(v);
  TensorMatcher({L, G_, 256}).with_dtype(f16).with_device(device).verify(ck);
  TensorMatcher({L, G_, 256}).with_dtype(f16).with_device(device).verify(cv);
  TensorMatcher({L}).with_dtype(i32).with_device(device).verify(tags);
  TensorMatcher({L}).with_dtype(i32).with_device(device).verify(stamp);
  TensorMatcher({R_, K_}).with_dtype(i32).with_device(device).verify(idx);
  TensorMatcher({any1, any2}).with_dtype(i32).with_device(device).verify(r2t);
  TensorMatcher({any3}).with_dtype(i32).with_device(device).verify(req);
  TensorMatcher({any4}).with_dtype(i32).with_device(device).verify(nk);
  const int R = (int)R_.unwrap(), G = (int)G_.unwrap(), topk = (int)K_.unwrap(), nsets = (int)(L.unwrap() / WAYS);
  const int S = (topk + C - 1) / C;
  CHECK_HOST(QH.unwrap() == 8 * G && S <= kMaxSplits && any3.unwrap() >= R && any4.unwrap() >= R) << "hot attention shapes";
  if (R == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto I = [](tvm::ffi::TensorView& t) { return static_cast<int*>(t.data_ptr()); };
  look_kernel<<<dim3((topk + 255) / 256, R), 256, 0, st>>>(
      I(idx), idx.stride(0), I(r2t), r2t.stride(0), I(req), I(nk), I(tags), I(stamp), I(clock), I(cells), topk, nsets);
  admit_kernel<<<dim3((topk + 255) / 256, R), 256, 0, st>>>(
      static_cast<const uint4*>(k.data_ptr()), static_cast<const uint4*>(v.data_ptr()), static_cast<uint4*>(ck.data_ptr()),
      static_cast<uint4*>(cv.data_ptr()), I(nk), I(tags), I(stamp), I(clock), I(cells), topk, nsets, G);
  attend_kernel<<<dim3(S, G, R), 256, 0, st>>>(
      static_cast<const __half*>(q.data_ptr()), static_cast<const __half*>(ck.data_ptr()), static_cast<const __half*>(cv.data_ptr()),
      static_cast<const __half*>(k.data_ptr()), static_cast<const __half*>(v.data_ptr()), I(cells), I(nk),
      static_cast<float*>(part.data_ptr()), static_cast<float*>(ml.data_ptr()), static_cast<unsigned*>(tickets.data_ptr()),
      static_cast<__half*>(out.data_ptr()), topk, G, (float)(scale * 1.4426950408889634));
  CHECK_CUDA(cudaGetLastError());
}

/// locs [n] int32 / int64 (< 0: skip), k, v [n, G, 256] fp16, n <= 16; the rest as above.
inline void hot_put_pascal_run(
    tvm::ffi::TensorView locs, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView ck, tvm::ffi::TensorView cv,
    tvm::ffi::TensorView tags, tvm::ffi::TensorView stamp, tvm::ffi::TensorView clock) {
  using namespace host;
  using namespace hot_attn_pascal;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  auto N = SymbolicSize{"n"}, G_ = SymbolicSize{"G"}, L = SymbolicSize{"L"};
  TensorMatcher({N, G_, 256}).with_dtype(f16).with_device(device).verify(k);
  TensorMatcher({N, G_, 256}).with_dtype(f16).with_device(device).verify(v);
  TensorMatcher({L, G_, 256}).with_dtype(f16).with_device(device).verify(ck);
  TensorMatcher({L, G_, 256}).with_dtype(f16).with_device(device).verify(cv);
  const int n = (int)N.unwrap();
  CHECK_HOST(n >= 1 && n <= 16 && locs.numel() == n);
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto go = [&](auto* l) {
    put_kernel<<<1, 256, 0, st>>>(
        l, static_cast<const uint4*>(k.data_ptr()), static_cast<const uint4*>(v.data_ptr()), static_cast<uint4*>(ck.data_ptr()),
        static_cast<uint4*>(cv.data_ptr()), static_cast<int*>(tags.data_ptr()), static_cast<int*>(stamp.data_ptr()),
        static_cast<int*>(clock.data_ptr()), n, (int)(L.unwrap() / WAYS), (int)G_.unwrap());
  };
  if (locs.dtype().bits == 64) go(static_cast<const int64_t*>(locs.data_ptr()));
  else go(static_cast<const int*>(locs.data_ptr()));
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
