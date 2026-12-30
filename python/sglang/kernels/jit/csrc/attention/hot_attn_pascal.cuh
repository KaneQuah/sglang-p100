// Attention of writing steps over K/V cached in VRAM (kv_hot.py), P100: the selected keys are read in place.
//
// A line holds a token's K and V as q8_0: int8 [G, 256] and an fp16 scale per 32 values [G, 8], half the bytes of
// fp16, so twice the tokens fit and an attention step reads half as much. The same fp16 row always gives the same line.
//
//   put     the keys written this step go into lines straight from VRAM; a new step starts (clock + 1).
//   look    tag lookup of every selected token: cells[r, t] = its cache line, or ~slot (host row); stamps hits.
//   admit   a miss takes the least recently stamped line of its set (CAS on the stamp: one writer a line, never a
//           line this step reads) and copies the row from the host; a set with no free line leaves ~slot.
//   pack    prompts: every token of the batch's requests as q8_0 rows of one KV head, from its line, else the host.
//   attend  8 query heads, 40 or 80 keys a CTA, K / V through cells; the last CTA of a row and of its 8 heads merges.
//           9 to 16 query heads a KV head (Qwen3.8 Flash Next: 12) take two passes, its first 8 and its last 8.
#pragma once
#include <cuda_fp16.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <type_traits>

namespace sglang {
namespace hot_attn_pascal {
constexpr int WAYS = 8, D = 256, H = 8, kMaxSplits = 64;
constexpr int kFewKeys = 40, kManyKeys = 80;  // keys an attend CTA; part and ml are sized for kFewKeys
constexpr int kSlots = 112;                    // attend CTAs a P100 runs at once

// the rows as stored: k8 / v8 [rows, G, 256] int8, ks / vs [rows, G, 8] fp16
struct Lines {
  int8_t *k, *v;
  __half *ks, *vs;
};

// one row of 256 fp16 values -> q8_0; a warp, lane l holds values 8 l .. 8 l + 7
__device__ __forceinline__ void quant_row(const uint4 x, int8_t* q, __half* s, int lane) {
  const __half2* h = reinterpret_cast<const __half2*>(&x);
  float f[8], m = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 a = __half22float2(h[i]); f[2 * i] = a.x; f[2 * i + 1] = a.y; }
#pragma unroll
  for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(f[i]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const float inv = m > 0.f ? 127.f / m : 0.f;
  unsigned w[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i >> 2] |= ((unsigned)__float2int_rn(f[i] * inv) & 0xffu) << (8 * (i & 3));
  reinterpret_cast<uint2*>(q)[lane] = make_uint2(w[0], w[1]);
  if ((lane & 3) == 0) s[lane >> 2] = __float2half_rn(m / 127.f);
}
__device__ __forceinline__ float i8(unsigned w, int i) { return (float)((int)(w << (24 - 8 * i)) >> 24); }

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

// the K / V rows of one token (fp16 [G, 256] each) into a line; a warp
__device__ __forceinline__ void put_row(const uint4* k, const uint4* v, const Lines c, int line, int G, int lane) {
#pragma unroll 2
  for (int g = 0; g < G; ++g) {
    const uint4 a = k[g * 32 + lane], b = v[g * 32 + lane];
    const long o = (long)line * G + g;
    quant_row(a, c.k + o * D, c.ks + o * 8, lane);
    quant_row(b, c.v + o * D, c.vs + o * 8, lane);
  }
}

// one CTA (n <= 16), a warp a token; k, v [n, G, 256]
template <typename Loc>
__global__ void put_kernel(const Loc* __restrict__ locs, const uint4* __restrict__ k, const uint4* __restrict__ v,
                           const Lines c, int* __restrict__ tags, int* __restrict__ stamp,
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
    put_row(k + (long)i * G * 32, v + (long)i * G * 32, c, line, G, lane);
    if (lane == 0) tags[line] = slot;
  }
}

// a prompt's rows, a warp a token. The slots' old rows and the clock are done before (kv_hot._invalidate): another
// warp may take a line the moment its stamp is cleared.
template <typename Loc>
__global__ void put_many_kernel(const Loc* __restrict__ locs, const uint4* __restrict__ k, const uint4* __restrict__ v,
                                const Lines c, int* __restrict__ tags, int* __restrict__ stamp,
                                const int* __restrict__ clock, int n, int nsets, int G) {
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (i >= n) return;
  const int slot = (int)locs[i];
  if (slot < 0) return;
  int line = lane == 0 ? take_line(stamp, slot % nsets * WAYS, *clock) : 0;
  line = __shfl_sync(0xffffffffu, line, 0);
  if (line < 0) return;
  if (lane == 0) tags[line] = slot;
  put_row(k + (long)i * G * 32, v + (long)i * G * 32, c, line, G, lane);
}

// KV head g of every token of the batch, as rows [total, 256] int8 + [total, 8] fp16 for K and V; a warp a token.
__global__ void pack_kernel(const uint4* __restrict__ k, const uint4* __restrict__ v, const Lines c, const Lines o,
                            const int* __restrict__ tags, int* __restrict__ stamp, const int* __restrict__ clock,
                            const int* __restrict__ r2t, long rs, const int* __restrict__ req, const int* __restrict__ cu,
                            int nb, int nsets, int G, int g) {
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (i >= cu[nb]) return;
  int lo = 0, hi = nb - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cu[mid] <= i) lo = mid; else hi = mid - 1;
  }
  const int slot = r2t[(long)req[lo] * rs + i - cu[lo]], base = slot % nsets * WAYS;
  const unsigned hit = __ballot_sync(0xffffffffu, lane < WAYS && tags[base + (lane & (WAYS - 1))] == slot);
  if (hit) {
    const int line = base + __ffs(hit) - 1;
    const long a = (long)line * G + g;
    const uint2 x = reinterpret_cast<const uint2*>(c.k + a * D)[lane], y = reinterpret_cast<const uint2*>(c.v + a * D)[lane];
    reinterpret_cast<uint2*>(o.k + (long)i * D)[lane] = x;
    reinterpret_cast<uint2*>(o.v + (long)i * D)[lane] = y;
    if (lane < 8) {
      o.ks[(long)i * 8 + lane] = c.ks[a * 8 + lane];
      o.vs[(long)i * 8 + lane] = c.vs[a * 8 + lane];
    }
    if (lane == 0) stamp[line] = *clock;
  } else {
    const long a = ((long)slot * G + g) * 32 + lane;
    const uint4 x = k[a], y = v[a];
    quant_row(x, o.k + (long)i * D, o.ks + (long)i * 8, lane);
    quant_row(y, o.v + (long)i * D, o.vs + (long)i * 8, lane);
  }
}

// rows of one request select mostly the same tokens: the first warp to miss a token copies it, the others take its line
// (attend is a later launch, so the copy need not be done). -1: no free line; copy says who copies
__device__ __forceinline__ int admit_line(int* tags, int* stamp, int* lock, int slot, int nsets, int now, int& copy) {
  const int set = slot % nsets, base = set * WAYS;
  copy = 0;
  bool open = false;  // a set this step fills or reads whole: no lock needed to know
  for (int w = 0; w < WAYS; ++w)
    open |= reinterpret_cast<volatile int*>(stamp)[base + w] != now || reinterpret_cast<volatile int*>(tags)[base + w] == slot;
  if (!open) return -1;
  while (atomicCAS(lock + set, 0, 1) != 0) {}
  int line = -1;
  for (int w = 0; w < WAYS; ++w)
    if (reinterpret_cast<volatile int*>(tags)[base + w] == slot) line = base + w;
  if (line < 0 && (line = take_line(stamp, base, now)) >= 0) {
    reinterpret_cast<volatile int*>(tags)[line] = slot;
    copy = 1;
  }
  __threadfence();
  atomicExch(lock + set, 0);
  return line;
}

// a warp a token
__global__ void admit_kernel(const uint4* __restrict__ k, const uint4* __restrict__ v, const Lines c,
                             const int* __restrict__ nk, int* __restrict__ tags, int* __restrict__ stamp, const int* __restrict__ clock,
                             int* __restrict__ cells, int* __restrict__ lock, int topk, int nsets, int G) {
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
    int copy = 0, line = lane == 0 ? admit_line(tags, stamp, lock, slot, nsets, now, copy) : 0;
    line = __shfl_sync(0xffffffffu, line, 0);
    copy = __shfl_sync(0xffffffffu, copy, 0);
    if (line < 0) continue;
    if (copy) put_row(k + (long)slot * G * 32, v + (long)slot * G * 32, c, line, G, lane);
    if (lane == 0) {
      cells[(long)r * topk + t0 + i] = line;
    }
  }
}

// an int8 times its scale without a conversion, exact: (32768 + u) d - (32768 + 128) d with u = value + 128
__device__ __forceinline__ float i8_scaled(unsigned u, float d, float e, int i) {
  return fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7404 | i << 4)), d, e);
}

// adds the 8 heads' partial dots over a warp by recursive halving; lanes 4 h .. 4 h + 3 end with head h
__device__ __forceinline__ float sum_heads(float (&a)[H], int lane) {
#pragma unroll
  for (int n = H / 2, o = 16; n; n >>= 1, o >>= 1)
#pragma unroll
    for (int i = 0; i < n; ++i) {
      const bool up = lane & o;
      a[i] = (up ? a[i + n] : a[i]) + __shfl_xor_sync(0xffffffffu, up ? a[i] : a[i + n], o);
    }
  a[0] += __shfl_xor_sync(0xffffffffu, a[0], 2);
  return a[0] + __shfl_xor_sync(0xffffffffu, a[0], 1);
}

// KC keys a CTA. At most 128 registers, so that two CTAs share an SM: KC is chosen to fill the card in one wave.
template <int KC>
__global__ void __launch_bounds__(256, 2) attend_kernel(
    const __half* __restrict__ q, const Lines ln, const __half* __restrict__ hk,
    const __half* __restrict__ hv, const int* __restrict__ cells, const int* __restrict__ nk, float* __restrict__ part,
    float* __restrict__ ml, unsigned* __restrict__ tickets, __half* __restrict__ out, int topk, int G, float scale_log2,
    int QG) {  // QG: query heads a KV head
  const int s = blockIdx.x, r = blockIdx.z, S = gridDim.x, passes = QG == H ? 1 : 2;
  const int g = blockIdx.y / passes, rg = r * G * passes + blockIdx.y;  // rg: these 8 heads in the scratch
  const long head = ((long)r * G + g) * QG + (blockIdx.y - g * passes) * (QG - H);  // the first of them in q and out
  const int n = nk[r], splits = (n + KC - 1) / KC;
  if (s >= splits) return;
  const int t0 = s * KC, cnt = min(KC, n - t0), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ __align__(16) float qsm[H * D];
  __shared__ uint4 vsm[H * 32];
  __shared__ __align__(16) float sc[H][KC];
  __shared__ int cs[KC];
  __shared__ bool last;
  for (int i = tid; i < KC; i += 256) cs[i] = i < cnt ? cells[(long)r * topk + t0 + i] : 0;
  for (int i = tid; i < H * D; i += 256) qsm[i] = __half2float(q[head * D + i]) * scale_log2;
  __syncthreads();
  constexpr int KPW = KC / 8;
  // 8 values a lane of key warp + 8 c, first of K, then of V: from a line int8 (.xy) and its scale, from the host
  // fp16 and scale -1
  uint4 raw[KPW];
  float rs[KPW];
  auto get = [&](const int8_t* c8, const __half* cs_, const __half* hp, int c) {
    const int t = warp + 8 * c, e = cs[t];
    raw[c] = make_uint4(0, 0, 0, 0), rs[c] = 1.f;
    if (t >= cnt) return;
    if (e >= 0) {
      const long a = (long)e * G + g;
      const uint2 x = __ldg(reinterpret_cast<const uint2*>(c8 + a * D) + lane);
      raw[c].x = x.x, raw[c].y = x.y;
      rs[c] = __half2float(cs_[a * 8 + (lane >> 2)]);
    } else {
      raw[c] = __ldg(reinterpret_cast<const uint4*>(hp + ((long)~e * G + g) * D) + lane);
      rs[c] = -1.f;
    }
  };
  auto wide = [&](int c, float (&f)[8]) {
    if (rs[c] >= 0.f) {
      const float d = rs[c], e = d * -32896.f;
      const unsigned u[2] = {raw[c].x ^ 0x80808080u, raw[c].y ^ 0x80808080u};
#pragma unroll
      for (int i = 0; i < 8; ++i) f[i] = i8_scaled(u[i >> 2], d, e, i & 3);
    } else {
      const unsigned u[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u[i]));
        f[2 * i] = a.x, f[2 * i + 1] = a.y;
      }
    }
  };
#pragma unroll
  for (int c = 0; c < KPW; ++c) get(ln.k, ln.ks, hk, c);
#pragma unroll
  for (int c = 0; c < KPW; ++c) {
    float kf[8], a[H];
    wide(c, kf);
    get(ln.v, ln.vs, hv, c);
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float4 qa = *reinterpret_cast<const float4*>(qsm + h * D + lane * 8), qb = *reinterpret_cast<const float4*>(qsm + h * D + lane * 8 + 4);
      float x = qa.x * kf[0];
      x = fmaf(qa.y, kf[1], x); x = fmaf(qa.z, kf[2], x); x = fmaf(qa.w, kf[3], x);
      x = fmaf(qb.x, kf[4], x); x = fmaf(qb.y, kf[5], x); x = fmaf(qb.z, kf[6], x); x = fmaf(qb.w, kf[7], x);
      a[h] = x;
    }
    const float x = sum_heads(a, lane);
    if ((lane & 3) == 0) sc[lane >> 2][warp + 8 * c] = warp + 8 * c < cnt ? x : -INFINITY;
  }
  __syncthreads();
  {
    const int h = warp;
    float m = -INFINITY, l = 0.f;
    for (int t = lane; t < KC; t += 32) m = fmaxf(m, sc[h][t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    for (int t = lane; t < KC; t += 32) { const float p = t < cnt ? exp2f(sc[h][t] - m) : 0.f; sc[h][t] = p; l += p; }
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
      {
        float f[8];
        wide(c, f);
        __half2* o = reinterpret_cast<__half2*>(vsm + warp * 32 + lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
      }
      __syncthreads();
      float vv[8];
#pragma unroll
      for (int t = 0; t < 8; ++t) vv[t] = __half2float(reinterpret_cast<const __half*>(vsm)[t * D + tid]);
#pragma unroll
      for (int h = 0; h < H; ++h) {
        const float4 pa = *reinterpret_cast<const float4*>(&sc[h][8 * c]), pb = *reinterpret_cast<const float4*>(&sc[h][8 * c + 4]);
        float x = acc[h];
        x = fmaf(pa.x, vv[0], x); x = fmaf(pa.y, vv[1], x); x = fmaf(pa.z, vv[2], x); x = fmaf(pa.w, vv[3], x);
        x = fmaf(pb.x, vv[4], x); x = fmaf(pb.y, vv[5], x); x = fmaf(pb.z, vv[6], x); x = fmaf(pb.w, vv[7], x);
        acc[h] = x;
      }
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
  for (int h = 0; h < H; ++h) out[(head + h) * D + tid] = __float2half(num[h]);
  if (tid == 0) tickets[rg] = 0;
}
}  // namespace hot_attn_pascal

/// idx [R, topk], r2t [*, ctx], req / nk [>= R] int32; k, v the pool (host or VRAM) [*, G, 256] fp16; ck, cv the cache
/// [L, G, 256] int8, cks, cvs its scales [L, G, 8] fp16;
/// cells [>= R * topk]; part [>= R * G * passes * ceil(topk / 40) * 2048] and ml [.. * 16] fp32 scratch; tickets [>= R * G * passes], zero
/// before the first call and left zero; q, out [R, QG * G, 256] fp16, QG 8 (one pass) to 16 (two).
inline void hot_attn_pascal_run(
    tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView ck, tvm::ffi::TensorView cv, tvm::ffi::TensorView cks, tvm::ffi::TensorView cvs,
    tvm::ffi::TensorView tags, tvm::ffi::TensorView stamp, tvm::ffi::TensorView clock, tvm::ffi::TensorView lock, tvm::ffi::TensorView idx,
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
  const auto s8 = DLDataType{kDLInt, 8, 1};
  TensorMatcher({L, G_, 256}).with_dtype(s8).with_device(device).verify(ck);
  TensorMatcher({L, G_, 256}).with_dtype(s8).with_device(device).verify(cv);
  TensorMatcher({L, G_, 8}).with_dtype(f16).with_device(device).verify(cks);
  TensorMatcher({L, G_, 8}).with_dtype(f16).with_device(device).verify(cvs);
  const Lines ln{static_cast<int8_t*>(ck.data_ptr()), static_cast<int8_t*>(cv.data_ptr()),
                 static_cast<__half*>(cks.data_ptr()), static_cast<__half*>(cvs.data_ptr())};
  TensorMatcher({L}).with_dtype(i32).with_device(device).verify(tags);
  TensorMatcher({L}).with_dtype(i32).with_device(device).verify(stamp);
  TensorMatcher({R_, K_}).with_dtype(i32).with_device(device).verify(idx);
  TensorMatcher({any1, any2}).with_dtype(i32).with_device(device).verify(r2t);
  TensorMatcher({any3}).with_dtype(i32).with_device(device).verify(req);
  TensorMatcher({any4}).with_dtype(i32).with_device(device).verify(nk);
  const int R = (int)R_.unwrap(), G = (int)G_.unwrap(), topk = (int)K_.unwrap(), nsets = (int)(L.unwrap() / WAYS);
  const int S = (topk + kFewKeys - 1) / kFewKeys;
  const int QG = (int)(QH.unwrap() / G), passes = QG == H ? 1 : 2;
  CHECK_HOST(QH.unwrap() == QG * G && QG >= H && QG <= 2 * H && S <= kMaxSplits && any3.unwrap() >= R && any4.unwrap() >= R) << "hot attention shapes";
  if (R == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto I = [](tvm::ffi::TensorView& t) { return static_cast<int*>(t.data_ptr()); };
  look_kernel<<<dim3((topk + 255) / 256, R), 256, 0, st>>>(
      I(idx), idx.stride(0), I(r2t), r2t.stride(0), I(req), I(nk), I(tags), I(stamp), I(clock), I(cells), topk, nsets);
  admit_kernel<<<dim3((topk + 255) / 256, R), 256, 0, st>>>(
      static_cast<const uint4*>(k.data_ptr()), static_cast<const uint4*>(v.data_ptr()), ln, I(nk), I(tags), I(stamp), I(clock), I(cells), I(lock), topk, nsets, G);
  const auto attend = [&](auto kc) {
    constexpr int KC = decltype(kc)::value;
    attend_kernel<KC><<<dim3((topk + KC - 1) / KC, G * passes, R), 256, 0, st>>>(
        static_cast<const __half*>(q.data_ptr()), ln,
        static_cast<const __half*>(k.data_ptr()), static_cast<const __half*>(v.data_ptr()), I(cells), I(nk),
        static_cast<float*>(part.data_ptr()), static_cast<float*>(ml.data_ptr()), static_cast<unsigned*>(tickets.data_ptr()),
        static_cast<__half*>(out.data_ptr()), topk, G, (float)(scale * 1.4426950408889634), QG);
  };
  if (S * G * passes * R <= kSlots) attend(std::integral_constant<int, kFewKeys>{});
  else attend(std::integral_constant<int, kManyKeys>{});
  CHECK_CUDA(cudaGetLastError());
}

/// locs [n] int32 / int64 (< 0: skip), k, v [n, G, 256] fp16; the rest as above.
inline void hot_put_pascal_run(
    tvm::ffi::TensorView locs, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView ck, tvm::ffi::TensorView cv, tvm::ffi::TensorView cks, tvm::ffi::TensorView cvs,
    tvm::ffi::TensorView tags, tvm::ffi::TensorView stamp, tvm::ffi::TensorView clock) {
  using namespace host;
  using namespace hot_attn_pascal;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  auto N = SymbolicSize{"n"}, G_ = SymbolicSize{"G"}, L = SymbolicSize{"L"};
  TensorMatcher({N, G_, 256}).with_dtype(f16).with_device(device).verify(k);
  TensorMatcher({N, G_, 256}).with_dtype(f16).with_device(device).verify(v);
  const auto s8 = DLDataType{kDLInt, 8, 1};
  TensorMatcher({L, G_, 256}).with_dtype(s8).with_device(device).verify(ck);
  TensorMatcher({L, G_, 256}).with_dtype(s8).with_device(device).verify(cv);
  TensorMatcher({L, G_, 8}).with_dtype(f16).with_device(device).verify(cks);
  TensorMatcher({L, G_, 8}).with_dtype(f16).with_device(device).verify(cvs);
  const Lines ln{static_cast<int8_t*>(ck.data_ptr()), static_cast<int8_t*>(cv.data_ptr()),
                 static_cast<__half*>(cks.data_ptr()), static_cast<__half*>(cvs.data_ptr())};
  const int n = (int)N.unwrap();
  CHECK_HOST(n >= 1 && locs.numel() == n);
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto go = [&](auto* l) {
    const auto* kp = static_cast<const uint4*>(k.data_ptr());
    const auto* vp = static_cast<const uint4*>(v.data_ptr());
    int *tg = static_cast<int*>(tags.data_ptr()), *sp = static_cast<int*>(stamp.data_ptr()), *ck_ = static_cast<int*>(clock.data_ptr());
    const int ns = (int)(L.unwrap() / WAYS), G = (int)G_.unwrap();
    if (n <= 16) put_kernel<<<1, 256, 0, st>>>(l, kp, vp, ln, tg, sp, ck_, n, ns, G);
    else put_many_kernel<<<(n + 7) / 8, 256, 0, st>>>(l, kp, vp, ln, tg, sp, ck_, n, ns, G);
  };
  if (locs.dtype().bits == 64) go(static_cast<const int64_t*>(locs.data_ptr()));
  else go(static_cast<const int*>(locs.data_ptr()));
  CHECK_CUDA(cudaGetLastError());
}

/// KV head g of requests req [B] (tokens cu[b] .. cu[b + 1], cu [B + 1] int32) into out: uint8 scratch of
/// total * 544 bytes = K [total, 256] int8, V, K scales [total, 8] fp16, V scales.
inline void hot_pack_pascal_run(
    tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView ck, tvm::ffi::TensorView cv, tvm::ffi::TensorView cks,
    tvm::ffi::TensorView cvs, tvm::ffi::TensorView tags, tvm::ffi::TensorView stamp, tvm::ffi::TensorView clock,
    tvm::ffi::TensorView r2t, tvm::ffi::TensorView req, tvm::ffi::TensorView cu, tvm::ffi::TensorView out, int64_t total, int64_t g) {
  using namespace host;
  using namespace hot_attn_pascal;
  CHECK_HOST(k.size(2) == 256 && ck.size(2) == 256 && k.size(1) == ck.size(1) && k.dtype().bits == 16 && ck.dtype().bits == 8);
  CHECK_HOST(out.size(0) >= total * 544 && r2t.dtype().bits == 32 && req.dtype().bits == 32 && cu.dtype().bits == 32);
  const Lines ln{static_cast<int8_t*>(ck.data_ptr()), static_cast<int8_t*>(cv.data_ptr()),
                 static_cast<__half*>(cks.data_ptr()), static_cast<__half*>(cvs.data_ptr())};
  int8_t* o = static_cast<int8_t*>(out.data_ptr());
  const Lines to{o, o + total * 256, reinterpret_cast<__half*>(o + total * 512), reinterpret_cast<__half*>(o + total * 528)};
  const auto st = LaunchKernel::resolve_device(ck.device());
  const auto I = [](tvm::ffi::TensorView& t) { return static_cast<int*>(t.data_ptr()); };
  pack_kernel<<<(total + 7) / 8, 256, 0, st>>>(
      static_cast<const uint4*>(k.data_ptr()), static_cast<const uint4*>(v.data_ptr()), ln, to, I(tags), I(stamp), I(clock),
      I(r2t), r2t.stride(0), I(req), I(cu), (int)req.size(0), (int)(ck.size(0) / WAYS), (int)ck.size(1), (int)g);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
