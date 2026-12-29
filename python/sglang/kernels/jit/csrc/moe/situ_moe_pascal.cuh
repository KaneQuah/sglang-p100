// Gated SiTU experts (Inkling 2) for Pascal, with NVFP4 (ggml type 40) or fp16 weights:
//
//   h[j]   = b tanh(g / b) sigmoid(g) * l tanh(u / l),  g = x . W1[e, j],  u = x . W1[e, I + j]
//   out[n] = sum over the token's routes of weight * (h . W2[e, n])
//
// up_kernel and down_kernel take a few tokens and read an expert once per route. Their warps have the next
// row on the way while they multiply one: in a decode step every weight comes from memory. tile_kernel takes
// a prompt chunk grouped by expert (gguf_moe_pf_tiles.cuh) and decodes a weight once per tile of routes.
//
// NVFP4 rows are blocks of 64 columns in 36 bytes: the E4M3 scales of 4 groups of 16 columns, then 8 bytes a
// group, whose low nibbles are columns 0-7 and whose high nibbles are columns 8-15. Each expert's matrix also
// has an fp32 scale. All products are fp16: they are summed 8 or 16 at a time before the fp32 sums.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include "gguf_moe_pf_tiles.cuh"
#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {
namespace situ_moe {

constexpr int kF16 = 1, kNvfp4 = 40;
constexpr int kWarps = 8;

template <int TY>
__device__ __host__ __forceinline__ constexpr int row_bytes(int K) {
  return TY == kF16 ? 2 * K : K / 64 * 36;
}

// PRMT with all four bits of each selector: __byte_perm ignores the top one, which repeats the byte's sign.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ __half2 as_half2(uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}

// The low 16 bits of q hold columns c, c + 8, c + 1, c + 9: their values as fp16 pairs (c, c + 1), (c + 8, c + 9).
__device__ __forceinline__ void nibbles(uint32_t q, __half2& lo, __half2& hi) {
  // high bytes of 0 .5 1 1.5 2 3 4 6 in fp16 (the low bytes are 0), with the sign set; cleared where bit 3 is
  const uint32_t v = __byte_perm(0xBEBCB880u, 0xC6C4C2C0u, q) ^ (prmt(0x40404040u, 0x40404040u, q) << 1);
  lo = as_half2(__byte_perm(v, 0u, 0x2404));
  hi = as_half2(__byte_perm(v, 0u, 0x3414));
}

__device__ __forceinline__ float situ(float g, float u, float b, float l) {
  return b * tanhf(g / b) / (1.f + expf(-g)) * (l * tanhf(u / l));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---------------------------------------------------------------- a few tokens
// Inputs in shared memory as fp16, scaled by a power of 2 to a largest value of 512 to 1024: 8 products with
// NVFP4's values, at most 6, then stay in range. Group g of 16 columns is a[g], b[g]. For NVFP4 the pairs are in
// the order nibbles() makes them, columns 0 8 2 10 and 4 12 6 14; for fp16 in their own.
struct Staged {
  uint4* a;
  uint4* b;
  float* unit;  // what a product is worth
  float* tops;
};
__device__ __host__ __forceinline__ constexpr int staged_bytes(int groups) {
  return 32 * groups + 16 + 4 * kWarps;
}
__device__ __forceinline__ Staged staged(uint8_t* smem, int groups) {
  Staged s;
  s.a = reinterpret_cast<uint4*>(smem);
  s.b = s.a + groups;
  s.unit = reinterpret_cast<float*>(s.b + groups);
  s.tops = s.unit + 4;
  return s;
}

__device__ __forceinline__ float top2(uint32_t v, float top) {
  const float2 f = __half22float2(as_half2(v));
  return fmaxf(top, fmaxf(fabsf(f.x), fabsf(f.y)));
}

// Ends with a barrier.
template <int TY, int GROUPS>
__device__ __forceinline__ void stage(Staged s, const __half* __restrict__ x) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float top = 0.f;
  for (int g = threadIdx.x; g < GROUPS; g += blockDim.x) {
    const uint4* from = reinterpret_cast<const uint4*>(x) + 2 * g;
    const uint4 p = from[0], q = from[1];
    top = top2(p.w, top2(p.z, top2(p.y, top2(p.x, top))));
    top = top2(q.w, top2(q.z, top2(q.y, top2(q.x, top))));
    s.a[g] = TY == kF16 ? p : make_uint4(p.x, q.x, p.y, q.y);
    s.b[g] = TY == kF16 ? q : make_uint4(p.z, q.z, p.w, q.w);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
  if (lane == 0) s.tops[warp] = top;
  __syncthreads();
  top = 0.f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w)
    top = fmaxf(top, s.tops[w]);
  // 2^k as two exact fp16 factors
  const int k = min(9 - ((__float_as_int(top) >> 23) - 127), 28), k0 = min(k, 14);
  const __half2 up0 = __float2half2_rn(__int_as_float((k0 + 127) << 23));
  const __half2 up1 = __float2half2_rn(__int_as_float((k - k0 + 127) << 23));
  const auto scale = [&](uint4 v) {
    uint32_t* u = &v.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 h = __hmul2(__hmul2(as_half2(u[i]), up0), up1);
      u[i] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return v;
  };
  for (int g = threadIdx.x; g < GROUPS; g += blockDim.x) {
    s.a[g] = scale(s.a[g]);
    s.b[g] = scale(s.b[g]);
  }
  if (threadIdx.x == 0) s.unit[0] = __int_as_float((127 - k) << 23);
  __syncthreads();
}

// Group g of an NVFP4 row in shared memory, times its staged columns.
__device__ __forceinline__ float nvfp4_group(const uint8_t* row, int g, const uint4& a, const uint4& b) {
  const uint8_t* block = row + 36 * (g >> 2);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(block + 4 + 8 * (g & 3));
  const uint32_t q0 = q[0], q1 = q[1];
  // E4M3's bits as fp32's: 2^120 corrects the exponent, also of the subnormals
  const float scale = __int_as_float((uint32_t)block[g & 3] << 20) * 0x1p120f;
  __half2 w[8];
  nibbles(q0, w[0], w[1]);
  nibbles(q0 >> 16, w[2], w[3]);
  nibbles(q1, w[4], w[5]);
  nibbles(q1 >> 16, w[6], w[7]);
  __half2 d = __hmul2(w[0], as_half2(a.x));
  d = __hfma2(w[1], as_half2(a.y), d);
  d = __hfma2(w[2], as_half2(a.z), d);
  d = __hfma2(w[3], as_half2(a.w), d);
  d = __hfma2(w[4], as_half2(b.x), d);
  d = __hfma2(w[5], as_half2(b.y), d);
  d = __hfma2(w[6], as_half2(b.z), d);
  d = __hfma2(w[7], as_half2(b.w), d);
  const float2 f = __half22float2(d);
  return scale * (f.x + f.y);
}

// 8 fp16 weights times staged columns, summed in fp32
__device__ __forceinline__ float f16_word(uint4 w, uint4 x, float acc) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 p = __half22float2(as_half2((&w.x)[i])), q = __half22float2(as_half2((&x.x)[i]));
    acc = fmaf(p.y, q.y, fmaf(p.x, q.x, acc));
  }
  return acc;
}

// grid (blocks a route, routes): h[p] of route p, zeros for a negative id
template <int TY, int K, int I, int TOPK>
__global__ void __launch_bounds__(kWarps * 32) up_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    __half* __restrict__ h,
    float beta,
    float linear_beta) {
  constexpr int RB = row_bytes<TY>(K), G = K / 16;
  constexpr int ROW_SMEM = TY == kF16 ? 0 : (RB + 15) / 16 * 16 + 16, LOADS = (ROW_SMEM + 511) / 512;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps;
  const int p = blockIdx.y, e = ids[p];
  int j = blockIdx.x * kWarps + warp;
  __half* out = h + (int64_t)p * I;
  if (e < 0) {
    for (; j < I; j += stride)
      if (lane == 0) out[j] = __float2half(0.f);
    return;
  }
  const uint8_t* we = w + (int64_t)e * (2 * I) * RB;
  uint8_t* ws = smem + warp * ROW_SMEM;
  uint4 next[LOADS > 0 ? LOADS : 1];
  const uint8_t* at = we;
  const auto fetch = [&](int row) {
    at = we + (int64_t)row * RB;
    const int off = (int)(reinterpret_cast<uintptr_t>(at) & 15);
#pragma unroll
    for (int i = 0; i < LOADS; ++i)
      if (512 * i + 16 * lane < RB + off) next[i] = __ldcg(reinterpret_cast<const uint4*>(at - off) + 32 * i + lane);
  };
  if (j < I) fetch(j);
  const Staged xs = staged(smem + kWarps * ROW_SMEM, G);
  stage<TY, G>(xs, x + (int64_t)(p / TOPK) * K);
  const float unit = scales[e] * xs.unit[0];
  bool up = false;
  float gate = 0.f;
  while (j < I) {
    const int row = j;
    const bool is_up = up;
    const uint8_t* direct = at;
    const int off = (int)(reinterpret_cast<uintptr_t>(at) & 15);
#pragma unroll
    for (int i = 0; i < LOADS; ++i)
      if (512 * i + 16 * lane < RB + off) reinterpret_cast<uint4*>(ws)[32 * i + lane] = next[i];
    if (up) j += stride;
    up = !up;
    if (j < I) fetch(up ? I + j : j);
    float acc = 0.f;
    if constexpr (TY == kF16) {
#pragma unroll 4
      for (int i = lane; i < 2 * G; i += 32)
        acc = f16_word(__ldcg(reinterpret_cast<const uint4*>(direct) + i), i & 1 ? xs.b[i >> 1] : xs.a[i >> 1], acc);
    } else {
      __syncwarp();
#pragma unroll
      for (int g = lane; g < G; g += 32)
        acc += nvfp4_group(ws + off, g, xs.a[g], xs.b[g]);
      __syncwarp();
    }
    acc = warp_sum(acc) * unit;
    if (!is_up)
      gate = acc;
    else if (lane == 0)
      out[row] = __float2half(situ(gate, acc, beta, linear_beta));
  }
}

// grid (blocks a token, tokens). A warp takes a row of all the token's experts, JOIN of them at a time, which
// fills its lanes better than one short row after another.
template <int TY, int N, int I, int TOPK>
__global__ void __launch_bounds__(kWarps * 32) down_kernel(
    const __half* __restrict__ h,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    const float* __restrict__ wts,
    __half* __restrict__ out) {
  constexpr int RB = row_bytes<TY>(I), G = I / 16;
  constexpr int JOIN = TY == kF16 ? TOPK : TOPK < 4 ? TOPK : 4, ROUNDS = (TOPK + JOIN - 1) / JOIN;
  // 16-byte words that hold one row, wherever it starts
  constexpr int WORDS = TY == kF16 ? RB / 16 : (RB + 12 + 15) / 16;
  constexpr int LOADS = TY == kF16 ? 0 : (JOIN * WORDS + 31) / 32, ROW_SMEM = TY == kF16 ? 0 : 16 * JOIN * WORDS;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps, t = blockIdx.y;
  int n = blockIdx.x * kWarps + warp, round = 0;
  uint8_t* ws = smem + warp * ROW_SMEM;
  const uint8_t** we = reinterpret_cast<const uint8_t**>(smem + kWarps * ROW_SMEM);
  float* unit = reinterpret_cast<float*>(we + TOPK);
  if (threadIdx.x < TOPK) {
    const int e = ids[t * TOPK + threadIdx.x];
    we[threadIdx.x] = w + (int64_t)max(e, 0) * N * RB;
    unit[threadIdx.x] = e < 0 ? 0.f : wts[t * TOPK + threadIdx.x] * scales[e];
  }
  __syncthreads();
  uint4 next[LOADS > 0 ? LOADS : 1];
  const auto fetch = [&]() {
#pragma unroll
    for (int i = 0; i < LOADS; ++i) {
      const int word = 32 * i + lane, k = round * JOIN + word / WORDS;
      if (word >= JOIN * WORDS || k >= TOPK) continue;
      const uintptr_t row = reinterpret_cast<uintptr_t>(we[k]) + (int64_t)n * RB;
      if ((int)(row & 15) + RB > 16 * (word % WORDS))
        next[i] = __ldcg(reinterpret_cast<const uint4*>(row & ~(uintptr_t)15) + word % WORDS);
    }
  };
  if (n < N) fetch();
  const Staged xs = staged(smem + kWarps * ROW_SMEM + (TOPK * 12 + 15) / 16 * 16, TOPK * G);
  stage<TY, TOPK * G>(xs, h + (int64_t)t * TOPK * I);
  float acc = 0.f;
  while (n < N) {
    const int row = n, r = round;
#pragma unroll
    for (int i = 0; i < LOADS; ++i)
      if (32 * i + lane < JOIN * WORDS) reinterpret_cast<uint4*>(ws)[32 * i + lane] = next[i];
    if (++round == ROUNDS) round = 0, n += stride;
    if (n < N) fetch();
    if constexpr (TY == kF16) {
#pragma unroll 4
      for (int i = lane; i < TOPK * WORDS; i += 32) {
        const int k = i / WORDS;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(we[k] + (int64_t)row * RB) + i % WORDS);
        acc += unit[k] * f16_word(v, i & 1 ? xs.b[i >> 1] : xs.a[i >> 1], 0.f);
      }
    } else {
      __syncwarp();
#pragma unroll
      for (int g = lane; g < JOIN * G; g += 32) {
        const int join = g / G, k = r * JOIN + join, x = r * JOIN * G + g;
        if (k >= TOPK) break;
        const int off = (int)((reinterpret_cast<uintptr_t>(we[k]) + (int64_t)row * RB) & 15);
        acc += unit[k] * nvfp4_group(ws + 16 * WORDS * join + off, g % G, xs.a[x], xs.b[x]);
      }
      __syncwarp();
    }
    if (r == ROUNDS - 1) {
      acc = warp_sum(acc) * xs.unit[0];
      if (lane == 0) out[(int64_t)t * N + row] = __float2half(acc);
      acc = 0.f;
    }
  }
}

// ---------------------------------------------------------------- a prompt chunk
// 16 columns of a weight row, in fp16. NVFP4's block scale is folded in, times 2^-8 to keep sums in range.
template <int TY>
struct RowReader {
  const uint8_t* row;
  uint32_t v[TY == kF16 ? 8 : 9];  // 16 columns, or a block of 64

  __device__ __forceinline__ void load(int step) {
    if constexpr (TY == kF16) {
      const uint4* p = reinterpret_cast<const uint4*>(row) + 2 * step;
      const uint4 a = __ldg(p), b = __ldg(p + 1);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    } else if ((step & 3) == 0) {
      const uint32_t* p = reinterpret_cast<const uint32_t*>(row) + 9 * (step >> 2);
#pragma unroll
      for (int i = 0; i < 9; ++i)
        v[i] = __ldg(p + i);
    }
  }
  // The values of the current step; call once a step.
  __device__ __forceinline__ void pairs(__half2 (&w)[8]) {
    if constexpr (TY == kF16) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        w[i] = as_half2(v[i]);
    } else {
      const uint32_t q0 = v[1], q1 = v[2];
      // E4M3's bits as fp16's have an exponent 8 too small
      const uint32_t s = (v[0] & 127u) << 7;
      const __half2 scale = as_half2(s | (s << 16));
      nibbles(q0, w[0], w[4]);
      nibbles(q0 >> 16, w[1], w[5]);
      nibbles(q1, w[2], w[6]);
      nibbles(q1 >> 16, w[3], w[7]);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        w[i] = __hmul2(w[i], scale);
      // The block's next group moves up: an index would put v into local memory.
      v[0] >>= 8;
#pragma unroll
      for (int i = 1; i < 7; ++i)
        v[i] = v[i + 2];
    }
  }
};

constexpr int kThreads = 256;
constexpr int KS = 16;   // columns a step
constexpr int BN = 256;  // weight rows a block: 128 gate and 128 up rows, or 256 down rows

// Up: A = x [T, K], h [P, ROWS] of the gate rows j and the up rows ROWS + j. Down: A = h [P, K], y [P, ROWS] times
// the route's weight. P is a route's place in the list sorted by expert. grid (tiles, ROWS / 128 or ROWS / 256)
// Thread (ty, tx) owns tokens ty * TM .. and rows tx * 4 .. + 3 of each half of the block.
template <int TY, bool DOWN, int BT, int K, int ROWS>
__global__ void __launch_bounds__(kThreads, 2) tile_kernel(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scales,
    const int32_t* __restrict__ list,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ ntiles,
    const float* __restrict__ wts,
    __half* __restrict__ out,
    int topk,
    float beta,
    float linear_beta) {
  constexpr int TM = BT / 8, RB = row_bytes<TY>(K), STEPS = K / KS;
  __shared__ __align__(16) __half As[KS][BT];
  __shared__ __align__(16) __half Ws[KS][BN];
  if ((int)blockIdx.x >= ntiles[0]) return;
  const int4 tile = tiles[blockIdx.x];
  const int e = tile.x, p0 = tile.y, cnt = tile.z;
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
  const int first = blockIdx.y * (DOWN ? BN : BN / 2);  // the block's first output column

  const int col = DOWN ? first + tid : first + (tid & 127);
  const bool has_row = col < ROWS;
  RowReader<TY> reader;
  reader.row = W + (int64_t)e * (DOWN ? ROWS : 2 * ROWS) * RB + (int64_t)(DOWN || tid < 128 ? col : ROWS + col) * RB;
  constexpr int AV = BT * KS / kThreads;  // inputs a thread stages: 2 (BT 32) or 4 (BT 64)
  constexpr int ATH = KS / AV;            // threads per input row
  const int am = tid / ATH, ak = (tid % ATH) * AV;
  const __half* arow = nullptr;
  if (am < cnt) arow = A + (int64_t)(DOWN ? p0 + am : list[p0 + am] / topk) * K;

  float acc[TM][8];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int c = 0; c < 8; ++c)
      acc[i][c] = 0.f;

  if (has_row) reader.load(0);
  for (int step = 0; step < STEPS; ++step) {
    __half2 v[8];
    if (has_row) {
      reader.pairs(v);
      if (step + 1 < STEPS) reader.load(step + 1);  // in flight during this step
    }
    __half2 av[AV / 2];
    if (arow) {
#pragma unroll
      for (int i = 0; i < AV / 2; ++i)
        av[i] = reinterpret_cast<const __half2*>(arow + step * KS + ak)[i];
    }
    __syncthreads();  // the previous step's reads are done
    if (has_row) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        Ws[2 * i][tid] = __low2half(v[i]);
        Ws[2 * i + 1][tid] = __high2half(v[i]);
      }
    }
    if (arow) {
#pragma unroll
      for (int i = 0; i < AV / 2; ++i) {
        As[ak + 2 * i][am] = __low2half(av[i]);
        As[ak + 2 * i + 1][am] = __high2half(av[i]);
      }
    }
    __syncthreads();
    if (ty * TM >= cnt) continue;
    __half2 sum[TM][4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        sum[i][c] = as_half2(0u);
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      const uint2 u0 = *reinterpret_cast<const uint2*>(&Ws[k][tx * 4]);
      const uint2 u1 = *reinterpret_cast<const uint2*>(&Ws[k][128 + tx * 4]);
      const __half2 w[4] = {as_half2(u0.x), as_half2(u0.y), as_half2(u1.x), as_half2(u1.y)};
#pragma unroll
      for (int i = 0; i < TM; i += 2) {
        const __half2 a = *reinterpret_cast<const __half2*>(&As[k][ty * TM + i]);
        const __half2 a0 = __low2half2(a), a1 = __high2half2(a);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          sum[i][c] = __hfma2(a0, w[c], sum[i][c]);
          sum[i + 1][c] = __hfma2(a1, w[c], sum[i + 1][c]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 f = __half22float2(sum[i][c]);
        acc[i][2 * c] += f.x;
        acc[i][2 * c + 1] += f.y;
      }
  }

  const float unit = scales[e] * (TY == kF16 ? 1.f : 256.f);
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = ty * TM + i;
    if (m >= cnt) break;
    __half* o = out + (int64_t)(p0 + m) * ROWS + first + 4 * tx;
    const int at = first + 4 * tx;
    if constexpr (DOWN) {
      const float s = unit * wts[list[p0 + m]];
      if (at < ROWS) gguf_moe_pf::store4(o, s * acc[i][0], s * acc[i][1], s * acc[i][2], s * acc[i][3]);
      if (at + 128 < ROWS) gguf_moe_pf::store4(o + 128, s * acc[i][4], s * acc[i][5], s * acc[i][6], s * acc[i][7]);
    } else if (at < ROWS) {
      float r[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        r[c] = situ(unit * acc[i][c], unit * acc[i][4 + c], beta, linear_beta);
      gguf_moe_pf::store4(o, r[0], r[1], r[2], r[3]);
    }
  }
}

struct Args {
  int T, S;
  const __half* x;
  const uint8_t *w1, *w2;
  const float *s1, *s2;
  const int32_t* ids;
  const float* wts;
  __half* h;
  __half* out;
  cudaStream_t stream;
};

// x and out [T, K] fp16; w1 [E, 2 I, row], w2 [E, K, row] u8 or fp16; s1, s2 [E]; ids, wts [T, TOPK]; h [T * TOPK, I]
template <int TY1, int TY2, int K, int I, int TOPK>
Args check(
    const tvm::ffi::TensorView& x,
    const tvm::ffi::TensorView& w1,
    const tvm::ffi::TensorView& s1,
    const tvm::ffi::TensorView& w2,
    const tvm::ffi::TensorView& s2,
    const tvm::ffi::TensorView& ids,
    const tvm::ffi::TensorView& wts,
    const tvm::ffi::TensorView& h,
    const tvm::ffi::TensorView& out,
    int64_t& experts) {
  using namespace host;
  static_assert((TY1 == kF16 || TY1 == kNvfp4) && (TY2 == kF16 || TY2 == kNvfp4));
  static_assert(K % 64 == 0 && I % 64 == 0);
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, E = SymbolicSize{"experts"}, S = SymbolicSize{"routes"};
  TensorMatcher({T, K})  //
      .with_dtype<fp16_t>()
      .template with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(x)
      .verify(out);
  const auto weights = [&](const tvm::ffi::TensorView& w, int type, int64_t rows, int64_t columns) {
    if (type == kF16)
      TensorMatcher({E, rows, columns}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(w);
    else
      TensorMatcher({E, rows, (int64_t)row_bytes<kNvfp4>((int)columns)})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(4)
          .verify(w);
  };
  weights(w1, TY1, 2 * I, K);
  weights(w2, TY2, K, I);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device).verify(s1).verify(s2);
  TensorMatcher({T, TOPK}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T, TOPK}).with_dtype<fp32_t>().with_device(device).verify(wts);
  TensorMatcher({S, I}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(h);
  CHECK_HOST(S.unwrap() == T.unwrap() * TOPK) << "situ_moe: " << S.unwrap() << " routes";
  experts = E.unwrap();
  return {
      (int)T.unwrap(),
      (int)S.unwrap(),
      static_cast<const __half*>(x.data_ptr()),
      static_cast<const uint8_t*>(w1.data_ptr()),
      static_cast<const uint8_t*>(w2.data_ptr()),
      static_cast<const float*>(s1.data_ptr()),
      static_cast<const float*>(s2.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(wts.data_ptr()),
      static_cast<__half*>(h.data_ptr()),
      static_cast<__half*>(out.data_ptr()),
      LaunchKernel::resolve_device(device.unwrap())};
}

}  // namespace situ_moe

/// The experts of a few tokens. h is scratch; blocks: the most a launch should have while the tokens allow it.
template <int TY1, int TY2, int K, int I, int TOPK>
void situ_moe_routes_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView s1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView out,
    double beta,
    double linear_beta,
    int64_t blocks) {
  using namespace situ_moe;
  int64_t experts;
  const Args a = check<TY1, TY2, K, I, TOPK>(x, w1, s1, w2, s2, ids, wts, h, out, experts);
  if (a.T == 0) return;
  const auto grid = [&](int rows, int items) {
    const int64_t most = (rows + kWarps - 1) / kWarps;
    return dim3((uint32_t)std::max<int64_t>(1, std::min<int64_t>(blocks / items, most)), (uint32_t)items);
  };
  constexpr int kUpRow = TY1 == kF16 ? 0 : (row_bytes<TY1>(K) + 15) / 16 * 16 + 16;
  constexpr int kUpSmem = kWarps * kUpRow + staged_bytes(K / 16);
  constexpr int kJoin = TOPK < 4 ? TOPK : 4;
  constexpr int kDownRow = TY2 == kF16 ? 0 : 16 * kJoin * ((row_bytes<TY2>(I) + 12 + 15) / 16);
  constexpr int kDownSmem = kWarps * kDownRow + (TOPK * 12 + 15) / 16 * 16 + staged_bytes(TOPK * I / 16);
  static_assert(kUpSmem <= 48 * 1024 && kDownSmem <= 48 * 1024);
  up_kernel<TY1, K, I, TOPK><<<grid(I, a.S), kWarps * 32, kUpSmem, a.stream>>>(
      a.x, a.w1, a.s1, a.ids, a.h, (float)beta, (float)linear_beta);
  CHECK_CUDA(cudaGetLastError()) << "situ_moe up";
  down_kernel<TY2, K, I, TOPK><<<grid(K, a.T), kWarps * 32, kDownSmem, a.stream>>>(
      a.h, a.w2, a.s2, a.ids, a.wts, a.out);
  CHECK_CUDA(cudaGetLastError()) << "situ_moe down";
}

/// The experts of a prompt chunk, grouped by expert. Scratch: ints [2 S + 1], tiles [max tiles, 4], h, y [S, K] fp16.
template <int TY1, int TY2, int K, int I, int TOPK, int BT>
void situ_moe_grouped_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView s1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ints,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView y,
    double beta,
    double linear_beta) {
  using namespace host;
  using namespace situ_moe;
  int64_t experts;
  const Args a = check<TY1, TY2, K, I, TOPK>(x, w1, s1, w2, s2, ids, wts, h, out, experts);
  const int E = (int)experts, max_tiles = (a.S + BT - 1) / BT + E;
  CHECK_HOST(E <= 4096) << "situ_moe: " << E << " experts";
  TensorMatcher({2 * (int64_t)a.S + 1}).with_dtype<int32_t>().verify(ints);
  TensorMatcher({(int64_t)max_tiles, 4}).with_dtype<int32_t>().ensure_alignment(16).verify(tiles);
  TensorMatcher({(int64_t)a.S, K}).with_dtype<fp16_t>().ensure_alignment(16).verify(y);
  if (a.T == 0) return;
  auto* list = static_cast<int32_t*>(ints.data_ptr());
  auto* pos = list + a.S;
  auto* ntiles = pos + a.S;
  auto* tile = static_cast<int4*>(tiles.data_ptr());
  auto* yp = static_cast<__half*>(y.data_ptr());
  gguf_moe_pf::prep_kernel<<<1, 1024, 3 * E * sizeof(int), a.stream>>>(a.ids, a.S, E, BT, list, pos, tile, ntiles);
  tile_kernel<TY1, false, BT, K, I><<<dim3(max_tiles, (I + 127) / 128), kThreads, 0, a.stream>>>(
      a.x, a.w1, a.s1, list, tile, ntiles, a.wts, a.h, TOPK, (float)beta, (float)linear_beta);
  tile_kernel<TY2, true, BT, I, K><<<dim3(max_tiles, (K + 255) / 256), kThreads, 0, a.stream>>>(
      a.h, a.w2, a.s2, list, tile, ntiles, a.wts, yp, TOPK, 0.f, 0.f);
  gguf_moe_pf::sum_kernel<<<a.T, 256, 0, a.stream>>>(yp, pos, a.out, K, TOPK);
  CHECK_CUDA(cudaGetLastError()) << "situ_moe grouped";
}

}  // namespace sglang
