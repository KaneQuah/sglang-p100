// GGUF routed experts for prefill on Pascal (sm_60): grouped by expert, the
// weights decoded once per (expert, token tile) into shared memory, fp32 FMA.
//
// The old prefill path ran each local expert as its own dequantize-to-fp16 +
// cuBLAS pair (about 10 launches and a host sync per expert per layer: ~1300
// launches a layer at 128 local experts). Here a chunk's (token, choice) slots
// are sorted by expert on the card (prep_kernel, one block), and two GEMM
// kernels walk the (expert, token tile) list:
//
//   gate_up: h[p, j] = silu(x[t] . W1[e, j]) * (x[t] . W1[e, I + j])     (fp32)
//   down:    y[p, n] = wt[slot] * (h[p] . W2[e, n])                        (fp32)
//   sum:     out[t, n] = sum_k y[pos[t*topk + k], n]                       (fp16)
//
// p is the slot's position in the expert-sorted list; slots routed to another
// EP rank's experts (id < 0) are skipped. Each output row is the same fp32 dot
// in the same k order whatever tile it lands in, so the result does not depend
// on the order the atomics in prep_kernel produce.
//
// Weight formats: Q4_K (12), Q5_K (13) for gate_up and down, and Q6R (114,
// Q6_K rows of K = 512 repacked by sglang.srt.pascal.moe_gguf.repack_q6k_down)
// for down.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include "gguf_iq_lane.cuh"
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

namespace sglang {
namespace gguf_moe_pf {

constexpr int kThreads = 256;
constexpr int KS = 16;   // k columns a step
constexpr int BN = 256;  // weight rows a block (gate_up: 128 gate + 128 up)

// ---------------------------------------------------------------- routing prep
// ids [S] local expert or -1. list[p] = slot, pos[slot] = p or -1,
// tiles[i] = (expert, start p, count, 0), ntiles[0] = number of tiles.
__global__ void __launch_bounds__(1024) prep_kernel(
    const int32_t* __restrict__ ids,
    int S,
    int E,
    int BT,
    int32_t* __restrict__ list,
    int32_t* __restrict__ pos,
    int4* __restrict__ tiles,
    int32_t* __restrict__ ntiles) {
  extern __shared__ int sm[];
  int* cnt = sm;
  int* off = sm + E;
  int* toff = sm + 2 * E;
  for (int i = threadIdx.x; i < E; i += blockDim.x)
    cnt[i] = 0;
  __syncthreads();
  for (int s = threadIdx.x; s < S; s += blockDim.x) {
    const int e = ids[s];
    if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int o = 0, t = 0;
    for (int e = 0; e < E; ++e) {
      off[e] = o;
      toff[e] = t;
      o += cnt[e];
      t += (cnt[e] + BT - 1) / BT;
    }
    ntiles[0] = t;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    const int c = cnt[e];
    for (int k = 0; k * BT < c; ++k)
      tiles[toff[e] + k] = make_int4(e, off[e] + k * BT, min(BT, c - k * BT), 0);
    cnt[e] = off[e];  // becomes the fill cursor
  }
  __syncthreads();
  for (int s = threadIdx.x; s < S; s += blockDim.x) {
    const int e = ids[s];
    if (e >= 0 && e < E) {
      const int p = atomicAdd(&cnt[e], 1);
      list[p] = s;
      pos[s] = p;
    } else {
      pos[s] = -1;
    }
  }
}

// ---------------------------------------------------------------- weight decode
// 16 consecutive columns 16 * ks .. 16 * ks + 15 of a packed row: load_raw issues the
// (16-byte, L1-cached) loads, decode16 turns them into fp32 values, so the next
// step's loads can be in flight while this step computes.
// small int -> float without I2F (quarter rate on sm_60): 2^23 + x as a float, minus 2^23 (exact)
__device__ __forceinline__ float i2f(int x) {
  return __int_as_float(0x4B000000 | x) - 8388608.f;
}

struct Raw {
  uint4 hdr, q, h;
  uint32_t s;
  gguf_iq::L8 a, b;  // IQ / Q8_0 / IQ4_NL: the two groups of 8
};

template <int TY>
__device__ __forceinline__ void load_raw(const uint8_t* __restrict__ row, int ks, Raw& r, int NSB) {
  const int k32 = ks >> 1, l0 = 16 * (ks & 1);
  if constexpr (gguf_iq::is_l8x<TY>()) {
    const uint8_t* b = row + (k32 >> 3) * gguf_iq::sb_bytes<TY>();
    r.a = gguf_iq::lane8_raw<TY>(b, k32 & 7, 2 * (ks & 1));
    r.b = gguf_iq::lane8_raw<TY>(b, k32 & 7, 2 * (ks & 1) + 1);
  } else if constexpr (TY == 12 || TY == 13) {
    constexpr int B = TY == 12 ? 144 : 176;
    const uint8_t* b = row + (k32 >> 3) * B;
    const int j = k32 & 7;
    r.hdr = __ldg((const uint4*)b);  // d, dmin, scales[12]
    r.q = __ldg((const uint4*)(b + (TY == 12 ? 16 : 48) + 32 * (j >> 1) + l0));
    if constexpr (TY == 13) r.h = __ldg((const uint4*)(b + 16 + l0));
  } else {  // 114: Q6R row of NSB super-blocks (K = 256 NSB: 2 whole experts, 1 split across 2 ranks)
    const int sb = k32 >> 3, j = k32 & 7, n = j >> 2, q = j & 3;
    const uint8_t* base = row + 192 * sb;
    r.hdr = __ldg((const uint4*)(row + 192 * NSB + 16 * sb));        // int8 scales of the super-block
    r.s = __ldg((const unsigned short*)(row + 208 * NSB + 2 * sb));  // d
    r.q = __ldg((const uint4*)(base + 64 * n + 32 * (q & 1) + l0));
    r.h = __ldg((const uint4*)(base + 128 + 32 * n + l0));
  }
}

template <int TY>
__device__ __forceinline__ void decode16(const Raw& r, int ks, float (&v)[16]) {
  const int k32 = ks >> 1, l0 = 16 * (ks & 1);
  const uint32_t qw[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
  if constexpr (gguf_iq::is_l8x<TY>()) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = gguf_iq::l8_val(r.a, i);
      v[8 + i] = gguf_iq::l8_val(r.b, i);
    }
  } else if constexpr (TY == 12 || TY == 13) {
    const int j = k32 & 7;
    const float d = __half2float(__ushort_as_half((unsigned short)(r.hdr.x & 0xFFFF)));
    const float dmin = __half2float(__ushort_as_half((unsigned short)(r.hdr.x >> 16)));
    const int sh8 = 8 * (j & 3);
    const int by = (r.hdr.y >> sh8) & 255, bz = (r.hdr.z >> sh8) & 255, bw = (r.hdr.w >> sh8) & 255;
    const int sc = j < 4 ? (by & 63) : ((bw & 15) | ((by >> 6) << 4));
    const int m = j < 4 ? (bz & 63) : ((bw >> 4) | ((bz >> 6) << 4));
    const float a = d * sc, c = dmin * m;
    const int sh = 4 * (j & 1);
    const uint32_t hw[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int x = (qw[i >> 2] >> (8 * (i & 3) + sh)) & 15;
      if constexpr (TY == 13) x |= ((hw[i >> 2] >> (8 * (i & 3) + j)) & 1) << 4;
      v[i] = fmaf(a, i2f(x), -c);
    }
  } else {
    const int j = k32 & 7, n = j >> 2, q = j & 3;
    const int si = 8 * n + 2 * q + (l0 >> 4);
    const uint32_t sw[4] = {r.hdr.x, r.hdr.y, r.hdr.z, r.hdr.w};
    const float d = __half2float(__ushort_as_half((unsigned short)(r.s & 0xFFFF)));
    const float a = d * (float)(int8_t)((sw[si >> 2] >> (8 * (si & 3))) & 255);
    const uint32_t hw[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
    const int shl = 4 * (q >> 1), shh = 2 * q;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int lo = (qw[i >> 2] >> (8 * (i & 3) + shl)) & 15;
      const int hi = (hw[i >> 2] >> (8 * (i & 3) + shh)) & 3;
      v[i] = a * (i2f(lo | (hi << 4)) - 32.f);
    }
  }
}

__device__ __forceinline__ float4 load4(const __half* p) {
  const uint2 u = *(const uint2*)p;
  const float2 a = __half22float2(*(const __half2*)&u.x), b = __half22float2(*(const __half2*)&u.y);
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 load4(const float* p) {
  return *(const float4*)p;
}

__device__ __forceinline__ void store4(float* p, float a, float b, float c, float d) {
  *(float4*)p = make_float4(a, b, c, d);
}
__device__ __forceinline__ void store4(__half* p, float a, float b, float c, float d) {
  const __half2 u = __floats2half2_rn(a, b), v = __floats2half2_rn(c, d);
  *(uint2*)p = make_uint2(*(const uint32_t*)&u, *(const uint32_t*)&v);
}

// ---------------------------------------------------------------- grouped GEMM
// MODE 0 (gate_up): A = x [T, K] fp16 rows slot / topk; block y covers gate rows
//   j0 .. j0 + 127 and up rows I + j0 ..; writes h [P, I] fp32 = silu(g) * u.
// MODE 1 (down): A = h [P, K] fp32 rows p; block y covers rows n0 .. n0 + 255;
//   writes y [P, N] = out_scale * wt * dot.
// MODE 2 (ungated up): A = x rows as in 0, weight rows as in 1; writes h [P, N] =
//   out_scale * relu(clamp * tanh(dot / clamp))^2.
// Thread (ty, tx): tokens ty * TM .. + TM, columns tx * 4 .. + 4 and 128 + tx * 4 .. + 4.
template <int TY, int MODE, int BT, typename AT, bool H16, typename OT = float>
__global__ void __launch_bounds__(kThreads, 2) gemm_kernel(
    const AT* __restrict__ A,
    int lda,
    const uint8_t* __restrict__ W,
    long eb,
    int rb,
    const int32_t* __restrict__ list,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ ntiles,
    const float* __restrict__ wts,
    OT* __restrict__ out,
    int ldo,
    int K,
    int I,
    int topk,
    float out_scale = 1.f,
    float clamp = 0.f) {
  constexpr int TM = BT / 8;
  // H16: tiles in fp16 and HFMA2 (twice the fp32 rate on sm_60) with fp16 sums over a
  // k-step of 16 columns, folded into the fp32 accumulators after every step
  using ST = std::conditional_t<H16, __half, float>;
  __shared__ __align__(16) ST As[KS][BT];
  __shared__ __align__(16) ST Ws[KS][BN];
  if ((int)blockIdx.x >= ntiles[0]) return;
  const int4 tile = tiles[blockIdx.x];
  const int e = tile.x, p0 = tile.y, cnt = tile.z;
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;

  // this thread's weight row (decode) and A row (staging)
  int wrow;
  if constexpr (MODE == 0) {
    const int j0 = blockIdx.y * 128;
    const int j = min(j0 + (tid & 127), I - 1);  // I may end inside the last block
    wrow = tid < 128 ? j : I + j;
  } else {
    wrow = blockIdx.y * BN + tid;
  }
  const uint8_t* wr = W + e * eb + (long)wrow * rb;
  constexpr int AV = BT * KS / kThreads;  // A values a thread stages: 2 (BT 32) or 4 (BT 64)
  constexpr int ATH = KS / AV;            // threads per A row
  const int am = tid / ATH, ak = (tid % ATH) * AV;
  const AT* arow = nullptr;
  if (am < cnt) {
    const int p = p0 + am;
    arow = MODE != 1 ? A + (long)(list[p] / topk) * lda : A + (long)p * lda;
  }

  float acc[TM][8];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int c = 0; c < 8; ++c)
      acc[i][c] = 0.f;

  const int nks = K / KS;
  Raw raw;
  load_raw<TY>(wr, 0, raw, K >> 8);
  for (int ks = 0; ks < nks; ++ks) {
    float v[16];
    decode16<TY>(raw, ks, v);
    if (ks + 1 < nks) load_raw<TY>(wr, ks + 1, raw, K >> 8);  // in flight during this step
    float av[AV];
    if (arow) {
      if constexpr (AV == 4) {
        const float4 f = load4(arow + ks * KS + ak);
        av[0] = f.x, av[1] = f.y, av[2] = f.z, av[3] = f.w;
      } else {
#pragma unroll
        for (int i = 0; i < AV; ++i)
          av[i] = (float)arow[ks * KS + ak + i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < AV; ++i)
        av[i] = 0.f;
    }
    __syncthreads();  // previous step's reads are done
#pragma unroll
    for (int i = 0; i < 16; ++i)
      Ws[i][tid] = (ST)v[i];
#pragma unroll
    for (int i = 0; i < AV; ++i)
      As[ak + i][am] = (ST)av[i];
    __syncthreads();
    if (ty * TM >= cnt) continue;  // a warp is one token group: skip the FMAs of empty rows
    if constexpr (H16) {
      half2 hacc[TM][4];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          hacc[i][c] = __float2half2_rn(0.f);
#pragma unroll
      for (int k = 0; k < KS; ++k) {
        half2 ap[TM / 2];
#pragma unroll
        for (int i = 0; i < TM; i += 4) {
          const uint2 u = *(const uint2*)&As[k][ty * TM + i];
          ap[i / 2] = *(const half2*)&u.x;
          ap[i / 2 + 1] = *(const half2*)&u.y;
        }
        const uint2 u0 = *(const uint2*)&Ws[k][tx * 4];
        const uint2 u1 = *(const uint2*)&Ws[k][128 + tx * 4];
        const half2 w[4] = {*(const half2*)&u0.x, *(const half2*)&u0.y, *(const half2*)&u1.x, *(const half2*)&u1.y};
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          const half2 a2 = (i & 1) ? __high2half2(ap[i / 2]) : __low2half2(ap[i / 2]);
#pragma unroll
          for (int c = 0; c < 4; ++c)
            hacc[i][c] = __hfma2(a2, w[c], hacc[i][c]);
        }
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 f = __half22float2(hacc[i][c]);
          acc[i][2 * c] += f.x;
          acc[i][2 * c + 1] += f.y;
        }
      continue;
    }
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      float a[TM];
#pragma unroll
      for (int i = 0; i < TM; i += 4) {
        const float4 f = *(const float4*)&As[k][ty * TM + i];
        a[i] = f.x, a[i + 1] = f.y, a[i + 2] = f.z, a[i + 3] = f.w;
      }
      const float4 w0 = *(const float4*)&Ws[k][tx * 4];  // (fp32 tiles)
      const float4 w1 = *(const float4*)&Ws[k][128 + tx * 4];
      const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int c = 0; c < 8; ++c)
          acc[i][c] = fmaf(a[i], w[c], acc[i][c]);
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = ty * TM + i;
    if (m >= cnt) break;
    const int p = p0 + m;
    OT* o = out + (long)p * ldo;
    if constexpr (MODE == 0) {
      if ((int)blockIdx.y * 128 + tx * 4 >= I) break;
      float r[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float g = acc[i][c];
        r[c] = g / (1.f + __expf(-g)) * acc[i][4 + c];
      }
      *(float4*)(o + blockIdx.y * 128 + tx * 4) = make_float4(r[0], r[1], r[2], r[3]);
    } else {
      const float s = MODE == 1 ? out_scale * wts[list[p]] : out_scale;
      const int n0 = blockIdx.y * BN;
      if constexpr (MODE == 2) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const float v = fmaxf(clamp * tanhf(acc[i][c] / clamp), 0.f);
          acc[i][c] = v * v;
        }
      }
      store4(o + n0 + tx * 4, s * acc[i][0], s * acc[i][1], s * acc[i][2], s * acc[i][3]);
      store4(o + n0 + 128 + tx * 4, s * acc[i][4], s * acc[i][5], s * acc[i][6], s * acc[i][7]);
    }
  }
}

// out[t, n] = sum over the token's local slots of y[pos, n]
template <typename YT>
__global__ void
sum_kernel(const YT* __restrict__ y, const int32_t* __restrict__ pos, __half* __restrict__ out, int N, int topk) {
  const int t = blockIdx.x;
  for (int n = threadIdx.x * 4; n < N; n += blockDim.x * 4) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < topk; ++k) {
      const int p = pos[t * topk + k];
      if (p < 0) continue;
      const float4 f = load4(y + (long)p * N + n);
      s.x += f.x, s.y += f.y, s.z += f.z, s.w += f.w;
    }
    __half2* o = (__half2*)(out + (long)t * N + n);
    o[0] = __floats2half2_rn(s.x, s.y);
    o[1] = __floats2half2_rn(s.z, s.w);
  }
}

}  // namespace gguf_moe_pf

}  // namespace sglang
