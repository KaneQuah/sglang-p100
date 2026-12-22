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

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

#include "gguf_iq_lane.cuh"

namespace sglang {
namespace gguf_moe_pf {

constexpr int kThreads = 256;
constexpr int KS = 16;   // k columns a step
constexpr int BN = 256;  // weight rows a block (gate_up: 128 gate + 128 up)

// ---------------------------------------------------------------- routing prep
// ids [S] local expert or -1. list[p] = slot, pos[slot] = p or -1,
// tiles[i] = (expert, start p, count, 0), ntiles[0] = number of tiles.
__global__ void __launch_bounds__(1024) prep_kernel(
    const int32_t* __restrict__ ids, int S, int E, int BT, int32_t* __restrict__ list, int32_t* __restrict__ pos,
    int4* __restrict__ tiles, int32_t* __restrict__ ntiles) {
  extern __shared__ int sm[];
  int* cnt = sm;
  int* off = sm + E;
  int* toff = sm + 2 * E;
  for (int i = threadIdx.x; i < E; i += blockDim.x) cnt[i] = 0;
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
    for (int k = 0; k * BT < c; ++k) tiles[toff[e] + k] = make_int4(e, off[e] + k * BT, min(BT, c - k * BT), 0);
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
__device__ __forceinline__ float i2f(int x) { return __int_as_float(0x4B000000 | x) - 8388608.f; }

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
    r.hdr = __ldg((const uint4*)(row + 192 * NSB + 16 * sb));  // int8 scales of the super-block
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
__device__ __forceinline__ float4 load4(const float* p) { return *(const float4*)p; }

// ---------------------------------------------------------------- grouped GEMM
// MODE 0 (gate_up): A = x [T, K] fp16 rows slot / topk; block y covers gate rows
//   j0 .. j0 + 127 and up rows I + j0 ..; writes h [P, I] fp32 = silu(g) * u.
// MODE 1 (down): A = h [P, K] fp32 rows p; block y covers rows n0 .. n0 + 255;
//   writes y [P, N] fp32 = wt * dot.
// Thread (ty, tx): tokens ty * TM .. + TM, columns tx * 4 .. + 4 and 128 + tx * 4 .. + 4.
template <int TY, int MODE, int BT, typename AT, bool H16>
__global__ void __launch_bounds__(kThreads, 2) gemm_kernel(
    const AT* __restrict__ A, int lda, const uint8_t* __restrict__ W, long eb, int rb, const int32_t* __restrict__ list,
    const int4* __restrict__ tiles, const int32_t* __restrict__ ntiles, const float* __restrict__ wts, float* __restrict__ out,
    int ldo, int K, int I, int topk) {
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
    wrow = tid < 128 ? j0 + tid : I + j0 + tid - 128;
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
    arow = MODE == 0 ? A + (long)(list[p] / topk) * lda : A + (long)p * lda;
  }

  float acc[TM][8];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[i][c] = 0.f;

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
        for (int i = 0; i < AV; ++i) av[i] = (float)arow[ks * KS + ak + i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < AV; ++i) av[i] = 0.f;
    }
    __syncthreads();  // previous step's reads are done
#pragma unroll
    for (int i = 0; i < 16; ++i) Ws[i][tid] = (ST)v[i];
#pragma unroll
    for (int i = 0; i < AV; ++i) As[ak + i][am] = (ST)av[i];
    __syncthreads();
    if (ty * TM >= cnt) continue;  // a warp is one token group: skip the FMAs of empty rows
    if constexpr (H16) {
      half2 hacc[TM][4];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) hacc[i][c] = __float2half2_rn(0.f);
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
          for (int c = 0; c < 4; ++c) hacc[i][c] = __hfma2(a2, w[c], hacc[i][c]);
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
        for (int c = 0; c < 8; ++c) acc[i][c] = fmaf(a[i], w[c], acc[i][c]);
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = ty * TM + i;
    if (m >= cnt) break;
    const int p = p0 + m;
    float* o = out + (long)p * ldo;
    if constexpr (MODE == 0) {
      float r[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float g = acc[i][c];
        r[c] = g / (1.f + __expf(-g)) * acc[i][4 + c];
      }
      *(float4*)(o + blockIdx.y * 128 + tx * 4) = make_float4(r[0], r[1], r[2], r[3]);
    } else {
      const float s = wts[list[p]];
      const int n0 = blockIdx.y * BN;
      *(float4*)(o + n0 + tx * 4) = make_float4(s * acc[i][0], s * acc[i][1], s * acc[i][2], s * acc[i][3]);
      *(float4*)(o + n0 + 128 + tx * 4) = make_float4(s * acc[i][4], s * acc[i][5], s * acc[i][6], s * acc[i][7]);
    }
  }
}

// gate_up for I = 160 rows a rank (fp16 tiles of 32 tokens): one block holds the whole expert, 160 gate + 160 up rows.
// Thread tid stages weight row tid: lane tx = tid / 10 owns gates 5 tx .. + 4 and the same ups; warps 0-7 multiply.
template <int TY>
__global__ void __launch_bounds__(320, 2) gate_up160_kernel(
    const __half* __restrict__ A, int lda, const uint8_t* __restrict__ W, long eb, int rb, const int32_t* __restrict__ list,
    const int4* __restrict__ tiles, const int32_t* __restrict__ ntiles, float* __restrict__ out, int K, int topk) {
  constexpr int BT = 32, TM = 4, I = 160;
  __shared__ __align__(16) __half As[KS][BT];
  __shared__ __align__(16) __half Ws[KS][2 * I];
  if ((int)blockIdx.x >= ntiles[0]) return;
  const int4 tile = tiles[blockIdx.x];
  const int p0 = tile.y, cnt = tile.z;
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
  const int rl = tid / 10, rc = tid % 10;
  const uint8_t* wr = W + tile.x * eb + (long)(rc < 5 ? 5 * rl + rc : I + 5 * rl + rc - 5) * rb;
  const int am = tid >> 3, ak = (tid & 7) * 2;  // 2 A values a thread
  const __half* arow = am < cnt ? A + (long)(list[p0 + am] / topk) * lda : nullptr;
  float acc[TM][10];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int c = 0; c < 10; ++c) acc[i][c] = 0.f;
  const int nks = K / KS;
  Raw raw;
  load_raw<TY>(wr, 0, raw, K >> 8);
  for (int ks = 0; ks < nks; ++ks) {
    float v[16];
    decode16<TY>(raw, ks, v);
    if (ks + 1 < nks) load_raw<TY>(wr, ks + 1, raw, K >> 8);
    __half2 av = __float2half2_rn(0.f);
    if (arow) av = *reinterpret_cast<const __half2*>(arow + ks * KS + ak);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) Ws[i][tid] = __float2half(v[i]);
    if (am < BT) {
      As[ak][am] = __low2half(av);
      As[ak + 1][am] = __high2half(av);
    }
    __syncthreads();
    if (ty * TM >= cnt || ty >= 8) continue;
    half2 hacc[TM][5];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int c = 0; c < 5; ++c) hacc[i][c] = __float2half2_rn(0.f);
#pragma unroll
    for (int k = 0; k < KS; ++k) {
      const uint2 u = *(const uint2*)&As[k][ty * TM];
      const half2 a01 = *(const half2*)&u.x, a23 = *(const half2*)&u.y;
      const half2 a[4] = {__low2half2(a01), __high2half2(a01), __low2half2(a23), __high2half2(a23)};
#pragma unroll
      for (int c = 0; c < 5; ++c) {
        const half2 w = *(const half2*)&Ws[k][10 * tx + 2 * c];
#pragma unroll
        for (int i = 0; i < TM; ++i) hacc[i][c] = __hfma2(a[i], w, hacc[i][c]);
      }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int c = 0; c < 5; ++c) {
        const float2 f = __half22float2(hacc[i][c]);
        acc[i][2 * c] += f.x;
        acc[i][2 * c + 1] += f.y;
      }
  }
  if (ty >= 8) return;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = ty * TM + i;
    if (m >= cnt) break;
    float* o = out + (long)(p0 + m) * I + 5 * tx;
#pragma unroll
    for (int c = 0; c < 5; ++c) o[c] = acc[i][c] / (1.f + __expf(-acc[i][c])) * acc[i][5 + c];
  }
}

// out[t, n] = sum over the token's local slots of y[pos, n]
__global__ void sum_kernel(const float* __restrict__ y, const int32_t* __restrict__ pos, __half* __restrict__ out, int N, int topk) {
  const int t = blockIdx.x;
  for (int n = threadIdx.x * 4; n < N; n += blockDim.x * 4) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < topk; ++k) {
      const int p = pos[t * topk + k];
      if (p < 0) continue;
      const float4 f = *(const float4*)(y + (long)p * N + n);
      s.x += f.x, s.y += f.y, s.z += f.z, s.w += f.w;
    }
    __half2* o = (__half2*)(out + (long)t * N + n);
    o[0] = __floats2half2_rn(s.x, s.y);
    o[1] = __floats2half2_rn(s.z, s.w);
  }
}

template <int TY, int MODE, typename AT>
inline void launch_gemm(int BT, bool h16, dim3 grid, cudaStream_t st, const AT* A, int lda, const uint8_t* W, long eb, int rb,
                        const int32_t* list, const int4* tiles, const int32_t* nt, const float* wts, float* out, int ldo,
                        int K, int I, int topk) {
#define GK(B, H) gemm_kernel<TY, MODE, B, AT, H><<<grid, kThreads, 0, st>>>(A, lda, W, eb, rb, list, tiles, nt, wts, out, ldo, K, I, topk)
  if (BT == 64) { if (h16) GK(64, true); else GK(64, false); }
  else { if (h16) GK(32, true); else GK(32, false); }
#undef GK
}

}  // namespace gguf_moe_pf

// x [T, K] fp16; w1 [E, 2I, b1] u8 (Q4_K / Q5_K); w2 [E, N, b2] u8 (Q4_K / Q5_K / Q6R);
// ids [T, topk] i32 (local expert or -1); wts [T, topk] f32;
// scratch: list [S] i32, pos [S] i32, tiles [maxT, 4] i32, ntiles [1] i32, h [S, I] f32, y [S, N] f32;
// out [T, N] fp16. bt: 32 or 64 tokens a tile.
inline void gguf_moe_pf_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView list,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView ntiles,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView out,
    int64_t type1,
    int64_t type2,
    int64_t bt,
    int64_t f16) {
  using namespace host;
  using namespace gguf_moe_pf;
  const bool h16 = f16 != 0;
  auto device = SymbolicDevice{};
  auto T_s = SymbolicSize{"T"}, K_s = SymbolicSize{"K"}, E_s = SymbolicSize{"E"};
  auto R1_s = SymbolicSize{"2I"}, B1_s = SymbolicSize{"b1"}, N_s = SymbolicSize{"N"}, B2_s = SymbolicSize{"b2"};
  auto TK_s = SymbolicSize{"topk"}, S_s = SymbolicSize{"S"}, I_s = SymbolicSize{"I"}, MT_s = SymbolicSize{"maxT"};
  TensorMatcher({T_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(w1);
  TensorMatcher({E_s, N_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({T_s, TK_s}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T_s, TK_s}).with_dtype<float>().with_device(device).verify(wts);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(list);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(pos);
  TensorMatcher({MT_s, 4}).with_dtype<int32_t>().with_device(device).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ntiles);
  TensorMatcher({S_s, I_s}).with_dtype<float>().with_device(device).verify(h);
  TensorMatcher({S_s, N_s}).with_dtype<float>().with_device(device).verify(y);
  TensorMatcher({T_s, N_s}).with_dtype<fp16_t>().with_device(device).verify(out);
  const int T = (int)T_s.unwrap(), K = (int)K_s.unwrap(), topk = (int)TK_s.unwrap(), E = (int)E_s.unwrap();
  const int I = (int)I_s.unwrap(), N = (int)N_s.unwrap(), S = (int)S_s.unwrap(), BT = (int)bt;
  CHECK_HOST(S == T * topk && R1_s.unwrap() == 2 * I) << "gguf_moe_pf: shapes";
  CHECK_HOST(K % 256 == 0 && N % BN == 0 &&
             (I % 256 == 0 || (I == 160 && BT == 32 && (type2 == 20 || type2 == 142 || type2 == 2)))) << "gguf_moe_pf: K, I % 256, N % 256";
  CHECK_HOST(BT == 32 || BT == 64) << "gguf_moe_pf: bt 32 or 64";
  CHECK_HOST(MT_s.unwrap() >= (S + BT - 1) / BT + E) << "gguf_moe_pf: tiles scratch too small";
  auto bytes = [](int64_t ty) -> int64_t {
    switch (ty) {
      case 12: return 144; case 13: return 176; case 14: return 210;
#define SB(T) case T: return gguf_iq::sb_bytes<T>();
      SB(2) SB(142) SB(8) SB(20) SB(16) SB(17) SB(18) SB(19) SB(21) SB(121) SB(22) SB(23) SB(29)
#undef SB
      default: return 0;
    }
  };
  // Q6R (114): 210 bytes a super-block, row rounded up to 16 (432 for I = 512, 224 for I = 256)
  const int64_t b2 = type2 == 114 ? (210 * (I / 256) + 15) / 16 * 16 : I * bytes(type2) / 256;
  CHECK_HOST(bytes(type1) && b2) << "gguf_moe_pf: unsupported expert type";
  CHECK_HOST(B1_s.unwrap() == K / 256 * bytes(type1) && B2_s.unwrap() == b2 && (type2 != 114 || I == 512 || I == 256))
      << "gguf_moe_pf: packed row size";
  if (T == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W1 = static_cast<const uint8_t*>(w1.data_ptr());
  const auto* W2 = static_cast<const uint8_t*>(w2.data_ptr());
  const auto* ID = static_cast<const int32_t*>(ids.data_ptr());
  const auto* WT = static_cast<const float*>(wts.data_ptr());
  auto* L = static_cast<int32_t*>(list.data_ptr());
  auto* P = static_cast<int32_t*>(pos.data_ptr());
  auto* TL = static_cast<int4*>(tiles.data_ptr());
  auto* NT = static_cast<int32_t*>(ntiles.data_ptr());
  auto* H = static_cast<float*>(h.data_ptr());
  auto* Y = static_cast<float*>(y.data_ptr());
  auto* O = static_cast<__half*>(out.data_ptr());
  const int rb1 = (int)B1_s.unwrap(), rb2 = (int)B2_s.unwrap();
  const long eb1 = (long)R1_s.unwrap() * rb1, eb2 = (long)N * rb2;
  prep_kernel<<<1, 1024, 3 * E * sizeof(int), st>>>(ID, S, E, BT, L, P, TL, NT);
  const int maxT = (S + BT - 1) / BT + E;
  const dim3 g1(maxT, I / 128), g2(maxT, N / BN);
  if (I == 160) switch (type1) {
#define G3(T) case T: gate_up160_kernel<T><<<maxT, 320, 0, st>>>(X, K, W1, eb1, rb1, L, TL, NT, H, K, topk); break;
    G3(2) G3(20) G3(18) G3(21) G3(22) G3(23) G3(8)
#undef G3
    default: CHECK_HOST(false) << "gguf_moe_pf: gate / up type for I = 160";
  } else switch (type1) {
#define G1(T) case T: launch_gemm<T, 0, __half>(BT, h16, g1, st, X, K, W1, eb1, rb1, L, TL, NT, WT, H, I, K, I, topk); break;
    G1(12) G1(13) G1(14) G1(8) G1(20) G1(16) G1(17) G1(18) G1(19) G1(21) G1(121) G1(22) G1(23) G1(29)
#undef G1
  }
  switch (type2) {
#define G2(T) case T: launch_gemm<T, 1, float>(BT, h16, g2, st, H, I, W2, eb2, rb2, L, TL, NT, WT, Y, N, I, I, topk); break;
    G2(12) G2(13) G2(114) G2(2) G2(142) G2(8) G2(20) G2(16) G2(17) G2(18) G2(19) G2(21) G2(121) G2(22) G2(23) G2(29)
#undef G2
  }
  sum_kernel<<<T, 256, 0, st>>>(Y, P, O, N, topk);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
