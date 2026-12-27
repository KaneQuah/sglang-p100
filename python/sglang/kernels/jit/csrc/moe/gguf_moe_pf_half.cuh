// GGUF routed experts of a prompt chunk in fp16 pairs (HFMA2) on Pascal, Q4_K / Q5_K gate and up,
// Q4_K / Q5_K / Q6R (gguf_moe_pf_pascal.cuh) down. Its launches:
//
//   prep    the (token, choice) slots grouped by expert, tiles of up to BT slots (gguf_moe_pf's)
//   scale   a power of two per token (then per slot) that brings its activations below 1
//   gemm    gate | up: h[p, j] = silu(g) * u;  down: y[p, n] = wt * (h[p] . W2[e, n])      (fp16)
//   sum     out[t, n] = the token's 8 slots, in fp32
//
// The tile (BT slots x 64 rows, 8 x 8 sums a thread, second-level fp16 sums) is Scream-P100's,
// engine-ds4/src/ds4_pf.cuh (tile8, k_moe8); weights become fp16 through their bits: 0x6400 | q is
// 1024 + q. Sums fold every 128 columns.
//
// MIT License
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Megla123 (the Tesla P100 port)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "gguf_moe_pf_pascal.cuh"

namespace sglang {
namespace gguf_moe_pf_half {

constexpr int kRows = 64, kFold = 128;  // weight rows a block; columns between two folds of the sums
constexpr float kScale = 64.f;          // weights are held times this in fp16
constexpr int kQ4K = 12, kQ5K = 13, kQ6R = 114;

__device__ __forceinline__ __half2 h2(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
__device__ __forceinline__ uint32_t u32(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ float h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short)bits)); }

/// s[i] = (2^-e, 2^e) with |x[i, k]| < 2^e for every k; one warp a row, cols a multiple of 256.
__global__ void __launch_bounds__(256) scale_kernel(const uint4* __restrict__ x, const int n, const int cols, float2* __restrict__ s) {
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (i >= n) return;
  uint32_t m = 0;
  for (int c = threadIdx.x & 31; c < cols / 8; c += 32) {
    const uint4 v = x[(size_t)i * (cols / 8) + c];
    for (uint32_t w : {v.x, v.y, v.z, v.w}) m = max(m, max(w & 0x7fffu, (w >> 16) & 0x7fffu));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) {
    const int e = min(14, (int)(m >> 10) - 14);
    s[i] = make_float2(__uint_as_float((uint32_t)(127 - e) << 23), __uint_as_float((uint32_t)(127 + e) << 23));
  }
}

// 16 columns of a packed row: half l (0, 1) of the 32 columns k32
struct Raw {
  uint4 hdr, q, h;
  uint32_t d;
};
template <int TY>
__device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k32, int l, int nsb, bool first, Raw& r) {
  const int sb = k32 >> 3, j = k32 & 7;
  if constexpr (TY == kQ6R) {
    const int n = j >> 2, q = j & 3;
    const uint8_t* b = row + 192 * sb;
    if (first) {
      r.hdr = __ldg((const uint4*)(row + 192 * nsb + 16 * sb));
      r.d = __ldg((const unsigned short*)(row + 208 * nsb + 2 * sb));
    }
    r.q = __ldg((const uint4*)(b + 64 * n + 32 * (q & 1) + 16 * l));
    r.h = __ldg((const uint4*)(b + 128 + 32 * n + 16 * l));
  } else {
    const uint8_t* b = row + sb * (TY == kQ4K ? 144 : 176);
    if (first) r.hdr = __ldg((const uint4*)b);
    r.q = __ldg((const uint4*)(b + (TY == kQ4K ? 16 : 48) + 32 * (j >> 1) + 16 * l));
    if constexpr (TY == kQ5K) r.h = __ldg((const uint4*)(b + 16 + 16 * l));
  }
}
// those columns times kScale as 8 fp16 pairs (k, k + 1)
template <int TY>
__device__ __forceinline__ void decode(const Raw& r, int k32, int l, uint32_t (&w)[8]) {
  const int j = k32 & 7;
  const uint32_t q[4] = {r.q.x, r.q.y, r.q.z, r.q.w}, h[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
  if constexpr (TY == kQ6R) {
    const int n = j >> 2, p = j & 3, si = 8 * n + 2 * p + l;
    const uint32_t sw[4] = {r.hdr.x, r.hdr.y, r.hdr.z, r.hdr.w};
    const __half2 a = __float2half2_rn(h2f(r.d) * (float)(int8_t)(sw[si >> 2] >> (8 * (si & 3))) * kScale);
    const __half2 off = h2(0xe420e420u);  // -(1024 + 32)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t b = ((q[i] >> (4 * (p >> 1))) & 0x0f0f0f0fu) | (((h[i] >> (2 * p)) & 0x03030303u) << 4);
      w[2 * i] = u32(__hmul2(__hadd2(h2(__byte_perm(b, 0x64646464u, 0x4140)), off), a));
      w[2 * i + 1] = u32(__hmul2(__hadd2(h2(__byte_perm(b, 0x64646464u, 0x4342)), off), a));
    }
  } else {
    const int sh = 8 * (j & 3);
    const uint32_t y = (r.hdr.y >> sh) & 255, z = (r.hdr.z >> sh) & 255, v = (r.hdr.w >> sh) & 255;
    const uint32_t sc = j < 4 ? (y & 63) : ((v & 15) | ((y >> 6) << 4));
    const uint32_t m = j < 4 ? (z & 63) : ((v >> 4) | ((z >> 6) << 4));
    const __half2 a = __float2half2_rn(h2f(r.hdr.x & 0xffff) * (float)sc * kScale);
    const __half2 c = __float2half2_rn(-h2f(r.hdr.x >> 16) * (float)m * kScale);
    const __half2 off = h2(0xe400e400u);  // -1024
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t b = (q[i] >> (4 * (j & 1))) & 0x0f0f0f0fu;
      if constexpr (TY == kQ5K) b |= ((h[i] >> j) & 0x01010101u) << 4;
      w[2 * i] = u32(__hfma2(__hadd2(h2(__byte_perm(b, 0x64646464u, 0x4140)), off), a, c));
      w[2 * i + 1] = u32(__hfma2(__hadd2(h2(__byte_perm(b, 0x64646464u, 0x4342)), off), a, c));
    }
  }
}

/// DOWN 0: x rows of the slots' tokens times 32 gate and 32 up rows; 1: h rows times 64 down rows.
template <int TY, int DOWN, int BT, int MB>
__global__ void __launch_bounds__(BT, MB) gemm_kernel(
    const uint4* __restrict__ x,
    const float2* __restrict__ xs,
    const uint8_t* __restrict__ W,
    const long eb,
    const int rb,
    const int32_t* __restrict__ list,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ ntiles,
    const float* __restrict__ wts,
    __half* __restrict__ out,
    const int K,
    const int I,
    const int N,
    const int topk) {
  constexpr int CS = BT == 128 ? 32 : 16, kPairs = CS / 2, XT = CS / 8;  // a thread decodes 16 columns a step
  __shared__ __align__(16) uint32_t ws[kPairs][kRows + 4];
  __shared__ __align__(16) uint32_t xw[kPairs][BT + 4];
  if ((int)blockIdx.y >= ntiles[0]) return;
  const int4 tile = tiles[blockIdx.y];
  const int p0 = tile.y, cnt = tile.z, tid = threadIdx.x, r = tid & (kRows - 1);
  const int row = DOWN ? blockIdx.x * kRows + r : blockIdx.x * 32 + (r & 31) + (r < 32 ? 0 : I);
  const uint8_t* wr = W + tile.x * eb + (long)row * rb;
  const uint4* xp = nullptr;
  float nf = 0.f;
  if (tid < cnt) {
    const int i = DOWN ? p0 + tid : list[p0 + tid] / topk;
    xp = x + (size_t)i * (K / 8);
    nf = xs[i].x;
  }
  const __half2 norm = __float2half2_rn(nf);
  const int tg = (tid >> 3) * 8, rg = tid & 7, steps = K / CS, nsb = K / 256;
  const int b0 = DOWN ? 8 * rg : 4 * rg, b1 = DOWN ? 8 * rg + 4 : 32 + 4 * rg;
  const bool act = tg < cnt;
  auto k32 = [&](int s) { return CS == 32 ? s : s >> 1; };
  auto part = [&](int s) { return CS == 32 ? tid >> 6 : s & 1; };

  Raw raw;
  raw.d = 0;
  raw.h = make_uint4(0, 0, 0, 0);
  uint4 a4[XT];
#pragma unroll
  for (int j = 0; j < XT; ++j) a4[j] = make_uint4(0, 0, 0, 0);
  auto fetch = [&](int s) {
    load<TY>(wr, k32(s), part(s), nsb, s % (256 / CS) == 0, raw);
    if (xp)
#pragma unroll
      for (int j = 0; j < XT; ++j) a4[j] = __ldg(xp + s * XT + j);
  };
  __half2 acc[8][8], hi[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = h2(0u);
#pragma unroll
    for (int j = 0; j < 4; ++j) hi[i][j] = h2(0u);
  }
  fetch(0);
  for (int s = 0; s < steps; ++s) {
    uint32_t w[8];
    decode<TY>(raw, k32(s), part(s), w);
    __syncthreads();
    const int o = CS == 32 ? 8 * (tid >> 6) : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) ws[o + i][r] = w[i];
#pragma unroll
    for (int j = 0; j < XT; ++j) {
      xw[4 * j][tid] = u32(__hmul2(h2(a4[j].x), norm));
      xw[4 * j + 1][tid] = u32(__hmul2(h2(a4[j].y), norm));
      xw[4 * j + 2][tid] = u32(__hmul2(h2(a4[j].z), norm));
      xw[4 * j + 3][tid] = u32(__hmul2(h2(a4[j].w), norm));
    }
    __syncthreads();
    if (s + 1 < steps) fetch(s + 1);
    if (!act) continue;
#pragma unroll
    for (int k = 0; k < kPairs; ++k) {
      const uint4 u0 = *(const uint4*)&xw[k][tg], u1 = *(const uint4*)&xw[k][tg + 4];
      const uint4 v0 = *(const uint4*)&ws[k][b0], v1 = *(const uint4*)&ws[k][b1];
      const uint32_t a[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      const uint32_t b[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(h2(a[i]), h2(b[j]), acc[i][j]);
    }
    if (s % (kFold / CS) == kFold / CS - 1)
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 a = acc[i][2 * j], b = acc[i][2 * j + 1];
          hi[i][j] = __hadd2(
              hi[i][j], __halves2half2(__hadd(__low2half(a), __high2half(a)), __hadd(__low2half(b), __high2half(b))));
          acc[i][2 * j] = acc[i][2 * j + 1] = h2(0u);
        }
  }
  if (!act) return;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (tg + i >= cnt) break;
    const int p = p0 + tg + i, slot = list[p];
    const float f = xs[DOWN ? p : slot / topk].y * (1.f / kScale) * (DOWN ? wts[slot] : 1.f);
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 u = __half22float2(hi[i][j]);
      v[2 * j] = u.x * f, v[2 * j + 1] = u.y * f;
    }
    if constexpr (DOWN) {
      *(uint4*)(out + (size_t)p * N + blockIdx.x * kRows + 8 * rg) = make_uint4(
          u32(__floats2half2_rn(v[0], v[1])), u32(__floats2half2_rn(v[2], v[3])), u32(__floats2half2_rn(v[4], v[5])),
          u32(__floats2half2_rn(v[6], v[7])));
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = v[j] / (1.f + __expf(-v[j])) * v[4 + j];
      *(uint2*)(out + (size_t)p * I + blockIdx.x * 32 + 4 * rg) =
          make_uint2(u32(__floats2half2_rn(v[0], v[1])), u32(__floats2half2_rn(v[2], v[3])));
    }
  }
}

/// out[t, n] = sum over the token's local slots of y[pos, n]
__global__ void __launch_bounds__(256) sum_kernel(
    const __half* __restrict__ y, const int32_t* __restrict__ pos, __half* __restrict__ out, const int N, const int topk) {
  const int t = blockIdx.x;
  for (int n = threadIdx.x * 4; n < N; n += 1024) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < topk; ++k) {
      const int p = pos[t * topk + k];
      if (p < 0) continue;
      const uint2 u = *(const uint2*)(y + (size_t)p * N + n);
      const float2 a = __half22float2(h2(u.x)), b = __half22float2(h2(u.y));
      s[0] += a.x, s[1] += a.y, s[2] += b.x, s[3] += b.y;
    }
    *(uint2*)(out + (size_t)t * N + n) = make_uint2(u32(__floats2half2_rn(s[0], s[1])), u32(__floats2half2_rn(s[2], s[3])));
  }
}

}  // namespace gguf_moe_pf_half

/// x [T, K] fp16; w1 [E, 2I, b1], w2 [E, N, b2] u8; ids [T, topk] i32 (local expert or -1); wts
/// [T, topk] f32; scratch: list, pos [S] i32, tiles [S / bt + E, 4] i32, ntiles [1] i32, scales
/// [S, 2] f32, h [S, I] and y [S, N] fp16; out [T, N] fp16. bt: 64 or 128 slots a tile.
inline void gguf_moe_pf_half_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView list,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView ntiles,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView out,
    int64_t type1,
    int64_t type2,
    int64_t bt) {
  using namespace host;
  using namespace gguf_moe_pf_half;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  auto T_ = SymbolicSize{"T"}, K_ = SymbolicSize{"K"}, E_ = SymbolicSize{"E"}, I2_ = SymbolicSize{"2I"}, N_ = SymbolicSize{"N"};
  auto B1_ = SymbolicSize{"b1"}, B2_ = SymbolicSize{"b2"}, TK_ = SymbolicSize{"topk"}, S_ = SymbolicSize{"S"};
  auto I_ = SymbolicSize{"I"}, MT_ = SymbolicSize{"max_tiles"};
  TensorMatcher({T_, K_}).with_dtype(f16).with_device(device).verify(x);
  TensorMatcher({E_, I2_, B1_}).with_dtype<uint8_t>().with_device(device).verify(w1);
  TensorMatcher({E_, N_, B2_}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({T_, TK_}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T_, TK_}).with_dtype<float>().with_device(device).verify(wts);
  TensorMatcher({S_}).with_dtype<int32_t>().with_device(device).verify(list);
  TensorMatcher({S_}).with_dtype<int32_t>().with_device(device).verify(pos);
  TensorMatcher({MT_, 4}).with_dtype<int32_t>().with_device(device).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ntiles);
  TensorMatcher({S_, 2}).with_dtype<float>().with_device(device).verify(scales);
  TensorMatcher({S_, I_}).with_dtype(f16).with_device(device).verify(h);
  TensorMatcher({S_, N_}).with_dtype(f16).with_device(device).verify(y);
  TensorMatcher({T_, N_}).with_dtype(f16).with_device(device).verify(out);
  const int T = (int)T_.unwrap(), K = (int)K_.unwrap(), E = (int)E_.unwrap(), I = (int)I_.unwrap(), N = (int)N_.unwrap();
  const int topk = (int)TK_.unwrap(), S = (int)S_.unwrap(), max_tiles = (int)((S + bt - 1) / bt) + E;
  auto row_bytes = [](int64_t ty, int cols) -> int64_t {
    return ty == kQ4K ? cols / 256 * 144 : ty == kQ5K ? cols / 256 * 176 : ty == kQ6R ? (210 * (cols / 256) + 15) / 16 * 16 : 0;
  };
  CHECK_HOST(S == T * topk && I2_.unwrap() == 2 * I && K % 256 == 0 && I % 256 == 0 && N % kRows == 0);
  CHECK_HOST(MT_.unwrap() >= max_tiles && (bt == 64 || bt == 128) && (type1 == kQ4K || type1 == kQ5K));
  CHECK_HOST(B1_.unwrap() == row_bytes(type1, K) && B2_.unwrap() == row_bytes(type2, I));
  if (T == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  auto* L = static_cast<int32_t*>(list.data_ptr());
  auto* P = static_cast<int32_t*>(pos.data_ptr());
  auto* TL = static_cast<int4*>(tiles.data_ptr());
  auto* NT = static_cast<int32_t*>(ntiles.data_ptr());
  auto* SC = static_cast<float2*>(scales.data_ptr());
  const auto* WT = static_cast<const float*>(wts.data_ptr());
  gguf_moe_pf::prep_kernel<<<1, 1024, 3 * E * sizeof(int), st>>>(static_cast<const int32_t*>(ids.data_ptr()), S, E, (int)bt, L, P, TL, NT);
  auto gemm = [&](auto type, auto down, const void* in, tvm::ffi::TensorView w, int64_t rb, void* dst, int cols, int grid_rows) {
    constexpr int TY = decltype(type)::value, DOWN = decltype(down)::value;
    const auto* a = static_cast<const uint4*>(in);
    const auto* W = static_cast<const uint8_t*>(w.data_ptr());
    const long eb = (long)w.size(1) * rb;
    auto* o = static_cast<__half*>(dst);
    scale_kernel<<<((DOWN ? S : T) + 7) / 8, 256, 0, st>>>(a, DOWN ? S : T, cols, SC);
    const dim3 grid(grid_rows, max_tiles);
    if (bt == 128) {
      gemm_kernel<TY, DOWN, 128, 3><<<grid, 128, 0, st>>>(a, SC, W, eb, (int)rb, L, TL, NT, WT, o, cols, I, N, topk);
    } else {
      gemm_kernel<TY, DOWN, 64, 6><<<grid, 64, 0, st>>>(a, SC, W, eb, (int)rb, L, TL, NT, WT, o, cols, I, N, topk);
    }
  };
  using Q4 = std::integral_constant<int, kQ4K>;
  using Q5 = std::integral_constant<int, kQ5K>;
  using Q6 = std::integral_constant<int, kQ6R>;
  using Up = std::integral_constant<int, 0>;
  using Down = std::integral_constant<int, 1>;
  if (type1 == kQ4K) gemm(Q4{}, Up{}, x.data_ptr(), w1, B1_.unwrap(), h.data_ptr(), K, I / 32);
  else gemm(Q5{}, Up{}, x.data_ptr(), w1, B1_.unwrap(), h.data_ptr(), K, I / 32);
  if (type2 == kQ4K) gemm(Q4{}, Down{}, h.data_ptr(), w2, B2_.unwrap(), y.data_ptr(), I, N / kRows);
  else if (type2 == kQ5K) gemm(Q5{}, Down{}, h.data_ptr(), w2, B2_.unwrap(), y.data_ptr(), I, N / kRows);
  else gemm(Q6{}, Down{}, h.data_ptr(), w2, B2_.unwrap(), y.data_ptr(), I, N / kRows);
  sum_kernel<<<T, 256, 0, st>>>(
      static_cast<const __half*>(y.data_ptr()), P, static_cast<__half*>(out.data_ptr()), N, topk);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
