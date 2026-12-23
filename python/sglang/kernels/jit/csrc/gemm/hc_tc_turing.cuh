#pragma once

// Fused hyper-connection mix for 3-16 rows on tensor cores (sm_75). Same contract, grid barrier
// and scratch layout as hc_fused_q8_kernel in hc_mix_pascal.cuh; the products are
// mma.m16n8k8 (16 weight rows x 8 k x 8 batch rows) with fp32 sums.
//
// A dot product does not care about the order of k, so nothing is staged in shared memory:
// lane l takes weight rows l/4 and l/4 + 8 (batch row l/4 on the other side) and the 16 bytes
// k = 64 u + 16 (l % 4), i.e. 8 k pairs = 8 mma steps per 16-byte load. Weights: int8 -> fp16
// two at a time (0x6400 | (q ^ 0x80) is 1152 + q exactly), times the block scale x 64.
// MT = 16 pairs each decoded weight with two groups of 8 batch rows (one read of the weights).
// Phase 1 multiplies x (1 + w) / 16 (no overflow); rsqrt(mean x^2) is applied to the sums.

#include "hc_mix_pascal.cuh"

namespace sglang {
namespace hc_tc {
using namespace hc_mix_pascal;

constexpr int kWS = 64;    // weight scale
constexpr float kXS = 0.0625f;  // x scale in phase 1

__device__ __forceinline__ void mma1688(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ __half2 h2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t u32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// 4 int8 k .. k+3 -> pairs (k, k+2), (k+1, k+3)
__device__ __forceinline__ void unpack4(uint32_t w, __half2 s, uint32_t& p, uint32_t& q) {
  const __half2 bias = __float2half2_rn(-1152.f);
  w ^= 0x80808080u;
  p = u32(__hmul2(__hadd2(h2((w & 0x00FF00FFu) | 0x64006400u), bias), s));
  q = u32(__hmul2(__hadd2(h2(((w >> 8) & 0x00FF00FFu) | 0x64006400u), bias), s));
}

// acc[g] += (weight rows a, b) x 16 k of the column pairs y[g] (already in (k, k+2), (k+1, k+3) order)
template <int NG>
__device__ __forceinline__ void mma16k(float (&acc)[NG][4], const uint4& a, float sa, const uint4& b, float sb, const uint32_t (&y)[NG][8]) {
  const uint32_t wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
  const __half2 ha = __float2half2_rn(sa * kWS), hb = __float2half2_rn(sb * kWS);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t a0, a1, b0, b1;
    unpack4(wa[i], ha, a0, a1);
    unpack4(wb[i], hb, b0, b1);
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      mma1688(acc[g], a0, b0, y[g][2 * i]);
      mma1688(acc[g], a1, b1, y[g][2 * i + 1]);
    }
  }
}

template <int MT>
__global__ void __launch_bounds__(256, 2) hc_fused_tc_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ nw,
    const int8_t* __restrict__ dq,
    const float* __restrict__ dsc,
    const int8_t* __restrict__ uq,
    const float* __restrict__ usc,
    float* __restrict__ part,
    float* __restrict__ rs_g,
    unsigned* __restrict__ bar,
    __half* __restrict__ out,
    float* __restrict__ out32,
    float* __restrict__ inj,
    int M,
    int hc,
    float eps) {
  constexpr int H = kFH, NG = MT / 8;
  __shared__ __align__(16) __half dsm[MT][kR];
  __shared__ float red[8][16 * MT];
  __shared__ float sq[8][MT];
  __shared__ float gx[128][MT];
  __shared__ float rsv[4][MT];
  const int K = hc * H, nrd = kR + hc;
  const int G = gridDim.x, groups = G / hc;
  const int b = blockIdx.x % hc, grp = blockIdx.x / hc;
  const int rbeg = grp * nrd / groups, nr = (grp + 1) * nrd / groups - rbeg;  // <= 16
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = lane >> 2, t = lane & 3;  // fragment row (or column) and k quarter
  const int jb = blockIdx.x * H / G, nj = (blockIdx.x + 1) * H / G - jb;

  // the up rows of this CTA into L2 while phase 1 runs
  {
    const int s = threadIdx.x >> 1;
    if (s < hc * nj) {
      const int64_t r = (int64_t)(s / nj) * H + jb + s % nj;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(uq + r * kR + 128 * (threadIdx.x & 1)));
      if (threadIdx.x & 1) asm volatile("prefetch.global.L2 [%0];" ::"l"(usc + r * (kR / 32)));
    }
  }

  // ---- phase 1: down + inject rows over branch b; warp = 256 of its 2048 k ----
  {
    uint4 w[4][2];
    float sc[4][2];
    uint4 xr[4][NG][2];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int kk = b * H + warp * 256 + u * 64 + t * 16;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int r = row + 8 * q;
        const bool live = r < nr;
        w[u][q] = live ? __ldg(reinterpret_cast<const uint4*>(dq + (int64_t)(rbeg + r) * K + kk)) : make_uint4(0, 0, 0, 0);
        sc[u][q] = live ? __ldg(dsc + (int64_t)(rbeg + r) * (K / 32) + kk / 32) : 0.f;
#pragma unroll
        for (int g = 0; g < NG; ++g)
          xr[u][g][q] = row + 8 * g < M ? *reinterpret_cast<const uint4*>(x + (int64_t)(row + 8 * g) * K + kk + 8 * q)
                                        : make_uint4(0, 0, 0, 0);
      }
    }
    float acc[NG][4] = {}, ss[NG] = {};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int kk = b * H + warp * 256 + u * 64 + t * 16;
      uint32_t y[NG][8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {  // k .. k+3
        const float4 n = __ldg(reinterpret_cast<const float4*>(nw + kk + 4 * i));
#pragma unroll
        for (int g = 0; g < NG; ++g) {
          const uint4& v = xr[u][g][i >> 1];
          const float2 f0 = __half22float2(h2(i & 1 ? v.z : v.x)), f1 = __half22float2(h2(i & 1 ? v.w : v.y));
          ss[g] = fmaf(f0.x, f0.x, ss[g]);
          ss[g] = fmaf(f0.y, f0.y, ss[g]);
          ss[g] = fmaf(f1.x, f1.x, ss[g]);
          ss[g] = fmaf(f1.y, f1.y, ss[g]);
          y[g][2 * i] = u32(__floats2half2_rn(f0.x * n.x * kXS, f1.x * n.z * kXS));
          y[g][2 * i + 1] = u32(__floats2half2_rn(f0.y * n.y * kXS, f1.y * n.w * kXS));
        }
      }
      mma16k<NG>(acc, w[u][0], sc[u][0], w[u][1], sc[u][1], y);
    }
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      ss[g] += __shfl_xor_sync(0xffffffffu, ss[g], 1);
      ss[g] += __shfl_xor_sync(0xffffffffu, ss[g], 2);
      if (t == 0) sq[warp][row + 8 * g] = ss[g];
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][(row + 8 * (i >> 1)) * MT + 8 * g + 2 * t + (i & 1)] = acc[g][i];
    }
    __syncthreads();
    if (threadIdx.x < MT) {
      float s = 0.f;
#pragma unroll
      for (int v = 0; v < 8; ++v) s += sq[v][threadIdx.x];
      const float r = rsqrtf(s / H + eps);
      rsv[0][threadIdx.x] = r;
      if (grp == 0 && (int)threadIdx.x < M) rs_g[b * M + threadIdx.x] = r;
    }
    __syncthreads();
    if (threadIdx.x < 16 * MT) {
      const int r = threadIdx.x / MT, m = threadIdx.x % MT;
      if (r < nr && m < M) {
        float s = 0.f;
#pragma unroll
        for (int v = 0; v < 8; ++v) s += red[v][threadIdx.x];
        part[((int64_t)b * M + m) * nrd + rbeg + r] = s * rsv[0][m] * (1.f / (kXS * kWS));
      }
    }
  }

  grid_barrier(bar);

  // ---- phase 2: warp = 16 of the hc * nj up rows, all 256 low-rank values ----
  const float inv_hc = 1.f / (float)hc;
  uint4 w[4][2];
  float sc[4][2];
#pragma unroll
  for (int u = 0; u < 4; ++u)
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int s = warp * 16 + row + 8 * q, kk = u * 64 + t * 16;
      const bool live = s < hc * nj;
      const int64_t r = live ? (int64_t)(s / nj) * H + jb + s % nj : 0;
      w[u][q] = live ? __ldg(reinterpret_cast<const uint4*>(uq + r * kR + kk)) : make_uint4(0, 0, 0, 0);
      sc[u][q] = live ? __ldg(usc + r * (kR / 32) + kk / 32) : 0.f;
    }
#pragma unroll
  for (int e = 0; e < MT; ++e) {
    const int i = threadIdx.x + e * 256, m = i / kR, r = i % kR;
    float s = 0.f;
    if (m < M) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (c < hc) s += __ldcg(part + ((int64_t)c * M + m) * nrd + r);
    }
    s *= inv_hc;
    dsm[m][r] = __float2half(s / (1.f + __expf(-s)));
  }
  if ((int)threadIdx.x < hc * M) {
    const int c = threadIdx.x / M, m = threadIdx.x % M;
    rsv[c][m] = __ldcg(rs_g + c * M + m);
    if (blockIdx.x == 0) {
      float s = 0.f;
      for (int c2 = 0; c2 < hc; ++c2) s += __ldcg(part + ((int64_t)c2 * M + m) * nrd + kR + c);
      inj[m * hc + c] = s;
    }
  }
  __syncthreads();
  float acc[NG][4] = {};
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    uint32_t y[NG][8];
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint4 v = *reinterpret_cast<const uint4*>(&dsm[row + 8 * g][u * 64 + t * 16 + 8 * q]);
        y[g][4 * q] = __byte_perm(v.x, v.y, 0x5410);
        y[g][4 * q + 1] = __byte_perm(v.x, v.y, 0x7632);
        y[g][4 * q + 2] = __byte_perm(v.z, v.w, 0x5410);
        y[g][4 * q + 3] = __byte_perm(v.z, v.w, 0x7632);
      }
    mma16k<NG>(acc, w[u][0], sc[u][0], w[u][1], sc[u][1], y);
  }
#pragma unroll
  for (int i = 0; i < 4 * NG; ++i) {
    const int s = warp * 16 + row + 8 * ((i >> 1) & 1), m = 8 * (i >> 2) + 2 * t + (i & 1);
    if (s < hc * nj && m < M) {
      const int br = s / nj;
      const int64_t kx = (int64_t)br * H + jb + s % nj;
      const float xn = __half2float(x[(int64_t)m * K + kx]) * rsv[br][m] * __ldg(nw + kx);
      gx[s][m] = xn / (1.f + __expf(-acc[i >> 2][i & 3] * (1.f / kWS)));
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * nj; i += 256) {
    const int m = i / nj, jj = i % nj;
    float s = 0.f;
    for (int c = 0; c < hc; ++c) s += gx[c * nj + jj][m];
    out[(int64_t)m * H + jb + jj] = __float2half(s * inv_hc);
    out32[(int64_t)m * H + jb + jj] = s * inv_hc;
  }
}

}  // namespace hc_tc

/// Arguments of hc_fused_pascal_q8_run; M in 1..16.
inline void hc_fused_tc_run(
    tvm::ffi::TensorView x, tvm::ffi::TensorView nw, tvm::ffi::TensorView down_q, tvm::ffi::TensorView down_d,
    tvm::ffi::TensorView up_q, tvm::ffi::TensorView up_d, tvm::ffi::TensorView part, tvm::ffi::TensorView rs,
    tvm::ffi::TensorView bar, tvm::ffi::TensorView out, tvm::ffi::TensorView out32, tvm::ffi::TensorView inj,
    int64_t hc, double eps, int64_t grid) {
  using namespace host;
  using namespace hc_mix_pascal;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"};
  auto K_s = SymbolicSize{"K"};
  auto KB_s = SymbolicSize{"K/32"};
  auto RD_s = SymbolicSize{"256+hc"};
  TensorMatcher({M_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({K_s}).with_dtype<float>().with_device(device).verify(nw);
  TensorMatcher({RD_s, K_s}).with_dtype<int8_t>().with_device(device).verify(down_q);
  TensorMatcher({RD_s, KB_s}).with_dtype<float>().with_device(device).verify(down_d);
  TensorMatcher({K_s, kR}).with_dtype<int8_t>().with_device(device).verify(up_q);
  TensorMatcher({K_s, kR / 32}).with_dtype<float>().with_device(device).verify(up_d);
  TensorMatcher({M_s, kFH}).with_dtype<fp16_t>().with_device(device).verify(out);
  TensorMatcher({M_s, kFH}).with_dtype<float>().with_device(device).verify(out32);
  TensorMatcher({M_s, hc}).with_dtype<float>().with_device(device).verify(inj);
  TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(bar);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), G = (int)grid;
  CHECK_HOST(M >= 1 && M <= 16) << "M must be in 1..16";
  CHECK_HOST(hc >= 1 && hc <= 4 && K == hc * kFH && KB_s.unwrap() * 32 == K && RD_s.unwrap() == kR + hc);
  CHECK_HOST(G % hc == 0 && (kR + hc + G / hc - 1) / (G / hc) <= 16 && hc * ((kFH + G - 1) / G) <= 128) << "bad grid " << G;
  CHECK_HOST(part.numel() >= hc * M * (kR + hc) && rs.numel() >= hc * M);
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const __half* X = static_cast<const __half*>(x.data_ptr());
  const float* NW = static_cast<const float*>(nw.data_ptr());
  const int8_t* DQ = static_cast<const int8_t*>(down_q.data_ptr());
  const float* DS = static_cast<const float*>(down_d.data_ptr());
  const int8_t* UQ = static_cast<const int8_t*>(up_q.data_ptr());
  const float* US = static_cast<const float*>(up_d.data_ptr());
  float* P = static_cast<float*>(part.data_ptr());
  float* RS = static_cast<float*>(rs.data_ptr());
  unsigned* B = static_cast<unsigned*>(bar.data_ptr());
  __half* O = static_cast<__half*>(out.data_ptr());
  float* O32 = static_cast<float*>(out32.data_ptr());
  float* I = static_cast<float*>(inj.data_ptr());
  int Mi = M, hci = (int)hc;
  float epsf = (float)eps;
  void* args[] = {&X, &NW, &DQ, &DS, &UQ, &US, &P, &RS, &B, &O, &O32, &I, &Mi, &hci, &epsf};
  CHECK_CUDA(cudaLaunchCooperativeKernel(M <= 8 ? (const void*)hc_tc::hc_fused_tc_kernel<8> : (const void*)hc_tc::hc_fused_tc_kernel<16>, dim3(G), dim3(256), args, 0, stream));
}

}  // namespace sglang
