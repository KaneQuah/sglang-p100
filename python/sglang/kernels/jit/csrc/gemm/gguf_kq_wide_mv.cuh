// Dense mat-vec for Q4_K, Q5_K and Q6R (Q6_K repacked by row) rows wider than 2,048 columns on Pascal.
//
// The kernels of moe/gguf_moe_pascal.cuh for K = 2,048 give a warp one row of 8 super-blocks, x in
// registers. Here a row takes several such passes: a warp walks its rows 8 super-blocks at a time and
// has the next 8 on the way from DRAM while it multiplies, x comes from shared memory in each pass.
#pragma once

#include "../moe/gguf_moe_pascal.cuh"

namespace sglang {
namespace gguf_kq_wide {

using namespace gguf_moe_pascal;

constexpr int kSmem = 48 * 1024;

constexpr size_t smem_bytes(int tokens, int ns) {  // x and its sums over 16 columns, fp32
  return (size_t)tokens * ns * (256 + 16) * sizeof(float);
}

// Super-blocks sb0 .. sb0 + ns - 1 of rows of nsb. part [MT, N] holds the sums of the super-blocks
// before sb0; the last piece writes y, the others part. BW: warps a block.
template <int TY, int MT, int BW>
__global__ void __launch_bounds__(BW * 32) wide_mv_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w,
    __half* __restrict__ y,
    float* __restrict__ part,
    int N,
    int nsb,
    int sb0,
    int ns,
    long ldx,
    long ldy,
    long rb) {
  extern __shared__ __align__(16) float xs[];
  const int K = ns * 256;
  float* s16 = xs + MT * K;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ls = lane >> 2;
  const int stride = gridDim.x * BW, passes = (ns + 7) >> 3;
  int r = blockIdx.x * BW + warp, p = 0;
  WideW<TY> cur;
  if (r < N && ls < ns) cur.load(w + (long)r * rb, sb0 + ls, lane, nsb);
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const __half* xm = x + m * ldx + (long)sb0 * 256;
    for (int c = threadIdx.x; c < K / 4; c += BW * 32) {
      const uint2 raw = *reinterpret_cast<const uint2*>(xm + 4 * c);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      *reinterpret_cast<float4*>(xs + m * K + swz<TY>(4 * c)) = make_float4(a.x, a.y, b.x, b.y);
    }
  }
  __syncthreads();
  // by row of x: the swizzle depends on the parity of the super-block within one row
#pragma unroll
  for (int m = 0; m < MT; ++m) sums16<TY>(xs + m * K, s16 + m * (K / 16), K);
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  while (r < N) {
    const bool row_ends = p + 1 == passes;
    const int pn = row_ends ? 0 : p + 1, rn = row_ends ? r + stride : r;
    WideW<TY> nxt;
    if (rn < N && 8 * pn + ls < ns) nxt.load(w + (long)rn * rb, sb0 + 8 * pn + ls, lane, nsb);
    const int s = 8 * p + ls;
    if (s < ns) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        WideX<TY> lx;
        lx.load(xs + m * K, s16 + m * (K / 16), s, lane);
        acc[m] += sb_dot_wide<TY>(cur, lane, lx);
      }
    }
    if (row_ends) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float v = warp_sum(acc[m]);
        acc[m] = 0.f;
        if (lane == 0) {
          if (sb0 > 0) v += part[(long)m * N + r];
          if (sb0 + ns == nsb) y[m * ldy + r] = __float2half(v);
          else part[(long)m * N + r] = v;
        }
      }
    }
    cur = nxt;
    p = pn;
    r = rn;
  }
}

}  // namespace gguf_kq_wide

/// y [M, N] = x [M, K] @ dequant(w[:N])^T; M is 1 or 2, K % 256 == 0.
/// type: 12 (Q4_K), 13 (Q5_K) or 114: [ql|qh (192) per super-block][scales (16)][d (2)][pad to 16].
/// part [M * N] fp32: scratch, used when x does not fit shared memory (45 super-blocks for one token,
/// 22 for two) and the rows are taken in pieces. sms: SMs of the card.
inline void gguf_kq_wide_mv_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView part,
    int64_t type,
    int64_t sms) {
  using namespace host;
  using namespace gguf_kq_wide;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"}, K_s = SymbolicSize{"K"}, N_s = SymbolicSize{"N"}, W_s = SymbolicSize{"Nw"};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"}, LW = SymbolicSize{"ldw"}, RB = SymbolicSize{"rb"};
  auto P_s = SymbolicSize{"part"};
  TensorMatcher({M_s, K_s}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({W_s, RB}).with_strides({LW, 1}).with_dtype<uint8_t>().with_device(device).verify(w);
  TensorMatcher({M_s, N_s}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  TensorMatcher({P_s}).with_dtype<float>().with_device(device).verify(part);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), N = (int)N_s.unwrap(), nsb = K / 256;
  const long rb = (long)LW.unwrap();
  const long row_bytes = (long)nsb * (type == 12 ? 144 : type == 13 ? 176 : 210);
  CHECK_HOST((M == 1 || M == 2) && K > 0 && K % 256 == 0 && (type == 12 || type == 13 || type == 114))
      << "gguf_kq_wide_mv: 1 or 2 tokens, K % 256 == 0, Q4_K / Q5_K / Q6R";
  CHECK_HOST(N <= W_s.unwrap() && (long)RB.unwrap() >= row_bytes && rb % 16 == 0 &&
             reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0 &&
             (M == 1 || LX.unwrap() % 4 == 0))
      << "gguf_kq_wide_mv: weight shape or alignment";
  const int most = (int)(kSmem / smem_bytes(M, 1));
  CHECK_HOST(nsb <= most || P_s.unwrap() >= (int64_t)M * N) << "gguf_kq_wide_mv: scratch";
  if (N == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W = static_cast<const uint8_t*>(w.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  auto* P = static_cast<float*>(part.data_ptr());
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap();
  for (int sb0 = 0, ns; sb0 < nsb; sb0 += ns) {
    ns = nsb - sb0 <= most ? nsb - sb0 : 16;  // whole passes of 8, then the rest
    const size_t smem = smem_bytes(M, ns);
    // two blocks of 8 warps an SM, or one of 16 where shared memory holds only one x
    const bool one = 2 * smem > (size_t)kSmem;
    const int warps = one ? 16 : 8;
    const int g = (int)std::min<int64_t>(sms * (one ? 1 : 2), (N + warps - 1) / warps);
#define WM(T, MT, BW) \
  wide_mv_kernel<T, MT, BW><<<g, BW * 32, smem, st>>>(X, W, Y, P, N, nsb, sb0, ns, ldx, ldy, rb)
#define WT(T)                                        \
  if (M == 1) { if (one) WM(T, 1, 16); else WM(T, 1, 8); } \
  else { if (one) WM(T, 2, 16); else WM(T, 2, 8); }
    if (type == 12) { WT(12) } else if (type == 13) { WT(13) } else { WT(114) }
#undef WT
#undef WM
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
