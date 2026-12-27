// Dense GGUF mat-vecs whose rows are decoded 8 columns at a time (gguf_iq_lane.cuh): the row step
// shared by the one-matrix kernel (gguf_moe_pascal.cuh) and by the two here. l8_multi_mv_kernel multiplies
// several matrices of different types with the same input; l8_routed_mv_kernel the experts of every route.
// Weights are cold in every decode step, so their warps have the next row on the way while they multiply one.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include "gguf_iq_lane.cuh"

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace gguf_l8_mv {

constexpr int kWarps = 8;

// sum_k byte_k(w) * (x_k with sign bit k of s flipped), over 4 bytes; bit 0 of s = k 0
__device__ __forceinline__ float dot4s(uint32_t w, uint32_t s, const float* x, float a) {
  using gguf_iq::ubyte_f;
  a = fmaf(ubyte_f<0>(w), __int_as_float(__float_as_int(x[0]) ^ ((s << 31) & 0x80000000u)), a);
  a = fmaf(ubyte_f<1>(w), __int_as_float(__float_as_int(x[1]) ^ ((s << 30) & 0x80000000u)), a);
  a = fmaf(ubyte_f<2>(w), __int_as_float(__float_as_int(x[2]) ^ ((s << 29) & 0x80000000u)), a);
  return fmaf(ubyte_f<3>(w), __int_as_float(__float_as_int(x[3]) ^ ((s << 28) & 0x80000000u)), a);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// x staged fp32 with 4 floats of pad every 4 groups of 8 (distinct banks per warp phase)
__device__ __host__ __forceinline__ constexpr int l8x_pos(int G) { return 8 * G + 4 * (G >> 2); }

// The block writes its MT rows of x (rows >= M are zero) to xs, l8x_pos(K / 8) floats a row.
template <int MT>
__device__ __forceinline__ void l8_stage(float* __restrict__ xs, const __half* __restrict__ x, int M, int K, long ldx) {
  const int KP = l8x_pos(K / 8);
  for (int i = threadIdx.x; i < MT * (K / 4); i += blockDim.x) {
    const int m = i / (K / 4), c = i % (K / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m < M) {
      const uint2 raw = *reinterpret_cast<const uint2*>(x + m * ldx + 4 * c);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    }
    *reinterpret_cast<float4*>(xs + m * KP + l8x_pos(c >> 1) + 4 * (c & 1)) = v;
  }
}

constexpr int kF16 = 1;  // ggml's F16: plain fp16 rows

// This lane's part of a row's dot with each staged x; lane l takes columns 8 l .. + 7 of a super-block.
template <int TY, int MT, typename P>
__device__ __forceinline__ void l8_row(P row, const float* __restrict__ xs, int KP, int nsb,
                                       int lane, float (&acc)[MT]) {
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
#pragma unroll 4
  for (int sb = 0; sb < nsb; ++sb) {
    const int xo = l8x_pos(32 * sb + lane);
    if constexpr (TY == kF16) {
      const uint4 raw = gguf_iq::ld_as<uint4>(row + (512 * sb + 16 * lane));
      const __half2* h = reinterpret_cast<const __half2*>(&raw);
      float2 w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) w[i] = __half22float2(h[i]);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const float4 a0 = *reinterpret_cast<const float4*>(xs + m * KP + xo);
        const float4 a1 = *reinterpret_cast<const float4*>(xs + m * KP + xo + 4);
        acc[m] = fmaf(w[1].y, a0.w, fmaf(w[1].x, a0.z, fmaf(w[0].y, a0.y, fmaf(w[0].x, a0.x, acc[m]))));
        acc[m] = fmaf(w[3].y, a1.w, fmaf(w[3].x, a1.z, fmaf(w[2].y, a1.y, fmaf(w[2].x, a1.x, acc[m]))));
      }
    } else {
      const gguf_iq::L8 q = gguf_iq::lane8_raw<TY>(row + sb * gguf_iq::sb_bytes<TY>(), lane >> 2, lane & 3);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const float4 a0 = *reinterpret_cast<const float4*>(xs + m * KP + xo);
        const float4 a1 = *reinterpret_cast<const float4*>(xs + m * KP + xo + 4);
        const float xv0[4] = {a0.x, a0.y, a0.z, a0.w}, xv1[4] = {a1.x, a1.y, a1.z, a1.w};
        float d = dot4s(q.w0, q.s, xv0, 0.f);
        d = dot4s(q.w1, q.s >> 4, xv1, d);
        const float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
        acc[m] += fmaf(q.f, d, q.c * xsum);
      }
    }
  }
}

constexpr int kMaxSegs = 8;
constexpr int kRowLoads = 4;  // 16-byte loads a lane makes for one row: 2 KB a warp

struct Seg {  // one matrix
  const uint8_t* w;
  int64_t rb;  // bytes from row to row
  int start;   // first output column
  int type;    // ggml type
};
struct Segs {
  Seg s[kMaxSegs];
  int n, rows;
};

/// Bytes of a row staged in shared memory; 0 for fp16 rows, which are read in place.
__device__ __host__ __forceinline__ constexpr int staged_bytes(int type, int K) {
  return type == kF16 ? 0 : K / 256 * (type == 12 ? 144 : gguf_iq::sb_bytes_rt(type));
}

// One row on its way from memory to the warp: the 16-byte words that hold it, 512 bytes a load.
struct RowFetch {
  uint4 v[kRowLoads];
  const uint8_t* row;
  int span;  // bytes from the first word to the end of the row

  __device__ __forceinline__ void load(const uint8_t* from, int bytes, int lane) {
    row = from;
    const int off = (int)(reinterpret_cast<uintptr_t>(row) & 15);
    span = bytes ? bytes + off : 0;
    // __ldcg: past L1, which then keeps the types' lookup tables
#pragma unroll
    for (int i = 0; i < kRowLoads; ++i)
      if (512 * i + 16 * lane < span) v[i] = __ldcg(reinterpret_cast<const uint4*>(row - off) + 32 * i + lane);
  }
  __device__ __forceinline__ gguf_iq::SmemRow store(uint8_t* ws, int lane) const {
#pragma unroll
    for (int i = 0; i < kRowLoads; ++i)
      if (512 * i + 16 * lane < span) reinterpret_cast<uint4*>(ws)[32 * i + lane] = v[i];
    __syncwarp();
    return {ws + (reinterpret_cast<uintptr_t>(row) & 15)};
  }
};

// relu(fp16(clamp tanh(h / clamp)))^2, as nemotron_shortcut.clamped_relu2
__device__ __forceinline__ __half relu2_clamped(__half h, float clamp) {
  const float c = fmaxf(__half2float(__float2half(clamp * tanhf(__half2float(h) / clamp))), 0.f);
  return __float2half(c * c);
}

// y[m, seg.start + r] = x[m] . W_seg[r], over the rows of every matrix; with clamp > 0 its squared ReLU.
template <int MT>
__global__ void __launch_bounds__(kWarps * 32) l8_multi_mv_kernel(const Segs segs, const __half* __restrict__ x,
                                                                  __half* __restrict__ y, int M, int K, long ldx,
                                                                  long ldy, int row_smem, float clamp) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps;
  int si = 0, r = blockIdx.x * kWarps + warp;
  RowFetch next;
  const auto fetch = [&]() {
    while (si + 1 < segs.n && r >= segs.s[si + 1].start) ++si;
    const Seg& s = segs.s[si];
    next.load(s.w + (r - s.start) * s.rb, staged_bytes(s.type, K), lane);
  };
  if (r < segs.rows) fetch();
  float* xs = reinterpret_cast<float*>(smem + kWarps * row_smem);
  l8_stage<MT>(xs, x, M, K, ldx);
  __syncthreads();
  const int KP = l8x_pos(K / 8), nsb = K / 256;
  while (r < segs.rows) {
    const gguf_iq::SmemRow row = next.store(smem + warp * row_smem, lane);
    const uint8_t* direct = next.row;
    const int type = segs.s[si].type, out = r;
    r += stride;
    if (r < segs.rows) fetch();
    float acc[MT];
    switch (type) {
#define L8_CASE(T) case T: l8_row<T, MT>(row, xs, KP, nsb, lane, acc); break;
      L8_CASE(12) L8_CASE(16) L8_CASE(17) L8_CASE(18) L8_CASE(19) L8_CASE(20) L8_CASE(21) L8_CASE(22) L8_CASE(23)
      L8_CASE(29)
#undef L8_CASE
      default: l8_row<kF16, MT>(direct, xs, KP, nsb, lane, acc);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const float v = warp_sum(acc[m]);
      if (lane == 0 && m < M) {
        const __half h = __float2half(v);
        y[m * ldy + out] = clamp > 0.f ? relu2_clamped(h, clamp) : h;
      }
    }
  }
}

__device__ __forceinline__ void put(__half* y, float v, float clamp) { *y = relu2_clamped(__float2half(v), clamp); }
__device__ __forceinline__ void put(float* y, float v, float weight) { *y = v * weight; }

// Route p sends x[p / per_x] through expert ids[p]: y[p, r] = put(x . W[ids[p], r]); a negative id gives zeros.
// fp16 y: the squared ReLU of the up projection. fp32 y: the down projection times the route's weight.
// grid (blocks a route, routes).
template <int TY, typename Y>
__global__ void __launch_bounds__(kWarps * 32) l8_routed_mv_kernel(const __half* __restrict__ x,
                                                                   const uint8_t* __restrict__ w,
                                                                   const int32_t* __restrict__ ids,
                                                                   const float* __restrict__ weights, Y* __restrict__ y,
                                                                   int per_x, int N, int K, int64_t rb, int row_smem,
                                                                   float clamp) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, stride = gridDim.x * kWarps;
  const int p = blockIdx.y, e = ids[p], nsb = K / 256, bytes = nsb * gguf_iq::sb_bytes<TY>();
  int r = blockIdx.x * kWarps + warp;
  Y* out = y + (int64_t)p * N;
  if (e < 0) {
    for (; r < N; r += stride)
      if (lane == 0) out[r] = Y{};
    return;
  }
  const uint8_t* we = w + (int64_t)e * N * rb;
  const float arg = weights ? weights[p] : clamp;
  RowFetch next;
  if (r < N) next.load(we + r * rb, bytes, lane);
  float* xs = reinterpret_cast<float*>(smem + kWarps * row_smem);
  l8_stage<1>(xs, x + (int64_t)(p / per_x) * K, 1, K, K);
  __syncthreads();
  while (r < N) {
    const gguf_iq::SmemRow row = next.store(smem + warp * row_smem, lane);
    const int at = r;
    r += stride;
    if (r < N) next.load(we + r * rb, bytes, lane);
    float acc[1];
    l8_row<TY, 1>(row, xs, l8x_pos(K / 8), nsb, lane, acc);
    const float v = warp_sum(acc[0]);
    if (lane == 0) put(out + at, v, arg);
  }
}

// out[t, n] = fp16(sum_k y[t * top_k + k, n]); grid (N / 128, tokens)
__global__ void __launch_bounds__(128) route_sum_kernel(const float* __restrict__ y, __half* __restrict__ out,
                                                        int top_k, int N) {
  const int n = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
  if (n >= N) return;
  float sum = 0.f;
  for (int k = 0; k < top_k; ++k) sum += y[((int64_t)t * top_k + k) * N + n];
  out[(int64_t)t * N + n] = __float2half(sum);
}

}  // namespace gguf_l8_mv

/// Ungated experts of top_k routes a token: x [T, H] fp16, w1 [E, I, bytes] of type TY1, w2 [E, H, bytes] of type
/// TY2, ids and weights [T, top_k], out [T, H] fp16. up [T * top_k, I] fp16 and down [T * top_k, H] fp32 are scratch.
template <int TY1, int TY2>
void gguf_l8_relu2_moe_run(tvm::ffi::TensorView x, tvm::ffi::TensorView w1, tvm::ffi::TensorView w2,
                           tvm::ffi::TensorView ids, tvm::ffi::TensorView weights, tvm::ffi::TensorView up,
                           tvm::ffi::TensorView down, tvm::ffi::TensorView out, double clamp, int64_t blocks) {
  using namespace host;
  using namespace gguf_l8_mv;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, H = SymbolicSize{"hidden"}, I = SymbolicSize{"intermediate"};
  auto E = SymbolicSize{"experts"}, R = SymbolicSize{"top_k"}, P = SymbolicSize{"routes"};
  auto B1 = SymbolicSize{"up row bytes"}, B2 = SymbolicSize{"down row bytes"};
  TensorMatcher({T, H}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).ensure_alignment(8).verify(x).verify(out);
  TensorMatcher({E, I, B1}).with_dtype<uint8_t>().verify(w1);  // may be host memory mapped for the GPU
  TensorMatcher({E, H, B2}).with_dtype<uint8_t>().verify(w2);
  TensorMatcher({T, R}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T, R}).with_dtype<fp32_t>().with_device(device).verify(weights);
  TensorMatcher({P, I}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(up);
  TensorMatcher({P, H}).with_dtype<fp32_t>().with_device(device).verify(down);
  const int h = (int)H.unwrap(), i = (int)I.unwrap(), top_k = (int)R.unwrap(), routes = (int)P.unwrap();
  CHECK_HOST(routes == T.unwrap() * top_k && h % 256 == 0 && i % 256 == 0) << "gguf_l8_relu2_moe: shapes";
  CHECK_HOST(B1.unwrap() == h / 256 * gguf_iq::sb_bytes<TY1>() && B2.unwrap() == i / 256 * gguf_iq::sb_bytes<TY2>())
      << "gguf_l8_relu2_moe: row bytes";
  if (routes == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* idp = static_cast<const int32_t*>(ids.data_ptr());
  auto* upp = static_cast<__half*>(up.data_ptr());
  auto* dnp = static_cast<float*>(down.data_ptr());
  const auto launch = [&](auto kernel, const __half* in, const tvm::ffi::TensorView& w, const float* wts, auto* y,
                          int per_x, int n, int k, int64_t rb) {
    const int row_smem = (int)(rb + 15) / 16 * 16 + 16;
    const size_t smem = (size_t)kWarps * row_smem + (size_t)l8x_pos(k / 8) * sizeof(float);
    CHECK_HOST(row_smem <= 512 * kRowLoads && smem <= 48 * 1024) << "gguf_l8_relu2_moe: rows too long";
    const int g = (int)std::max<int64_t>(1, std::min<int64_t>((blocks + routes - 1) / routes, (n + kWarps - 1) / kWarps));
    kernel<<<dim3(g, routes), kWarps * 32, smem, st>>>(in, static_cast<const uint8_t*>(w.data_ptr()), idp, wts, y, per_x,
                                                       n, k, rb, row_smem, (float)clamp);
    CHECK_CUDA(cudaGetLastError());
  };
  launch(l8_routed_mv_kernel<TY1, __half>, static_cast<const __half*>(x.data_ptr()), w1, (const float*)nullptr, upp,
         top_k, i, h, (int64_t)B1.unwrap());
  launch(l8_routed_mv_kernel<TY2, float>, (const __half*)upp, w2, static_cast<const float*>(weights.data_ptr()), dnp, 1,
         h, i, (int64_t)B2.unwrap());
  route_sum_kernel<<<dim3((h + 127) / 128, (int)T.unwrap()), 128, 0, st>>>(
      dnp, static_cast<__half*>(out.data_ptr()), top_k, h);
  CHECK_CUDA(cudaGetLastError());
}

/// y [M, rows of all matrices] = x [M, K] @ [W_0; W_1; ..]^T, M <= 2, K % 256 == 0.
/// table: int64 on the CPU, a row {address, row bytes, first output column, type} per matrix; the
/// caller checked the matrices and keeps them alive. clamp > 0 applies the squared ReLU.
inline void gguf_l8_multi_mv_run(tvm::ffi::TensorView x, tvm::ffi::TensorView table, tvm::ffi::TensorView y,
                                 double clamp, int64_t blocks) {
  using namespace host;
  using namespace gguf_l8_mv;
  auto device = SymbolicDevice{};
  auto M_s = SymbolicSize{"M"}, K_s = SymbolicSize{"K"}, N_s = SymbolicSize{"N"}, S_s = SymbolicSize{"matrices"};
  auto LX = SymbolicSize{"ldx"}, LY = SymbolicSize{"ldy"};
  TensorMatcher({M_s, K_s}).with_strides({LX, 1}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({M_s, N_s}).with_strides({LY, 1}).with_dtype<fp16_t>().with_device(device).verify(y);
  TensorMatcher({S_s, 4}).with_dtype<int64_t>().template with_device<kDLCPU>().verify(table);
  const int M = (int)M_s.unwrap(), K = (int)K_s.unwrap(), n = (int)S_s.unwrap();
  CHECK_HOST(M >= 1 && M <= 2 && K % 256 == 0 && n >= 1 && n <= kMaxSegs) << "gguf_l8_multi_mv: M " << M << ", K " << K;
  int row_smem = 0;  // whole loads, plus one word for rows that start inside one
  Segs segs{};
  segs.n = n;
  segs.rows = (int)N_s.unwrap();
  const auto* t = static_cast<const int64_t*>(table.data_ptr());
  for (int i = 0; i < n; ++i) {
    const Seg s{reinterpret_cast<const uint8_t*>(t[4 * i]), t[4 * i + 1], (int)t[4 * i + 2], (int)t[4 * i + 3]};
    const int bytes = staged_bytes(s.type, K);
    CHECK_HOST(s.type == kF16 || bytes > 0) << "gguf_l8_multi_mv: type " << s.type;
    if (bytes) row_smem = std::max(row_smem, (bytes + 15) / 16 * 16 + 16);
    segs.s[i] = s;
  }
  CHECK_HOST(row_smem <= 512 * kRowLoads) << "gguf_l8_multi_mv: row too long";
  const size_t smem = (size_t)kWarps * row_smem + (size_t)M * l8x_pos(K / 8) * sizeof(float);
  CHECK_HOST(smem <= 48 * 1024) << "gguf_l8_multi_mv: x too large for smem";
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int g = (int)std::max<int64_t>(1, std::min<int64_t>(blocks, (segs.rows + kWarps - 1) / kWarps));
  const auto* X = static_cast<const __half*>(x.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const long ldx = (long)LX.unwrap(), ldy = (long)LY.unwrap();
  if (M == 1) {
    l8_multi_mv_kernel<1><<<g, kWarps * 32, smem, st>>>(segs, X, Y, M, K, ldx, ldy, row_smem, (float)clamp);
  } else {
    l8_multi_mv_kernel<2><<<g, kWarps * 32, smem, st>>>(segs, X, Y, M, K, ldx, ldy, row_smem, (float)clamp);
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
