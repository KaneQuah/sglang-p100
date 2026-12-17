// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet over a prompt, for GPUs without tensor cores (Pascal). Four launches for the ~14 of the
// Triton chain (unpack, conv, split, gates, 2 norms, chunk solve / W-U / H / O, snapshots, gated norm):
//   conv   causal conv1d (width 4) + SiLU, 8 tokens read at once; the slot's window is advanced
//   qk     q, k to unit length in place (q also times the scale), the two gates of every value head
//   delta  the recurrence itself, token by token: one warp per (sequence, value head, 8 rows of V), so a
//          token's state lives in registers and there is no chunk algebra. The state after snap[n] tokens
//          (if >= 0) also goes to slot snap_slot[n], for the prefix cache
//   norm   gated RMSNorm, heads in out_proj's order
// The recurrence follows Project Neo's k_gdn_delta2 (MIT, (c) 2026 JahadTK): a warp sums its 8 rows with a
// halving butterfly, 9 shuffles instead of 40.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace gdn_prefill {

constexpr int D = 128;

struct P {
  const void* x;  // [rows, 2 H D + 2 HV D]: q k v z
  int64_t xs;
  const __half* ba;
  int64_t bas;
  void* conv;
  int64_t cs_seq, cs_dim, cs_tok;
  const float *w, *A_log, *dt, *nw;
  float* ssm;
  int64_t ssm_seq;
  const int32_t *cu, *slots, *snap, *snap_slot;
  float *u, *g;  // [rows, 2 H D + HV D], [rows, HV, 2]
  void* out;
  int N, H, HV, rows, silu, tiled;
  float eps, scale;
};

__device__ __forceinline__ float f(float v) { return v; }
__device__ __forceinline__ float f(__half v) { return __half2float(v); }
__device__ __forceinline__ float f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T to(float v);
template <> __device__ __forceinline__ float to<float>(float v) { return v; }
template <> __device__ __forceinline__ __half to<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 to<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}

template <typename X, typename C>
__global__ void __launch_bounds__(256) conv_kernel(const P p) {
  const int c = blockIdx.x * 256 + threadIdx.x, n = blockIdx.y, ch = (2 * p.H + p.HV) * D;
  if (c >= ch || p.slots[n] < 0) return;
  const int beg = p.cu[n], T = p.cu[n + 1] - beg;
  if (T <= 0) return;
  C* cs = static_cast<C*>(p.conv) + p.slots[n] * p.cs_seq + c * p.cs_dim;
  const float4 w = *reinterpret_cast<const float4*>(p.w + 4 * c);
  const X* x = static_cast<const X*>(p.x) + beg * p.xs + c;
  float* u = p.u + (int64_t)beg * ch + c;
  float s[11];
#pragma unroll
  for (int i = 0; i < 3; ++i) s[i] = f(cs[i * p.cs_tok]);
  int t = 0;
  for (; t + 8 <= T; t += 8) {
#pragma unroll
    for (int e = 0; e < 8; ++e) s[3 + e] = f(x[(t + e) * p.xs]);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float a = s[e] * w.x + s[e + 1] * w.y + s[e + 2] * w.z + s[e + 3] * w.w;
      u[(int64_t)(t + e) * ch] = a / (1.f + expf(-a));
    }
    s[0] = s[8], s[1] = s[9], s[2] = s[10];
  }
  for (; t < T; ++t) {
    const float v = f(x[t * p.xs]);
    const float a = s[0] * w.x + s[1] * w.y + s[2] * w.z + v * w.w;
    u[(int64_t)t * ch] = a / (1.f + expf(-a));
    s[0] = s[1], s[1] = s[2], s[2] = v;
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) cs[i * p.cs_tok] = to<C>(s[i]);
}

// one warp per (token, key head)
__global__ void __launch_bounds__(256) qk_kernel(const P p) {
  const int id = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int t = id / p.H, kh = id % p.H, r = p.HV / p.H;
  if (t >= p.rows) return;
  float* u = p.u + (int64_t)t * (2 * p.H + p.HV) * D;
#pragma unroll
  for (int which = 0; which < 2; ++which) {
    float4* a = reinterpret_cast<float4*>(u + (which * p.H + kh) * D) + lane;
    float4 v = *a;
    const float s = wsum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float m = rsqrtf(s + 1e-6f) * (which ? 1.f : p.scale);
    v.x *= m, v.y *= m, v.z *= m, v.w *= m;
    *a = v;
  }
  if (lane < r) {
    const int hv = kh * r + lane;
    const __half* b = p.ba + t * p.bas;
    const float x = f(b[p.HV + hv]) + p.dt[hv];
    const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
    float* g = p.g + ((int64_t)t * p.HV + hv) * 2;
    g[0] = 1.f / (1.f + expf(-f(b[hv])));
    g[1] = expf(-expf(p.A_log[hv]) * sp);
  }
}

// sum over the 32 lanes of v[c], c < 8; returns the sum of column col(lane)
__device__ __forceinline__ int col(int lane) { return 4 * (lane >> 4) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1); }
__device__ __forceinline__ float red8(const float (&v)[8], int lane) {
  float a[4], b[2];
  const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
#pragma unroll
  for (int c = 0; c < 4; ++c) a[c] = (h16 ? v[c + 4] : v[c]) + __shfl_xor_sync(~0u, h16 ? v[c] : v[c + 4], 16);
#pragma unroll
  for (int c = 0; c < 2; ++c) b[c] = (h8 ? a[c + 2] : a[c]) + __shfl_xor_sync(~0u, h8 ? a[c] : a[c + 2], 8);
  float s = (h4 ? b[1] : b[0]) + __shfl_xor_sync(~0u, h4 ? b[0] : b[1], 4);
  s += __shfl_xor_sync(~0u, s, 2);
  s += __shfl_xor_sync(~0u, s, 1);
  return s;
}

__global__ void __launch_bounds__(32) delta_kernel(const P p) {
  const int hv = blockIdx.x, v0 = blockIdx.y * 8, n = blockIdx.z, lane = threadIdx.x;
  const int slot = p.slots[n], beg = p.cu[n], T = p.cu[n + 1] - beg;
  if (slot < 0 || T <= 0) return;
  const int kh = hv / (p.HV / p.H), ch = (2 * p.H + p.HV) * D, mc = col(lane);
  const int snap = p.snap_slot[n] >= 0 ? p.snap[n] : -1;
  const int64_t at = (int64_t)hv * D * D + (int64_t)v0 * D;
  float* S = p.ssm + slot * p.ssm_seq + at;
  float s[4][8];  // k = 4 lane + r (float4), v = v0 + c
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const float4 a = reinterpret_cast<const float4*>(S + c * D)[lane];
    s[0][c] = a.x, s[1][c] = a.y, s[2][c] = a.z, s[3][c] = a.w;
  }
  auto store = [&](float* d) {
#pragma unroll
    for (int c = 0; c < 8; ++c)
      reinterpret_cast<float4*>(d + c * D)[lane] = make_float4(s[0][c], s[1][c], s[2][c], s[3][c]);
  };
  float4 nq, nk;
  float nv;
  float2 ng;
  float* u = p.u + (int64_t)beg * ch;
  const float2* g = reinterpret_cast<const float2*>(p.g) + (int64_t)beg * p.HV + hv;
  auto load = [&](int t) {
    const float* row = u + (int64_t)t * ch;
    nq = reinterpret_cast<const float4*>(row + kh * D)[lane];
    nk = reinterpret_cast<const float4*>(row + (p.H + kh) * D)[lane];
    nv = row[(2 * p.H + hv) * D + v0 + mc];
    ng = g[(int64_t)t * p.HV];
  };
  load(0);
  for (int t = 0; t < T; ++t) {
    if (t == snap) store(p.ssm + p.snap_slot[n] * p.ssm_seq + at);
    const float q[4] = {nq.x, nq.y, nq.z, nq.w}, k[4] = {nk.x, nk.y, nk.z, nk.w};
    const float v = nv, beta = ng.x, eg = ng.y;
    if (t + 1 < T) load(t + 1);  // its latency hides behind this token
    float a[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      a[c] = 0.f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s[r][c] *= eg;
        a[c] = fmaf(s[r][c], k[r], a[c]);
      }
    }
    const float d = (v - red8(a, lane)) * beta;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float dc = __shfl_sync(~0u, d, (c >> 2) * 16 + ((c >> 1) & 1) * 8 + (c & 1) * 4);
      a[c] = 0.f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s[r][c] = fmaf(k[r], dc, s[r][c]);
        a[c] = fmaf(s[r][c], q[r], a[c]);
      }
    }
    const float o = red8(a, lane);
    // the value is read (above, one token ahead), so its place takes the output
    if ((lane & 3) == 0) u[(int64_t)t * ch + (2 * p.H + hv) * D + v0 + mc] = o;
  }
  if (snap == T) store(p.ssm + p.snap_slot[n] * p.ssm_seq + at);
  store(S);
}

// one warp per (token, value head)
template <typename X>
__global__ void __launch_bounds__(256) norm_kernel(const P p) {
  const int64_t id = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, t = id / p.HV, hv = id % p.HV, r = p.HV / p.H;
  if (t >= p.rows) return;
  const float4 x = reinterpret_cast<const float4*>(p.u + (int64_t)t * (2 * p.H + p.HV) * D + (2 * p.H + hv) * D)[lane];
  const float4 w = reinterpret_cast<const float4*>(p.nw)[lane];
  const X* z = static_cast<const X*>(p.x) + t * p.xs + (2 * p.H + p.HV + hv) * D + lane * 4;
  const float m = rsqrtf(wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) / D + p.eps);
  const int ohv = p.tiled ? (hv % r) * p.H + hv / r : hv;
  X* o = static_cast<X*>(p.out) + (int64_t)t * p.HV * D + ohv * D + lane * 4;
  const float xv[4] = {x.x * w.x, x.y * w.y, x.z * w.z, x.w * w.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float zz = f(z[i]), s = 1.f / (1.f + expf(-zz));
    o[i] = to<X>(xv[i] * m * (p.silu ? zz * s : s));
  }
}

}  // namespace gdn_prefill

inline void gdn_prefill_pascal(
    tvm::ffi::TensorView x, tvm::ffi::TensorView ba, tvm::ffi::TensorView conv, tvm::ffi::TensorView w,
    tvm::ffi::TensorView A_log, tvm::ffi::TensorView dt, tvm::ffi::TensorView ssm, tvm::ffi::TensorView cu,
    tvm::ffi::TensorView slots, tvm::ffi::TensorView snap, tvm::ffi::TensorView snap_slot, tvm::ffi::TensorView nw,
    tvm::ffi::TensorView u, tvm::ffi::TensorView g, tvm::ffi::TensorView out, int64_t N, int64_t H, int64_t HV,
    int64_t conv_dtype, int64_t silu, int64_t tiled, double eps, double scale) {
  using namespace host;
  using namespace gdn_prefill;
  auto fp = [](const tvm::ffi::TensorView& t) { return static_cast<float*>(t.data_ptr()); };
  auto ip = [](const tvm::ffi::TensorView& t) { return static_cast<const int32_t*>(t.data_ptr()); };
  P p;
  p.x = x.data_ptr(), p.xs = x.stride(0);
  p.ba = static_cast<const __half*>(ba.data_ptr()), p.bas = ba.stride(0);
  p.conv = conv.data_ptr(), p.cs_seq = conv.stride(0), p.cs_dim = conv.stride(1), p.cs_tok = conv.stride(2);
  p.w = fp(w), p.A_log = fp(A_log), p.dt = fp(dt), p.nw = fp(nw);
  p.ssm = fp(ssm), p.ssm_seq = ssm.stride(0);
  p.cu = ip(cu), p.slots = ip(slots), p.snap = ip(snap), p.snap_slot = ip(snap_slot);
  p.u = fp(u), p.g = fp(g), p.out = out.data_ptr();
  p.N = N, p.H = H, p.HV = HV, p.rows = x.size(0), p.silu = silu, p.tiled = tiled;
  p.eps = eps, p.scale = scale;
  CHECK_HOST(x.dtype().bits == out.dtype().bits) << "gdn prefill: input and output of one type";
  const auto st = LaunchKernel::resolve_device(x.device());
  const bool f32 = x.dtype().bits == 32;
  const dim3 cg(((2 * H + HV) * D + 255) / 256, N);
#define L(CT) if (f32) conv_kernel<float, CT><<<cg, 256, 0, st>>>(p); else conv_kernel<__half, CT><<<cg, 256, 0, st>>>(p);
  if (conv_dtype == 0) { L(__half) } else if (conv_dtype == 1) { L(__nv_bfloat16) } else { L(float) }
#undef L
  qk_kernel<<<(p.rows * H + 7) / 8, 256, 0, st>>>(p);
  delta_kernel<<<dim3(HV, D / 8, N), 32, 0, st>>>(p);
  const int ng = (p.rows * HV + 7) / 8;
  if (f32) norm_kernel<float><<<ng, 256, 0, st>>>(p);
  else norm_kernel<__half><<<ng, 256, 0, st>>>(p);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
