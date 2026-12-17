#pragma once

// Qwen4's n-gram embedding layer after its two projections, for a verify step of up to 8 tokens a request, in
// one launch instead of ~25 (grouped norms of key and query, gate, gated value and its norm, the dilated
// depthwise conv with the saved state, silu, the state window of every token, the add to the residual):
//   g = key_n . query_n / sqrt(H);  a = sigmoid(sign(g) sqrt(max(|g|, 1e-6)));  v = a value;  x = norm(v)
//   out = hidden + valid (v + silu(sum_j w[j] in[t + dil j])),  in = [state (S columns), x of the request's tokens]
// One CTA per request and hyper-connection branch, 8 channels a thread; everything between loads and stores is fp32.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace sglang {
namespace ple_step_pascal {

constexpr int H = 2048, HC = 4, KW = 4, DIL = 3, S = (KW - 1) * DIL, NT = 256;

__device__ __forceinline__ void load8(const __half* p, float (&f)[8]) {
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}
__device__ __forceinline__ void load8(const float* p, float (&f)[8]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) *reinterpret_cast<float4*>(f + 4 * i) = __ldg(reinterpret_cast<const float4*>(p) + i);
}
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ void put(__half* p, float x) { *p = __float2half_rn(x); }
__device__ __forceinline__ void put(__nv_bfloat16* p, float x) { *p = __float2bfloat16_rn(x); }
__device__ __forceinline__ void put(float* p, float x) { *p = x; }

// w: 1 + norm weights of key, query, value [3, HC * H], then the conv weights [HC * H, KW]
template <int W, typename St>
__global__ void __launch_bounds__(NT) step_kernel(
    const __half* __restrict__ key, const __half* __restrict__ hid, const __half* __restrict__ val,
    const float* __restrict__ w, const St* __restrict__ state, const int64_t* __restrict__ slots,
    const bool* __restrict__ valid, St* __restrict__ inter, const int* __restrict__ inter_idx, int64_t inter_s0,
    __half* __restrict__ out, float eps) {
  const int c = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ch0 = c * H + tid * 8;
  __shared__ float sm[NT / 32][4 * W];
  float v[W][8], sum[4 * W], wk[8], wq[8];
  load8(w + ch0, wk);
  load8(w + HC * H + ch0, wq);
#pragma unroll
  for (int t = 0; t < W; ++t) {
    const int64_t tok = (int64_t)r * W + t;
    float k[8], q[8];
    load8(key + tok * HC * H + ch0, k);
    load8(hid + tok * HC * H + ch0, q);
    load8(val + tok * H + tid * 8, v[t]);
    float kk = 0.f, qq = 0.f, vv = 0.f, kq = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      kk += k[e] * k[e];
      qq += q[e] * q[e];
      vv += v[t][e] * v[t][e];
      kq += (k[e] * wk[e]) * (q[e] * wq[e]);
    }
    sum[4 * t] = kk;
    sum[4 * t + 1] = qq;
    sum[4 * t + 2] = vv;
    sum[4 * t + 3] = kq;
  }
#pragma unroll
  for (int i = 0; i < 4 * W; ++i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], o);
    if (lane == 0) sm[warp][i] = sum[i];
  }
  __syncthreads();
  float a[W], rn[W];
#pragma unroll
  for (int t = 0; t < W; ++t) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int p = 0; p < NT / 32; ++p) s[i] += sm[p][4 * t + i];
    const float g = s[3] * rsqrtf(s[0] / H + eps) * rsqrtf(s[1] / H + eps) * rsqrtf((float)H);
    const float m = sqrtf(fmaxf(fabsf(g), 1e-6f));
    a[t] = 1.f / (1.f + __expf(g > 0.f ? -m : g < 0.f ? m : 0.f));
    rn[t] = a[t] * rsqrtf(a[t] * a[t] * s[2] / H + eps);
  }
  const int64_t slot = slots[r], ir = inter_idx ? inter_idx[r] : r;
  const St* st = state + (slot * HC * H + ch0) * S;
  float wv[8], o[W][8];
  load8(w + 2 * HC * H + ch0, wv);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float in[S + W];
#pragma unroll
    for (int j = 0; j < S; ++j) in[j] = to_f(st[e * S + j]);
#pragma unroll
    for (int t = 0; t < W; ++t) in[S + t] = v[t][e] * rn[t] * wv[e];
    const float4 cw = __ldg(reinterpret_cast<const float4*>(w + 3 * HC * H) + ch0 + e);
#pragma unroll
    for (int t = 0; t < W; ++t) {
      const float y = cw.x * in[t] + cw.y * in[t + DIL] + cw.z * in[t + 2 * DIL] + cw.w * in[t + 3 * DIL];
      const bool ok = valid[r * W + t];
      o[t][e] = ok ? a[t] * v[t][e] + y / (1.f + __expf(-y)) : 0.f;
      if (inter) {
        St* d = inter + ir * inter_s0 + ((int64_t)t * HC * H + ch0 + e) * S;
#pragma unroll
        for (int j = 0; j < S; ++j) put(d + j, ok ? in[t + 1 + j] : 0.f);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < W; ++t) {
    const int64_t at = ((int64_t)r * W + t) * HC * H + ch0;
    float q[8];
    load8(hid + at, q);
    __align__(16) __half2 h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(q[2 * i] + o[t][2 * i], q[2 * i + 1] + o[t][2 * i + 1]);
    *reinterpret_cast<uint4*>(out + at) = *reinterpret_cast<const uint4*>(h);
  }
}

}  // namespace ple_step_pascal

/// key, hidden, out [R * W, 8192] fp16, value [R * W, 2048] fp16, w as above, state [slots, 8192, 9] and inter
/// [rows, steps, 8192, 9] (same type; data pointer 0: none) fp16 / bf16 / fp32, slots [R] int64, valid [R * W] bool.
inline void ple_step_pascal_run(
    tvm::ffi::TensorView key, tvm::ffi::TensorView hidden, tvm::ffi::TensorView value, tvm::ffi::TensorView w,
    tvm::ffi::TensorView state, tvm::ffi::TensorView slots, tvm::ffi::TensorView valid, int64_t inter,
    int64_t inter_idx, int64_t inter_s0, tvm::ffi::TensorView out, int64_t W, double eps, int64_t state_type) {
  using namespace host;
  using namespace ple_step_pascal;
  const int R = (int)slots.numel();
  CHECK_HOST(
      R >= 1 && W >= 1 && W <= 8 && key.numel() == R * W * HC * H && hidden.numel() == key.numel() &&
      out.numel() == key.numel() && value.numel() == R * W * H && w.numel() == (3 + KW) * HC * H &&
      valid.numel() == R * W && state.size(1) == HC * H && state.size(2) == S);
  const auto stream = LaunchKernel::resolve_device(key.device());
#define PLE_RUN(w_, St)                                                                                          \
  step_kernel<w_, St><<<dim3(HC, R), NT, 0, stream>>>(                                                           \
      static_cast<const __half*>(key.data_ptr()), static_cast<const __half*>(hidden.data_ptr()),                 \
      static_cast<const __half*>(value.data_ptr()), static_cast<const float*>(w.data_ptr()),                     \
      static_cast<const St*>(state.data_ptr()), static_cast<const int64_t*>(slots.data_ptr()),                   \
      static_cast<const bool*>(valid.data_ptr()), reinterpret_cast<St*>(inter),                                  \
      reinterpret_cast<const int*>(inter_idx), inter_s0, static_cast<__half*>(out.data_ptr()), (float)eps)
#define PLE_CASE(w_)                                \
  case w_:                                          \
    if (state_type == 0) PLE_RUN(w_, __half);       \
    else if (state_type == 1) PLE_RUN(w_, __nv_bfloat16); \
    else PLE_RUN(w_, float);                        \
    break
  switch (W) {
    PLE_CASE(1);
    PLE_CASE(2);
    PLE_CASE(3);
    PLE_CASE(4);
    PLE_CASE(5);
    PLE_CASE(6);
    PLE_CASE(7);
    PLE_CASE(8);
  }
#undef PLE_CASE
#undef PLE_RUN
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
