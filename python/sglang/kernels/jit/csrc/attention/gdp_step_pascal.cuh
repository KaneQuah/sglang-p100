// One decode step of a Gated DeltaProduct layer (NemoChonk) on a P100, from the projections to the gated norm:
// causal conv of width 4 + SiLU, decay, kSteps Householder updates, the read, and the gated RMSNorm.
//
// A row of the projections is [V_0.. | K_0.. | q | z | a | b_0..], each householder slot head-major:
//   h *= exp(-exp(A) softplus(a + dt));  per slot: u = (v - h k) sigmoid(b), h += u k^T;  o = h q / sqrt(K)
//   out = rms(o silu(z)) w
//
// A block is one head of one row: no head shares a channel or a state row with another, so both states are updated
// in place without a ticket. A warp holds kRows state rows, a lane 4 neighbouring values of each.
//
// The verify form chains the tokens of a draft: it leaves both states of the slot alone and writes the state after
// every token to scratch rows, of which the caller commits one.
#pragma once
#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {
namespace gdp_step_pascal {

constexpr int kK = 128, kV = 64, kSteps = 3;
constexpr int kThreads = 512, kWarps = kThreads / 32, kRows = kV / kWarps;
constexpr int kChannels = kSteps * kV + (kSteps + 1) * kK;  // conv channels of a head
static_assert(kRows * kWarps == kV && kK == 4 * 32, "a warp holds whole state rows");
static_assert(kSteps + 1 <= kWarps, "a warp takes the norm of one key or of the query");

struct Params {
  const __half* x;  // [N, x_stride]
  int64_t x_stride;
  __half* conv;  // [slots, channels, 3]
  int64_t conv_stride;
  const float4* conv_w;  // [channels]
  const float* A_log;    // [H]
  const float* dt_bias;  // [H]
  float* state;          // [slots, H, V, K]
  int64_t state_stride;
  const int32_t* slots;  // [N]
  const float* norm_w;   // [H * V]
  __half* out;           // [N, H * V]
  int H;
  float eps;
  // Verify only.
  int tokens;                   // rows of x and out per slot
  const int32_t* scratch_rows;  // [N]
  float* scratch;               // [rows, tokens, H, V, K]
  int64_t scratch_stride;
  __half* windows;  // [rows, channels, 2 + tokens]: the inputs before and in this call; token t's window starts at t
  int64_t windows_stride, window_channel, window_step;
};

__device__ __forceinline__ float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// Sums over the lanes, the rows' shuffles interleaved.
__device__ __forceinline__ void warp_sums(float (&v)[kRows]) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
#pragma unroll
    for (int j = 0; j < kRows; ++j) v[j] += __shfl_xor_sync(device::warp::kFullMask, v[j], offset);
}

template <bool kVerify>
__global__ void __launch_bounds__(kThreads) step_kernel(const Params p) {
  const int head = blockIdx.x, n = blockIdx.y, tid = threadIdx.x, warp = tid / 32;
  const int lane = device::get_lane_id();
  const int tokens = kVerify ? p.tokens : 1;
  __half* out = p.out + (int64_t{n} * tokens * p.H + head) * kV;
  const int64_t slot = p.slots[n];
  if (slot < 0) {  // a padded row
    if (tid < kV)
      for (int t = 0; t < tokens; ++t) out[int64_t{t} * p.H * kV + tid] = __float2half_rn(0.f);
    return;
  }
  __shared__ __align__(16) float keys[kSteps + 1][kK];  // K_0.., q
  __shared__ float values[kSteps][kV];
  __shared__ float scale[kSteps + 1], beta[kSteps], o[kV], squares[kWarps];
  __shared__ float decay;

  const __half* x = p.x + int64_t{n} * tokens * p.x_stride;
  float4* state = reinterpret_cast<float4*>(p.state + slot * p.state_stride) +
                  ((int64_t{head} * kV + warp * kRows) * kK) / 4 + lane;
  float4 h[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) h[j] = state[j * kK / 4];

  float4* after = state;
  if constexpr (kVerify)
    after = reinterpret_cast<float4*>(p.scratch + p.scratch_rows[n] * p.scratch_stride) +
            ((int64_t{head} * kV + warp * kRows) * kK) / 4 + lane;
#pragma unroll 1
  for (int t = 0; t < tokens; ++t) {
    for (int c = tid; c < kChannels; c += kThreads) {
      const bool is_value = c < kSteps * kV;
      const int size = is_value ? kV : kK, rest = is_value ? c : c - kSteps * kV;
      const int part = rest / size, at = rest % size;
      const int channel = (is_value ? 0 : kSteps * kV * p.H) + (part * p.H + head) * size + at;
      __half* past = p.conv + slot * p.conv_stride + int64_t{channel} * 3;
      __half past0 = past[t < 3 ? t : 0], past1 = past[t < 2 ? t + 1 : 0], past2 = past[t < 1 ? t + 2 : 0];
      if constexpr (kVerify) {  // x is this token's row; the ones before it follow the slot's window
        if (t > 2) past0 = x[channel - 3 * p.x_stride];
        if (t > 1) past1 = x[channel - 2 * p.x_stride];
        if (t > 0) past2 = x[channel - p.x_stride];
      }
      const __half now = x[channel];
      const float4 w = p.conv_w[channel];
      const float sum = __half2float(past0) * w.x + __half2float(past1) * w.y + __half2float(past2) * w.z +
                        __half2float(now) * w.w;
      (is_value ? values[part] : keys[part])[at] = device::activation::silu(sum);
      if constexpr (kVerify) {
        __half* window = p.windows + int64_t{p.scratch_rows[n]} * p.windows_stride + channel * p.window_channel;
        if (t == 0) {
          window[0] = past1;
          window[p.window_step] = past2;
        }
        window[(t + 2) * p.window_step] = now;
      } else {
        past[0] = past1;
        past[1] = past2;
        past[2] = now;
      }
    }
    const __half* gates = x + (kChannels + kV) * p.H;  // [a | b_0..]
    if (tid == 0) {
      const float a = __half2float(gates[head]) + p.dt_bias[head];
      decay = expf(-expf(p.A_log[head]) * device::activation::softplus(a));
    } else if (tid <= kSteps) {
      beta[tid - 1] = device::activation::sigmoid(__half2float(gates[tid * p.H + head]));
    }
    __syncthreads();

    if (warp <= kSteps) {
      const float4 k = reinterpret_cast<const float4*>(keys[warp])[lane];
      const float sum = device::warp::reduce_sum(dot(k, k));
      if (lane == 0) scale[warp] = rsqrtf(sum + 1e-6f);
    }
    __syncthreads();

    const float first = decay;
#pragma unroll
    for (int j = 0; j < kRows; ++j) h[j] = make_float4(h[j].x * first, h[j].y * first, h[j].z * first, h[j].w * first);
    float sums[kRows];
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      float4 k = reinterpret_cast<const float4*>(keys[step])[lane];
      const float unit = scale[step], gate = beta[step];
      k = make_float4(k.x * unit, k.y * unit, k.z * unit, k.w * unit);
#pragma unroll
      for (int j = 0; j < kRows; ++j) sums[j] = dot(h[j], k);
      warp_sums(sums);
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        const float u = (values[step][warp * kRows + j] - sums[j]) * gate;
        h[j] = make_float4(h[j].x + u * k.x, h[j].y + u * k.y, h[j].z + u * k.z, h[j].w + u * k.w);
      }
    }
    const float4 q = reinterpret_cast<const float4*>(keys[kSteps])[lane];
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      after[j * kK / 4] = h[j];
      sums[j] = dot(h[j], q);
    }
    warp_sums(sums);
    if (lane < kRows) {
      // sums[lane], without an indexed register
      float mine = 0.f;
#pragma unroll
      for (int j = 0; j < kRows; ++j) mine = lane == j ? sums[j] : mine;
      const int at = warp * kRows + lane;
      const float z = __half2float(x[(kChannels * p.H) + head * kV + at]);
      const float gated = mine * scale[kSteps] * 0.08838834764831845f * device::activation::silu(z);  // K^-0.5
      o[at] = gated;
      sums[0] = gated * gated;
    } else {
      sums[0] = 0.f;
    }
    const float total = device::warp::reduce_sum(sums[0]);
    if (lane == 0) squares[warp] = total;
    __syncthreads();

    if (tid < kV) {
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) sum += squares[i];
      out[tid] = __float2half_rn(o[tid] * rsqrtf(sum / kV + p.eps) * p.norm_w[head * kV + tid]);
    }
    if constexpr (kVerify) {
      x += p.x_stride;
      out += int64_t{p.H} * kV;
      after += int64_t{p.H} * kV * kK / 4;
      __syncthreads();
    }
  }
}

// What both forms take: a layer of H heads and ``rows`` rows of x.
inline void check_layer(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView conv,
    tvm::ffi::TensorView conv_w,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView out,
    int64_t H,
    int64_t rows,
    host::SymbolicDevice& device) {
  using namespace host;
  const int64_t channels = H * kChannels, values = H * kV;
  auto S = SymbolicSize{"slots"};
  TensorMatcher({H}).with_dtype<fp32_t>().with_device(device).verify(A_log).verify(dt_bias);
  TensorMatcher({rows, channels + values + H * (kSteps + 1)}).with_dtype<fp16_t>().with_device(device).verify(x);
  TensorMatcher({S, channels, 3})
      .with_dtype<fp16_t>()
      .with_strides({-1, 3, 1})
      .with_device(device)
      .verify(conv);
  TensorMatcher({channels, 4}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(conv_w);
  TensorMatcher({S, H, kV, kK})
      .with_dtype<fp32_t>()
      .with_strides({-1, kV * kK, kK, 1})
      .with_device(device)
      .ensure_alignment(16)
      .verify(state);
  TensorMatcher({values}).with_dtype<fp32_t>().with_device(device).verify(norm_w);
  TensorMatcher({rows, values}).with_dtype<fp16_t>().with_device(device).verify(out);
}

inline Params layer_params(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView conv,
    tvm::ffi::TensorView conv_w,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView out,
    int64_t H,
    double eps) {
  return Params{
      .x = static_cast<const __half*>(x.data_ptr()),
      .x_stride = x.size(1),
      .conv = static_cast<__half*>(conv.data_ptr()),
      .conv_stride = conv.stride(0),
      .conv_w = static_cast<const float4*>(conv_w.data_ptr()),
      .A_log = static_cast<const float*>(A_log.data_ptr()),
      .dt_bias = static_cast<const float*>(dt_bias.data_ptr()),
      .state = static_cast<float*>(state.data_ptr()),
      .state_stride = state.stride(0),
      .slots = static_cast<const int32_t*>(slots.data_ptr()),
      .norm_w = static_cast<const float*>(norm_w.data_ptr()),
      .out = static_cast<__half*>(out.data_ptr()),
      .H = static_cast<int>(H),
      .eps = static_cast<float>(eps)};
}

}  // namespace gdp_step_pascal

/**
 * \brief One token of N rows; advances the conv and recurrent states of slots[n] in place. A row whose slot is
 *        negative gives zeros and touches no state.
 */
inline void gdp_step_pascal_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView conv,
    tvm::ffi::TensorView conv_w,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView out,
    double eps) {
  using namespace host;
  namespace gdp = gdp_step_pascal;
  auto device = SymbolicDevice{};
  auto N = SymbolicSize{"rows"};
  TensorMatcher({N}).with_dtype<int32_t>().with_device<kDLGPU>(device).verify(slots);
  const int64_t H = A_log.size(0), rows = N.unwrap();
  gdp::check_layer(x, conv, conv_w, A_log, dt_bias, state, norm_w, out, H, rows, device);
  if (rows == 0) return;
  const gdp::Params p = gdp::layer_params(x, conv, conv_w, A_log, dt_bias, state, slots, norm_w, out, H, eps);
  LaunchKernel(dim3(H, rows), gdp::kThreads, device.unwrap())(gdp::step_kernel<false>, p);
}

/**
 * \brief A chain of draft tokens for each of N slots, x and out [N * T, ..]. The states of slots[n] stay as they are;
 *        those after token t go to scratch[scratch_rows[n], t] and windows[scratch_rows[n], t]. The windows of a
 *        row's tokens overlap: a stride of one column a token.
 */
inline void gdp_verify_pascal_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView conv,
    tvm::ffi::TensorView conv_w,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView scratch,
    tvm::ffi::TensorView windows,
    tvm::ffi::TensorView scratch_rows,
    double eps) {
  using namespace host;
  namespace gdp = gdp_step_pascal;
  auto device = SymbolicDevice{};
  auto N = SymbolicSize{"slots"}, R = SymbolicSize{"scratch rows"}, T = SymbolicSize{"tokens"};
  auto WC = SymbolicSize{"window channel stride"}, WS = SymbolicSize{"window column stride"};
  TensorMatcher({N}).with_dtype<int32_t>().with_device<kDLGPU>(device).verify(slots).verify(scratch_rows);
  TensorMatcher({R, T, -1, gdp::kV, gdp::kK})
      .with_dtype<fp32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(scratch);
  const int64_t H = scratch.size(2), channels = H * gdp::kChannels;
  const int64_t rows = N.unwrap(), tokens = T.unwrap();
  TensorMatcher({R, T, channels, 3})
      .with_dtype<fp16_t>()
      .with_strides({-1, WS, WC, WS})
      .with_device(device)
      .verify(windows);
  gdp::check_layer(x, conv, conv_w, A_log, dt_bias, state, norm_w, out, H, rows * tokens, device);
  if (rows == 0) return;
  gdp::Params p = gdp::layer_params(x, conv, conv_w, A_log, dt_bias, state, slots, norm_w, out, H, eps);
  p.tokens = static_cast<int>(tokens);
  p.scratch_rows = static_cast<const int32_t*>(scratch_rows.data_ptr());
  p.scratch = static_cast<float*>(scratch.data_ptr());
  p.scratch_stride = scratch.stride(0);
  p.windows = static_cast<__half*>(windows.data_ptr());
  p.windows_stride = windows.stride(0);
  p.window_channel = WC.unwrap();
  p.window_step = WS.unwrap();
  LaunchKernel(dim3(H, rows), gdp::kThreads, device.unwrap())(gdp::step_kernel<true>, p);
}

}  // namespace sglang
