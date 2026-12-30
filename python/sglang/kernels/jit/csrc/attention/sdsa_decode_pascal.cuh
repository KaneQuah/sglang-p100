// Token-sparse MQA of decode steps (NemoChonk) on a P100: each query token attends to its topk best keys.
//
//   score   score(p) = sum_h w[h] * relu(q[h] . key[p]) for every causal position p, as integers in score order.
//   pick    the topk best positions by radix selection, as KV slots in position order: those above the topk-th
//           best score, then as many equal to it as still fit, first positions first.
//   attend  attend_kernel of hot_attn_pascal.cuh, which reads the picked fp16 rows in place.
//
// With at most topk causal keys all are kept: score then does nothing and pick lists every position. The lengths are
// read on the card, so a captured graph costs what its current context needs.
#pragma once
#include "hot_attn_pascal.cuh"

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {
namespace sdsa_decode_pascal {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kHeads = 4, kDim = 128;
constexpr int kKeysPerStep = 4;     // keys a warp has in flight
constexpr int kKeysPerBlock = 128;  // 64 blocks for 8,192 positions: one wave of a P100
constexpr int kRound = 4 * kThreads;
static_assert(kKeysPerBlock % (kWarps * kKeysPerStep) == 0, "whole steps a warp");

// maps floats to integers with the same order
__device__ __forceinline__ uint32_t sortable(float f) {
  const uint32_t b = __float_as_uint(f);
  return b & 0x80000000u ? ~b : b | 0x80000000u;
}

__device__ __forceinline__ float4 half4(uint2 raw) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__global__ void __launch_bounds__(kThreads, 2) score_kernel(
    const __half* __restrict__ q,     // [R, kHeads, kDim]
    const float* __restrict__ w,      // [R, kHeads]
    const __half* __restrict__ keys,  // [slots, kDim]
    const int32_t* __restrict__ r2t,
    int64_t r2t_stride,
    const int64_t* __restrict__ req,
    const int64_t* __restrict__ lens,
    uint32_t* __restrict__ score,  // [R, stride]
    int stride,
    int width,
    int topk) {
  const int r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = min(static_cast<int>(lens[r]), width), first = blockIdx.x * kKeysPerBlock;
  if (n <= topk || first >= n) return;
  __shared__ float4 qsm[kHeads][kDim / 4];
  if (tid < kHeads * (kDim / 4))
    qsm[tid / 32][lane] = half4(reinterpret_cast<const uint2*>(q + static_cast<int64_t>(r) * kHeads * kDim)[tid]);
  static_assert(kDim / 4 == 32 && kHeads * 32 <= kThreads, "a thread loads 4 values of q");
  __syncthreads();
  const int32_t* slots = r2t + req[r] * r2t_stride;
  for (int s = 0; s < kKeysPerBlock / kWarps; s += kKeysPerStep) {
    const int p0 = first + warp * (kKeysPerBlock / kWarps) + s;
    if (p0 >= n) break;
    uint2 raw[kKeysPerStep];
#pragma unroll
    for (int i = 0; i < kKeysPerStep; ++i)
      raw[i] = __ldg(reinterpret_cast<const uint2*>(keys + static_cast<int64_t>(slots[min(p0 + i, n - 1)]) * kDim) + lane);
    constexpr int V = kKeysPerStep * kHeads;
    float a[V];
#pragma unroll
    for (int i = 0; i < kKeysPerStep; ++i) {
      const float4 k = half4(raw[i]);
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        const float4 v = qsm[h][lane];
        a[i * kHeads + h] = fmaf(v.w, k.w, fmaf(v.z, k.z, fmaf(v.y, k.y, v.x * k.x)));
      }
    }
    // Recursive halving: lanes 2 j and 2 j + 1 end with dot j.
    static_assert(V == 16, "16 dots, two lanes each");
#pragma unroll
    for (int m = V / 2, o = 16; m; m >>= 1, o >>= 1)
#pragma unroll
      for (int i = 0; i < m; ++i) {
        const bool up = lane & o;
        a[i] = (up ? a[i + m] : a[i]) + __shfl_xor_sync(0xffffffffu, up ? a[i] : a[i + m], o);
      }
    const float dot = a[0] + __shfl_xor_sync(0xffffffffu, a[0], 1);
    float sum = w[static_cast<int64_t>(r) * kHeads + ((lane >> 1) & (kHeads - 1))] * fmaxf(dot, 0.f);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    const int p = p0 + (lane >> 3);
    if ((lane & 7) == 0 && p < n) score[static_cast<int64_t>(r) * stride + p] = sortable(sum + 0.f);  // -0 -> 0
  }
}

// One block a row. cells: ~slot, as attend_kernel takes rows that are not in a cache.
__global__ void __launch_bounds__(kThreads) pick_kernel(
    const uint32_t* __restrict__ score,
    int stride,
    const int32_t* __restrict__ r2t,
    int64_t r2t_stride,
    const int64_t* __restrict__ req,
    const int64_t* __restrict__ lens,
    int32_t* __restrict__ cells,  // [R, topk]
    int32_t* __restrict__ nk,     // [R]
    int width,
    int topk) {
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = min(static_cast<int>(lens[r]), width);
  const int32_t* slots = r2t + req[r] * r2t_stride;
  int32_t* out = cells + static_cast<int64_t>(r) * topk;
  if (tid == 0) nk[r] = min(n, topk);
  if (n <= topk) {
    for (int p = tid; p < n; p += kThreads)
      out[p] = ~slots[p];
    return;
  }
  const uint4* sv = reinterpret_cast<const uint4*>(score + static_cast<int64_t>(r) * stride);
  const int rounds = (n + kRound - 1) / kRound;
  __shared__ int bins[256];
  __shared__ int found[2];
  uint32_t prefix = 0;  // the leading digits of the topk-th best score
  int need = topk;      // its rank, from 1, among the scores with that prefix
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    for (int c = 0; c < rounds; ++c) {
      const int p = c * kRound + 4 * tid;
      const uint4 v4 = p < n ? sv[p / 4] : make_uint4(0, 0, 0, 0);
      const uint32_t v[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const bool valid = p + i < n;
        const uint32_t digit = (v[i] >> shift) & 255u;
        if (shift == 24) {
          // The leading digit is a sign and an exponent, so few differ: one add for all equal lanes of a warp.
          bool left = valid;
          while (uint32_t todo = __ballot_sync(0xffffffffu, left)) {
            const int src = __ffs(todo) - 1;
            const uint32_t d = __shfl_sync(0xffffffffu, digit, src);
            const uint32_t same = __ballot_sync(0xffffffffu, left && digit == d);
            if (lane == src) atomicAdd(&bins[d], __popc(same));
            left = left && digit != d;
          }
        } else if (valid && (v[i] >> (shift + 8)) == prefix) {
          atomicAdd(&bins[digit], 1);
        }
      }
    }
    __syncthreads();
    // Lane 0 of a warp takes the sum of its 32 bins, then thread 0 finds the warp, then the bin.
    __shared__ int total[kWarps];
    int sum = bins[tid];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) total[warp] = sum;
    __syncthreads();
    if (tid == 0) {
      int g = kWarps - 1, left = need;
      while (g > 0 && left > total[g])
        left -= total[g--];
      int b = 31;
      while (b > 0 && left > bins[32 * g + b])
        left -= bins[32 * g + b--];
      found[0] = 32 * g + b;
      found[1] = left;
    }
    __syncthreads();
    prefix = prefix << 8 | static_cast<uint32_t>(found[0]);
    need = found[1];
    __syncthreads();
  }
  // need scores equal to prefix still fit behind the topk - need better ones.
  __shared__ int count[2][kWarps];
  int base[2] = {0, topk - need};
  for (int c = 0; c < rounds; ++c) {
    const int p = c * kRound + 4 * tid;
    const uint4 v4 = p < n ? sv[p / 4] : make_uint4(0, 0, 0, 0);
    const uint32_t v[4] = {v4.x, v4.y, v4.z, v4.w};
    const uint32_t below = (1u << lane) - 1u;
    int rank[2] = {0, 0}, all[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bool valid = p + i < n;
      const uint32_t m[2] = {
          __ballot_sync(0xffffffffu, valid && v[i] > prefix), __ballot_sync(0xffffffffu, valid && v[i] == prefix)};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        rank[e] += __popc(m[e] & below);
        all[e] += __popc(m[e]);
      }
    }
    if (lane == 0) count[0][warp] = all[0], count[1][warp] = all[1];
    __syncthreads();
    int next[2] = {base[0], base[1]};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
#pragma unroll
      for (int g = 0; g < kWarps; ++g) {
        const int k = count[e][g];
        next[e] += k;
        if (g < warp) rank[e] += k;
      }
      rank[e] += base[e];
      base[e] = next[e];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (p + i >= n || v[i] < prefix) continue;
      const int to = rank[v[i] == prefix]++;
      if (to < topk) out[to] = ~slots[p + i];
    }
    __syncthreads();
  }
}

}  // namespace sdsa_decode_pascal

/// One query token a request: q [R, 8, 256], index_q [R, 4, 128] fp16, index_w [R, 4] fp32 over k, v [slots, 1, 256] and
/// index_k [slots, 128] fp16; r2t [requests, context] int32; req, lens [R] int64. Looks at the first width positions.
/// Scratch: score [R, stride] uint32, stride >= width and a multiple of 4; cells [R, topk], nk [R] int32;
/// part [R * ceil(topk / 40) * 2048], ml [R * ceil(topk / 40) * 16] fp32; tickets [>= R] int32, zero before the first
/// call and left zero. out [R, 8, 256] fp16.
inline void sdsa_decode_pascal_run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView index_q,
    tvm::ffi::TensorView index_w,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView index_k,
    tvm::ffi::TensorView r2t,
    tvm::ffi::TensorView req,
    tvm::ffi::TensorView lens,
    tvm::ffi::TensorView score,
    tvm::ffi::TensorView cells,
    tvm::ffi::TensorView nk,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView ml,
    tvm::ffi::TensorView tickets,
    tvm::ffi::TensorView out,
    int64_t width,
    double scale) {
  using namespace host;
  namespace hot = hot_attn_pascal;
  namespace sdsa = sdsa_decode_pascal;
  auto device = SymbolicDevice{};
  auto R_ = SymbolicSize{"rows"}, N = SymbolicSize{"slots"}, K = SymbolicSize{"topk"}, W = SymbolicSize{"stride"};
  TensorMatcher({R_, hot::H, hot::D}).with_dtype<fp16_t>().with_device<kDLGPU>(device).verify(q).verify(out);
  TensorMatcher({R_, sdsa::kHeads, sdsa::kDim})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(index_q);
  TensorMatcher({R_, sdsa::kHeads}).with_dtype<fp32_t>().with_device(device).verify(index_w);
  TensorMatcher({N, 1, hot::D}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(k).verify(v);
  TensorMatcher({N, sdsa::kDim}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(index_k);
  TensorMatcher({R_}).with_dtype<int64_t>().with_device(device).verify(req).verify(lens);
  TensorMatcher({R_, W}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(score);
  TensorMatcher({R_, K}).with_dtype<int32_t>().with_device(device).verify(cells);
  TensorMatcher({R_}).with_dtype<int32_t>().with_device(device).verify(nk);
  const int R = static_cast<int>(R_.unwrap()), topk = static_cast<int>(K.unwrap());
  const int splits = div_ceil(topk, hot::kFewKeys);
  CHECK_HOST(splits <= hot::kMaxSplits && tickets.numel() >= R) << "sdsa decode: topk " << topk << ", rows " << R;
  CHECK_HOST(part.numel() >= int64_t{R} * splits * hot::H * hot::D && ml.numel() >= int64_t{R} * splits * hot::H * 2)
      << "sdsa decode: scratch";
  CHECK_HOST(r2t.ndim() == 2 && is_type<int32_t>(r2t.dtype()) && width <= r2t.size(1) && width <= W.unwrap())
      << "sdsa decode: width " << width;
  if (R == 0 || width <= 0) return;
  const DLDevice dev = device.unwrap();
  const auto* slots = static_cast<const int32_t*>(r2t.data_ptr());
  const auto* rows = static_cast<const int64_t*>(req.data_ptr());
  const auto* lengths = static_cast<const int64_t*>(lens.data_ptr());
  auto* scores = static_cast<uint32_t*>(score.data_ptr());
  auto* picked = static_cast<int32_t*>(cells.data_ptr());
  auto* counts = static_cast<int32_t*>(nk.data_ptr());
  if (width > topk) {
    LaunchKernel(dim3(div_ceil(static_cast<int>(width), sdsa::kKeysPerBlock), R), sdsa::kThreads, dev)(
        sdsa::score_kernel,
        static_cast<const __half*>(index_q.data_ptr()),
        static_cast<const float*>(index_w.data_ptr()),
        static_cast<const __half*>(index_k.data_ptr()),
        slots,
        r2t.stride(0),
        rows,
        lengths,
        scores,
        static_cast<int>(W.unwrap()),
        static_cast<int>(width),
        topk);
  }
  LaunchKernel(R, sdsa::kThreads, dev)(
      sdsa::pick_kernel,
      scores,
      static_cast<int>(W.unwrap()),
      slots,
      r2t.stride(0),
      rows,
      lengths,
      picked,
      counts,
      static_cast<int>(width),
      topk);
  const auto attend = [&](auto keys) {
    constexpr int KC = decltype(keys)::value;
    LaunchKernel(dim3(div_ceil(topk, KC), 1, R), 256, dev)(
        hot::attend_kernel<KC>,
        static_cast<const __half*>(q.data_ptr()),
        hot::Lines{},
        static_cast<const __half*>(k.data_ptr()),
        static_cast<const __half*>(v.data_ptr()),
        picked,
        counts,
        static_cast<float*>(part.data_ptr()),
        static_cast<float*>(ml.data_ptr()),
        static_cast<unsigned*>(tickets.data_ptr()),
        static_cast<__half*>(out.data_ptr()),
        topk,
        1,
        static_cast<float>(scale * 1.4426950408889634),  // log2(e): attend_kernel works in powers of 2
        hot::H);
  };
  if (splits * R <= hot::kSlots)
    attend(std::integral_constant<int, hot::kFewKeys>{});
  else
    attend(std::integral_constant<int, hot::kManyKeys>{});
}

}  // namespace sglang
