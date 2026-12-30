// Token-sparse MQA (NemoChonk) on a P100 with the keys and values in system RAM and 8-bit index keys in VRAM.
//
//   put       a step's keys and values as q8_0 or q4_0 rows into RAM, its index keys as int8 with one scale into VRAM.
//   score     score(p) = sum_h w[h] * relu(q[h] . key[p]), as integers in score order. Rows of one request can share a
//             block (8 of them), so that a prompt reads every index key once for 8 rows.
//   pick      each row's topk best causal positions: a radix search for the topk-th best score over many blocks (hist,
//             find, three digits), then those above it in position order, then as many equal to it as still fit, first
//             positions first (count, write). With at most topk causal keys all are kept.
//   fetch     the K and V rows of picked positions from RAM into VRAM, always as q8_0.
//   mark,     a prompt's rows mostly pick the same positions: the union of the picks, and the picks as indices into it.
//   renumber
//   attend    attend_kernel of hot_attn_pascal.cuh over the fetched rows (writing steps).
//
// A row in RAM is one head's 256 values: int8 or two 4-bit values a byte (first value in the low bits), then an fp16
// scale per 32 values: 272 or 144 bytes.
#pragma once
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include "hot_attn_pascal.cuh"
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

namespace sglang {
namespace sdsa_host_pascal {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kHeads = 4, kDim = 128, kValues = 256;
constexpr int kDots = 32;  // dot products a warp works on at once: one ends in each lane
constexpr int kDigit = 11, kBins = 1 << kDigit;
constexpr int kScoresABlock = 16384, kRound = 4 * kThreads;  // of hist, count and write
constexpr int kMaxBlocks = kThreads;                         // write: a thread reads one block's counts

template <int Bits>
constexpr int kRowBytes = kValues * Bits / 8 + 16;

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

// one row of 256 fp16 values; a warp, lane l holds values 8 l .. 8 l + 7
template <int Bits>
__device__ __forceinline__ void put_row(const __half* __restrict__ x, uint8_t* __restrict__ row, int lane) {
  __half* scales = reinterpret_cast<__half*>(row + kValues * Bits / 8);
  if constexpr (Bits == 8) {
    hot_attn_pascal::quant_row(reinterpret_cast<const uint4*>(x)[lane], reinterpret_cast<int8_t*>(row), scales, lane);
  } else {
    // q4_0: the value of largest magnitude, with its sign, is -8 times the scale
    float f[8], top = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      f[i] = __half2float(x[8 * lane + i]);
      if (fabsf(f[i]) > fabsf(top)) top = f[i];
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
      const float other = __shfl_xor_sync(0xffffffffu, top, o);
      // lanes of a group must agree when +m and -m are both there
      if (fabsf(other) > fabsf(top) || (fabsf(other) == fabsf(top) && other > top)) top = other;
    }
    const float d = top / -8.f, inv = d != 0.f ? 1.f / d : 0.f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      w |= static_cast<uint32_t>(min(15, max(0, __float2int_rn(f[i] * inv) + 8))) << (4 * i);
    reinterpret_cast<uint32_t*>(row)[lane] = w;
    if ((lane & 3) == 0) scales[lane >> 2] = __float2half_rn(d);
  }
}

// a warp a token, eight a block
template <int Bits>
__global__ void put_kernel(
    const int64_t* __restrict__ locs,
    const __half* __restrict__ k,        // [n, kValues]
    const __half* __restrict__ v,        // [n, kValues]
    const __half* __restrict__ index_k,  // [n, kDim]
    uint8_t* __restrict__ pool_k,        // [slots, kRowBytes]
    uint8_t* __restrict__ pool_v,
    int8_t* __restrict__ index,        // [slots, kDim]
    __half* __restrict__ index_scale,  // [slots]
    int n) {
  const int i = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (i >= n) return;
  const int64_t slot = locs[i];
  if (slot < 0) return;
  put_row<Bits>(k + static_cast<int64_t>(i) * kValues, pool_k + slot * kRowBytes<Bits>, lane);
  put_row<Bits>(v + static_cast<int64_t>(i) * kValues, pool_v + slot * kRowBytes<Bits>, lane);
  const float4 x = half4(reinterpret_cast<const uint2*>(index_k + static_cast<int64_t>(i) * kDim)[lane]);
  float m = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
  for (int o = 16; o; o >>= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float inv = m > 0.f ? 127.f / m : 0.f;
  reinterpret_cast<uint32_t*>(index + slot * kDim)[lane] =
      (static_cast<uint32_t>(__float2int_rn(x.x * inv)) & 0xffu) |
      (static_cast<uint32_t>(__float2int_rn(x.y * inv)) & 0xffu) << 8 |
      (static_cast<uint32_t>(__float2int_rn(x.z * inv)) & 0xffu) << 16 |
      (static_cast<uint32_t>(__float2int_rn(x.w * inv)) & 0xffu) << 24;
  if (lane == 0) index_scale[slot] = __float2half_rn(m / 127.f);
}

// Recursive halving over a warp: lane j ends with the sum of the lanes' a[j] in a[0].
template <int M>
__device__ __forceinline__ void halve(float (&a)[kDots], int lane) {
  if constexpr (M > 0) {
    const bool up = lane & M;
#pragma unroll
    for (int i = 0; i < M; ++i)
      a[i] = (up ? a[i + M] : a[i]) + __shfl_xor_sync(0xffffffffu, up ? a[i] : a[i + M], M);
    halve<M / 2>(a, lane);
  }
}

// Rows: query rows a block, all of one request; a warp then has kDots / (kHeads * Rows) keys in flight.
template <int Rows>
constexpr int kKeysAStep = kDots / (kHeads * Rows);
template <int Rows>
constexpr int kKeysABlock = kWarps * kKeysAStep<Rows> * 16;

template <int Rows>
__global__ void __launch_bounds__(kThreads, 2) score_kernel(
    const __half* __restrict__ q,            // [R, kHeads, kDim]
    const float* __restrict__ w,             // [R, kHeads]
    const int8_t* __restrict__ index,        // [slots, kDim]
    const __half* __restrict__ index_scale,  // [slots]
    const int32_t* __restrict__ r2t,
    int64_t r2t_stride,
    const int64_t* __restrict__ req,   // [R]
    const int64_t* __restrict__ lens,  // [R], not falling within a block's rows
    uint32_t* __restrict__ score,      // [R, stride]
    int64_t stride,
    int R,
    int width,
    int topk) {
  constexpr int K = kKeysAStep<Rows>, Q = Rows * kHeads;
  const int r0 = blockIdx.y * Rows, rows = min(Rows, R - r0), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = static_cast<int>(min(lens[r0 + rows - 1], static_cast<int64_t>(width)));
  const int first = blockIdx.x * kKeysABlock<Rows>;
  if (n <= topk || first >= n) return;
  __shared__ float4 qsm[Q][kDim / 4];
  for (int i = tid; i < Q * (kDim / 4); i += kThreads)
    qsm[i / 32][lane] = i / 32 < rows * kHeads
                            ? half4(reinterpret_cast<const uint2*>(q + static_cast<int64_t>(r0) * kHeads * kDim)[i])
                            : make_float4(0.f, 0.f, 0.f, 0.f);
  const int key = lane / Q, row = (lane % Q) / kHeads;  // the dot product that ends in this lane
  const float weight = row < rows ? w[static_cast<int64_t>(r0 + row) * kHeads + (lane & (kHeads - 1))] : 0.f;
  __syncthreads();
  const int32_t* slots = r2t + req[r0] * r2t_stride;
  uint32_t next[K];
  float next_scale = 0.f;
  const auto load = [&](int p0) {
#pragma unroll
    for (int i = 0; i < K; ++i) {
      const int64_t slot = slots[min(p0 + i, n - 1)];
      next[i] = __ldg(reinterpret_cast<const uint32_t*>(index + slot * kDim) + lane);
      if (i == key) next_scale = __half2float(index_scale[slot]);
    }
  };
  int p0 = first + warp * K;
  if (p0 < n) load(p0);
  for (int s = 0; s < 16 && p0 < n; ++s) {
    uint32_t raw[K];
#pragma unroll
    for (int i = 0; i < K; ++i)
      raw[i] = next[i];
    const float scale = next_scale;
    const int here = p0;
    p0 += kWarps * K;
    if (s + 1 < 16 && p0 < n) load(p0);
    float a[kDots];
#pragma unroll
    for (int i = 0; i < K; ++i) {
      const float4 k = make_float4(
          static_cast<float>(static_cast<int8_t>(raw[i])),
          static_cast<float>(static_cast<int8_t>(raw[i] >> 8)),
          static_cast<float>(static_cast<int8_t>(raw[i] >> 16)),
          static_cast<float>(static_cast<int8_t>(raw[i] >> 24)));
#pragma unroll
      for (int h = 0; h < Q; ++h) {
        const float4 x = qsm[h][lane];
        a[i * Q + h] = fmaf(x.w, k.w, fmaf(x.z, k.z, fmaf(x.y, k.y, x.x * k.x)));
      }
    }
    halve<kDots / 2>(a, lane);
    float sum = weight * fmaxf(a[0], 0.f);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int p = here + key;
    if ((lane & (kHeads - 1)) == 0 && p < n && row < rows)
      score[static_cast<int64_t>(r0 + row) * stride + p] = sortable(sum * scale + 0.f);  // -0 -> 0
  }
}

struct Found {
  uint32_t prefix;  // the leading digits of the topk-th best score
  int32_t need;     // its rank, from 1, among the scores with that prefix
};

__device__ __forceinline__ uint4 four_scores(const uint32_t* row, int p, int n) {
  return p < n ? *reinterpret_cast<const uint4*>(row + p) : make_uint4(0, 0, 0, 0);
}

// bins[r]: how many scores with the known prefix have each value of the next digit
__global__ void hist_kernel(
    const uint32_t* __restrict__ score,
    int64_t stride,
    const int64_t* __restrict__ lens,
    const Found* __restrict__ found,
    int32_t* __restrict__ bins,  // [R, kBins]
    int width,
    int topk,
    int shift,
    int bits) {
  const int r = blockIdx.y, tid = threadIdx.x, first = blockIdx.x * kScoresABlock;
  const int n = static_cast<int>(min(lens[r], static_cast<int64_t>(width)));
  if (n <= topk || first >= n) return;
  __shared__ int32_t mine[kBins];
  for (int i = tid; i < kBins; i += kThreads)
    mine[i] = 0;
  __syncthreads();
  const uint32_t* row = score + r * stride;
  const bool top = shift + bits == 32;
  const uint32_t prefix = top ? 0u : found[r].prefix, mask = (1u << bits) - 1u;
  for (int p = first + 4 * tid; p < min(n, first + kScoresABlock); p += kRound) {
    const uint4 v4 = four_scores(row, p, n);
    const uint32_t v[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (p + i < n && (top || v[i] >> (shift + bits) == prefix)) atomicAdd(&mine[v[i] >> shift & mask], 1);
  }
  __syncthreads();
  for (int i = tid; i < kBins; i += kThreads)
    if (mine[i]) atomicAdd(&bins[static_cast<int64_t>(r) * kBins + i], mine[i]);
}

// One block a row: the digit that holds the wanted rank. Leaves the bins zero.
__global__ void find_kernel(
    const int64_t* __restrict__ lens,
    Found* __restrict__ found,
    int32_t* __restrict__ bins,
    int width,
    int topk,
    int shift,
    int bits) {
  constexpr int kEach = kBins / kThreads;
  const int r = blockIdx.x, tid = threadIdx.x;
  if (min(lens[r], static_cast<int64_t>(width)) <= topk) return;
  int32_t* mine = bins + static_cast<int64_t>(r) * kBins + tid * kEach;
  __shared__ int32_t count[kBins], total[kThreads];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < kEach; ++i) {
    const int c = mine[i];
    count[tid * kEach + i] = c;
    sum += c;
    mine[i] = 0;
  }
  total[tid] = sum;
  __syncthreads();
  if (tid) return;
  const bool top = shift + bits == 32;
  int left = top ? topk : found[r].need, g = kThreads - 1, b = kEach - 1;
  while (g > 0 && left > total[g])
    left -= total[g--];
  while (b > 0 && left > count[g * kEach + b])
    left -= count[g * kEach + b--];
  found[r].prefix = (top ? 0u : found[r].prefix << bits) | static_cast<uint32_t>(g * kEach + b);
  found[r].need = left;
}

// counts[r, block]: its scores above the topk-th best one, and those equal to it
__global__ void count_kernel(
    const uint32_t* __restrict__ score,
    int64_t stride,
    const int64_t* __restrict__ lens,
    const Found* __restrict__ found,
    int2* __restrict__ counts,  // [R, blocks]
    int width,
    int topk) {
  const int r = blockIdx.y, tid = threadIdx.x, first = blockIdx.x * kScoresABlock;
  const int n = static_cast<int>(min(lens[r], static_cast<int64_t>(width)));
  if (n <= topk) return;
  __shared__ int32_t sum[2];
  if (tid == 0) sum[0] = sum[1] = 0;
  __syncthreads();
  const uint32_t* row = score + r * stride;
  const uint32_t kth = found[r].prefix;
  int above = 0, equal = 0;
  for (int p = first + 4 * tid; p < min(n, first + kScoresABlock); p += kRound) {
    const uint4 v4 = four_scores(row, p, n);
    const uint32_t v[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      above += p + i < n && v[i] > kth;
      equal += p + i < n && v[i] == kth;
    }
  }
  atomicAdd(&sum[0], above);
  atomicAdd(&sum[1], equal);
  __syncthreads();
  if (tid == 0) counts[static_cast<int64_t>(r) * gridDim.x + blockIdx.x] = make_int2(sum[0], sum[1]);
}

__global__ void write_kernel(
    const uint32_t* __restrict__ score,
    int64_t stride,
    const int64_t* __restrict__ lens,
    const Found* __restrict__ found,
    const int2* __restrict__ counts,
    int32_t* __restrict__ picks,  // [R, topk]: positions, -1 behind the last one
    int32_t* __restrict__ nk,     // [R]
    int width,
    int topk) {
  const int r = blockIdx.y, b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int first = b * kScoresABlock, blocks = gridDim.x;
  const int n = static_cast<int>(min(lens[r], static_cast<int64_t>(width)));
  int32_t* out = picks + static_cast<int64_t>(r) * topk;
  if (b == 0 && tid == 0) nk[r] = min(n, topk);
  if (n <= topk) {
    if (b == 0)
      for (int t = tid; t < topk; t += kThreads)
        out[t] = t < n ? t : -1;
    return;
  }
  if (first >= n) return;
  __shared__ int32_t start[2];
  if (tid == 0) start[0] = start[1] = 0;
  __syncthreads();
  if (tid < blocks) {
    const int2 c = counts[static_cast<int64_t>(r) * blocks + tid];
    if (tid < b) atomicAdd(&start[0], c.x);
    atomicAdd(&start[1], tid < b ? c.x + c.y : c.x);  // equal ones follow all the better ones
  }
  __syncthreads();
  const uint32_t* row = score + r * stride;
  const uint32_t kth = found[r].prefix, below = (1u << lane) - 1u;
  __shared__ int32_t count[2][kWarps];
  int base[2] = {start[0], start[1]};
  for (int c = 0; c < kScoresABlock && first + c < n; c += kRound) {
    const int p = first + c + 4 * tid;
    const uint4 v4 = four_scores(row, p, n);
    const uint32_t v[4] = {v4.x, v4.y, v4.z, v4.w};
    int rank[2] = {0, 0}, all[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bool valid = p + i < n;
      const uint32_t m[2] = {
          __ballot_sync(0xffffffffu, valid && v[i] > kth), __ballot_sync(0xffffffffu, valid && v[i] == kth)};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        rank[e] += __popc(m[e] & below);
        all[e] += __popc(m[e]);
      }
    }
    if (lane == 0) count[0][warp] = all[0], count[1][warp] = all[1];
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      rank[e] += base[e];
#pragma unroll
      for (int g = 0; g < kWarps; ++g) {
        const int k = count[e][g];
        base[e] += k;
        if (g < warp) rank[e] += k;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (p + i >= n || v[i] < kth) continue;
      const int to = rank[v[i] == kth]++;
      if (to < topk) out[to] = p + i;
    }
    __syncthreads();
  }
}

// a row in RAM to 256 int8 and 8 scales; a warp
template <int Bits>
__device__ __forceinline__ void
fetch_row(const uint8_t* __restrict__ row, int8_t* __restrict__ values, __half* __restrict__ scales, int lane) {
  const __half* from = reinterpret_cast<const __half*>(row + kValues * Bits / 8);
  if constexpr (Bits == 8) {
    reinterpret_cast<uint2*>(values)[lane] = reinterpret_cast<const uint2*>(row)[lane];
    if (lane < 8) scales[lane] = from[lane];
  } else {
    // 8 (x - 8) as int8 with an eighth of the scale, and the scale's sign on the values: attend_kernel takes no scale
    // below zero. The top bit of each byte keeps the four sums apart.
    const float d = __half2float(from[lane >> 2]);
    const uint32_t x = reinterpret_cast<const uint32_t*>(row)[lane];
    const uint32_t lo = (x & 0x0f0f0f0fu) << 3, hi = (x >> 1) & 0x78787878u;  // values 0 2 4 6 and 1 3 5 7
    const uint32_t a = (d >= 0.f ? (lo | 0x80808080u) - 0x40404040u : 0xc0c0c0c0u - lo) ^ 0x80808080u;
    const uint32_t b = (d >= 0.f ? (hi | 0x80808080u) - 0x40404040u : 0xc0c0c0c0u - hi) ^ 0x80808080u;
    reinterpret_cast<uint2*>(values)[lane] = make_uint2(
        (a & 0xffu) | (b & 0xffu) << 8 | (a & 0xff00u) << 8 | (b & 0xff00u) << 16,
        (a >> 16 & 0xffu) | (b >> 16 & 0xffu) << 8 | (a >> 24) << 16 | (b >> 24) << 24);
    if ((lane & 3) == 0) scales[lane >> 2] = __float2half_rn(fabsf(d) * 0.125f);
  }
}

// a warp a token; out: K [n, 256] int8, V, K scales [n, 8] fp16, V scales, with n = R * topk
template <int Bits>
__global__ void fetch_kernel(
    const uint8_t* __restrict__ pool_k,
    const uint8_t* __restrict__ pool_v,
    const int32_t* __restrict__ r2t,
    int64_t r2t_stride,
    const int64_t* __restrict__ req,
    const int32_t* __restrict__ picks,  // [R, topk]
    int8_t* __restrict__ out,
    int64_t n,
    int topk) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (i >= n) return;
  const int p = picks[i];
  if (p < 0) return;
  const int64_t slot = r2t[req[i / topk] * r2t_stride + p];
  __half* scales = reinterpret_cast<__half*>(out + n * 2 * kValues);
  fetch_row<Bits>(pool_k + slot * kRowBytes<Bits>, out + i * kValues, scales + i * 8, lane);
  fetch_row<Bits>(pool_v + slot * kRowBytes<Bits>, out + (n + i) * kValues, scales + (n + i) * 8, lane);
}

__global__ void mark_kernel(const int32_t* __restrict__ picks, uint8_t* __restrict__ marks, int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kScoresABlock + threadIdx.x;
       i < min(n, static_cast<int64_t>(blockIdx.x + 1) * kScoresABlock);
       i += blockDim.x)
    if (picks[i] >= 0) marks[picks[i]] = 1;
}

// ranks[p]: how many marked positions there are up to p
__global__ void renumber_kernel(const int32_t* __restrict__ ranks, int32_t* __restrict__ picks, int64_t n) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kScoresABlock + threadIdx.x;
       i < min(n, static_cast<int64_t>(blockIdx.x + 1) * kScoresABlock);
       i += blockDim.x)
    if (picks[i] >= 0) picks[i] = ranks[picks[i]] - 1;
}

template <typename F>
void with_bits(int64_t row_bytes, F&& f) {
  if (row_bytes == kRowBytes<8>)
    f(std::integral_constant<int, 8>{});
  else if (row_bytes == kRowBytes<4>)
    f(std::integral_constant<int, 4>{});
  else
    CHECK_HOST(false) << "sdsa host: rows of " << row_bytes << " bytes";
}

}  // namespace sdsa_host_pascal

/// locs [n] int64 (< 0: skip); k, v [n, 256], index_k [n, 128] fp16; pool_k, pool_v [slots, 1, 272 or 144] uint8;
/// index [slots, 128] int8, index_scale [slots] fp16.
inline void sdsa_host_put(
    tvm::ffi::TensorView locs,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView index_k,
    tvm::ffi::TensorView pool_k,
    tvm::ffi::TensorView pool_v,
    tvm::ffi::TensorView index,
    tvm::ffi::TensorView index_scale) {
  using namespace host;
  namespace sdsa = sdsa_host_pascal;
  auto device = SymbolicDevice{};
  auto n_ = SymbolicSize{"tokens"}, N = SymbolicSize{"slots"}, B = SymbolicSize{"row bytes"};
  TensorMatcher({n_}).with_dtype<int64_t>().with_device<kDLGPU>(device).verify(locs);
  TensorMatcher({n_, sdsa::kValues}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(k).verify(v);
  TensorMatcher({n_, sdsa::kDim}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(index_k);
  TensorMatcher({N, 1, B}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(pool_k).verify(pool_v);
  TensorMatcher({N, sdsa::kDim}).with_dtype<int8_t>().with_device(device).ensure_alignment(4).verify(index);
  TensorMatcher({N}).with_dtype<fp16_t>().with_device(device).verify(index_scale);
  const int n = static_cast<int>(n_.unwrap());
  if (n == 0) return;
  sdsa::with_bits(B.unwrap(), [&](auto bits) {
    LaunchKernel(div_ceil(n, sdsa::kWarps), sdsa::kThreads, device.unwrap())(
        sdsa::put_kernel<decltype(bits)::value>,
        static_cast<const int64_t*>(locs.data_ptr()),
        static_cast<const __half*>(k.data_ptr()),
        static_cast<const __half*>(v.data_ptr()),
        static_cast<const __half*>(index_k.data_ptr()),
        static_cast<uint8_t*>(pool_k.data_ptr()),
        static_cast<uint8_t*>(pool_v.data_ptr()),
        static_cast<int8_t*>(index.data_ptr()),
        static_cast<__half*>(index_scale.data_ptr()),
        n);
  });
}

/// index_q [R, 4, 128] fp16, index_w [R, 4] fp32; r2t [requests, context] int32; req, lens [R] int64. one_request: all
/// rows are of one request and lens do not fall. Looks at the first width positions. Scratch: score [R, stride] int32,
/// stride >= width and a multiple of 4; bins [R, 2048] int32, zero before and after; found [R, 2], counts
/// [R, ceil(width / 16384), 2] int32. Out: picks [R, topk], nk [R] int32.
inline void sdsa_host_select(
    tvm::ffi::TensorView index_q,
    tvm::ffi::TensorView index_w,
    tvm::ffi::TensorView index,
    tvm::ffi::TensorView index_scale,
    tvm::ffi::TensorView r2t,
    tvm::ffi::TensorView req,
    tvm::ffi::TensorView lens,
    tvm::ffi::TensorView score,
    tvm::ffi::TensorView bins,
    tvm::ffi::TensorView found,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView picks,
    tvm::ffi::TensorView nk,
    int64_t width_,
    bool one_request) {
  using namespace host;
  namespace sdsa = sdsa_host_pascal;
  auto device = SymbolicDevice{};
  auto R_ = SymbolicSize{"rows"}, N = SymbolicSize{"slots"}, K = SymbolicSize{"topk"}, W = SymbolicSize{"stride"},
       C = SymbolicSize{"blocks"};
  TensorMatcher({R_, sdsa::kHeads, sdsa::kDim})
      .with_dtype<fp16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(8)
      .verify(index_q);
  TensorMatcher({R_, sdsa::kHeads}).with_dtype<fp32_t>().with_device(device).verify(index_w);
  TensorMatcher({N, sdsa::kDim}).with_dtype<int8_t>().with_device(device).ensure_alignment(4).verify(index);
  TensorMatcher({N}).with_dtype<fp16_t>().with_device(device).verify(index_scale);
  TensorMatcher({R_}).with_dtype<int64_t>().with_device(device).verify(req).verify(lens);
  TensorMatcher({R_, W}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(score);
  TensorMatcher({R_, sdsa::kBins}).with_dtype<int32_t>().with_device(device).verify(bins);
  TensorMatcher({R_, 2}).with_dtype<int32_t>().with_device(device).verify(found);
  TensorMatcher({R_, C, 2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(counts);
  TensorMatcher({R_, K}).with_dtype<int32_t>().with_device(device).verify(picks);
  TensorMatcher({R_}).with_dtype<int32_t>().with_device(device).verify(nk);
  const int R = static_cast<int>(R_.unwrap()), topk = static_cast<int>(K.unwrap()), width = static_cast<int>(width_);
  const int64_t stride = W.unwrap();
  CHECK_HOST(r2t.ndim() == 2 && is_type<int32_t>(r2t.dtype()) && width <= r2t.size(1) && width <= stride)
      << "sdsa host: width " << width;
  if (R == 0 || width <= 0) return;
  const int blocks = div_ceil(width, sdsa::kScoresABlock);
  CHECK_HOST(blocks == C.unwrap() && blocks <= sdsa::kMaxBlocks && stride % 4 == 0 && topk <= sdsa::kScoresABlock)
      << "sdsa host: " << width << " positions, " << C.unwrap() << " blocks, topk " << topk;
  const DLDevice dev = device.unwrap();
  const auto* lengths = static_cast<const int64_t*>(lens.data_ptr());
  auto* scores = static_cast<uint32_t*>(score.data_ptr());
  auto* state = reinterpret_cast<sdsa::Found*>(found.data_ptr());
  auto* hist = static_cast<int32_t*>(bins.data_ptr());
  auto* tally = reinterpret_cast<int2*>(counts.data_ptr());
  if (width > topk) {
    const auto launch_score = [&](auto rows) {
      constexpr int Rows = decltype(rows)::value;
      LaunchKernel(dim3(div_ceil(width, sdsa::kKeysABlock<Rows>), div_ceil(R, Rows)), sdsa::kThreads, dev)(
          sdsa::score_kernel<Rows>,
          static_cast<const __half*>(index_q.data_ptr()),
          static_cast<const float*>(index_w.data_ptr()),
          static_cast<const int8_t*>(index.data_ptr()),
          static_cast<const __half*>(index_scale.data_ptr()),
          static_cast<const int32_t*>(r2t.data_ptr()),
          r2t.stride(0),
          static_cast<const int64_t*>(req.data_ptr()),
          lengths,
          scores,
          stride,
          R,
          width,
          topk);
    };
    if (one_request)
      launch_score(std::integral_constant<int, 8>{});
    else
      launch_score(std::integral_constant<int, 1>{});
    for (int shift = 32; shift > 0;) {
      const int bits = min(shift, sdsa::kDigit);
      shift -= bits;
      LaunchKernel(dim3(blocks, R), sdsa::kThreads, dev)(
          sdsa::hist_kernel, scores, stride, lengths, state, hist, width, topk, shift, bits);
      LaunchKernel(R, sdsa::kThreads, dev)(sdsa::find_kernel, lengths, state, hist, width, topk, shift, bits);
    }
    LaunchKernel(dim3(blocks, R), sdsa::kThreads, dev)(
        sdsa::count_kernel, scores, stride, lengths, state, tally, width, topk);
  }
  LaunchKernel(dim3(blocks, R), sdsa::kThreads, dev)(
      sdsa::write_kernel,
      scores,
      stride,
      lengths,
      state,
      tally,
      static_cast<int32_t*>(picks.data_ptr()),
      static_cast<int32_t*>(nk.data_ptr()),
      width,
      topk);
}

/// picks [R, topk] int32, positions of request req[r] (< 0: skip); out uint8 [R * topk * 544]: K int8 [R * topk, 256],
/// V, K scales fp16 [R * topk, 8], V scales.
inline void sdsa_host_fetch(
    tvm::ffi::TensorView pool_k,
    tvm::ffi::TensorView pool_v,
    tvm::ffi::TensorView r2t,
    tvm::ffi::TensorView req,
    tvm::ffi::TensorView picks,
    tvm::ffi::TensorView out) {
  using namespace host;
  namespace sdsa = sdsa_host_pascal;
  auto device = SymbolicDevice{};
  auto R_ = SymbolicSize{"rows"}, N = SymbolicSize{"slots"}, K = SymbolicSize{"topk"}, B = SymbolicSize{"row bytes"},
       O = SymbolicSize{"out bytes"};
  TensorMatcher({N, 1, B}).with_dtype<uint8_t>().with_device<kDLGPU>(device).ensure_alignment(16).verify(pool_k).verify(
      pool_v);
  TensorMatcher({R_}).with_dtype<int64_t>().with_device(device).verify(req);
  TensorMatcher({R_, K}).with_dtype<int32_t>().with_device(device).verify(picks);
  TensorMatcher({O}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(out);
  const int64_t n = R_.unwrap() * K.unwrap();
  CHECK_HOST(r2t.ndim() == 2 && is_type<int32_t>(r2t.dtype()) && O.unwrap() >= n * 544) << "sdsa host: fetch " << n;
  if (n == 0) return;
  sdsa::with_bits(B.unwrap(), [&](auto bits) {
    LaunchKernel(static_cast<unsigned>(div_ceil(n, int64_t{sdsa::kWarps})), sdsa::kThreads, device.unwrap())(
        sdsa::fetch_kernel<decltype(bits)::value>,
        static_cast<const uint8_t*>(pool_k.data_ptr()),
        static_cast<const uint8_t*>(pool_v.data_ptr()),
        static_cast<const int32_t*>(r2t.data_ptr()),
        r2t.stride(0),
        static_cast<const int64_t*>(req.data_ptr()),
        static_cast<const int32_t*>(picks.data_ptr()),
        static_cast<int8_t*>(out.data_ptr()),
        n,
        static_cast<int>(K.unwrap()));
  });
}

/// picks: any int32 tensor of positions (< 0: skip); marks uint8 [positions]: 1 where picked.
inline void sdsa_host_mark(tvm::ffi::TensorView picks, tvm::ffi::TensorView marks) {
  using namespace host;
  CHECK_HOST(is_type<int32_t>(picks.dtype()) && is_type<uint8_t>(marks.dtype())) << "sdsa host: mark";
  const int64_t n = picks.numel();
  if (n == 0) return;
  LaunchKernel(static_cast<unsigned>(div_ceil(n, int64_t{sdsa_host_pascal::kScoresABlock})), 256, picks.device())(
      sdsa_host_pascal::mark_kernel,
      static_cast<const int32_t*>(picks.data_ptr()),
      static_cast<uint8_t*>(marks.data_ptr()),
      n);
}

/// ranks int32 [positions]: running sum of the marks. Turns every pick into its index among the marked positions.
inline void sdsa_host_renumber(tvm::ffi::TensorView ranks, tvm::ffi::TensorView picks) {
  using namespace host;
  CHECK_HOST(is_type<int32_t>(picks.dtype()) && is_type<int32_t>(ranks.dtype())) << "sdsa host: renumber";
  const int64_t n = picks.numel();
  if (n == 0) return;
  LaunchKernel(static_cast<unsigned>(div_ceil(n, int64_t{sdsa_host_pascal::kScoresABlock})), 256, picks.device())(
      sdsa_host_pascal::renumber_kernel,
      static_cast<const int32_t*>(ranks.data_ptr()),
      static_cast<int32_t*>(picks.data_ptr()),
      n);
}

/// q, out [R, 8, 256] fp16 over the first nk[r] of the topk rows that sdsa_host_fetch left in rows for each query row.
/// Scratch: cells [R * topk] int32 = 0, 1, 2, ..; part [R * ceil(topk / 40) * 2048], ml [.. * 16] fp32; tickets [>= R]
/// int32, zero before the first call and left zero.
inline void sdsa_host_attend(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView cells,
    tvm::ffi::TensorView nk,
    tvm::ffi::TensorView part,
    tvm::ffi::TensorView ml,
    tvm::ffi::TensorView tickets,
    tvm::ffi::TensorView out,
    double scale) {
  using namespace host;
  namespace hot = hot_attn_pascal;
  auto device = SymbolicDevice{};
  auto R_ = SymbolicSize{"rows"}, K = SymbolicSize{"topk"};
  TensorMatcher({R_, hot::H, hot::D}).with_dtype<fp16_t>().with_device<kDLGPU>(device).verify(q).verify(out);
  TensorMatcher({R_, K}).with_dtype<int32_t>().with_device(device).verify(cells);
  TensorMatcher({R_}).with_dtype<int32_t>().with_device(device).verify(nk);
  const int R = static_cast<int>(R_.unwrap()), topk = static_cast<int>(K.unwrap());
  const int splits = div_ceil(topk, hot::kFewKeys);
  const int64_t n = int64_t{R} * topk;
  CHECK_HOST(splits <= hot::kMaxSplits && tickets.numel() >= R && rows.numel() >= n * 544) << "sdsa host: attend " << n;
  CHECK_HOST(part.numel() >= int64_t{R} * splits * hot::H * hot::D && ml.numel() >= int64_t{R} * splits * hot::H * 2)
      << "sdsa host: scratch";
  if (R == 0) return;
  auto* values = static_cast<int8_t*>(rows.data_ptr());
  auto* scales = reinterpret_cast<__half*>(values + n * 2 * hot::D);
  const hot::Lines lines{values, values + n * hot::D, scales, scales + n * 8};
  const auto attend = [&](auto keys) {
    constexpr int KC = decltype(keys)::value;
    LaunchKernel(dim3(div_ceil(topk, KC), 1, R), 256, device.unwrap())(
        hot::attend_kernel<KC>,
        static_cast<const __half*>(q.data_ptr()),
        lines,
        static_cast<const __half*>(nullptr),
        static_cast<const __half*>(nullptr),
        static_cast<const int32_t*>(cells.data_ptr()),
        static_cast<const int32_t*>(nk.data_ptr()),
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
