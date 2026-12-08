#pragma once

// GGUF mat-vec for GPUs without int8 dot instructions (Pascal sm_60).
//
// llama.cpp's mmvq quantizes activations to Q8_1 and uses __dp4a; sm_60 emulates
// it with 32-bit integer multiplies, so mmvq is ALU-bound there (~1 ms per token
// for a 124k x 2048 Q6_K LM head, 8x the memory-bound time). This kernel
// dequantizes each weight to fp32 in registers and FMAs it against fp32
// activations held in shared memory, for up to kCols input rows per weight pass.
//
// One warp owns one weight row; the 32 lanes cover one 256-value group (a K-quant
// super-block, or 8 consecutive 32-value blocks for Q8_0 / IQ4_NL) with 8
// values each. Work items: an item is up to kCols (input row, output row) pairs
// that share one expert's weights.
//   dense: expert 0, input row = output row = token.
//   MoE:   pair p = t * topk + j reads input row p / topk (or p when the input
//          already has one row per pair) and expert ids[p]; negative ids write 0.

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <limits>

namespace sglang {
namespace gguf_fma {

constexpr int kWarps = 16;           // rows per CTA
constexpr int kSmemFloats = 4096;    // 16 KB: 4 CTAs (64 warps) per SM on sm_60

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Bytes per 256 values, and the dequantized 8 values of `lane` with their
// offsets within the 256-value group.
template <int QT>
struct Group;

template <>
struct Group<12> {  // Q4_K
  static constexpr int kBytes = sizeof(block_q4_K);
  static __host__ __device__ int64_t row_bytes(int K) { return (int64_t)K / 256 * kBytes; }
  static __device__ __forceinline__ void load(const uint8_t* row, int gi, int K, int l, float v[8], int o[8]) {
    const uint8_t* g = row + (int64_t)gi * kBytes;
    const block_q4_K* b = reinterpret_cast<const block_q4_K*>(g);
    const float2 dm = __half22float2(b->dm);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int s1, m1, s2, m2;
      scale_min_k4(2 * j, b->scales, s1, m1);
      scale_min_k4(2 * j + 1, b->scales, s2, m2);
      const int q = b->qs[j * 32 + l];
      v[2 * j] = dm.x * s1 * (q & 0xF) - dm.y * m1;
      v[2 * j + 1] = dm.x * s2 * (q >> 4) - dm.y * m2;
      o[2 * j] = j * 64 + l;
      o[2 * j + 1] = j * 64 + 32 + l;
    }
  }
};

template <>
struct Group<13> {  // Q5_K
  static constexpr int kBytes = sizeof(block_q5_K);
  static __host__ __device__ int64_t row_bytes(int K) { return (int64_t)K / 256 * kBytes; }
  static __device__ __forceinline__ void load(const uint8_t* row, int gi, int K, int l, float v[8], int o[8]) {
    const uint8_t* g = row + (int64_t)gi * kBytes;
    const block_q5_K* b = reinterpret_cast<const block_q5_K*>(g);
    const float2 dm = __half22float2(b->dm);
    const int h = b->qh[l];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int s1, m1, s2, m2;
      scale_min_k4(2 * j, b->scales, s1, m1);
      scale_min_k4(2 * j + 1, b->scales, s2, m2);
      const int q = b->qs[j * 32 + l];
      const int q1 = (q & 0xF) | (((h >> (2 * j)) & 1) << 4);
      const int q2 = (q >> 4) | (((h >> (2 * j + 1)) & 1) << 4);
      v[2 * j] = dm.x * s1 * q1 - dm.y * m1;
      v[2 * j + 1] = dm.x * s2 * q2 - dm.y * m2;
      o[2 * j] = j * 64 + l;
      o[2 * j + 1] = j * 64 + 32 + l;
    }
  }
};

template <>
struct Group<14> {  // Q6_K
  static constexpr int kBytes = sizeof(block_q6_K);
  static __host__ __device__ int64_t row_bytes(int K) { return (int64_t)K / 256 * kBytes; }
  static __device__ __forceinline__ void load(const uint8_t* row, int gi, int K, int l, float v[8], int o[8]) {
    const uint8_t* g = row + (int64_t)gi * kBytes;
    const block_q6_K* b = reinterpret_cast<const block_q6_K*>(g);
    const float d = __half2float(b->d);
    const int is = l / 16;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int a = b->ql[n * 64 + l];
      const int c = b->ql[n * 64 + l + 32];
      const int h = b->qh[n * 32 + l];
      const int8_t* sc = b->scales + n * 8;
      v[4 * n + 0] = d * sc[is + 0] * (((a & 0xF) | ((h & 3) << 4)) - 32);
      v[4 * n + 1] = d * sc[is + 2] * (((c & 0xF) | (((h >> 2) & 3) << 4)) - 32);
      v[4 * n + 2] = d * sc[is + 4] * (((a >> 4) | (((h >> 4) & 3) << 4)) - 32);
      v[4 * n + 3] = d * sc[is + 6] * (((c >> 4) | (((h >> 6) & 3) << 4)) - 32);
      o[4 * n + 0] = n * 128 + l;
      o[4 * n + 1] = n * 128 + l + 32;
      o[4 * n + 2] = n * 128 + l + 64;
      o[4 * n + 3] = n * 128 + l + 96;
    }
  }
};

template <>
struct Group<8> {  // Q8_0, 8 blocks of 32
  static constexpr int kBytes = 8 * sizeof(block_q8_0);
  static __host__ __device__ int64_t row_bytes(int K) { return (int64_t)K / 256 * kBytes; }
  static __device__ __forceinline__ void load(const uint8_t* row, int gi, int K, int l, float v[8], int o[8]) {
    const uint8_t* g = row + (int64_t)gi * kBytes;
    const block_q8_0* b = reinterpret_cast<const block_q8_0*>(g) + (l >> 2);
    const float d = __half2float(b->d);
    const int off = (l & 3) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = d * b->qs[off + i];
      o[i] = (l >> 2) * 32 + off + i;
    }
  }
};

template <>
struct Group<20> {  // IQ4_NL, 8 blocks of 32
  static constexpr int kBytes = 8 * sizeof(block_iq4_nl);
  static __host__ __device__ int64_t row_bytes(int K) { return (int64_t)K / 256 * kBytes; }
  static __device__ __forceinline__ void load(const uint8_t* row, int gi, int K, int l, float v[8], int o[8]) {
    const uint8_t* g = row + (int64_t)gi * kBytes;
    const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(g) + (l >> 2);
    const float d = __half2float(b->d);
    const int i0 = (l & 3) * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = b->qs[i0 + i];
      v[i] = d * kvalues_iq4nl[q & 0xF];
      v[4 + i] = d * kvalues_iq4nl[q >> 4];
      o[i] = (l >> 2) * 32 + i0 + i;
      o[4 + i] = (l >> 2) * 32 + 16 + i0 + i;
    }
  }
};

template <>
struct Group<1008> {  // Q8_0R: row = q int8[K] | d fp16[K / 32]
  static __host__ __device__ int64_t row_bytes(int K) { return (int64_t)K + K / 32 * 2; }
  static __device__ __forceinline__ void load(const uint8_t* row, int gi, int K, int l, float v[8], int o[8]) {
    const int blk = gi * 8 + (l >> 2);
    const float d = __half2float(reinterpret_cast<const half*>(row + K)[blk]);
    const int off = (l & 3) * 8;
    const int2 q = *reinterpret_cast<const int2*>(row + blk * 32 + off);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = d * qb[i];
      o[i] = (l >> 2) * 32 + off + i;
    }
  }
};

template <>
struct Group<1> {  // F16 dense rows
  static __host__ __device__ int64_t row_bytes(int K) { return (int64_t)K * 2; }
  static __device__ __forceinline__ void load(const uint8_t* row, int gi, int K, int l, float v[8], int o[8]) {
    const int4 raw = *reinterpret_cast<const int4*>(row + ((int64_t)gi * 256 + l * 8) * 2);
    const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
      o[2 * i] = l * 8 + 2 * i;
      o[2 * i + 1] = l * 8 + 2 * i + 1;
    }
  }
};

template <typename scalar_t, int QT, int kCols>
__global__ void __launch_bounds__(kWarps * 32) fma_mv(
    const uint8_t* __restrict__ W,
    const scalar_t* __restrict__ X,
    scalar_t* __restrict__ Y,
    const int* __restrict__ ids,      // MoE expert per pair, or nullptr (dense)
    const int* __restrict__ items,    // [n_items, kCols] pair indices (-1 pad), or nullptr
    int n_items,
    int pairs,
    int in_div,                       // input row = pair / in_div
    int nrows,
    int K,
    int64_t expert_bytes) {
  using G = Group<QT>;
  __shared__ float xs[kSmemFloats];
  constexpr int kChunk = kSmemFloats / kCols;  // multiple of 256

  const int item = blockIdx.y;
  int pair[kCols];
  int expert = 0;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    pair[c] = items ? items[item * kCols + c] : item * kCols + c;
    if (pair[c] >= pairs) pair[c] = -1;
  }
  if (ids != nullptr && pair[0] >= 0) expert = ids[pair[0]];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kWarps + warp;

  if (expert < 0) {  // inactive route: zero rows, read nothing
    if (row < nrows && lane < kCols && pair[lane] >= 0) Y[(int64_t)pair[lane] * nrows + row] = scalar_t(0.0f);
    return;
  }

  const uint8_t* wrow = W + expert * expert_bytes + (int64_t)row * G::row_bytes(K);

  float acc[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) acc[c] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += kChunk) {
    const int kn = min(kChunk, K - k0);
    __syncthreads();
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      const scalar_t* xr = X + (int64_t)(pair[c] >= 0 ? pair[c] / in_div : 0) * K + k0;
      for (int k = threadIdx.x; k < kn; k += kWarps * 32) xs[c * kChunk + k] = pair[c] >= 0 ? float(xr[k]) : 0.0f;
    }
    __syncthreads();
    if (row < nrows) {
      for (int g = 0; g < kn / 256; ++g) {
        float v[8];
        int o[8];
        G::load(wrow, k0 / 256 + g, K, lane, v, o);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          const float* x = xs + c * kChunk + g * 256;
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[c] = fmaf(v[i], x[o[i]], acc[c]);
        }
      }
    }
  }
  if (row >= nrows) return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], m);
  }
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < kCols; ++c)
      if (pair[c] >= 0) Y[(int64_t)pair[c] * nrows + row] = scalar_t(acc[c]);
  }
}

template <typename scalar_t, int QT, int kCols>
void launch(
    const uint8_t* W, const scalar_t* X, scalar_t* Y, const int* ids, const int* items, int n_items, int pairs,
    int in_div, int nrows, int K, int64_t expert_bytes, cudaStream_t s) {
  const dim3 grid((nrows + kWarps - 1) / kWarps, n_items, 1);
  fma_mv<scalar_t, QT, kCols><<<grid, kWarps * 32, 0, s>>>(W, X, Y, ids, items, n_items, pairs, in_div, nrows, K, expert_bytes);
}

}  // namespace gguf_fma

/// y[pair, row] = x[pair / in_div] @ dequant(W[expert(pair), row]).T
/// weight: [experts, rows, packed] uint8; ids: [pairs] int32 or empty (dense, expert 0);
/// items: [n_items, cols] int32 pair lists sharing an expert, or empty (consecutive pairs).
template <typename scalar_t, int kQuantType>
void gguf_fma_mv(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView items,
    int64_t cols,
    int64_t in_div) {
  using namespace host;
  using G = gguf_fma::Group<kQuantType>;
  auto device = SymbolicDevice{};
  auto in_rows = SymbolicSize{"in_rows"};
  auto columns = SymbolicSize{"columns"};
  TensorMatcher({in_rows, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k % 256 == 0) << "K must be a multiple of 256";
  auto experts = SymbolicSize{"experts"};
  auto rows = SymbolicSize{"rows"};
  TensorMatcher({experts, rows, G::row_bytes((int)k)}).with_dtype<uint8_t>().with_device(device).verify(weight);
  auto pairs_s = SymbolicSize{"pairs"};
  TensorMatcher({pairs_s, rows}).with_dtype<scalar_t>().with_device(device).verify(output);
  const int64_t pairs = pairs_s.unwrap();
  const int64_t nrows = rows.unwrap();
  CHECK_HOST(in_div >= 1 && (pairs + in_div - 1) / in_div <= in_rows.unwrap());
  const int* ids_ptr = ids.numel() ? static_cast<const int*>(ids.data_ptr()) : nullptr;
  if (ids_ptr) CHECK_HOST(ids.numel() == pairs);
  const int* items_ptr = items.numel() ? static_cast<const int*>(items.data_ptr()) : nullptr;
  const int64_t n_items = items_ptr ? items.numel() / cols : (pairs + cols - 1) / cols;
  if (items_ptr) CHECK_HOST(items.numel() % cols == 0);
  if (pairs == 0 || n_items == 0) return;
  CHECK_HOST(n_items <= 65535);
  const int64_t expert_bytes = nrows * G::row_bytes((int)k);

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const auto* W = static_cast<const uint8_t*>(weight.data_ptr());
  const auto* X = static_cast<const scalar_t*>(input.data_ptr());
  auto* Y = static_cast<scalar_t*>(output.data_ptr());
#define FMA_MV_LAUNCH(C)                                                                                   \
  gguf_fma::launch<scalar_t, kQuantType, C>(                                                               \
      W, X, Y, ids_ptr, items_ptr, (int)n_items, (int)pairs, (int)in_div, (int)nrows, (int)k, expert_bytes, stream)
  switch (cols) {
    case 1: FMA_MV_LAUNCH(1); break;
    case 2: FMA_MV_LAUNCH(2); break;
    case 4: FMA_MV_LAUNCH(4); break;
    case 8: FMA_MV_LAUNCH(8); break;
    case 16: FMA_MV_LAUNCH(16); break;
    default: CHECK_HOST(false) << "cols must be 1, 2, 4, 8 or 16";
  }
#undef FMA_MV_LAUNCH
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
