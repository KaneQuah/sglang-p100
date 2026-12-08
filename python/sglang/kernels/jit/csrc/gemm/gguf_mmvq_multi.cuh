#pragma once

// Dense GGUF mat-vec for a few tokens: y[t, r] = dot(W[r, :], x[t, :]).
// llama.cpp mmvq with ncols_y > 1: each warp owns one weight row and accumulates
// up to kCols tokens per pass, so a weight block is read from DRAM once per
// kCols tokens instead of once per token (the MoE vec kernel's 1-route layout).
// Activations are quantized to Q8_1 first, exactly as the MoE vec path does.

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>

#include <cstdint>
#include <limits>

namespace sglang {
namespace gguf {

constexpr int kMmvqRowsPerBlock = 4;

template <
    typename scalar_t,
    int qk,
    int qi,
    typename block_q_t,
    int vdr,
    vec_dot_q_cuda_t vec_dot_q_cuda,
    int kCols>
static __global__ void mmvq_multi(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int tokens) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) return;
  const int tok0 = blockIdx.z * kCols;

  const int blocks_per_row = ncols / qk;
  const int blocks_per_warp = vdr * WARP_SIZE / qi;
  const block_q_t* x = ((const block_q_t*)vx) + (int64_t)row * blocks_per_row;

  float tmp[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) tmp[c] = 0.0f;

  for (int i = threadIdx.x / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
    const int iby = i * (qk / QK8_1);
    const int iqs = vdr * (threadIdx.x % (qi / vdr));
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (tok0 + c < tokens) {
        const block_q8_1* y = (const block_q8_1*)(((const int*)vy) + (int64_t)(tok0 + c) * token_stride);
        tmp[c] += vec_dot_q_cuda(&x[i], &y[iby], iqs);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      tmp[c] += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), tmp[c], mask);
    }
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (tok0 + c < tokens) dst[(int64_t)(tok0 + c) * nrows + row] = tmp[c];
    }
  }
}

template <int kQuantType>
struct MmvqFormat;

#define GGUF_MMVQ_FORMAT(type, qk_, qi_, block, vdr_, dot)                                                       \
  template <>                                                                                                    \
  struct MmvqFormat<type> {                                                                                      \
    static constexpr int kBlockSize = qk_;                                                                       \
    static constexpr int kBlockBytes = sizeof(block);                                                            \
    static constexpr int kAlignment = alignof(block);                                                            \
    template <typename scalar_t, int kCols>                                                                      \
    static void launch(const void* w, const void* q, scalar_t* y, int tokens, int k, int n, int stride, cudaStream_t s) { \
      const dim3 grid((n + kMmvqRowsPerBlock - 1) / kMmvqRowsPerBlock, 1, (tokens + kCols - 1) / kCols);        \
      const dim3 dims(WARP_SIZE, kMmvqRowsPerBlock, 1);                                                         \
      mmvq_multi<scalar_t, qk_, qi_, block, vdr_, dot, kCols><<<grid, dims, 0, s>>>(w, q, y, k, n, stride, tokens); \
    }                                                                                                            \
    template <typename scalar_t>                                                                                 \
    static void run(const void* w, const void* q, scalar_t* y, int tokens, int k, int n, int stride, cudaStream_t s) { \
      if (tokens <= 1) launch<scalar_t, 1>(w, q, y, tokens, k, n, stride, s);                                    \
      else if (tokens <= 2) launch<scalar_t, 2>(w, q, y, tokens, k, n, stride, s);                               \
      else if (tokens <= 4) launch<scalar_t, 4>(w, q, y, tokens, k, n, stride, s);                               \
      else launch<scalar_t, 8>(w, q, y, tokens, k, n, stride, s);                                                \
    }                                                                                                            \
  }

GGUF_MMVQ_FORMAT(8, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1);
GGUF_MMVQ_FORMAT(12, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1);
GGUF_MMVQ_FORMAT(13, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1);
GGUF_MMVQ_FORMAT(14, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1);
GGUF_MMVQ_FORMAT(20, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1);

#undef GGUF_MMVQ_FORMAT

}  // namespace gguf

/// \brief y[tokens, row] = x[tokens, k] @ dequant(W[row, k]).T with Q8_1 activations.
template <typename scalar_t, int kQuantType>
void gguf_mmvq_a8(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    int64_t row,
    int64_t tokens) {
  using namespace host;
  using Format = gguf::MmvqFormat<kQuantType>;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= 65535 && row > 0 && row <= kMaxIndex);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex - 511 && k % Format::kBlockSize == 0);
  const int64_t packed_columns = k / Format::kBlockSize * Format::kBlockBytes;
  TensorMatcher({row, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(std::max(2, Format::kAlignment))
      .verify(weight);
  TensorMatcher({tokens, row}).with_dtype<scalar_t>().with_device(device).verify(output);
  const int64_t padded = (k + 511) / 512 * 512;
  TensorMatcher({tokens, padded / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  if (tokens == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  quantize_row_q8_1_cuda<scalar_t>(
      static_cast<const scalar_t*>(input.data_ptr()),
      quantized_input.data_ptr(),
      static_cast<int>(k),
      static_cast<int>(tokens),
      stream);
  Format::template run<scalar_t>(
      weight.data_ptr(),
      quantized_input.data_ptr(),
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<int>(tokens),
      static_cast<int>(k),
      static_cast<int>(row),
      static_cast<int>(padded / 32 * 9),
      stream);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
