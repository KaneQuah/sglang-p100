#pragma once

// The best token of a draft row and its probability, from logits split over the cards by columns.
// local: a card's best token and sum of exp, per range of columns; merge: over every card's ranges.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include <cstdint>

namespace sglang {
namespace draft_top1 {

constexpr int kThreads = 256;
constexpr float kMaxExp = 80.f;  // bounds the sum, not the choice: exp stays finite in fp32

struct Range {  // 16 bytes, two int64 on the Python side
  float best;  // -inf: no column
  int token;
  float sum;
  int pad;
};

__global__ void local_kernel(const __half* __restrict__ logits, int64_t stride, int columns, int first, Range* __restrict__ out) {
  __shared__ float best[kThreads / 32], sum[kThreads / 32];
  __shared__ int token[kThreads / 32];
  const int span = (columns + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * span, hi = min(lo + span, columns);
  const __half* row = logits + blockIdx.y * stride;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float b = -INFINITY, s = 0.f;
  int t = 0x7fffffff;
  for (int c = lo + threadIdx.x; c < hi; c += kThreads) {
    const float v = __half2float(row[c]);
    s += __expf(fminf(v, kMaxExp));
    if (v > b) b = v, t = first + c;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ob = __shfl_xor_sync(0xffffffffu, b, o);
    const int ot = __shfl_xor_sync(0xffffffffu, t, o);
    if (ob > b || (ob == b && ot < t)) b = ob, t = ot;
    s += __shfl_xor_sync(0xffffffffu, s, o);
  }
  if (lane == 0) best[warp] = b, sum[warp] = s, token[warp] = t;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kThreads / 32; ++w) {
      s += sum[w];
      if (best[w] > b || (best[w] == b && token[w] < t)) b = best[w], t = token[w];
    }
    out[blockIdx.y * gridDim.x + blockIdx.x] = Range{b, t, s, 0};
  }
}

// ranges [cards, rows, parts]; ties go to the lower id
__global__ void merge_kernel(const Range* __restrict__ ranges, int cards, int rows, int parts, int64_t* __restrict__ tokens,
                             float* __restrict__ probs) {
  const int r = threadIdx.x;
  if (r >= rows) return;
  float b = -INFINITY, s = 0.f;
  int t = 0x7fffffff;
  for (int c = 0; c < cards; ++c)
    for (int p = 0; p < parts; ++p) {
      const Range x = ranges[((int64_t)c * rows + r) * parts + p];
      s += x.sum;
      if (x.best > b || (x.best == b && x.token < t)) b = x.best, t = x.token;
    }
  tokens[r] = t == 0x7fffffff ? 0 : t;
  probs[r] = __expf(fminf(b, kMaxExp)) / s;
}

}  // namespace draft_top1

/// logits fp16 [rows, columns], ids first .. first + columns - 1 -> out int64 [rows, parts, 2]
inline void draft_top1_local_run(tvm::ffi::TensorView logits, tvm::ffi::TensorView out, int64_t first) {
  using namespace host;
  using namespace draft_top1;
  RuntimeCheck(logits.dtype().bits == 16 && logits.stride(1) == 1, "draft_top1: logits must be fp16 with unit stride");
  RuntimeCheck(out.is_contiguous() && out.size(0) == logits.size(0) && out.size(2) == 2, "draft_top1: bad output");
  local_kernel<<<dim3((unsigned)out.size(1), (unsigned)out.size(0)), kThreads, 0, LaunchKernel::resolve_device(logits.device())>>>(
      static_cast<const __half*>(logits.data_ptr()), logits.stride(0), (int)logits.size(1), (int)first, static_cast<Range*>(out.data_ptr()));
  CHECK_CUDA(cudaGetLastError());
}

/// gathered int64 [cards, rows, parts, 2] -> tokens int64 [rows], probs fp32 [rows]
inline void draft_top1_merge_run(tvm::ffi::TensorView gathered, tvm::ffi::TensorView tokens, tvm::ffi::TensorView probs) {
  using namespace host;
  using namespace draft_top1;
  const int rows = (int)gathered.size(1);
  RuntimeCheck(gathered.is_contiguous() && tokens.numel() == rows && probs.numel() == rows, "draft_top1: bad shapes");
  merge_kernel<<<1, rows, 0, LaunchKernel::resolve_device(gathered.device())>>>(
      static_cast<const Range*>(gathered.data_ptr()), (int)gathered.size(0), rows, (int)gathered.size(2),
      static_cast<int64_t*>(tokens.data_ptr()), static_cast<float*>(probs.data_ptr()));
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
