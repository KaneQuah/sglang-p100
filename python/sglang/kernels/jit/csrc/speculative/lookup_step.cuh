#pragma once

// Prompt-lookup drafting, one launch a step (srt/speculative/lookup_drafter.py):
// append the verified tokens to each request's history, find the longest (then
// latest) earlier match of its last tokens + d1, and copy what followed it. Reports the
// match length and how many tokens the verify step gave.
// One block a request; matching is an early-exit scan, so it costs one read a token.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace lookup_step {

struct Ints {  // an int32 or int64 tensor
  const void* p;
  int wide;
  __device__ int operator[](int64_t i) const {
    return wide ? (int)static_cast<const int64_t*>(p)[i] : static_cast<const int32_t*>(p)[i];
  }
};

struct Params {
  int32_t* hist;  // [slots, cap]
  int64_t cap;
  int32_t* next;  // [slots, k]
  int32_t* length;  // [N] match length | accept tokens << 8
  Ints slots, old_lens, lens, predict, d1;
  int width, k, max_match;
};

__global__ void step_kernel(Params p) {
  __shared__ unsigned long long best;
  const int b = blockIdx.x, tid = threadIdx.x;
  const int64_t slot = p.slots[b];
  int32_t* h = p.hist + slot * p.cap;
  if (tid == 0) best = 0;
  if (tid < p.width) h[p.old_lens[b] + 1 + tid] = p.predict[(int64_t)b * p.width + tid];
  __syncthreads();
  const int last = p.lens[b], d1 = p.d1[b];  // h[0..last] is the text, d1 comes next
  for (int i = tid; i <= last; i += blockDim.x) {
    if (h[i] != d1) continue;
    int n = 1;
    while (n < p.max_match && i - n >= 0 && h[i - n] == h[last + 1 - n]) ++n;
    atomicMax(&best, ((unsigned long long)n << 32) | (unsigned)i);
  }
  __syncthreads();
  const int n = (int)(best >> 32), src = (int)(best & 0xffffffffu);
  if (tid == 0) p.length[b] = n | (last - p.old_lens[b]) << 8;
  if (tid < p.k) {
    // a match that ends near the tail repeats with that period
    const int period = last + 1 - src;
    int i = src + 1 + tid;
    if (i > last) i -= (i - last + period - 1) / period * period;
    p.next[slot * p.k + tid] = n ? h[i] : 0;
  }
}

}  // namespace lookup_step

inline void lookup_step_run(
    tvm::ffi::TensorView hist,
    tvm::ffi::TensorView next,
    tvm::ffi::TensorView length,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView old_lens,
    tvm::ffi::TensorView lens,
    tvm::ffi::TensorView predict,
    tvm::ffi::TensorView d1,
    int64_t N,
    int64_t width,
    int64_t max_match) {
  using namespace host;
  using namespace lookup_step;
  const auto ints = [](tvm::ffi::TensorView& t) { return Ints{t.data_ptr(), t.dtype().bits == 64}; };
  Params p;
  p.hist = static_cast<int32_t*>(hist.data_ptr());
  p.cap = hist.size(1);
  p.next = static_cast<int32_t*>(next.data_ptr());
  p.length = static_cast<int32_t*>(length.data_ptr());
  p.slots = ints(slots);
  p.old_lens = ints(old_lens);
  p.lens = ints(lens);
  p.predict = ints(predict);
  p.d1 = ints(d1);
  p.width = (int)width;
  p.k = (int)next.size(1);
  p.max_match = (int)max_match;
  step_kernel<<<(unsigned)N, 512, 0, LaunchKernel::resolve_device(hist.device())>>>(p);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
