#pragma once

// The attention index a draft layer picks when it reads the accepted tokens, kept for its
// next draft steps (QSAMTPSharedSparseIndices), one launch each way, one block a request.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace qsa_mtp_indices {

constexpr int kThreads = 128;

struct Ints {  // an int32 or int64 tensor; p == nullptr: absent
  const void* p;
  int wide;
  __device__ int64_t operator[](int64_t i) const {
    return wide ? static_cast<const int64_t*>(p)[i] : (int64_t)static_cast<const int32_t*>(p)[i];
  }
};

struct Capture {
  const int32_t* picked;  // [rows, width]
  int64_t picked_stride;
  int32_t* indices;  // [slots + 1, stride]
  int32_t* captured_len;  // [slots + 1]
  int64_t stride;
  Ints extend_lens, num_accept, req, seq_lens;
  int rows, width, front, trash;
};

// The kept row of a request is its last accepted one. A request packs its rows as
// [front][draft window], so that row lies window - front - num_accept before its end.
__global__ void capture_kernel(Capture p) {
  const int b = blockIdx.x;
  int64_t end = -1;
  for (int i = 0; i <= b; ++i) end += p.extend_lens[i];
  const int64_t len = p.extend_lens[b];
  int64_t row = p.num_accept.p ? end - (len - p.front - p.num_accept[b]) : end;
  row = row < 0 ? 0 : row > p.rows - 1 ? p.rows - 1 : row;
  const int64_t req = p.req[b], to = len > 0 && req > 0 ? req : p.trash;
  const int32_t* from = p.picked + row * p.picked_stride;
  for (int i = threadIdx.x; i < p.width; i += kThreads) p.indices[to * p.stride + i] = from[i];
  if (threadIdx.x == 0) p.captured_len[to] = (int32_t)p.seq_lens[row];
}

struct Lookup {
  const int32_t* indices;
  const int32_t* captured_len;
  int64_t stride;
  int32_t* out;  // [batch, stride]
  Ints req, positions;
  int tail;
};

// The kept valid entries, then the positions drafted since, then -1.
__global__ void lookup_kernel(Lookup p) {
  __shared__ int valid;
  const int b = blockIdx.x, kept = (int)p.stride - p.tail;
  const int64_t req = p.req[b];
  const int32_t* from = p.indices + req * p.stride;
  if (threadIdx.x == 0) valid = 0;
  __syncthreads();
  int n = 0;
  for (int i = threadIdx.x; i < kept; i += kThreads) n += from[i] >= 0;
  atomicAdd(&valid, n);
  __syncthreads();
  const int64_t base = p.captured_len[req], last = p.positions[b];
  for (int i = threadIdx.x; i < (int)p.stride; i += kThreads) {
    int v = i < kept ? from[i] : -1;
    const int t = i - valid;
    if (t >= 0 && t < p.tail) v = base + t <= last ? (int)(base + t) : -1;
    p.out[b * p.stride + i] = v;
  }
}

}  // namespace qsa_mtp_indices

inline void qsa_mtp_capture_run(
    tvm::ffi::TensorView picked, tvm::ffi::TensorView indices, tvm::ffi::TensorView captured_len,
    tvm::ffi::TensorView extend_lens, tvm::ffi::Optional<tvm::ffi::TensorView> num_accept,
    tvm::ffi::TensorView req, tvm::ffi::TensorView seq_lens, int64_t batch, int64_t front) {
  using namespace host;
  using namespace qsa_mtp_indices;
  const auto at = [](tvm::ffi::TensorView& t) { return static_cast<char*>(t.data_ptr()) + t.byte_offset(); };
  const auto ints = [&](tvm::ffi::TensorView& t) { return Ints{at(t), t.dtype().bits == 64}; };
  RuntimeCheck(picked.dtype().bits == 32 && indices.dtype().bits == 32 && captured_len.dtype().bits == 32,
               "qsa_mtp_indices: indices must be int32");
  Capture p;
  p.picked = reinterpret_cast<const int32_t*>(at(picked));
  p.picked_stride = picked.stride(0);
  p.indices = reinterpret_cast<int32_t*>(at(indices));
  p.captured_len = reinterpret_cast<int32_t*>(at(captured_len));
  p.stride = indices.size(1);
  p.extend_lens = ints(extend_lens);
  p.num_accept = Ints{nullptr, 0};
  if (num_accept.has_value()) {
    tvm::ffi::TensorView a = num_accept.value();
    p.num_accept = ints(a);
  }
  p.req = ints(req);
  p.seq_lens = ints(seq_lens);
  p.rows = (int)picked.size(0);
  p.width = (int)picked.size(1);
  p.front = (int)front;
  p.trash = (int)indices.size(0) - 1;
  RuntimeCheck(p.width <= p.stride, "qsa_mtp_indices: picked rows wider than the store");
  capture_kernel<<<(unsigned)batch, kThreads, 0, LaunchKernel::resolve_device(picked.device())>>>(p);
  CHECK_CUDA(cudaGetLastError());
}

inline void qsa_mtp_lookup_run(
    tvm::ffi::TensorView indices, tvm::ffi::TensorView captured_len, tvm::ffi::TensorView req,
    tvm::ffi::TensorView positions, tvm::ffi::TensorView out, int64_t tail) {
  using namespace host;
  using namespace qsa_mtp_indices;
  const auto at = [](tvm::ffi::TensorView& t) { return static_cast<char*>(t.data_ptr()) + t.byte_offset(); };
  const auto ints = [&](tvm::ffi::TensorView& t) { return Ints{at(t), t.dtype().bits == 64}; };
  Lookup p;
  p.indices = reinterpret_cast<const int32_t*>(at(indices));
  p.captured_len = reinterpret_cast<const int32_t*>(at(captured_len));
  p.stride = indices.size(1);
  p.out = reinterpret_cast<int32_t*>(at(out));
  p.req = ints(req);
  p.positions = ints(positions);
  p.tail = (int)tail;
  RuntimeCheck(out.is_contiguous() && out.size(1) == p.stride, "qsa_mtp_indices: bad output");
  lookup_kernel<<<(unsigned)out.size(0), kThreads, 0, LaunchKernel::resolve_device(out.device())>>>(p);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
