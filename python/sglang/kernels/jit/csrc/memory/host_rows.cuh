#pragma once

// Ask a host thread for table rows from inside the stream (srt/pascal/ple_ssd.py): write the ids to pinned memory,
// ring, wait for the answer. One small CTA; the rows are then read from pinned memory by the next kernel.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace host_rows {

// box: [0] request number, [1] n, [16] answered number, [17] timeouts (ple_host_gather.cpp)
__global__ void ask_kernel(const int64_t* __restrict__ ids, int64_t* __restrict__ out, volatile uint32_t* box, uint32_t* count, int n) {
  const int tid = threadIdx.x;
  for (int i = tid; i < n; i += blockDim.x) out[i] = ids[i];
  __threadfence_system();
  __syncthreads();
  if (tid) return;
  const uint32_t r = ++*count;
  box[1] = n;
  __threadfence_system();
  box[0] = r;
  __threadfence_system();
  const long long t0 = clock64();
  while (box[16] != r) {
    if (clock64() - t0 > 20000000000ll) {  // ~15 s
      box[17] = box[17] + 1;
      break;
    }
    for (const long long t = clock64(); clock64() - t < 300;) {}
  }
}

}  // namespace host_rows

inline void host_rows_ask(tvm::ffi::TensorView ids, tvm::ffi::TensorView count, int64_t ids_host, int64_t box) {
  using namespace host;
  const int n = (int)ids.numel();
  CHECK_HOST(ids.dtype().bits == 64 && n >= 1);
  const auto st = LaunchKernel::resolve_device(ids.device());
  host_rows::ask_kernel<<<1, 128, 0, st>>>(
      static_cast<const int64_t*>(ids.data_ptr()), reinterpret_cast<int64_t*>(ids_host),
      reinterpret_cast<volatile uint32_t*>(box), static_cast<uint32_t*>(count.data_ptr()), n);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
