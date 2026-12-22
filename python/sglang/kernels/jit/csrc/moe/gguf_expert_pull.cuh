// Copy the routed experts of a decode step from pinned host memory into VRAM, inside the step.
//
// The decode kernels read a super-block's fields lane by lane; over PCIe that turns into small
// scattered requests that move about twice the bytes they use. Here every warp reads 512
// consecutive bytes, so the link carries whole requests, and the kernels then run on VRAM.
// Plain loads and stores: works inside a CUDA graph, no host sync on the routes.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace gguf_expert_pull {

constexpr int kThreads = 256;
constexpr int kChunk = 32768;  // bytes a block

// block (c, r): chunk c of route r; bytes [0, eb1) come from w1, [eb1, eb1 + eb2) from w2
__global__ void pull_kernel(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int32_t* __restrict__ ids,
                            uint8_t* __restrict__ d1, uint8_t* __restrict__ d2, long eb1, long eb2, int chunks1) {
  const int r = blockIdx.y, e = ids[r];
  if (e < 0) return;
  const bool first = (int)blockIdx.x < chunks1;
  const long eb = first ? eb1 : eb2, o = (long)(first ? blockIdx.x : blockIdx.x - chunks1) * kChunk;
  const uint4* s = (const uint4*)((first ? w1 : w2) + e * eb + o);
  uint4* d = (uint4*)((first ? d1 : d2) + r * eb + o);
  const int n = (int)((eb - o < kChunk ? eb - o : kChunk) / 16);
  for (int i = threadIdx.x; i < n; i += kThreads) d[i] = s[i];
}

}  // namespace gguf_expert_pull

// w1 [E, R1, B1] u8, w2 [E, R2, B2] u8 (host-mapped); ids [R] i32 (< 0 skipped);
// d1 [>= R, R1, B1], d2 [>= R, R2, B2] u8 in VRAM: slot r gets expert ids[r].
inline void gguf_expert_pull_run(tvm::ffi::TensorView w1, tvm::ffi::TensorView w2, tvm::ffi::TensorView ids,
                                 tvm::ffi::TensorView d1, tvm::ffi::TensorView d2) {
  using namespace host;
  using namespace gguf_expert_pull;
  auto device = SymbolicDevice{};
  auto E_s = SymbolicSize{"E"}, R1_s = SymbolicSize{"R1"}, B1_s = SymbolicSize{"B1"}, R2_s = SymbolicSize{"R2"};
  auto B2_s = SymbolicSize{"B2"}, R_s = SymbolicSize{"R"}, C1_s = SymbolicSize{"C1"}, C2_s = SymbolicSize{"C2"};
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().template with_device<kDLGPU>(device).verify(w1);
  TensorMatcher({E_s, R2_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({R_s}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({C1_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(d1);
  TensorMatcher({C2_s, R2_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(d2);
  const long eb1 = R1_s.unwrap() * B1_s.unwrap(), eb2 = R2_s.unwrap() * B2_s.unwrap();
  const int R = (int)R_s.unwrap();
  CHECK_HOST(eb1 % 16 == 0 && eb2 % 16 == 0) << "gguf_expert_pull: expert bytes % 16";
  CHECK_HOST(C1_s.unwrap() >= R && C2_s.unwrap() >= R) << "gguf_expert_pull: scratch too small";
  if (R == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int c1 = (int)((eb1 + kChunk - 1) / kChunk), c2 = (int)((eb2 + kChunk - 1) / kChunk);
  pull_kernel<<<dim3(c1 + c2, R), kThreads, 0, st>>>(
      static_cast<const uint8_t*>(w1.data_ptr()), static_cast<const uint8_t*>(w2.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()), static_cast<uint8_t*>(d1.data_ptr()),
      static_cast<uint8_t*>(d2.data_ptr()), eb1, eb2, c1);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
