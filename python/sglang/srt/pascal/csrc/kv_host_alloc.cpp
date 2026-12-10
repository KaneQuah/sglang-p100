// PyTorch pluggable allocator (torch.cuda.memory.CUDAPluggableAllocator) that hands out pinned,
// device-mapped host memory: tensors allocated through it are "cuda" tensors whose bytes live in
// host RAM, read and written by kernels over PCIe (zero copy, unified addressing: the device
// pointer equals the host pointer). Used for the full-attention KV cache when it is kept in RAM.
#include <cuda_runtime_api.h>
#include <sys/types.h>

#include <cstdio>

extern "C" void* kv_host_malloc(ssize_t size, int device, cudaStream_t) {
  int prev = 0;
  cudaGetDevice(&prev);
  if (prev != device) cudaSetDevice(device);
  void* host = nullptr;
  cudaError_t e = cudaHostAlloc(&host, size > 0 ? size : 1, cudaHostAllocMapped | cudaHostAllocPortable);
  void* dev = nullptr;
  if (e == cudaSuccess) e = cudaHostGetDevicePointer(&dev, host, 0);
  if (prev != device) cudaSetDevice(prev);
  if (e != cudaSuccess) {
    std::fprintf(stderr, "kv_host_malloc(%zd): %s\n", size, cudaGetErrorString(e));
    return nullptr;
  }
  return dev;
}

extern "C" void kv_host_free(void* ptr, ssize_t, int, cudaStream_t) {
  if (ptr) cudaFreeHost(ptr);  // unified addressing: the device pointer is the host pointer
}
