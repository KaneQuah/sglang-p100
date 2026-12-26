#pragma once

// Host-memory all-reduce for two Pascal GPUs that cannot use P2P (an IOMMU in
// DMA mode corrupts card-to-card copies), for decode-sized messages.
//
// The scheme, tagged words that each card stores into the other's inbox and spins on,
// is the one Project Neo (github.com/JahadTK/Project-Neo, duo.cu) and Scream-P100
// (github.com/Megla123/Scream-P100, engine-mg) use between two P100s; the code is new.
//
// Both ranks map one block of page-locked host memory (POSIX shared memory,
// cudaHostRegister'ed by each process on its own card). Each rank owns an inbox
// of kSlots slots; a slot holds the message as 16-byte vectors
//
//     { tag, word0, word1, word2 }        (12 bytes of payload per store)
//
// A thread loads three 32-bit words of its input, stores them with the tag to
// the peer's inbox in one 16-byte store, then spins on the same vector of its
// own inbox until the tag matches and adds. A 16-byte aligned store never
// straddles a PCIe TLP or a host cache line, so the reader sees the old vector
// or the new one; the tag tells them apart. (logs/tune/ar-test and the host-AR
// stress test check this on this PC.)
//
// The tag is a per-communicator sequence number kept on the device (state[0]),
// so it advances on every CUDA graph replay without the host: every block reads
// it at entry, and the last block to finish (ticket in state[1]) stores tag+1.
// Kernels of one communicator run in stream order, so no block of the next call
// reads it early. A slot is rewritten kSlots calls later; the peer can be at
// most one call ahead, so the slot it writes is never one this rank still reads.
//
// Sum: with two ranks each element is a + b once, the same as NCCL's ring;
// IEEE addition is commutative, so both ranks get identical bits. fp16 uses
// __hadd2 (NCCL's choice on sm_60), bf16 adds in fp32 and rounds to nearest,
// fp32 adds directly. All three are correctly rounded a + b.
//
// A wait longer than timeout_ns records the failure in mapped host memory
// (err[0..4], read by a host thread without any CUDA call) and traps, so a lost
// peer becomes a CUDA error instead of a hung GPU.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sglang {
namespace pascal_host_ar {

constexpr int kThreads = 128;
constexpr int kSlots = 4;  // keep in sync with pascal_host_ar.py

__device__ __forceinline__ void st16(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};" ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p)
               : "memory");
}

__device__ __forceinline__ uint4 ld16(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// kDType: 0 fp16, 1 bf16, 2 fp32, 3 no sum: take the peer's word. a is this rank's word, b the peer's.
template <int kDType>
__device__ __forceinline__ uint32_t add_word(uint32_t a, uint32_t b) {
  if constexpr (kDType == 0) {
    __half2 x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    const __half2 s = __hadd2(x, y);
    uint32_t r;
    memcpy(&r, &s, 4);
    return r;
  } else if constexpr (kDType == 1) {
    __nv_bfloat162 x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    const float lo = __low2float(x) + __low2float(y);
    const float hi = __high2float(x) + __high2float(y);
    const __nv_bfloat162 s = __floats2bfloat162_rn(lo, hi);
    uint32_t r;
    memcpy(&r, &s, 4);
    return r;
  } else if constexpr (kDType == 3) {
    return b;
  } else {
    return __float_as_uint(__uint_as_float(a) + __uint_as_float(b));
  }
}

template <int kDType>
__global__ void __launch_bounds__(kThreads) host_ar_kernel(
    uint32_t* __restrict__ data,
    const int nwords,
    uint4* __restrict__ peer_base,
    const uint4* __restrict__ my_base,
    const int slot_vecs,
    unsigned* __restrict__ state,
    volatile unsigned* __restrict__ err,
    const unsigned long long timeout_ns,
    const int rank) {
  const unsigned k = *reinterpret_cast<volatile unsigned*>(&state[0]) + 1u;
  const size_t slot = (size_t)(k % kSlots) * (size_t)slot_vecs;
  const int v = blockIdx.x * kThreads + threadIdx.x;
  const int nvec = (nwords + 2) / 3;
  if (v < nvec) {
    const int w = 3 * v;
    const uint32_t a0 = data[w];
    const uint32_t a1 = w + 1 < nwords ? data[w + 1] : 0u;
    const uint32_t a2 = w + 2 < nwords ? data[w + 2] : 0u;
    st16(peer_base + slot + v, make_uint4(k, a0, a1, a2));
    const uint4* in = my_base + slot + v;
    uint4 r = ld16(in);
    if (r.x != k) {
      const uint64_t t0 = global_ns();
      unsigned spins = 0;
      do {
        r = ld16(in);
        if ((++spins & 63u) == 0 && r.x != k && global_ns() - t0 > timeout_ns) {
          err[1] = k;
          err[2] = r.x;
          err[3] = (unsigned)rank;
          err[4] = (unsigned)v;
          __threadfence_system();
          err[0] = 1u;
          __threadfence_system();
          __trap();
        }
      } while (r.x != k);
    }
    data[w] = add_word<kDType>(a0, r.y);
    if (w + 1 < nwords) data[w + 1] = add_word<kDType>(a1, r.z);
    if (w + 2 < nwords) data[w + 2] = add_word<kDType>(a2, r.w);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned ticket = atomicAdd(&state[1], 1u);
    if (ticket == gridDim.x - 1) {
      state[1] = 0u;
      *reinterpret_cast<volatile unsigned*>(&state[0]) = k;
      __threadfence();
    }
  }
}

// Verify mode: count 32-bit words where a != b bitwise. cnt (device, u64 x 4):
// [0] mismatching words, [1] words compared, [2] calls, [3] block ticket. The
// last block copies [0..2] to stats (mapped host memory) for a host thread.
__global__ void __launch_bounds__(256) compare_kernel(
    const uint32_t* __restrict__ a,
    const uint32_t* __restrict__ b,
    const int nwords,
    unsigned long long* __restrict__ cnt,
    volatile unsigned long long* __restrict__ stats) {
  __shared__ unsigned bad_s;
  if (threadIdx.x == 0) bad_s = 0;
  __syncthreads();
  unsigned bad = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nwords; i += gridDim.x * blockDim.x) bad += a[i] != b[i];
  if (bad) atomicAdd(&bad_s, bad);
  __syncthreads();
  if (threadIdx.x == 0) {
    if (bad_s) atomicAdd(&cnt[0], (unsigned long long)bad_s);
    __threadfence();
    const unsigned long long ticket = atomicAdd(&cnt[3], 1ull);
    if (ticket == gridDim.x - 1) {
      cnt[3] = 0ull;
      const unsigned long long total = atomicAdd(&cnt[1], (unsigned long long)nwords) + nwords;
      const unsigned long long calls = atomicAdd(&cnt[2], 1ull) + 1;
      const unsigned long long mism = atomicAdd(&cnt[0], 0ull);
      stats[0] = mism;
      stats[1] = total;
      stats[2] = calls;
      __threadfence_system();
    }
  }
}

}  // namespace pascal_host_ar

/// In place: x += the peer's x. x contiguous, 4-byte aligned, nbytes % 4 == 0,
/// at most slot_vecs * 12 bytes; state int32 [4] on x's device (zero at start);
/// peer_base / my_base / err are device addresses of the mapped host block.
/// int64 x is exchanged instead: x = the peer's x.
inline void pascal_host_ar_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView state,
    int64_t nbytes,
    int64_t peer_base,
    int64_t my_base,
    int64_t slot_vecs,
    int64_t err,
    int64_t timeout_ns,
    int64_t rank) {
  using namespace host;
  using namespace pascal_host_ar;
  RuntimeCheck(x.device().device_type == kDLCUDA, "pascal_host_ar: x must be on a CUDA device");
  RuntimeCheck(x.is_contiguous(), "pascal_host_ar: x must be contiguous");
  auto* data = reinterpret_cast<uint32_t*>(static_cast<char*>(x.data_ptr()) + x.byte_offset());
  RuntimeCheck(reinterpret_cast<uintptr_t>(data) % 4 == 0 && nbytes % 4 == 0 && nbytes > 0,
               "pascal_host_ar: needs 4-byte alignment and size");
  const int64_t nwords = nbytes / 4;
  const int64_t nvec = (nwords + 2) / 3;
  RuntimeCheck(nvec <= slot_vecs, "pascal_host_ar: message larger than the slot");
  RuntimeCheck(state.numel() >= 4, "pascal_host_ar: state needs 4 words");
  const auto stream = LaunchKernel::resolve_device(x.device());
  auto* st = static_cast<unsigned*>(state.data_ptr());
  auto* peer = reinterpret_cast<uint4*>(peer_base);
  auto* mine = reinterpret_cast<const uint4*>(my_base);
  auto* e = reinterpret_cast<volatile unsigned*>(err);
  const dim3 grid((unsigned)((nvec + kThreads - 1) / kThreads));
  const auto dt = x.dtype();
  if (dt.code == kDLFloat && dt.bits == 16) {
    host_ar_kernel<0><<<grid, kThreads, 0, stream>>>(
        data, (int)nwords, peer, mine, (int)slot_vecs, st, e, (unsigned long long)timeout_ns, (int)rank);
  } else if (dt.code == kDLBfloat && dt.bits == 16) {
    host_ar_kernel<1><<<grid, kThreads, 0, stream>>>(
        data, (int)nwords, peer, mine, (int)slot_vecs, st, e, (unsigned long long)timeout_ns, (int)rank);
  } else if (dt.code == kDLFloat && dt.bits == 32) {
    host_ar_kernel<2><<<grid, kThreads, 0, stream>>>(
        data, (int)nwords, peer, mine, (int)slot_vecs, st, e, (unsigned long long)timeout_ns, (int)rank);
  } else if (dt.code == kDLInt && dt.bits == 64) {
    host_ar_kernel<3><<<grid, kThreads, 0, stream>>>(
        data, (int)nwords, peer, mine, (int)slot_vecs, st, e, (unsigned long long)timeout_ns, (int)rank);
  } else {
    RuntimeCheck(false, "pascal_host_ar: dtype must be fp16, bf16, fp32 or int64");
  }
  CHECK_CUDA(cudaGetLastError());
}

/// Bitwise compare of two same-sized contiguous tensors (verify mode).
inline void pascal_host_ar_compare(
    tvm::ffi::TensorView a, tvm::ffi::TensorView b, tvm::ffi::TensorView cnt, int64_t nbytes, int64_t stats) {
  using namespace host;
  using namespace pascal_host_ar;
  RuntimeCheck(a.is_contiguous() && b.is_contiguous() && nbytes % 4 == 0, "pascal_host_ar_compare: bad input");
  RuntimeCheck(cnt.numel() >= 4 && cnt.dtype().bits == 64, "pascal_host_ar_compare: cnt must be int64 [4]");
  const auto stream = LaunchKernel::resolve_device(a.device());
  const auto* pa = reinterpret_cast<const uint32_t*>(static_cast<const char*>(a.data_ptr()) + a.byte_offset());
  const auto* pb = reinterpret_cast<const uint32_t*>(static_cast<const char*>(b.data_ptr()) + b.byte_offset());
  const int nwords = (int)(nbytes / 4);
  const int blocks = std::min(32, std::max(1, (nwords + 255) / 256));
  compare_kernel<<<blocks, 256, 0, stream>>>(
      pa,
      pb,
      nwords,
      static_cast<unsigned long long*>(cnt.data_ptr()),
      reinterpret_cast<volatile unsigned long long*>(stats));
  CHECK_CUDA(cudaGetLastError());
}

/// Page-lock and map [host_ptr, host_ptr + nbytes) for the current device;
/// returns its device address.
inline int64_t pascal_host_ar_register(int64_t host_ptr, int64_t nbytes) {
  using namespace host;
  void* p = reinterpret_cast<void*>(host_ptr);
  CHECK_CUDA(cudaHostRegister(p, (size_t)nbytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
  void* d = nullptr;
  CHECK_CUDA(cudaHostGetDevicePointer(&d, p, 0));
  return reinterpret_cast<int64_t>(d);
}

inline void pascal_host_ar_unregister(int64_t host_ptr) {
  using namespace host;
  CHECK_CUDA(cudaHostUnregister(reinterpret_cast<void*>(host_ptr)));
}

}  // namespace sglang
