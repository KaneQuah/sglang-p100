#pragma once

// Picks the blocks a prompt row attends to: the k columns of its window with the largest
// sum over heads of max(q.k, 0), one CTA a row. Finds the k-th largest score by splitting the
// value range that holds it into 256 bins until one value (or an exact cut) is left.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace qsa_select_blocks {

constexpr int kBins = 256;
constexpr int kMaxWidth = 65536;

__device__ __forceinline__ int warp_sum(int x) {
#pragma unroll
  for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

__device__ __forceinline__ int warp_scan(int x) {  // inclusive, by lane
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  return x;
}

template <int NW>
__device__ __forceinline__ void block_range(float& lo, float& hi, float (&sm)[NW][2]) {
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
  }
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5][0] = lo, sm[threadIdx.x >> 5][1] = hi;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < NW; ++w) lo = fminf(lo, sm[w][0]), hi = fmaxf(hi, sm[w][1]);
  __syncthreads();
}

// Set bits of ``bits`` before each of its ``words`` words, in ``before``.
template <int NW>
__device__ __forceinline__ void count_before(const unsigned* bits, int words, int* before, int* totals) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, groups = (words + 31) / 32;
  for (int g = warp; g < groups; g += NW) {
    const int m = 32 * g + lane, c = m < words ? __popc(bits[m]) : 0, s = warp_scan(c);
    if (m < words) before[m] = s - c;
    if (lane == 31) totals[g] = s;
  }
  __syncthreads();
  int sum = 0, at = 0;
  for (int g = warp; g < groups; g += NW) {
    for (; at < g; ++at) sum += totals[at];
    const int m = 32 * g + lane;
    if (m < words) before[m] += sum;
  }
  __syncthreads();
}

// scores [rows * H, ld]: q.k by row, head and column. kCap: scores a CTA holds in shared
// memory; 0: the summed scores go back to the row of the first head.
template <int H, int NT, int kCap>
__global__ void __launch_bounds__(NT) select_kernel(
    float* __restrict__ scores, int64_t ld, const int* __restrict__ starts, const int* __restrict__ ends, int k,
    int* __restrict__ out, int64_t out_stride) {
  constexpr int NW = NT / 32, kWords = (kCap ? kCap : kMaxWidth) / 32;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int start = starts[row], n = ends[row] - start;
  int* o = out + row * out_stride;
  if (n <= k) {
    for (int i = tid; i < k; i += NT) o[i] = i < n ? i : -1;
    return;
  }
  __shared__ float held[kCap ? kCap : 1];
  __shared__ int hist[kBins];
  __shared__ unsigned above[kWords], tied[kWords];
  __shared__ int before[kWords], totals[kWords / 32];
  __shared__ float range[NW][2];
  float* first = scores + (int64_t)row * H * ld + start;
  float* s = kCap ? held : first;

  float lo = INFINITY, hi = -INFINITY;
  for (int j = tid; j < n; j += NT) {
    float x[H], sum = 0.f;
#pragma unroll
    for (int h = 0; h < H; ++h) x[h] = first[h * ld + j];
#pragma unroll
    for (int h = 0; h < H; ++h) sum += fmaxf(x[h], 0.f);
    sum = fminf(sum, 1e30f);  // an infinite range would never split
    s[j] = sum;
    lo = fminf(lo, sum);
    hi = fmaxf(hi, sum);
  }
  block_range<NW>(lo, hi, range);

  int need = k;  // of the scores in [lo, hi]; every score above hi is picked
  while (hi - lo > 1e-30f) {
    const float to_bin = (kBins - 1) / (hi - lo);
    for (int b = tid; b < kBins; b += NT) hist[b] = 0;
    __syncthreads();
    for (int j = tid; j < n; j += NT) {
      const float x = s[j];
      if (x >= lo && x <= hi) atomicAdd(&hist[min((int)((x - lo) * to_bin), kBins - 1)], 1);
    }
    __syncthreads();
    int count = 0, bin = 0, in_bin = 0;
    for (int c = kBins / 32 - 1; c >= 0; --c) {
      const int v = hist[32 * c + 31 - lane], sum = warp_scan(v), total = __shfl_sync(0xffffffffu, sum, 31);
      if (count + total < need && c > 0) {
        count += total;
        continue;
      }
      const int f = __ffs(__ballot_sync(0xffffffffu, count + sum >= need)) - 1;
      bin = 32 * c + 31 - f;
      in_bin = __shfl_sync(0xffffffffu, v, f);
      count += __shfl_sync(0xffffffffu, sum - v, f);
      break;
    }
    need -= count;
    float bin_lo = INFINITY, bin_hi = -INFINITY;
    for (int j = tid; j < n; j += NT) {
      const float x = s[j];
      if (x >= lo && x <= hi && min((int)((x - lo) * to_bin), kBins - 1) == bin) {
        bin_lo = fminf(bin_lo, x);
        bin_hi = fmaxf(bin_hi, x);
      }
    }
    block_range<NW>(bin_lo, bin_hi, range);
    lo = bin_lo;
    hi = bin_hi;
    if (need == in_bin) break;
  }

  const int words = (n + 31) / 32;
  for (int m = warp; m < words; m += NW) {
    const int j = 32 * m + lane;
    const float x = j < n ? s[j] : -1.f;
    const unsigned a = __ballot_sync(0xffffffffu, x > hi), t = __ballot_sync(0xffffffffu, x >= lo && x <= hi);
    if (lane == 0) above[m] = a, tied[m] = t;
  }
  __syncthreads();
  count_before<NW>(tied, words, before, totals);
  for (int m = tid; m < words; m += NT) {  // the first ``need`` of the tied scores
    unsigned t = tied[m];
    for (int extra = __popc(t) - max(need - before[m], 0); extra > 0 && t; --extra) t ^= 1u << (31 - __clz(t));
    above[m] |= t;
  }
  __syncthreads();
  count_before<NW>(above, words, before, totals);
  for (int m = warp; m < words; m += NW) {
    const unsigned a = above[m];
    if (a >> lane & 1u) o[before[m] + __popc(a & ((1u << lane) - 1u))] = 32 * m + lane;
  }
}

struct Args {
  float* scores;
  int64_t ld;
  const int *starts, *ends;
  int* out;
  int64_t out_stride;
  int rows, k;
};

template <int NT, int kCap>
void launch(const Args& a, cudaStream_t stream) {
  select_kernel<4, NT, kCap><<<a.rows, NT, 0, stream>>>(
      a.scores, a.ld, a.starts, a.ends, a.k, a.out, a.out_stride);
}

}  // namespace qsa_select_blocks

/// \brief Selects each row's k best blocks from per-head scores.
/// \param scores [rows * heads, ld] fp32, overwritten.
/// \param starts, ends [rows] int32: a row's columns.
/// \param out [rows, k] int32: columns relative to the row's start, ascending, then -1.
inline void qsa_select_blocks_run(
    tvm::ffi::TensorView scores, tvm::ffi::TensorView starts, tvm::ffi::TensorView ends, tvm::ffi::TensorView out,
    int64_t heads, int64_t width) {
  using namespace host;
  using namespace qsa_select_blocks;
  const int64_t rows = out.size(0), k = out.size(1);
  CHECK_HOST(heads == 4 && scores.dtype().bits == 32 && scores.size(0) >= rows * heads && scores.size(1) >= width);
  CHECK_HOST(starts.dtype().bits == 32 && ends.dtype().bits == 32 && out.dtype().bits == 32);
  CHECK_HOST(starts.numel() >= rows && ends.numel() >= rows && width <= kMaxWidth);
  const auto stream = LaunchKernel::resolve_device(scores.device());
  const Args args{static_cast<float*>(scores.data_ptr()), scores.stride(0), static_cast<const int*>(starts.data_ptr()),
                  static_cast<const int*>(ends.data_ptr()), static_cast<int*>(out.data_ptr()), out.stride(0),
                  (int)rows, (int)k};
  if (width <= 4096) launch<256, 4096>(args, stream);
  else if (width <= 8192) launch<512, 8192>(args, stream);
  else launch<512, 0>(args, stream);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
