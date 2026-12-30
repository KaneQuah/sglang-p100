// Attention over every earlier token, with 8-bit keys and values split between VRAM and system RAM (P100).
// For models whose layers read their whole history: Qwen3.5 types and Muse Glimmer (srt/pascal/kv_tiers.py).
//
//   put      a step's fp16 rows into their slots: slots below Tiers::cut are in VRAM, the others in pinned RAM.
//   fetch    prompts: the rows of a run of positions that are in RAM, copied to VRAM once for all query rows.
//   attend   H query heads of one KV head and row over a run of keys. Leaves the running maximum, the sum of the
//            weights and the weighted values, so that a longer history takes several runs or several blocks.
//   finish   joins the blocks of a row and divides by the sum.
//
// A row is D values as int8, an fp16 scale per 32 of them, and zeros up to a multiple of 16 bytes.
#pragma once
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

namespace sglang {
namespace tiered_attn_pascal {
constexpr int kTile = 32;  // keys a block works on at a time

constexpr int row_bytes(int dim) {
  return dim + (dim / 16 + 15) / 16 * 16;
}

// k, v: [slots, G, row_bytes], slot `cut` being the first one in RAM
struct Tiers {
  uint8_t *vram_k, *vram_v, *ram_k, *ram_v;
  int64_t cut;
};

// One warp a row; lane l quantizes values P l .. P l + P - 1.
template <int D>
__device__ __forceinline__ void quantize(const __half* from, uint8_t* to, int lane) {
  constexpr int P = D / 32;
  float x[P], m = 0.f;
#pragma unroll
  for (int i = 0; i < P; ++i) {
    x[i] = __half2float(from[lane * P + i]);
    m = fmaxf(m, fabsf(x[i]));
  }
#pragma unroll
  for (int o = 1; o < 32 / P; o <<= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float inv = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
  for (int w = 0; w < P / 4; ++w) {
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      packed |= (static_cast<uint32_t>(__float2int_rn(x[4 * w + i] * inv)) & 0xffu) << (8 * i);
    reinterpret_cast<uint32_t*>(to)[lane * (P / 4) + w] = packed;
  }
  if (lane % (32 / P) == 0) reinterpret_cast<__half*>(to + D)[lane / (32 / P)] = __float2half_rn(m / 127.f);
}

// k, v: [n, G, D]
template <int D>
__global__ void put_kernel(const int64_t* locs, const __half* k, const __half* v, const Tiers t, int64_t rows, int G) {
  constexpr int RB = row_bytes(D);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);  // token and KV head
  if (i >= rows) return;
  const int64_t slot = locs[i / G];
  if (slot < 0) return;
  const bool ram = slot >= t.cut;
  const int64_t at = ((ram ? slot - t.cut : slot) * G + i % G) * RB;
  quantize<D>(k + i * D, (ram ? t.ram_k : t.vram_k) + at, threadIdx.x & 31);
  quantize<D>(v + i * D, (ram ? t.ram_v : t.vram_v) + at, threadIdx.x & 31);
}

// out: [2, n, G, RB], keys then values; rows that are in VRAM are left as they are
__global__ void fetch_kernel(const int32_t* slots, const Tiers t, uint8_t* out, int64_t n, int row) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (i >= n || slots[i] < t.cut) return;
  const int64_t from = (slots[i] - t.cut) * row;
  for (int b = (threadIdx.x & 31) * 16; b < row; b += 512) {
    *reinterpret_cast<uint4*>(out + i * row + b) = *reinterpret_cast<const uint4*>(t.ram_k + from + b);
    *reinterpret_cast<uint4*>(out + (n + i) * row + b) = *reinterpret_cast<const uint4*>(t.ram_v + from + b);
  }
}

struct Run {
  const int32_t* r2t;  // [requests, stride]
  int64_t stride;
  const int64_t* req;      // [rows]
  const int64_t* lens;     // [rows]: a row sees positions 0 .. lens - 1
  int64_t first, last;     // the positions of this run
  const uint8_t* fetched;  // of fetch_kernel, or null: rows in RAM are read there
};

__device__ __forceinline__ float byte_at(uint32_t word, int i) {
  return static_cast<float>(static_cast<int>(word << (24 - 8 * i)) >> 24);
}

// D threads. Grid: blocks of a row, groups of H query heads, rows. top [.., H, 2], sums [.., H, D].
template <int H, int D>
__global__ void attend_kernel(
    const __half* q, const Tiers t, const Run run, float* top, float* sums, int G, int groups_a_head, float scale) {
  constexpr int T = D, W = D / 32, RB = row_bytes(D), Q = D / 16;
  const int s = blockIdx.x, group = blockIdx.y, r = blockIdx.z, S = gridDim.x, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, g = group / groups_a_head;
  const int64_t block = (static_cast<int64_t>(r) * gridDim.y + group) * S + s;
  const int64_t seen = max(min(run.lens[r], run.last) - run.first, static_cast<int64_t>(0));
  const int64_t each = (seen + static_cast<int64_t>(S) * kTile - 1) / (static_cast<int64_t>(S) * kTile) * kTile;
  const int64_t begin = min(s * each, seen), end = min(begin + each, seen);
  const int32_t* slots = run.r2t + run.req[r] * run.stride + run.first;
  const bool resume = run.first > 0;
  if (resume && begin == end) return;

  __shared__ __align__(16) float qs[H][D];
  __shared__ __align__(16) uint32_t keys[kTile][D / 4];
  __shared__ __align__(16) uint32_t shared[kTile * D / 4];  // partial scores, then the values
  __shared__ float key_scale[kTile][W], value_scale[kTile][W];
  __shared__ __align__(16) float p[kTile][8];
  __shared__ float best[H], total[H], shrink[H];
  static_assert(sizeof(float) * W * H * kTile <= sizeof(uint32_t) * kTile * D / 4, "partial scores do not fit");
  float(*part)[H][kTile] = reinterpret_cast<float(*)[H][kTile]>(shared);
  uint32_t(*values)[D / 4] = reinterpret_cast<uint32_t(*)[D / 4]>(shared);

  const __half* mine = q + (static_cast<int64_t>(r) * gridDim.y + group) * H * D;
  for (int i = tid; i < H * D; i += T)
    qs[i / D][i % D] = __half2float(mine[i]) * scale;
  for (int h = tid; h < H; h += T) {
    best[h] = resume ? top[(block * H + h) * 2] : -INFINITY;
    total[h] = resume ? top[(block * H + h) * 2 + 1] : 0.f;
  }
  float acc[H];
#pragma unroll
  for (int h = 0; h < H; ++h)
    acc[h] = resume ? sums[(block * H + h) * D + tid] : 0.f;
  __syncthreads();

  for (int64_t j = begin; j < end; j += kTile) {
    const int n = static_cast<int>(min(end - j, static_cast<int64_t>(kTile)));
    // Where a key's rows are. Whole rows are read by neighbouring lanes, which PCIe needs.
    const auto rows_of = [&](int key, const uint8_t*& kp, const uint8_t*& vp) {
      const int64_t pos = j + key, slot = slots[pos];
      if (slot < t.cut) {
        kp = t.vram_k + (slot * G + g) * RB, vp = t.vram_v + (slot * G + g) * RB;
      } else if (run.fetched) {
        const int64_t count = run.last - run.first;
        kp = run.fetched + (pos * G + g) * RB, vp = kp + count * G * RB;
      } else {
        kp = t.ram_k + ((slot - t.cut) * G + g) * RB, vp = t.ram_v + ((slot - t.cut) * G + g) * RB;
      }
    };
    uint4 v_raw[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = tid + c * T, key = i / Q, at = i % Q;
      uint4 k_raw = make_uint4(0, 0, 0, 0);
      v_raw[c] = k_raw;
      if (key < n) {
        const uint8_t *kp, *vp;
        rows_of(key, kp, vp);
        k_raw = reinterpret_cast<const uint4*>(kp)[at];
        v_raw[c] = reinterpret_cast<const uint4*>(vp)[at];
      }
      reinterpret_cast<uint4*>(keys[key])[at] = k_raw;
    }
    {
      const int key = tid / W, at = tid % W;
      float ks = 0.f, vs = 0.f;
      if (key < n) {
        const uint8_t *kp, *vp;
        rows_of(key, kp, vp);
        ks = __half2float(reinterpret_cast<const __half*>(kp + D)[at]);
        vs = __half2float(reinterpret_cast<const __half*>(vp + D)[at]);
      }
      key_scale[key][at] = ks, value_scale[key][at] = vs;
    }
    __syncthreads();
    {  // key `lane`, dimensions 32 warp .. 32 warp + 31
      float x[H];
#pragma unroll
      for (int h = 0; h < H; ++h)
        x[h] = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t word = keys[lane][warp * 8 + w];
        const float a = byte_at(word, 0), b = byte_at(word, 1), c = byte_at(word, 2), d = byte_at(word, 3);
#pragma unroll
        for (int h = 0; h < H; ++h) {
          const float4 y = *reinterpret_cast<const float4*>(&qs[h][warp * 32 + w * 4]);
          x[h] = fmaf(y.w, d, fmaf(y.z, c, fmaf(y.y, b, fmaf(y.x, a, x[h]))));
        }
      }
#pragma unroll
      for (int h = 0; h < H; ++h)
        part[warp][h][lane] = x[h] * key_scale[lane][warp];
    }
    __syncthreads();
    for (int i = tid; i < H * kTile; i += T) {
      const int h = i / kTile, key = i % kTile;
      float x = 0.f;
#pragma unroll
      for (int w = 0; w < W; ++w)
        x += part[w][h][key];
      p[key][h] = key < n ? x : -INFINITY;
    }
    __syncthreads();
    for (int h = warp; h < H; h += W) {
      const float x = p[lane][h], before = best[h], sum = total[h];
      float m = x;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      m = fmaxf(m, before);
      const float weight = lane < n ? exp2f(x - m) : 0.f, factor = before == -INFINITY ? 0.f : exp2f(before - m);
      p[lane][h] = weight;
      float l = weight;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        l += __shfl_xor_sync(0xffffffffu, l, o);
      if (lane == 0) best[h] = m, total[h] = sum * factor + l, shrink[h] = factor;
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = tid + c * T;
      reinterpret_cast<uint4*>(values[i / Q])[i % Q] = v_raw[c];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < H; ++h)
      acc[h] *= shrink[h];
#pragma unroll 8
    for (int key = 0; key < kTile; ++key) {
      const float v = byte_at(values[key][tid >> 2], tid & 3) * value_scale[key][tid >> 5];
#pragma unroll
      for (int h = 0; h < H; ++h)
        acc[h] = fmaf(p[key][h], v, acc[h]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int h = 0; h < H; ++h)
    sums[(block * H + h) * D + tid] = acc[h];
  for (int h = tid; h < H; h += T) {
    top[(block * H + h) * 2] = best[h];
    top[(block * H + h) * 2 + 1] = total[h];
  }
}

// D threads, a block a query head
template <int D>
__global__ void finish_kernel(const float* top, const float* sums, __half* out, int H, int S, int64_t heads) {
  const int64_t head = blockIdx.x, group = head / H, h = head % H;
  if (head >= heads) return;
  const int tid = threadIdx.x;
  const float* m = top + (group * S * H + h) * 2;
  float best = -INFINITY, total = 0.f, x = 0.f;
  for (int s = 0; s < S; ++s)
    best = fmaxf(best, m[static_cast<int64_t>(s) * H * 2]);
  for (int s = 0; s < S; ++s) {
    const float* one = m + static_cast<int64_t>(s) * H * 2;
    if (one[0] == -INFINITY) continue;
    const float w = exp2f(one[0] - best);
    total = fmaf(w, one[1], total);
    x = fmaf(w, sums[((group * S + s) * H + h) * D + tid], x);
  }
  out[head * D + tid] = __float2half(total > 0.f ? x / total : 0.f);
}

template <typename F>
void with_dim(int64_t dim, F f) {
  CHECK_HOST(dim == 128 || dim == 256) << "keys and values are " << dim << " wide, not 128 or 256";
  if (dim == 128)
    f(std::integral_constant<int, 128>{});
  else
    f(std::integral_constant<int, 256>{});
}

inline Tiers tiers(tvm::ffi::TensorView vk, tvm::ffi::TensorView vv, tvm::ffi::TensorView rk, tvm::ffi::TensorView rv) {
  return {
      static_cast<uint8_t*>(vk.data_ptr()),
      static_cast<uint8_t*>(vv.data_ptr()),
      static_cast<uint8_t*>(rk.data_ptr()),
      static_cast<uint8_t*>(rv.data_ptr()),
      vk.size(0)};
}
}  // namespace tiered_attn_pascal

/// locs int64 [n]; k, v fp16 [n, G, D]; vk, vv uint8 [slots in VRAM, G, row_bytes(D)] and rk, rv the slots in RAM.
inline void tiered_attn_put(
    tvm::ffi::TensorView locs,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView vk,
    tvm::ffi::TensorView vv,
    tvm::ffi::TensorView rk,
    tvm::ffi::TensorView rv) {
  using namespace host;
  using namespace tiered_attn_pascal;
  auto device = SymbolicDevice{};
  auto N = SymbolicSize{"n"}, G = SymbolicSize{"G"}, D_ = SymbolicSize{"D"};
  TensorMatcher({N}).with_dtype(DLDataType{kDLInt, 64, 1}).with_device(device).verify(locs);
  TensorMatcher({N, G, D_}).with_dtype(DLDataType{kDLFloat, 16, 1}).with_device(device).verify(k);
  TensorMatcher({N, G, D_}).with_dtype(DLDataType{kDLFloat, 16, 1}).with_device(device).verify(v);
  const int64_t rows = N.unwrap() * G.unwrap();
  if (rows == 0) return;
  with_dim(D_.unwrap(), [&](auto dim) {
    constexpr int D = decltype(dim)::value;
    CHECK_HOST(vk.size(1) == G.unwrap() && vk.size(2) == row_bytes(D)) << "rows of another shape";
    LaunchKernel(div_ceil(rows, 8), 256, device.unwrap())(
        put_kernel<D>,
        static_cast<const int64_t*>(locs.data_ptr()),
        static_cast<const __half*>(k.data_ptr()),
        static_cast<const __half*>(v.data_ptr()),
        tiers(vk, vv, rk, rv),
        rows,
        static_cast<int>(G.unwrap()));
  });
}

/// slots int32 [n]; out uint8 [2, n, G, row_bytes].
inline void tiered_attn_fetch(
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView vk,
    tvm::ffi::TensorView vv,
    tvm::ffi::TensorView rk,
    tvm::ffi::TensorView rv,
    tvm::ffi::TensorView out) {
  using namespace host;
  using namespace tiered_attn_pascal;
  const int64_t n = slots.size(0), row = vk.size(1) * vk.size(2);
  CHECK_HOST(slots.dtype().bits == 32 && out.size(0) == 2 && out.size(1) == n && out.size(2) * out.size(3) == row);
  if (n == 0) return;
  LaunchKernel(div_ceil(n, 8), 256, out.device())(
      fetch_kernel,
      static_cast<const int32_t*>(slots.data_ptr()),
      tiers(vk, vv, rk, rv),
      static_cast<uint8_t*>(out.data_ptr()),
      n,
      static_cast<int>(row));
}

/// q fp16 [R, heads, D]; r2t int32 [*, *]; req, lens int64 [R]; positions first .. last - 1, a run with first > 0
/// continuing the one before; fetched: tiered_attn_fetch of these positions, or empty; heads_a_block 6 or 8;
/// top fp32 [R, heads, blocks, 2], sums fp32 [R, heads, blocks, D] (their layout inside is the kernel's own).
inline void tiered_attn_attend(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView vk,
    tvm::ffi::TensorView vv,
    tvm::ffi::TensorView rk,
    tvm::ffi::TensorView rv,
    tvm::ffi::TensorView r2t,
    tvm::ffi::TensorView req,
    tvm::ffi::TensorView lens,
    int64_t first,
    int64_t last,
    tvm::ffi::TensorView fetched,
    int64_t heads_a_block,
    tvm::ffi::TensorView top,
    tvm::ffi::TensorView sums,
    double scale) {
  using namespace host;
  using namespace tiered_attn_pascal;
  auto device = SymbolicDevice{};
  auto R = SymbolicSize{"R"}, QH = SymbolicSize{"heads"}, D_ = SymbolicSize{"D"}, S = SymbolicSize{"blocks"};
  auto any = SymbolicSize{"requests"}, width = SymbolicSize{"width"}, two = SymbolicSize{"2"};
  TensorMatcher({R, QH, D_}).with_dtype(DLDataType{kDLFloat, 16, 1}).with_device(device).verify(q);
  TensorMatcher({any, width}).with_dtype(DLDataType{kDLInt, 32, 1}).with_device(device).verify(r2t);
  TensorMatcher({R}).with_dtype(DLDataType{kDLInt, 64, 1}).with_device(device).verify(req);
  TensorMatcher({R}).with_dtype(DLDataType{kDLInt, 64, 1}).with_device(device).verify(lens);
  TensorMatcher({R, QH, S, two}).with_dtype(DLDataType{kDLFloat, 32, 1}).with_device(device).verify(top);
  TensorMatcher({R, QH, S, D_}).with_dtype(DLDataType{kDLFloat, 32, 1}).with_device(device).verify(sums);
  const int G = static_cast<int>(vk.size(1)), heads = static_cast<int>(QH.unwrap()),
            H = static_cast<int>(heads_a_block);
  CHECK_HOST(two.unwrap() == 2 && (H == 6 || H == 8) && heads % (G * H) == 0 && last <= width.unwrap())
      << "attention shapes";
  CHECK_HOST(first == 0 || S.unwrap() == 1) << "only a row's single block can continue a run";
  if (R.unwrap() == 0 || last <= first) return;
  const Run run{
      static_cast<const int32_t*>(r2t.data_ptr()),
      r2t.stride(0),
      static_cast<const int64_t*>(req.data_ptr()),
      static_cast<const int64_t*>(lens.data_ptr()),
      first,
      last,
      fetched.numel() ? static_cast<const uint8_t*>(fetched.data_ptr()) : nullptr};
  with_dim(D_.unwrap(), [&](auto dim) {
    constexpr int D = decltype(dim)::value;
    CHECK_HOST(vk.size(2) == row_bytes(D)) << "rows of another shape";
    const auto go = [&](auto a_block) {
      constexpr int HB = decltype(a_block)::value;
      LaunchKernel(dim3(S.unwrap(), heads / HB, R.unwrap()), D, device.unwrap())(
          attend_kernel<HB, D>,
          static_cast<const __half*>(q.data_ptr()),
          tiers(vk, vv, rk, rv),
          run,
          static_cast<float*>(top.data_ptr()),
          static_cast<float*>(sums.data_ptr()),
          G,
          heads / (G * HB),
          static_cast<float>(scale * 1.4426950408889634));  // log2(e): the kernel works in powers of 2
    };
    if (H == 6)
      go(std::integral_constant<int, 6>{});
    else
      go(std::integral_constant<int, 8>{});
  });
}

/// out fp16 [R, heads, D]
inline void tiered_attn_finish(
    tvm::ffi::TensorView top, tvm::ffi::TensorView sums, int64_t heads_a_block, tvm::ffi::TensorView out) {
  using namespace host;
  using namespace tiered_attn_pascal;
  const int64_t heads = out.size(0) * out.size(1);
  CHECK_HOST(sums.size(0) * sums.size(1) == heads && sums.size(3) == out.size(2) && out.dtype().bits == 16);
  if (heads == 0) return;
  with_dim(out.size(2), [&](auto dim) {
    constexpr int D = decltype(dim)::value;
    LaunchKernel(heads, D, out.device())(
        finish_kernel<D>,
        static_cast<const float*>(top.data_ptr()),
        static_cast<const float*>(sums.data_ptr()),
        static_cast<__half*>(out.data_ptr()),
        static_cast<int>(heads_a_block),
        static_cast<int>(sums.size(2)),
        heads);
  });
}
}  // namespace sglang
