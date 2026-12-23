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

// Least-recently-used cache of one layer's experts. state [2 W + 1] i32: expert of each slot, step of its last use, step
// (all -1: empty). slot[r]: where route r's expert is (or will be), fetch[r]: that slot if it must be copied, else -1. A
// slot used in this step is never evicted: W >= R.
constexpr int kMaxWays = 128;
__global__ void plan_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ state, int32_t* __restrict__ slot,
                            int32_t* __restrict__ fetch, int R, int W) {
  const int lane = threadIdx.x, nc = (W + 31) / 32, now = state[2 * W] + 1;
  int tag[kMaxWays / 32], last[kMaxWays / 32];
  for (int c = 0; c < nc; ++c) {
    const int w = 32 * c + lane;
    tag[c] = w < W ? state[w] : -2;
    last[c] = w < W ? state[W + w] : now;
  }
  for (int r = 0; r < R; ++r) {
    const int e = ids[r];
    int s = -1, f = -1;
    if (e >= 0) {
      for (int c = 0; c < nc; ++c) {
        const unsigned m = __ballot_sync(0xffffffffu, tag[c] == e);
        if (m) s = 32 * c + __ffs(m) - 1;
      }
      if (s < 0) {  // oldest slot: (age, index) max
        unsigned k = 0;
        for (int c = 0; c < nc; ++c) k = max(k, ((unsigned)min(now - last[c], (1 << 24) - 1) << 7) | (unsigned)(32 * c + lane));
        for (int o = 16; o > 0; o >>= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, o));
        s = f = (int)(k & 127u);
      }
      if ((s & 31) == lane) tag[s >> 5] = e, last[s >> 5] = now;
    }
    if (lane == 0) slot[r] = s, fetch[r] = f;
  }
  for (int c = 0; c < nc; ++c) {
    const int w = 32 * c + lane;
    if (w < W) state[w] = tag[c], state[W + w] = last[c];
  }
  if (lane == 0) state[2 * W] = now;
}

// The same cache over two cards that both map every expert's host copy (ids global, 2 W slots: card c owns [c W, c W + W)).
// Both cards run this on the same ids and state, so they agree without talking: an expert in VRAM runs where it is, a miss
// goes to the card with less work so far in this layer (cost_f a fetch, cost_r a route), which evicts its oldest slot.
// slot / fetch get this card's part, local; -1 elsewhere. state [4 W + 69]: tags, last uses, step, both cards' cost (kept
// over the passes of one layer, first = 0), resyncs, resync due, own hashes [kRing]. hash [2, kRing] is host memory both
// cards map: each writes a hash of its state, and if the two differed kLag calls ago (more than one layer's passes, so the
// all-reduce between has ordered them) both drop the cache and start again at the next call.
constexpr int kMaxPool = 256, kMaxPoolRoutes = 64, kRing = 64, kLag = 16;
__global__ void pool_plan_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ state, int32_t* __restrict__ slot,
                                 int32_t* __restrict__ fetch, volatile uint32_t* hash, int R, int W, int me, int first,
                                 int cost_f, int cost_r) {
  const int lane = threadIdx.x, P = 2 * W, nc = (P + 31) / 32;
  int now = state[2 * P] + 1, tag[kMaxPool / 32], last[kMaxPool / 32], at[kMaxPoolRoutes];
  int cost[2] = {first ? 0 : state[2 * P + 1], first ? 0 : state[2 * P + 2]};
  const bool bad = state[2 * P + 4] == 1;  // found by the last call
  if (bad) now = 0;
  int32_t* own = state + 2 * P + 5;
  uint32_t theirs = 0;  // read over PCIe while the rest runs, used at the end
  if (lane == 0) theirs = hash[(1 - me) * kRing + (now + kRing - kLag) % kRing];
  for (int c = 0; c < nc; ++c) {
    const int w = 32 * c + lane;
    tag[c] = w >= P ? -2 : bad ? -1 : state[w];
    last[c] = w >= P ? now : bad ? -1 : state[P + w];
  }
  auto find = [&](int e) {
    int s = -1;
    for (int c = 0; c < nc; ++c) {
      const unsigned m = __ballot_sync(0xffffffffu, tag[c] == e);
      if (m) s = 32 * c + __ffs(m) - 1;
    }
    return s;
  };
  for (int r = 0; r < R; ++r) {  // hits first: a miss must not evict what this step still reads
    const int s = at[r] = ids[r] < 0 ? -1 : find(ids[r]);
    if (s < 0) continue;
    cost[s >= W] += cost_r;
    if ((s & 31) == lane) last[s >> 5] = now;
  }
  for (int r = 0; r < R; ++r) {
    int s = at[r], f = -1;
    if (s < 0 && ids[r] >= 0) {
      s = find(ids[r]);  // an earlier route of this step may have brought it
      if (s < 0) {
        const int h = cost[0] == cost[1] ? (now & 1) : cost[1] < cost[0];
        unsigned k = 0;
        for (int c = 0; c < nc; ++c) {
          const int w = 32 * c + lane;
          if (w < P && (w >= W) == (h != 0)) k = max(k, ((unsigned)min(now - last[c], (1 << 23) - 1) << 8) | (unsigned)w);
        }
        for (int o = 16; o > 0; o >>= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, o));
        s = f = (int)(k & 255u);
        cost[h] += cost_f;
        if ((s & 31) == lane) tag[s >> 5] = ids[r], last[s >> 5] = now;
      }
      cost[s >= W] += cost_r;
    }
    if (lane == 0) {
      const bool mine = s >= 0 && (s >= W) == (me != 0);
      slot[r] = mine ? s - me * W : -1;
      fetch[r] = mine && f >= 0 ? f - me * W : -1;
    }
  }
  uint32_t h = 0;
  for (int c = 0; c < nc; ++c) {
    const int w = 32 * c + lane;
    if (w >= P) continue;
    state[w] = tag[c], state[P + w] = last[c];
    uint32_t x = ((uint32_t)tag[c] * 0x9e3779b1u) ^ ((uint32_t)last[c] * 0x85ebca77u) ^ ((uint32_t)w * 0xc2b2ae3du);
    x = (x ^ (x >> 15)) * 0x2c1b3c6du;
    h += x ^ (x >> 13);
  }
  for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
  if (lane == 0) {
    state[2 * P] = now, state[2 * P + 1] = cost[0], state[2 * P + 2] = cost[1];
    if (bad) ++state[2 * P + 3];
    state[2 * P + 4] = now >= kLag && theirs != (uint32_t)own[(now - kLag) % kRing];
    own[now % kRing] = (int)h;
    hash[me * kRing + now % kRing] = h;
  }
}

// as pull_kernel, into slot fetch[r]; experts from E on are in the second pair of tensors
__global__ void fetch_kernel(const uint8_t* __restrict__ w1a, const uint8_t* __restrict__ w2a, const uint8_t* __restrict__ w1b,
                             const uint8_t* __restrict__ w2b, int E, const int32_t* __restrict__ ids,
                             const int32_t* __restrict__ fetch, uint8_t* __restrict__ d1, uint8_t* __restrict__ d2, long eb1,
                             long eb2, int chunks1) {
  const int r = blockIdx.y, t = fetch[r];
  if (t < 0) return;
  const bool first = (int)blockIdx.x < chunks1;
  const long eb = first ? eb1 : eb2, o = (long)(first ? blockIdx.x : blockIdx.x - chunks1) * kChunk;
  const bool lo = ids[r] < E;
  const uint4* s = (const uint4*)((first ? (lo ? w1a : w1b) : (lo ? w2a : w2b)) + (lo ? ids[r] : ids[r] - E) * eb + o);
  uint4* d = (uint4*)((first ? d1 : d2) + t * eb + o);
  const int n = (int)((eb - o < kChunk ? eb - o : kChunk) / 16);
  for (int i = threadIdx.x; i < n; i += kThreads) d[i] = s[i];
}

}  // namespace gguf_expert_pull

// As below through a cache: d1 [W, R1, B1], d2 [W, R2, B2] slots in VRAM, state [2 W + 1], slot / fetch [R] i32.
inline void gguf_expert_cache_run(tvm::ffi::TensorView w1, tvm::ffi::TensorView w2, tvm::ffi::TensorView ids,
                                  tvm::ffi::TensorView d1, tvm::ffi::TensorView d2, tvm::ffi::TensorView state,
                                  tvm::ffi::TensorView slot, tvm::ffi::TensorView fetch) {
  using namespace host;
  using namespace gguf_expert_pull;
  auto device = SymbolicDevice{};
  auto E_s = SymbolicSize{"E"}, R1_s = SymbolicSize{"R1"}, B1_s = SymbolicSize{"B1"}, R2_s = SymbolicSize{"R2"};
  auto B2_s = SymbolicSize{"B2"}, R_s = SymbolicSize{"R"}, W_s = SymbolicSize{"W"}, S_s = SymbolicSize{"S"};
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().template with_device<kDLGPU>(device).verify(w1);
  TensorMatcher({E_s, R2_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({W_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(d1);
  TensorMatcher({W_s, R2_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(d2);
  TensorMatcher({R_s}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({R_s}).with_dtype<int32_t>().with_device(device).verify(slot);
  TensorMatcher({R_s}).with_dtype<int32_t>().with_device(device).verify(fetch);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(state);
  const long eb1 = R1_s.unwrap() * B1_s.unwrap(), eb2 = R2_s.unwrap() * B2_s.unwrap();
  const int R = (int)R_s.unwrap(), W = (int)W_s.unwrap();
  CHECK_HOST(eb1 % 16 == 0 && eb2 % 16 == 0) << "gguf_expert_cache: expert bytes % 16";
  CHECK_HOST(W >= R && W <= kMaxWays && S_s.unwrap() == 2 * W + 1) << "gguf_expert_cache: slots";
  if (R == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int c1 = (int)((eb1 + kChunk - 1) / kChunk), c2 = (int)((eb2 + kChunk - 1) / kChunk);
  const auto* I = static_cast<const int32_t*>(ids.data_ptr());
  auto* F = static_cast<int32_t*>(fetch.data_ptr());
  plan_kernel<<<1, 32, 0, st>>>(I, static_cast<int32_t*>(state.data_ptr()), static_cast<int32_t*>(slot.data_ptr()), F, R, W);
  const auto *p1 = static_cast<const uint8_t*>(w1.data_ptr()), *p2 = static_cast<const uint8_t*>(w2.data_ptr());
  fetch_kernel<<<dim3(c1 + c2, R), kThreads, 0, st>>>(p1, p2, p1, p2, (int)E_s.unwrap(), I, F,
      static_cast<uint8_t*>(d1.data_ptr()), static_cast<uint8_t*>(d2.data_ptr()), eb1, eb2, c1);
  CHECK_CUDA(cudaGetLastError());
}

// The cache over both cards (pool_plan_kernel): w1a, w2a experts [0, E), w1b, w2b experts [E, 2 E), all host-mapped here;
// ids [R] global; hash [2, 64] i32 host-mapped on both cards; state [4 W + 69].
inline void gguf_expert_pool_run(tvm::ffi::TensorView w1a, tvm::ffi::TensorView w2a, tvm::ffi::TensorView w1b,
                                 tvm::ffi::TensorView w2b, tvm::ffi::TensorView ids, tvm::ffi::TensorView d1,
                                 tvm::ffi::TensorView d2, tvm::ffi::TensorView state, tvm::ffi::TensorView hash,
                                 tvm::ffi::TensorView slot, tvm::ffi::TensorView fetch, int me, int first) {
  using namespace host;
  using namespace gguf_expert_pull;
  auto device = SymbolicDevice{};
  auto E_s = SymbolicSize{"E"}, R1_s = SymbolicSize{"R1"}, B1_s = SymbolicSize{"B1"}, R2_s = SymbolicSize{"R2"};
  auto B2_s = SymbolicSize{"B2"}, R_s = SymbolicSize{"R"}, W_s = SymbolicSize{"W"}, S_s = SymbolicSize{"S"};
  auto H_s = SymbolicSize{"H"};
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().template with_device<kDLGPU>(device).verify(w1a);
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(w1b);
  TensorMatcher({E_s, R2_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2a);
  TensorMatcher({E_s, R2_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2b);
  TensorMatcher({W_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(d1);
  TensorMatcher({W_s, R2_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(d2);
  TensorMatcher({R_s}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({R_s}).with_dtype<int32_t>().with_device(device).verify(slot);
  TensorMatcher({R_s}).with_dtype<int32_t>().with_device(device).verify(fetch);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(state);
  TensorMatcher({H_s}).with_dtype<int32_t>().with_device(device).verify(hash);
  const long eb1 = R1_s.unwrap() * B1_s.unwrap(), eb2 = R2_s.unwrap() * B2_s.unwrap();
  const int R = (int)R_s.unwrap(), W = (int)W_s.unwrap();
  CHECK_HOST(eb1 % 16 == 0 && eb2 % 16 == 0) << "gguf_expert_pool: expert bytes % 16";
  CHECK_HOST(W >= R && 2 * W <= kMaxPool && R <= kMaxPoolRoutes && S_s.unwrap() == 4 * W + 5 + kRing && H_s.unwrap() == 2 * kRing)
      << "gguf_expert_pool: slots";
  if (R == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int c1 = (int)((eb1 + kChunk - 1) / kChunk), c2 = (int)((eb2 + kChunk - 1) / kChunk);
  const auto* I = static_cast<const int32_t*>(ids.data_ptr());
  auto* F = static_cast<int32_t*>(fetch.data_ptr());
  const auto u8 = [](tvm::ffi::TensorView& t) { return static_cast<uint8_t*>(t.data_ptr()); };
  // us on a T10: an expert over PCIe at 13 GB/s, a route's share of the expert kernels
  const int cost_f = (int)((eb1 + eb2) / 13000), cost_r = 15;
  pool_plan_kernel<<<1, 32, 0, st>>>(I, static_cast<int32_t*>(state.data_ptr()), static_cast<int32_t*>(slot.data_ptr()), F,
                                    static_cast<volatile uint32_t*>(hash.data_ptr()), R, W, me, first, cost_f, cost_r);
  fetch_kernel<<<dim3(c1 + c2, R), kThreads, 0, st>>>(u8(w1a), u8(w2a), u8(w1b), u8(w2b), (int)E_s.unwrap(), I, F, u8(d1), u8(d2),
                                                     eb1, eb2, c1);
  CHECK_CUDA(cudaGetLastError());
}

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
