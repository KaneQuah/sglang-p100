// Merged small steps of an Inkling 2 layer in FP32 arithmetic for a P100, where a launch costs about as much as
// one of these steps. Decode calls them for a few tokens; ops/attention/inkling2_step_pascal.py describes each.
//
// The convolution state of a slot is [kTaps - 1, columns], oldest first. Slot 0 is where padded rows point: it is
// neither read nor written.
#pragma once
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {
namespace inkling2_step {

constexpr int kTaps = 4, kMaxStates = 5, kMaxQueries = 3, kBank = 2, kInputs = 4;

__device__ __forceinline__ float4 half4(uint2 raw) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 to_half4(float4 v) {
  const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ float dot(float4 a, float4 b) {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}
__device__ __forceinline__ float4 fma4(float s, float4 a, float4 b) {
  return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z), fmaf(s, a.w, b.w));
}
__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float4 zero4() {
  return make_float4(0.f, 0.f, 0.f, 0.f);
}

struct ConvState {
  uint2* cache;                     // fp16 [slots, kTaps - 1, columns]
  int64_t slot_stride, tap_stride;  // in groups of 4 columns
  const int64_t* slots;
  const uint8_t* live;         // [T] bool
  const uint8_t* track;        // [T] bool, or null
  const int64_t* track_slots;  // [T]

  __device__ __forceinline__ bool owns(int t) const {
    return live[t] && slots[t] > 0;
  }
  // The three past inputs, oldest first; then moves the window on by ``now``.
  __device__ __forceinline__ void step(int t, int col4, uint2 now, float4 (&past)[kTaps - 1]) const {
    if (!owns(t)) {
#pragma unroll
      for (int i = 0; i < kTaps - 1; ++i)
        past[i] = zero4();
      return;
    }
    uint2* at = cache + slots[t] * slot_stride + col4;
    uint2 raw[kTaps];
#pragma unroll
    for (int i = 0; i < kTaps - 1; ++i) {
      raw[i] = at[i * tap_stride];
      past[i] = half4(raw[i]);
    }
    raw[kTaps - 1] = now;
#pragma unroll
    for (int i = 0; i < kTaps - 1; ++i)
      at[i * tap_stride] = raw[i + 1];
    if (track != nullptr && track[t]) {
      uint2* copy = cache + track_slots[t] * slot_stride + col4;
#pragma unroll
      for (int i = 0; i < kTaps - 1; ++i)
        copy[i * tap_stride] = raw[i + 1];
    }
  }
};

struct MixParams {
  // x_new = conv(delta) + (add ? x : 0), or x without delta
  const float4* x;
  const uint2* delta;
  const float4* taps;  // [D, kTaps], oldest first
  ConvState conv;
  float4* x_new;
  int add;
  // states [T, kMaxStates, D]: the first N are read, x_new / rms goes to row N
  float4* states;
  const float4* queries;  // [Q, D]; without them the mix is x_new
  int Q;
  // Norms of the mixes: out [T, max(Q, 1), D] fp16
  const float4* norm;  // [max(Q, 1), D]
  uint2* out;
  // Loop: C controllers. inputs [T, C, D] = mix - tanh(forget h) mix + tanh(gain h) message, h = down (mix, message),
  // where down reads both normalized. fp16: down [R, 2 D], gain and forget [D, R]
  const uint4 *down[kMaxQueries], *gain[kMaxQueries], *forget[kMaxQueries];
  const float4* bank;             // [T, kBank, D]; null reads the messages of an earlier call
  const float4* message_queries;  // [kInputs, D]
  float4* messages;               // [T, kInputs, D]
  float* inputs;
  float mix_eps, norm_eps;
  uint64_t* meeting;  // [T, meeting_size], see grid_sums
  int first;          // token of the first blocks
};

constexpr int kMixThreads = 96;    // a block of mix_kernel
constexpr int kLoopThreads = 256;  // of loop_kernel, whose first warp does the mixing
constexpr int kRank = 64;          // of the loop controllers
constexpr int kMaxSums = 64;
// Where a token's blocks meet, in 8 bytes: a counter, a warp's sums, a loop_kernel block's part of the controllers
template <int D>
__device__ __host__ constexpr int meeting_size() {
  return 8 + D / 4 / 32 * (kMaxSums + kMaxQueries * kRank) / 2;
}

// One thread of each of a token's blocks: returns once all of them came. So they must all fit on the card at once.
// The counter counts over all calls: it starts at 0, and calls that share it run one after the other. Kernels with
// different numbers of blocks share it, so each block adds its ``share`` of a sum, ``all``, that they have in common.
// What other threads wrote before is seen after it if they made a __threadfence and the block synchronized.
__device__ __forceinline__ void meet(uint64_t* meeting, int share, int all) {
  const uint64_t came = atomicAdd(reinterpret_cast<unsigned long long*>(meeting), (unsigned long long)share);
  const uint64_t goal = (came / all + 1) * all;
  while (*reinterpret_cast<const volatile uint64_t*>(meeting) < goal) {
  }
  __threadfence();
}

template <int THREADS>
__device__ __forceinline__ void sync_first() {
  if constexpr (THREADS == 32) {
    __syncwarp();
  } else {
    __syncthreads();
  }
}

// Adds up the columns of v over the first THREADS threads of a token's blocks; each of these gets all sums, the same
// bits.
template <int THREADS, int N>
__device__ __forceinline__ void grid_sums(float (&v)[N], uint64_t* meeting, int block, int blocks) {
  static_assert(N <= kMaxSums);
  constexpr int kWarps = THREADS / 32;
  const int tid = threadIdx.x, lane = tid & 31;
  auto* parts = reinterpret_cast<float*>(meeting + 8);
  float* mine = parts + (block * kWarps + (tid >> 5)) * kMaxSums;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int i = 0; i < N; ++i)
      v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
#pragma unroll
  for (int i = 0; i < N; ++i)
    if ((i & 31) == lane) mine[i] = v[i];
  __threadfence();
  sync_first<THREADS>();
  if (tid == 0) meet(meeting, kWarps, blocks * kWarps);  // counts warps of 128 columns
  sync_first<THREADS>();
  __shared__ float sums[N];
  for (int i = tid; i < N; i += THREADS) {
    float sum = 0.f;
    for (int w = 0; w < blocks * kWarps; ++w)
      sum += __ldcg(parts + w * kMaxSums + i);
    sums[i] = sum;
  }
  sync_first<THREADS>();
#pragma unroll
  for (int i = 0; i < N; ++i)
    v[i] = sums[i];
}

// Entry (i, j) of a symmetric matrix kept as its lower triangle
__device__ __host__ __forceinline__ constexpr int tri(int i, int j) {
  return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i;
}
// |sum_i w[i] row_i|^2 from the rows' products
template <int N>
__device__ __forceinline__ float square_of(const float* w, const float* products) {
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float row = 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j)
      if (j < i) row = fmaf(w[j], products[tri(i, j)], row);
    sum = fmaf(w[i], fmaf(w[i], products[tri(i, i)], 2.f * row), sum);
  }
  return sum;
}

// v becomes its softmax after scaling
template <int N>
__device__ __forceinline__ void softmax(float* v, float scale) {
  float top = v[0] * scale, sum = 0.f;
#pragma unroll
  for (int i = 1; i < N; ++i)
    top = fmaxf(top, v[i] * scale);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    v[i] = __expf(v[i] * scale - top);
    sum += v[i];
  }
  const float inv = 1.f / sum;
#pragma unroll
  for (int i = 0; i < N; ++i)
    v[i] *= inv;
}

// The mixes of token t and with LOOP the messages, and their squares, in columns 4 tid .. 4 tid + 3; for the first
// THREADS threads of a block. The one meeting of a token's blocks takes all products of two vectors that the
// softmaxes and the norms of the mixes need. N of the states are read, x is the next.
template <int D, bool LOOP, int N, int THREADS>
__device__ __forceinline__ void mixes_of(
    const MixParams& p,
    int t,
    float4 (&mix)[kMaxQueries],
    float4 (&message)[kInputs],
    float (&s)[kMaxQueries + kInputs]) {
  constexpr int D4 = D / 4, S = N + 1, kStatePairs = S * (S + 1) / 2, kBankPairs = kBank * (kBank + 1) / 2;
  constexpr int kScores = kStatePairs, kBankScores = kScores + kMaxQueries * S;
  constexpr int kBankProducts = kBankScores + kInputs * kBank, kMessage = kBankProducts + kBankPairs;
  constexpr int kSums = LOOP ? kMessage + 1 : kBankScores;
  static_assert(D4 % THREADS == 0);
  const int tid = blockIdx.x * THREADS + threadIdx.x;
  const float per_column = 1.f / D;

  float4 x = zero4();
  if (p.delta == nullptr || p.add) x = p.x[(int64_t)t * D4 + tid];
  if (p.delta != nullptr) {
    const uint2 raw = p.delta[(int64_t)t * D4 + tid];
    const float4 now = half4(raw);
    float4 past[kTaps - 1];
    p.conv.step(t, tid, raw, past);
    const float scale = 0.4472135954999579f;  // (kTaps + 1)^-0.5
    float y[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float4 w = p.taps[4 * tid + c];
      const float sum =
          fmaf((&past[0].x)[c], w.x, fmaf((&past[1].x)[c], w.y, fmaf((&past[2].x)[c], w.z, (&now.x)[c] * w.w)));
      y[c] = (sum + (&now.x)[c]) * scale;
    }
    x = make_float4(x.x + y[0], x.y + y[1], x.z + y[2], x.w + y[3]);
    p.x_new[(int64_t)t * D4 + tid] = x;
  }

  float4 state[S], bank[kBank];
#pragma unroll
  for (int j = 0; j < N; ++j)
    state[j] = p.states[((int64_t)t * kMaxStates + j) * D4 + tid];
  state[N] = x;
  float v[kSums];
#pragma unroll
  for (int i = 0; i < S; ++i)
#pragma unroll
    for (int j = 0; j < S; ++j)
      if (j <= i) v[tri(i, j)] = dot(state[i], state[j]);
#pragma unroll
  for (int q = 0; q < kMaxQueries; ++q) {
    const float4 query = q < p.Q ? p.queries[q * D4 + tid] : zero4();
#pragma unroll
    for (int j = 0; j < S; ++j)
      v[kScores + q * S + j] = dot(query, state[j]);
  }
  const bool new_messages = LOOP && p.bank != nullptr;
  float4 last_message = zero4();
  if constexpr (LOOP) {
#pragma unroll
    for (int j = 0; j < kBank; ++j)
      bank[j] = new_messages ? p.bank[((int64_t)t * kBank + j) * D4 + tid] : zero4();
#pragma unroll
    for (int i = 0; i < kInputs; ++i) {
      const float4 query = new_messages ? p.message_queries[i * D4 + tid] : zero4();
#pragma unroll
      for (int j = 0; j < kBank; ++j)
        v[kBankScores + i * kBank + j] = dot(query, bank[j]);
    }
#pragma unroll
    for (int i = 0; i < kBank; ++i)
#pragma unroll
      for (int j = 0; j < kBank; ++j)
        if (j <= i) v[kBankProducts + tri(i, j)] = dot(bank[i], bank[j]);
    if (!new_messages) last_message = p.messages[((int64_t)t * kInputs + kInputs - 1) * D4 + tid];
    v[kMessage] = dot(last_message, last_message);
  }
  grid_sums<THREADS>(v, p.meeting + (int64_t)t * meeting_size<D>(), blockIdx.x, gridDim.x);

  const float x_square = v[tri(N, N)];
  const float inv = rsqrtf(fmaf(x_square, per_column, p.mix_eps)), scale = rsqrtf((float)D);
  const float4 x_norm = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
  p.states[((int64_t)t * kMaxStates + N) * D4 + tid] = x_norm;
  // From x to x_norm, which is what the mixes take
  state[N] = x_norm;
#pragma unroll
  for (int j = 0; j < S; ++j)
    v[tri(N, j)] *= j == N ? inv * inv : inv;
#pragma unroll
  for (int q = 0; q < kMaxQueries; ++q) {
    float* w = v + kScores + q * S;
    mix[q] = zero4();
    s[q] = 0.f;
    if (q < p.Q) {
      w[N] *= inv;
      softmax<S>(w, scale);
#pragma unroll
      for (int j = 0; j < S; ++j)
        mix[q] = fma4(w[j], state[j], mix[q]);
      s[q] = square_of<S>(w, v);
    } else if (q == 0) {
      mix[q] = x;
      s[q] = x_square;
    }
  }
  if constexpr (LOOP) {
#pragma unroll
    for (int i = 0; i < kInputs; ++i) {
      message[i] = i == kInputs - 1 ? last_message : zero4();
      s[kMaxQueries + i] = v[kMessage];
      if (new_messages) {
        float* w = v + kBankScores + i * kBank;
        softmax<kBank>(w, scale);
        message[i] = fma4(w[1], bank[1], fma4(w[0], bank[0], zero4()));
        p.messages[((int64_t)t * kInputs + i) * D4 + tid] = message[i];
        s[kMaxQueries + i] = square_of<kBank>(w, v + kBankProducts);
      }
    }
  }
}

// 4 columns a thread; grid (blocks of a token, tokens)
template <int D, int N>
__global__ void __launch_bounds__(kMixThreads) mix_kernel(const MixParams p) {
  constexpr int D4 = D / 4;
  const int tid = blockIdx.x * kMixThreads + threadIdx.x, t = blockIdx.y + p.first, Q = max(p.Q, 1);
  float4 mix[kMaxQueries], message[kInputs];
  float s[kMaxQueries + kInputs];
  mixes_of<D, false, N, kMixThreads>(p, t, mix, message, s);
#pragma unroll
  for (int q = 0; q < kMaxQueries; ++q) {
    if (q >= Q || p.norm == nullptr) break;
    const float unit = rsqrtf(fmaf(s[q], 1.f / D, p.norm_eps));
    const float4 w = p.norm[q * D4 + tid];
    p.out[((int64_t)t * Q + q) * D4 + tid] = to_half4(fma4(unit, mul4(mix[q], w), zero4()));
  }
}

// The mixes and their C controllers; grid (blocks of 128 columns of a token, tokens). The first warp makes the block's
// columns of the mixes. Then all multiply: ``down`` in the block's columns, whose sums over the blocks take a second
// meeting, and the block's rows of ``gain`` and ``forget``.
template <int D, int N, int C>
__global__ void __launch_bounds__(kLoopThreads) loop_kernel(const MixParams p) {
  constexpr int kColumns = 128, kWarps = kLoopThreads / 32, kRows = kRank / kWarps;
  static_assert(D % kColumns == 0 && kRank == 64);
  __shared__ __align__(16) float4 raw[C][2][kColumns / 4];  // mix and message
  __shared__ float unit[C][2];
  __shared__ __align__(16) float hidden[C * kRank];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x, t = blockIdx.y + p.first;
  uint64_t* meeting = p.meeting + (int64_t)t * meeting_size<D>();

  // Rows warp + 8 i of a controller; lanes 0-15 the mix's columns, 16-31 the message's
  uint4 w[kRows];
  const auto fetch_down = [&](int c) {
    const uint4* from = p.down[c] + warp * (D / 4) + (lane >> 4) * (D / 8) + b * (kColumns / 8) + (lane & 15);
#pragma unroll
    for (int i = 0; i < kRows; ++i)
      w[i] = __ldcg(from + i * kWarps * (D / 4));
  };
  // 16 lanes a row of the block, 8 for each matrix: rows (tid >> 4) + 16 i
  const int part = lane & 7, group = tid >> 4;
  const auto fetch_up = [&](int c) {
    const uint4* from = ((lane & 8) ? p.forget[c] : p.gain[c]) + (b * kColumns + group) * (kRank / 8) + part;
#pragma unroll
    for (int i = 0; i < kRows; ++i)
      w[i] = __ldcg(from + i * 2 * kWarps * (kRank / 8));
  };

  fetch_down(0);
  if (warp == 0) {
    float4 mix[kMaxQueries], message[kInputs];
    float s[kMaxQueries + kInputs];
    mixes_of<D, true, N, 32>(p, t, mix, message, s);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const bool own = c < p.Q;  // or all take the first mix
      const int i = C == 1 ? kInputs - 1 : c;
      const float4 m = own ? mix[c] : mix[0];
      raw[c][0][lane] = m;
      raw[c][1][lane] = message[i];
      if (lane == 0) {
        unit[c][0] = rsqrtf(fmaf(own ? s[c] : s[0], 1.f / D, p.mix_eps));
        unit[c][1] = rsqrtf(fmaf(s[kMaxQueries + i], 1.f / D, p.mix_eps));
      }
    }
  }
  __syncthreads();

  float* parts = reinterpret_cast<float*>(meeting + 8) + D / 128 * kMaxSums;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    float sums[kRows];
    const float4 *x = raw[c][lane >> 4] + 2 * (lane & 15), x0 = x[0], x1 = x[1];
    const float scale = unit[c][lane >> 4];
#pragma unroll
    for (int i = 0; i < kRows; ++i)
      sums[i] = scale * (dot(half4(make_uint2(w[i].x, w[i].y)), x0) + dot(half4(make_uint2(w[i].z, w[i].w)), x1));
    if (c + 1 < C)
      fetch_down(c + 1);
    else
      fetch_up(0);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int i = 0; i < kRows; ++i)
        sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], o);
#pragma unroll
    for (int i = 0; i < kRows; ++i)
      if (i == lane) parts[b * kMaxQueries * kRank + c * kRank + warp + i * kWarps] = sums[i];
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) meet(meeting, 1, gridDim.x);
  __syncthreads();
  if (tid < C * kRank) {
    float sum = 0.f;
    for (int i = 0; i < (int)gridDim.x; ++i)
      sum += __ldcg(parts + i * kMaxQueries * kRank + tid);
    hidden[tid] = sum;
  }
  __syncthreads();

#pragma unroll
  for (int c = 0; c < C; ++c) {
    const float4 *h = reinterpret_cast<const float4*>(hidden + c * kRank) + 2 * part, h0 = h[0], h1 = h[1];
    float sums[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i)
      sums[i] = dot(half4(make_uint2(w[i].x, w[i].y)), h0) + dot(half4(make_uint2(w[i].z, w[i].w)), h1);
    if (c + 1 < C) fetch_up(c + 1);
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
#pragma unroll
      for (int o = 4; o > 0; o >>= 1)
        sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], o);
      const float gain = tanhf(sums[i]), forget = __shfl_xor_sync(0xffffffffu, gain, 8);
      if ((lane & 15) == 0) {
        const int d = group + i * 2 * kWarps;
        const float x = reinterpret_cast<const float*>(raw[c][0])[d], m = reinterpret_cast<const float*>(raw[c][1])[d];
        p.inputs[((int64_t)t * C + c) * D + b * kColumns + d] = fmaf(gain, m, fmaf(-forget, x, x));
      }
    }
  }
}

struct HeadParams {
  const uint4 *query, *key, *value, *rel;                      // fp16 [T, heads * size]
  int64_t query_stride, key_stride, value_stride, rel_stride;  // in 8 columns
  const __half *key_taps, *value_taps;                         // [T, KV * kTaps], newest first, or null
  int64_t key_taps_stride, value_taps_stride;
  const float *key_w, *value_w;  // [columns, kTaps] oldest first; with taps [kTaps, columns] newest first
  ConvState key_conv, value_conv;
  const float* query_scale;  // [H, HD]
  const float* rel_scale;    // [H, RD]
  const float* rel_table;    // [extent, RD]
  const float* tau;          // [T], or null
  __half *query_out, *key_out, *value_out;
  float* rel_out;  // [T, H, extent]
  int H, KV, extent;
  float qk_clip, rel_clip, value_eps;
};

template <int THREADS>
__device__ __forceinline__ float small_sum(float v, float* parts, int tid) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((tid & 31) == 0) parts[tid >> 5] = v;
  __syncthreads();
  v = 0.f;
#pragma unroll
  for (int i = 0; i < THREADS / 32; ++i)
    v += parts[i];
  return v;
}

// A block a head of a token: queries with their position biases, then keys, then values.
template <int HD, int RD>
__global__ void __launch_bounds__(HD) head_kernel(const HeadParams p) {
  static_assert(HD % 32 == 0 && RD == 16);
  __shared__ float parts[HD / 32];
  __shared__ float rel[RD];
  const int tid = threadIdx.x, b = blockIdx.x, t = blockIdx.y;
  if (b < p.H) {
    const float tau = p.tau != nullptr ? p.tau[t] : 1.f;
    const __half* q = reinterpret_cast<const __half*>(p.query + t * p.query_stride) + b * HD;
    float v = __half2float(q[tid]) * p.query_scale[b * HD + tid];
    const float norm = sqrtf(small_sum<HD>(v * v, parts, tid));
    v *= p.qk_clip / fmaxf(norm, p.qk_clip) * tau;
    p.query_out[((int64_t)t * p.H + b) * HD + tid] = __float2half_rn(v);
    const __half* r = reinterpret_cast<const __half*>(p.rel + t * p.rel_stride) + b * RD;
    float e = tid < RD ? __half2float(r[tid]) * p.rel_scale[b * RD + tid] : 0.f;
    __syncthreads();
    const float rel_norm = sqrtf(small_sum<HD>(e * e, parts, tid));
    if (tid < RD) rel[tid] = e * (p.rel_clip / fmaxf(rel_norm, p.rel_clip) * tau);
    __syncthreads();
    for (int i = tid; i < p.extent; i += HD) {
      const float4* row = reinterpret_cast<const float4*>(p.rel_table + (int64_t)i * RD);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < RD / 4; ++j)
        sum += dot(row[j], *reinterpret_cast<const float4*>(rel + 4 * j));
      p.rel_out[((int64_t)t * p.H + b) * p.extent + i] = sum;
    }
    return;
  }
  const bool is_key = b < p.H + p.KV;
  const int head = b - p.H - (is_key ? 0 : p.KV), columns = p.KV * HD, col = head * HD + tid;
  const uint4* in = is_key ? p.key + t * p.key_stride : p.value + t * p.value_stride;
  const __half* taps = is_key ? p.key_taps : p.value_taps;
  const float* w = is_key ? p.key_w : p.value_w;
  float v = 0.f;
  // 4 columns a load: a thread of 4 moves the window, all four read it before
  const ConvState& conv = is_key ? p.key_conv : p.value_conv;
  const int group = col >> 2, at = col & 3;
  __shared__ float4 window[HD / 4][kTaps];
  if (tid < HD / 4) {
    const int g = head * (HD / 4) + tid;
    const uint2 raw = reinterpret_cast<const uint2*>(in)[g];
    float4 past[kTaps - 1];
    conv.step(t, g, raw, past);
#pragma unroll
    for (int i = 0; i < kTaps - 1; ++i)
      window[tid][i] = past[i];
    window[tid][kTaps - 1] = half4(raw);
  }
  __syncthreads();
  const float4* mine = window[group - head * (HD / 4)];
  const float now = reinterpret_cast<const float*>(mine + kTaps - 1)[at];
  if (taps == nullptr) {
#pragma unroll
    for (int i = 0; i < kTaps; ++i)
      v = fmaf(reinterpret_cast<const float*>(mine + i)[at], w[col * kTaps + i], v);
    v = (v + now) * 0.4472135954999579f;  // (kTaps + 1)^-0.5
  } else {
    taps += t * (is_key ? p.key_taps_stride : p.value_taps_stride) + head * kTaps;
#pragma unroll
    for (int lag = 0; lag < kTaps; ++lag)
      v = fmaf(
          reinterpret_cast<const float*>(mine + kTaps - 1 - lag)[at],
          w[lag * columns + col] + __half2float(taps[lag]),
          v);
    v = (v + now) * (1.f / 3.f);  // (2 kTaps + 1)^-0.5
  }
  const float sum = small_sum<HD>(v * v, parts, tid);
  const int64_t to = (int64_t)t * columns + col;
  if (is_key) {
    p.key_out[to] = __float2half_rn(v * (p.qk_clip / fmaxf(sqrtf(sum), p.qk_clip)));
  } else {
    p.value_out[to] = __float2half_rn(v * rsqrtf(sum / HD + p.value_eps));
  }
}

constexpr int kMaxMatrices = 8, kBatch = 8, kBlockRows = 2 * kBatch;

struct Matrix {
  const uint4* w;  // rows of K numbers
  int64_t stride;  // in 16 bytes
  int rows, input, start, first_block;
};
struct Matrices {
  Matrix m[kMaxMatrices];
  int n;
};

// This thread's 8 columns of input row ``at``: fp16, or fp32 to be normalized with the weights w.
template <int K, bool NORM>
__device__ __forceinline__ void
load_input(const void* x, const float4* w, int64_t at, float eps, float4 (&v)[2], float* parts, int tid) {
  if constexpr (NORM) {
    const float4* from = static_cast<const float4*>(x) + at * (K / 4) + 2 * tid;
    v[0] = __ldcg(from);
    v[1] = __ldcg(from + 1);
    float sum = dot(v[0], v[0]) + dot(v[1], v[1]);
    sum = small_sum<K / 8>(sum, parts, tid);
    const float unit = rsqrtf(fmaf(sum, 1.f / K, eps));
#pragma unroll
    for (int i = 0; i < 2; ++i)
      v[i] = fma4(unit, mul4(v[i], __ldcg(w + 2 * tid + i)), zero4());
    __syncthreads();  // parts are used again
  } else {
    const uint4 raw = __ldcg(static_cast<const uint4*>(x) + at * (K / 8) + tid);
    v[0] = half4(make_uint2(raw.x, raw.y));
    v[1] = half4(make_uint2(raw.z, raw.w));
  }
}

// y [T, rows of all matrices] = W x: a thread keeps its columns of x in registers and takes kBatch rows at a time.
// MT tokens a block, grid (blocks of kBlockRows rows, T / MT).
template <int K, int MT, bool NORM>
__global__ void __launch_bounds__(K / 8) dense_kernel(
    const Matrices list,
    const void* __restrict__ x,       // [T, C, K]
    const float4* __restrict__ norm,  // [C or 1, K]
    __half* __restrict__ y,
    int C,
    int norms,
    int64_t y_stride,
    float eps) {
  static_assert(K % 256 == 0 && MT * kBatch <= 32);
  constexpr int kWarps = K / 256;
  __shared__ float parts[MT * kBatch][kWarps];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int k = 0;
  while (k + 1 < list.n && (int)blockIdx.x >= list.m[k + 1].first_block)
    ++k;
  const Matrix m = list.m[k];
  const int row0 = (blockIdx.x - m.first_block) * kBlockRows;
  const uint4* w = m.w + row0 * m.stride + tid;
  uint4 ahead[kBatch];
#pragma unroll
  for (int r = 0; r < kBatch; ++r)
    if (row0 + r < m.rows) ahead[r] = __ldcg(w + r * m.stride);
  const int t0 = blockIdx.y * MT;
  float4 in[MT][2];
#pragma unroll
  for (int t = 0; t < MT; ++t)
    load_input<K, NORM>(
        x, norm + (norms > 1 ? m.input : 0) * (K / 4), (int64_t)(t0 + t) * C + m.input, eps, in[t], parts[0], tid);
#pragma unroll 1
  for (int base = 0; base < kBlockRows; base += kBatch) {
    if (row0 + base >= m.rows) break;
    float sums[MT][kBatch];
#pragma unroll
    for (int r = 0; r < kBatch; ++r) {
      const float4 a = half4(make_uint2(ahead[r].x, ahead[r].y)), b = half4(make_uint2(ahead[r].z, ahead[r].w));
#pragma unroll
      for (int t = 0; t < MT; ++t)
        sums[t][r] = dot(a, in[t][0]) + dot(b, in[t][1]);
    }
#pragma unroll
    for (int r = 0; r < kBatch; ++r)
      if (base == 0 && row0 + kBatch + r < m.rows) ahead[r] = __ldcg(w + (kBatch + r) * m.stride);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int r = 0; r < kBatch; ++r)
          sums[t][r] += __shfl_xor_sync(0xffffffffu, sums[t][r], o);
    if (lane == 0)
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int r = 0; r < kBatch; ++r)
          parts[t * kBatch + r][warp] = sums[t][r];
    __syncthreads();
    if (tid < MT * kBatch) {
      const int row = row0 + base + tid % kBatch;
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < kWarps; ++i)
        sum += parts[tid][i];
      if (row < m.rows) y[(t0 + tid / kBatch) * y_stride + m.start + row] = __float2half_rn(sum);
    }
    __syncthreads();
  }
}

// logits [T, E] = gate (fp32) x, 4 rows a block; an fp32 x is normalized and also returned in fp16.
template <int K, bool NORM>
__global__ void __launch_bounds__(K / 8) router_kernel(
    const void* __restrict__ x,
    const float4* __restrict__ norm,
    const float4* __restrict__ gate,
    float* __restrict__ logits,
    uint4* __restrict__ x_out,
    int E,
    float eps) {
  constexpr int kRows = 4, kWarps = K / 256;
  __shared__ float parts[kRows][kWarps];
  const int tid = threadIdx.x, t = blockIdx.y, row0 = blockIdx.x * kRows;
  float4 w[kRows][2], in[1][2];
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int i = 0; i < 2; ++i)
      w[r][i] = __ldcg(gate + (int64_t)(row0 + r) * (K / 4) + 2 * tid + i);
  load_input<K, NORM>(x, norm, t, eps, in[0], parts[0], tid);
  if (NORM && blockIdx.x == 0) {
    const uint2 a = to_half4(in[0][0]), b = to_half4(in[0][1]);
    x_out[(int64_t)t * (K / 8) + tid] = make_uint4(a.x, a.y, b.x, b.y);
  }
  float sums[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r)
    sums[r] = dot(w[r][0], in[0][0]) + dot(w[r][1], in[0][1]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      sums[r] += __shfl_xor_sync(0xffffffffu, sums[r], o);
  if ((tid & 31) == 0)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      parts[r][tid >> 5] = sums[r];
  __syncthreads();
  if (tid < kRows) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i)
      sum += parts[tid][i];
    logits[(int64_t)t * E + row0 + tid] = sum;
  }
}

template <typename P>
P* at(const tvm::ffi::Optional<tvm::ffi::TensorView>& t) {
  return t.has_value() ? static_cast<P*>(t.value().data_ptr()) : nullptr;
}

using OptionalTensor = tvm::ffi::Optional<tvm::ffi::TensorView>;

// TensorMatcher has no name for torch.bool.
inline const uint8_t* mask(host::SymbolicDevice& device, host::SymbolicSize& T, const tvm::ffi::TensorView& t) {
  using namespace host;
  CHECK_HOST(t.dtype().code == kDLBool && t.dtype().bits == 8) << "inkling2_step: masks must be bool";
  TensorMatcher({T}).with_device(device).verify(t);
  return static_cast<const uint8_t*>(t.data_ptr());
}

inline ConvState conv_state(
    host::SymbolicDevice& device,
    host::SymbolicSize& T,
    int64_t columns,
    const tvm::ffi::TensorView& cache,
    const tvm::ffi::TensorView& slots,
    const tvm::ffi::TensorView& live,
    const OptionalTensor& track,
    const OptionalTensor& track_slots) {
  using namespace host;
  TensorMatcher({-1, kTaps - 1, columns})
      .with_strides({-1, -1, 1})
      .with_dtype<fp16_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(cache);
  CHECK_HOST(cache.stride(0) % 4 == 0 && cache.stride(1) % 4 == 0) << "inkling2_step: conv state strides";
  TensorMatcher({T}).with_dtype<int64_t>().with_device(device).verify(slots);
  const uint8_t* live_rows = mask(device, T, live);
  const uint8_t* tracked = nullptr;
  CHECK_HOST(track.has_value() == track_slots.has_value()) << "inkling2_step: track mask without slots";
  if (track.has_value()) {
    tracked = mask(device, T, track.value());
    TensorMatcher({T}).with_dtype<int64_t>().with_device(device).verify(track_slots.value());
  }
  return {
      static_cast<uint2*>(cache.data_ptr()),
      cache.stride(0) / 4,
      cache.stride(1) / 4,
      static_cast<const int64_t*>(slots.data_ptr()),
      live_rows,
      tracked,
      at<const int64_t>(track_slots)};
}

}  // namespace inkling2_step

/// The next inputs of a layer. x [T, D]; delta [T, D] fp16 goes through the convolution (taps, cache) and becomes
/// x_new with x added if add. states [T, 5, D]: rows below n are read, row n written. Without a loop, out
/// [T, max(Q, 1), D] fp16 gets the normalized mixes, if norm is given. In a loop, inputs [T, C, D] gets the mixes
/// after their controllers. controllers: int64 [3, C] on the CPU, the addresses of the fp16 matrices down [64, 2 D],
/// gain and forget [D, 64], which the caller checked and keeps alive.
template <int D>
void inkling2_mix_run(
    tvm::ffi::TensorView x,
    inkling2_step::OptionalTensor delta,
    inkling2_step::OptionalTensor taps,
    inkling2_step::OptionalTensor cache,
    inkling2_step::OptionalTensor slots,
    inkling2_step::OptionalTensor live,
    inkling2_step::OptionalTensor track,
    inkling2_step::OptionalTensor track_slots,
    inkling2_step::OptionalTensor x_new,
    bool add,
    tvm::ffi::TensorView states,
    int64_t n,
    inkling2_step::OptionalTensor queries,
    inkling2_step::OptionalTensor norm,
    inkling2_step::OptionalTensor out,
    inkling2_step::OptionalTensor bank,
    inkling2_step::OptionalTensor message_queries,
    inkling2_step::OptionalTensor messages,
    inkling2_step::OptionalTensor controllers,
    inkling2_step::OptionalTensor inputs,
    tvm::ffi::TensorView meeting,
    double mix_eps,
    double norm_eps) {
  using namespace host;
  using namespace inkling2_step;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, Q = SymbolicSize{"queries"}, C = SymbolicSize{"controllers"};
  const auto check = [&](const tvm::ffi::TensorView& t, std::initializer_list<details::SizeRef> shape, bool half) {
    if (half) {
      TensorMatcher(shape).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(t);
    } else {
      TensorMatcher(shape).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(t);
    }
  };
  TensorMatcher({T, D}).with_dtype<fp32_t>().with_device<kDLGPU>(device).ensure_alignment(16).verify(x);
  check(states, {T, kMaxStates, D}, false);
  CHECK_HOST(n >= 0 && n < kMaxStates) << "inkling2_mix: " << n << " states";
  MixParams p{};
  p.x = static_cast<const float4*>(x.data_ptr());
  if (delta.has_value()) {
    check(delta.value(), {T, D}, true);
    check(taps.value(), {D, kTaps}, false);
    check(x_new.value(), {T, D}, false);
    p.conv = conv_state(device, T, D, cache.value(), slots.value(), live.value(), track, track_slots);
  }
  p.delta = at<const uint2>(delta);
  p.taps = at<const float4>(taps);
  p.x_new = at<float4>(x_new);
  p.add = add;
  p.states = static_cast<float4*>(states.data_ptr());
  if (queries.has_value()) {
    check(queries.value(), {Q, D}, false);
    p.Q = static_cast<int>(Q.unwrap());
    CHECK_HOST(p.Q <= kMaxQueries) << "inkling2_mix: " << p.Q << " queries";
  }
  p.queries = at<const float4>(queries);
  p.mix_eps = static_cast<float>(mix_eps);
  p.norm_eps = static_cast<float>(norm_eps);
  const bool loop = inputs.has_value();
  const int rows = std::max(p.Q, 1);
  if (loop) {
    check(inputs.value(), {T, C, D}, false);
    check(messages.value(), {T, kInputs, D}, false);
    TensorMatcher({3, C}).with_dtype<int64_t>().with_device<kDLCPU>().verify(controllers.value());
    CHECK_HOST(C.unwrap() == 1 || C.unwrap() == kMaxQueries) << "inkling2_mix: " << C.unwrap() << " controllers";
    const auto* table = static_cast<const int64_t*>(controllers.value().data_ptr());
    for (int c = 0; c < C.unwrap(); ++c) {
      p.down[c] = reinterpret_cast<const uint4*>(table[c]);
      p.gain[c] = reinterpret_cast<const uint4*>(table[C.unwrap() + c]);
      p.forget[c] = reinterpret_cast<const uint4*>(table[2 * C.unwrap() + c]);
    }
    if (bank.has_value()) {
      check(bank.value(), {T, kBank, D}, false);
      check(message_queries.value(), {kInputs, D}, false);
    }
    p.inputs = at<float>(inputs);
    p.messages = at<float4>(messages);
    p.bank = at<const float4>(bank);
    p.message_queries = at<const float4>(message_queries);
  } else if (norm.has_value()) {
    check(norm.value(), {rows, D}, false);
    check(out.value(), {T, rows, D}, true);
    p.norm = at<const float4>(norm);
    p.out = at<uint2>(out);
  }
  const auto tokens = static_cast<uint32_t>(T.unwrap());
  if (tokens == 0) return;
  auto most = SymbolicSize{"most tokens"};
  TensorMatcher({most, meeting_size<D>()}).with_dtype<int64_t>().with_device(device).verify(meeting);
  CHECK_HOST(tokens <= most.unwrap()) << "inkling2_mix: " << tokens << " tokens at once";
  p.meeting = static_cast<uint64_t*>(meeting.data_ptr());
  // The blocks of a few tokens at a time, which certainly fit on the card together
  constexpr uint32_t kAtOnce = 4;
  const auto run = [&]<int N>() {
    for (uint32_t first = 0; first < tokens; first += kAtOnce) {
      p.first = static_cast<int>(first);
      const uint32_t some = std::min(kAtOnce, tokens - first);
      if (!loop) {
        LaunchKernel(dim3(D / 4 / kMixThreads, some), kMixThreads, device.unwrap())(mix_kernel<D, N>, p);
      } else if (C.unwrap() == 1) {
        LaunchKernel(dim3(D / 128, some), kLoopThreads, device.unwrap())(loop_kernel<D, N, 1>, p);
      } else {
        LaunchKernel(dim3(D / 128, some), kLoopThreads, device.unwrap())(loop_kernel<D, N, kMaxQueries>, p);
      }
    }
  };
  static_assert(kMaxStates == 5);
  if (n == 0) run.template operator()<0>();
  if (n == 1) run.template operator()<1>();
  if (n == 2) run.template operator()<2>();
  if (n == 3) run.template operator()<3>();
  if (n == 4) run.template operator()<4>();
}

/// From the projections of a token to what attention reads: the convolutions of keys and values, the clips, the
/// values' norm, and every head's position biases.
template <int HD, int RD>
void inkling2_heads_run(
    tvm::ffi::TensorView query,
    tvm::ffi::TensorView rel,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView value,
    inkling2_step::OptionalTensor key_taps,
    inkling2_step::OptionalTensor value_taps,
    tvm::ffi::TensorView key_w,
    tvm::ffi::TensorView value_w,
    tvm::ffi::TensorView key_cache,
    tvm::ffi::TensorView value_cache,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView live,
    inkling2_step::OptionalTensor track,
    inkling2_step::OptionalTensor track_slots,
    tvm::ffi::TensorView query_scale,
    tvm::ffi::TensorView rel_scale,
    tvm::ffi::TensorView rel_table,
    inkling2_step::OptionalTensor tau,
    tvm::ffi::TensorView query_out,
    tvm::ffi::TensorView key_out,
    tvm::ffi::TensorView value_out,
    tvm::ffi::TensorView rel_out,
    double qk_clip,
    double rel_clip,
    double value_eps) {
  using namespace host;
  using namespace inkling2_step;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, H = SymbolicSize{"heads"}, E = SymbolicSize{"extent"};
  TensorMatcher({H, HD}).with_dtype<fp32_t>().with_device<kDLGPU>(device).verify(query_scale);
  TensorMatcher({H, RD}).with_dtype<fp32_t>().with_device(device).verify(rel_scale);
  TensorMatcher({E, RD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(rel_table);
  const int64_t h = H.unwrap(), columns = key.size(1), kv = columns / HD;
  CHECK_HOST(columns % HD == 0) << "inkling2_heads: key columns";
  const auto input = [&](const tvm::ffi::TensorView& t, int64_t size) {
    TensorMatcher({T, size}).with_strides({-1, 1}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(
        t);
    CHECK_HOST(t.stride(0) % 8 == 0) << "inkling2_heads: input stride";
    return static_cast<const uint4*>(t.data_ptr());
  };
  HeadParams p{};
  p.query = input(query, h * HD);
  p.rel = input(rel, h * RD);
  p.key = input(key, columns);
  p.value = input(value, columns);
  p.query_stride = query.stride(0) / 8;
  p.rel_stride = rel.stride(0) / 8;
  p.key_stride = key.stride(0) / 8;
  p.value_stride = value.stride(0) / 8;
  CHECK_HOST(key_taps.has_value() == value_taps.has_value()) << "inkling2_heads: taps of one stream";
  if (key_taps.has_value()) {
    TensorMatcher({T, kv * kTaps})
        .with_strides({-1, 1})
        .with_dtype<fp16_t>()
        .with_device(device)
        .verify(key_taps.value())
        .verify(value_taps.value());
    p.key_taps_stride = key_taps.value().stride(0);
    p.value_taps_stride = value_taps.value().stride(0);
    TensorMatcher({kTaps, columns}).with_dtype<fp32_t>().with_device(device).verify(key_w).verify(value_w);
  } else {
    TensorMatcher({columns, kTaps}).with_dtype<fp32_t>().with_device(device).verify(key_w).verify(value_w);
  }
  p.key_taps = at<const __half>(key_taps);
  p.value_taps = at<const __half>(value_taps);
  p.key_w = static_cast<const float*>(key_w.data_ptr());
  p.value_w = static_cast<const float*>(value_w.data_ptr());
  p.key_conv = conv_state(device, T, columns, key_cache, slots, live, track, track_slots);
  p.value_conv = conv_state(device, T, columns, value_cache, slots, live, track, track_slots);
  if (tau.has_value()) TensorMatcher({T}).with_dtype<fp32_t>().with_device(device).verify(tau.value());
  TensorMatcher({T, h * HD}).with_dtype<fp16_t>().with_device(device).verify(query_out);
  TensorMatcher({T, columns}).with_dtype<fp16_t>().with_device(device).verify(key_out).verify(value_out);
  TensorMatcher({T, H, E}).with_dtype<fp32_t>().with_device(device).verify(rel_out);
  p.query_scale = static_cast<const float*>(query_scale.data_ptr());
  p.rel_scale = static_cast<const float*>(rel_scale.data_ptr());
  p.rel_table = static_cast<const float*>(rel_table.data_ptr());
  p.tau = at<const float>(tau);
  p.query_out = static_cast<__half*>(query_out.data_ptr());
  p.key_out = static_cast<__half*>(key_out.data_ptr());
  p.value_out = static_cast<__half*>(value_out.data_ptr());
  p.rel_out = static_cast<float*>(rel_out.data_ptr());
  p.H = static_cast<int>(h);
  p.KV = static_cast<int>(kv);
  p.extent = static_cast<int>(E.unwrap());
  p.qk_clip = static_cast<float>(qk_clip);
  p.rel_clip = static_cast<float>(rel_clip);
  p.value_eps = static_cast<float>(value_eps);
  const auto tokens = static_cast<uint32_t>(T.unwrap());
  if (tokens == 0) return;
  LaunchKernel(dim3(static_cast<uint32_t>(h + 2 * kv), tokens), HD, device.unwrap())(head_kernel<HD, RD>, p);
}

/// y [T, N] fp16: every matrix of the table times its row of x [T, C, K]. x is fp16, or fp32 and normalized with
/// norm [C or 1, K]. table: int64 on the CPU, {address, 16-byte words from row to row, rows, row of x} a matrix; the
/// caller checked the fp16 matrices and keeps them alive.
template <int K>
void inkling2_dense_run(
    tvm::ffi::TensorView x,
    inkling2_step::OptionalTensor norm,
    tvm::ffi::TensorView table,
    tvm::ffi::TensorView y,
    double eps) {
  using namespace host;
  using namespace inkling2_step;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, C = SymbolicSize{"inputs"}, N = SymbolicSize{"outputs"},
       S = SymbolicSize{"matrices"};
  auto W = SymbolicSize{"norms"};
  TensorMatcher({T, N}).with_strides({-1, 1}).with_dtype<fp16_t>().with_device<kDLGPU>(device).verify(y);
  if (norm.has_value()) {
    TensorMatcher({T, C, K}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({W, K}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(norm.value());
    CHECK_HOST(W.unwrap() == 1 || W.unwrap() == C.unwrap()) << "inkling2_dense: norm weights";
  } else {
    TensorMatcher({T, C, K}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(x);
  }
  TensorMatcher({S, 4}).with_dtype<int64_t>().with_device<kDLCPU>().verify(table);
  Matrices list{};
  list.n = static_cast<int>(S.unwrap());
  CHECK_HOST(list.n >= 1 && list.n <= kMaxMatrices) << "inkling2_dense: " << list.n << " matrices";
  const auto* row = static_cast<const int64_t*>(table.data_ptr());
  int start = 0, blocks = 0;
  for (int i = 0; i < list.n; ++i, row += 4) {
    const int rows = static_cast<int>(row[2]), input = static_cast<int>(row[3]);
    CHECK_HOST(input >= 0 && input < C.unwrap()) << "inkling2_dense: input " << input;
    list.m[i] = {reinterpret_cast<const uint4*>(row[0]), row[1], rows, input, start, blocks};
    start += rows;
    blocks += (rows + kBlockRows - 1) / kBlockRows;
  }
  CHECK_HOST(start == N.unwrap()) << "inkling2_dense: " << start << " rows";
  const int tokens = static_cast<int>(T.unwrap()), c = static_cast<int>(C.unwrap());
  if (tokens == 0) return;
  const int norms = norm.has_value() ? static_cast<int>(W.unwrap()) : 0;
  const auto run = [&]<int MT, bool NORM>() {
    LaunchKernel(dim3(blocks, tokens / MT), K / 8, device.unwrap())(
        dense_kernel<K, MT, NORM>,
        list,
        static_cast<const void*>(x.data_ptr()),
        at<const float4>(norm),
        static_cast<__half*>(y.data_ptr()),
        c,
        norms,
        y.stride(0),
        static_cast<float>(eps));
  };
  const auto pick = [&]<int MT>() {
    if (norms) {
      run.template operator()<MT, true>();
    } else {
      run.template operator()<MT, false>();
    }
  };
  if (tokens % 4 == 0) {
    pick.template operator()<4>();
  } else if (tokens % 2 == 0) {
    pick.template operator()<2>();
  } else {
    pick.template operator()<1>();
  }
}

/// logits [T, E] = x @ gate^T. x [T, K] is fp16, or fp32 and normalized with norm [K]; x_out gets that in fp16.
template <int K>
void inkling2_router_run(
    tvm::ffi::TensorView x,
    inkling2_step::OptionalTensor norm,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView logits,
    inkling2_step::OptionalTensor x_out,
    double eps) {
  using namespace host;
  using namespace inkling2_step;
  auto device = SymbolicDevice{};
  auto T = SymbolicSize{"tokens"}, E = SymbolicSize{"experts"};
  TensorMatcher({E, K}).with_dtype<fp32_t>().with_device<kDLGPU>(device).ensure_alignment(16).verify(gate);
  TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device).verify(logits);
  if (norm.has_value()) {
    TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({K}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(norm.value());
    TensorMatcher({T, K}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(x_out.value());
  } else {
    TensorMatcher({T, K}).with_dtype<fp16_t>().with_device(device).ensure_alignment(16).verify(x);
  }
  const auto tokens = static_cast<uint32_t>(T.unwrap()), experts = static_cast<uint32_t>(E.unwrap());
  CHECK_HOST(experts % 4 == 0) << "inkling2_router: " << experts << " experts";
  if (tokens == 0) return;
  LaunchKernel launch(dim3(experts / 4, tokens), K / 8, device.unwrap());
  const auto* in = static_cast<const void*>(x.data_ptr());
  const auto* g = static_cast<const float4*>(gate.data_ptr());
  auto* out = static_cast<float*>(logits.data_ptr());
  if (norm.has_value()) {
    launch(router_kernel<K, true>, in, at<const float4>(norm), g, out, at<uint4>(x_out), (int)experts, (float)eps);
  } else {
    launch(router_kernel<K, false>, in, at<const float4>(norm), g, out, at<uint4>(x_out), (int)experts, (float)eps);
  }
}

}  // namespace sglang
