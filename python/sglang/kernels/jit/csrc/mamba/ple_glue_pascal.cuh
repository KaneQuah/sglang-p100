#pragma once

// Bookkeeping of Qwen4's n-gram embedding state around a verify step, one launch each instead of ~20
// (srt/pascal/ple_step.py): prep = the token layout, the n-gram windows and every token's saved context;
// commit = the accepted token's conv window and context into the request's slot (and the tracked one).

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace ple_glue_pascal {

struct Ints {  // an int32 or int64 array
  const void* p;
  bool wide;
  __device__ __forceinline__ int64_t operator[](int64_t i) const {
    return wide ? static_cast<const int64_t*>(p)[i] : (int64_t)static_cast<const int32_t*>(p)[i];
  }
};
inline Ints ints(const tvm::ffi::TensorView& t) { return {t.data_ptr(), t.dtype().bits == 64}; }

struct Prep {
  Ints tokens, lens, slots, loc;  // lens.p / loc.p may be null
  const int64_t* hist;            // [slots, 2]
  int64_t *req, *off, *len_out, *slot_out, *ctx /* [R, 2 + W] */, *win /* [T, 3] */, *inter /* [rows, steps, 2] */;
  bool *row_ok, *tok_ok;
  int64_t inter_s0, eos;
  int R, W;
};

__global__ void prep_kernel(const Prep a) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= a.R * a.W) return;
  const int r = k / a.W, t = k % a.W;
  const int64_t len = a.lens.p ? a.lens[r] : a.W;
  int64_t slot = a.slots[r];
  bool ok = len != 0 && slot > 0;
  if (a.loc.p) {
    bool any = false;
    for (int i = 0; i < a.W; ++i) any |= a.loc[(int64_t)r * a.W + i] != 0;
    ok = ok && any;
  }
  if (!ok) slot = 0;
  auto token = [&](int i) -> int64_t {  // column i of [2 saved tokens, this step's]
    if (i < 2) return a.hist[slot * 2 + i];
    return ok && i - 2 < len ? a.tokens[(int64_t)r * a.W + i - 2] : a.eos;
  };
  const bool good = ok && t < len;
  const int64_t w0 = token(t), w1 = token(t + 1), w2 = token(t + 2);
  a.req[k] = r;
  a.off[k] = t;
  a.tok_ok[k] = good;
  a.win[3 * k] = w0;
  a.win[3 * k + 1] = w1;
  a.win[3 * k + 2] = w2;
  a.ctx[(int64_t)r * (2 + a.W) + t + 2] = w2;
  int64_t* s = a.inter + r * a.inter_s0 + t * 2;
  s[0] = good ? w1 : a.eos;
  s[1] = good ? w2 : a.eos;
  if (t == 0) {
    a.len_out[r] = len;
    a.slot_out[r] = slot;
    a.row_ok[r] = ok;
    a.ctx[(int64_t)r * (2 + a.W)] = w0;
    a.ctx[(int64_t)r * (2 + a.W) + 1] = w1;
  }
}

struct Commit {
  Ints dst1, step1, dst2, step2;
  char* state;  // [L, slots, bytes]
  const char* inter;
  int64_t *ctx, *ctx_inter;  // [slots, 2], [rows, steps, 2]
  int64_t layer_s, slot_s, ilayer_s, irow_s, istep_s, ctx_irow_s, bytes;  // bytes
  int n1, slots, rows, steps;
};

__global__ void commit_kernel(const Commit a) {
  const int q = blockIdx.y, r = q < a.n1 ? q : q - a.n1;
  const int64_t step = q < a.n1 ? a.step1[r] : a.step2[r];
  if (step < 0 || step >= a.steps || r >= a.rows) return;
  const int64_t dst = q < a.n1 ? a.dst1[r] : a.dst2[r];
  if (dst < 0 || dst >= a.slots) return;
  const char* s = a.inter + blockIdx.z * a.ilayer_s + r * a.irow_s + step * a.istep_s;
  char* d = a.state + blockIdx.z * a.layer_s + dst * a.slot_s;
  const int64_t n = a.bytes / 16;
  for (int64_t i = (int64_t)blockIdx.x * 1024 + threadIdx.x; i < min(n, ((int64_t)blockIdx.x + 1) * 1024); i += blockDim.x)
    reinterpret_cast<uint4*>(d)[i] = reinterpret_cast<const uint4*>(s)[i];
  if (blockIdx.x == 0 && blockIdx.z == 0 && threadIdx.x < 2)
    a.ctx[dst * 2 + threadIdx.x] = a.ctx_inter[r * a.ctx_irow_s + step * 2 + threadIdx.x];
}

}  // namespace ple_glue_pascal

/// lens, loc: empty tensors = absent
inline void ple_prep_pascal(
    tvm::ffi::TensorView tokens, tvm::ffi::TensorView lens, tvm::ffi::TensorView slots, tvm::ffi::TensorView loc,
    tvm::ffi::TensorView hist, tvm::ffi::TensorView req, tvm::ffi::TensorView off, tvm::ffi::TensorView len_out,
    tvm::ffi::TensorView slot_out, tvm::ffi::TensorView ctx, tvm::ffi::TensorView win, tvm::ffi::TensorView row_ok,
    tvm::ffi::TensorView tok_ok, tvm::ffi::TensorView inter, int64_t inter_s0, int64_t eos, int64_t W) {
  using namespace host;
  using namespace ple_glue_pascal;
  const int T = (int)tokens.numel(), R = T / (int)W;
  CHECK_HOST(T == R * W && slots.numel() >= R && win.numel() == 3 * T && ctx.numel() == R * (2 + W));
  const auto stream = LaunchKernel::resolve_device(tokens.device());
  auto i64 = [](tvm::ffi::TensorView& t) { return static_cast<int64_t*>(t.data_ptr()); };
  Prep a{ints(tokens), ints(lens), ints(slots), ints(loc), i64(hist), i64(req), i64(off), i64(len_out), i64(slot_out),
         i64(ctx), i64(win), i64(inter), static_cast<bool*>(row_ok.data_ptr()), static_cast<bool*>(tok_ok.data_ptr()),
         inter_s0, eos, R, (int)W};
  if (lens.numel() == 0) a.lens.p = nullptr;
  if (loc.numel() == 0) a.loc.p = nullptr;
  prep_kernel<<<(T + 127) / 128, 128, 0, stream>>>(a);
  CHECK_CUDA(cudaGetLastError());
}

/// state [L, slots, C, S], inter [L, rows, steps, C, S], ctx [slots, 2], ctx_inter [rows, steps, 2] int64;
/// dst2 / step2 empty: no tracked slots. Strides of the first dims are read from the tensors.
inline void ple_commit_pascal(
    tvm::ffi::TensorView state, tvm::ffi::TensorView inter, tvm::ffi::TensorView ctx, tvm::ffi::TensorView ctx_inter,
    tvm::ffi::TensorView dst1, tvm::ffi::TensorView step1, tvm::ffi::TensorView dst2, tvm::ffi::TensorView step2) {
  using namespace host;
  using namespace ple_glue_pascal;
  const int64_t e = state.dtype().bits / 8, entry = state.size(2) * state.size(3) * e;
  const int n1 = (int)step1.numel(), n2 = (int)step2.numel();
  CHECK_HOST(entry % 16 == 0 && inter.size(3) * inter.size(4) * e == entry && dst1.numel() == n1 && dst2.numel() == n2);
  const auto stream = LaunchKernel::resolve_device(state.device());
  const int64_t steps = inter.size(2), rows = inter.size(1), slots = state.size(1);
  Commit a{ints(dst1), ints(step1), ints(dst2), ints(step2), static_cast<char*>(state.data_ptr()),
           static_cast<const char*>(inter.data_ptr()), static_cast<int64_t*>(ctx.data_ptr()),
           static_cast<int64_t*>(ctx_inter.data_ptr()), slots * entry, entry, rows * steps * entry, steps * entry, entry,
           steps * 2, entry, n1, (int)slots, (int)rows, (int)steps};
  commit_kernel<<<dim3((unsigned)((entry / 16 + 1023) / 1024), n1 + n2, (unsigned)state.size(0)), 256, 0, stream>>>(a);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
