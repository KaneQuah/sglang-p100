// Launcher of ungated squared-ReLU routed experts (NemoChonk) of a prompt chunk, for one pair of
// weight types: gguf_moe_pf_tiles.cuh with fp16 products and fp16 values between the launches.
#pragma once

#include "gguf_moe_pf_tiles.cuh"

namespace sglang {

/// Ungated squared-ReLU experts of a prompt chunk, grouped by expert: x [T, K] fp16; w1 [E, I, b1],
/// w2 [E, N, b2] u8; ids [T, topk] i32 (local expert or -1); wts [T, topk] f32; scratch: ints
/// [2 S + 1] i32, tiles [max tiles, 4] i32, h [S, I] and y [S, N] fp16; out [T, N] fp16.
template <int UP, int DOWN, int BT>
inline void gguf_moe_pf_relu2_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView ints,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView out,
    double clamp) {
  using namespace host;
  using namespace gguf_moe_pf;
  static_assert((gguf_iq::is_lane8<UP>() || UP == 12) && (gguf_iq::is_lane8<DOWN>() || DOWN == 12));
  // squares reach clamp^2, and 16 products of them are added in fp16
  constexpr float kHidden = 1.f / 16;
  auto device = SymbolicDevice{};
  auto T_ = SymbolicSize{"T"}, K_ = SymbolicSize{"K"}, E_ = SymbolicSize{"E"}, I_ = SymbolicSize{"I"},
       N_ = SymbolicSize{"N"};
  auto TK_ = SymbolicSize{"topk"}, S_ = SymbolicSize{"S"};
  TensorMatcher({T_, K_})  //
      .with_dtype<fp16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(8)
      .verify(x);
  const int64_t b1 = K_.unwrap() / 256 * gguf_iq::sb_bytes<UP>();
  TensorMatcher({E_, I_, b1})  //
      .with_dtype<uint8_t>()
      .with_device<kDLGPU>(device)
      .verify(w1);
  const int64_t b2 = I_.unwrap() / 256 * gguf_iq::sb_bytes<DOWN>();
  TensorMatcher({E_, N_, b2})  //
      .with_dtype<uint8_t>()
      .with_device<kDLGPU>(device)
      .verify(w2);
  TensorMatcher({T_, TK_})  //
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device)
      .verify(ids);
  TensorMatcher({T_, TK_})  //
      .with_dtype<float>()
      .with_device<kDLGPU>(device)
      .verify(wts);
  TensorMatcher({S_, I_})  //
      .with_dtype<fp16_t>()
      .with_device<kDLGPU>(device)
      .verify(h);
  TensorMatcher({S_, N_})  //
      .with_dtype<fp16_t>()
      .with_device<kDLGPU>(device)
      .verify(y);
  TensorMatcher({T_, N_})  //
      .with_dtype<fp16_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(8)
      .verify(out);
  const int T = (int)T_.unwrap(), K = (int)K_.unwrap(), E = (int)E_.unwrap(), I = (int)I_.unwrap(),
            N = (int)N_.unwrap();
  const int topk = (int)TK_.unwrap(), S = (int)S_.unwrap(), max_tiles = (S + BT - 1) / BT + E;
  TensorMatcher({2 * S_.unwrap() + 1})  //
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device)
      .verify(ints);
  TensorMatcher({(int64_t)max_tiles, 4})  //
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device)
      .ensure_alignment(16)
      .verify(tiles);
  CHECK_HOST(S == T * topk && K % 256 == 0 && I % 256 == 0 && N % 256 == 0 && clamp > 0) << "gguf_moe_pf_relu2: shapes";
  CHECK_HOST(E <= 4096) << "gguf_moe_pf_relu2: the counters of " << E << " experts exceed shared memory";
  if (T == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  auto* L = static_cast<int32_t*>(ints.data_ptr());
  auto* P = L + S;
  auto* NT = L + 2 * S;
  auto* TL = static_cast<int4*>(tiles.data_ptr());
  auto* H = static_cast<__half*>(h.data_ptr());
  auto* Y = static_cast<__half*>(y.data_ptr());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W1 = static_cast<const uint8_t*>(w1.data_ptr());
  const auto* W2 = static_cast<const uint8_t*>(w2.data_ptr());
  const auto* WT = static_cast<const float*>(wts.data_ptr());
  prep_kernel<<<1, 1024, 3 * E * sizeof(int), st>>>(
      static_cast<const int32_t*>(ids.data_ptr()), S, E, BT, L, P, TL, NT);
  gemm_kernel<UP, 2, BT, __half, true, __half><<<dim3(max_tiles, I / BN), kThreads, 0, st>>>(
      X, K, W1, (long)I * b1, (int)b1, L, TL, NT, WT, H, I, K, I, topk, kHidden, (float)clamp);
  gemm_kernel<DOWN, 1, BT, __half, true, __half><<<dim3(max_tiles, N / BN), kThreads, 0, st>>>(
      H, I, W2, (long)N * b2, (int)b2, L, TL, NT, WT, Y, N, I, I, topk, 1.f / kHidden, 0.f);
  sum_kernel<<<T, 256, 0, st>>>(Y, P, static_cast<__half*>(out.data_ptr()), N, topk);
  CHECK_CUDA(cudaGetLastError()) << "gguf_moe_pf_relu2";
}

}  // namespace sglang
