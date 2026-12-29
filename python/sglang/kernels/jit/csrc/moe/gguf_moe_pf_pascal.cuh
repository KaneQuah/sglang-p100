// Launcher of the gated (SiLU) routed experts of a prompt chunk: gguf_moe_pf_tiles.cuh with every
// supported pair of weight types.
#pragma once

#include "gguf_moe_pf_tiles.cuh"

namespace sglang {
namespace gguf_moe_pf {

template <int TY, int MODE, typename AT>
inline void launch_gemm(int BT, bool h16, dim3 grid, cudaStream_t st, const AT* A, int lda, const uint8_t* W, long eb, int rb,
                        const int32_t* list, const int4* tiles, const int32_t* nt, const float* wts, float* out, int ldo,
                        int K, int I, int topk) {
#define GK(B, H) gemm_kernel<TY, MODE, B, AT, H><<<grid, kThreads, 0, st>>>(A, lda, W, eb, rb, list, tiles, nt, wts, out, ldo, K, I, topk)
  if (BT == 64) { if (h16) GK(64, true); else GK(64, false); }
  else { if (h16) GK(32, true); else GK(32, false); }
#undef GK
}

}  // namespace gguf_moe_pf

// x [T, K] fp16; w1 [E, 2I, b1] u8 (Q4_K / Q5_K); w2 [E, N, b2] u8 (Q4_K / Q5_K / Q6R);
// ids [T, topk] i32 (local expert or -1); wts [T, topk] f32;
// scratch: list [S] i32, pos [S] i32, tiles [maxT, 4] i32, ntiles [1] i32, h [S, I] f32, y [S, N] f32;
// out [T, N] fp16. bt: 32 or 64 tokens a tile.
inline void gguf_moe_pf_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView wts,
    tvm::ffi::TensorView list,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView ntiles,
    tvm::ffi::TensorView h,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView out,
    int64_t type1,
    int64_t type2,
    int64_t bt,
    int64_t f16) {
  using namespace host;
  using namespace gguf_moe_pf;
  const bool h16 = f16 != 0;
  auto device = SymbolicDevice{};
  auto T_s = SymbolicSize{"T"}, K_s = SymbolicSize{"K"}, E_s = SymbolicSize{"E"};
  auto R1_s = SymbolicSize{"2I"}, B1_s = SymbolicSize{"b1"}, N_s = SymbolicSize{"N"}, B2_s = SymbolicSize{"b2"};
  auto TK_s = SymbolicSize{"topk"}, S_s = SymbolicSize{"S"}, I_s = SymbolicSize{"I"}, MT_s = SymbolicSize{"maxT"};
  TensorMatcher({T_s, K_s}).with_dtype<fp16_t>().template with_device<kDLGPU>(device).verify(x);
  TensorMatcher({E_s, R1_s, B1_s}).with_dtype<uint8_t>().with_device(device).verify(w1);
  TensorMatcher({E_s, N_s, B2_s}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({T_s, TK_s}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({T_s, TK_s}).with_dtype<float>().with_device(device).verify(wts);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(list);
  TensorMatcher({S_s}).with_dtype<int32_t>().with_device(device).verify(pos);
  TensorMatcher({MT_s, 4}).with_dtype<int32_t>().with_device(device).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ntiles);
  TensorMatcher({S_s, I_s}).with_dtype<float>().with_device(device).verify(h);
  TensorMatcher({S_s, N_s}).with_dtype<float>().with_device(device).verify(y);
  TensorMatcher({T_s, N_s}).with_dtype<fp16_t>().with_device(device).verify(out);
  const int T = (int)T_s.unwrap(), K = (int)K_s.unwrap(), topk = (int)TK_s.unwrap(), E = (int)E_s.unwrap();
  const int I = (int)I_s.unwrap(), N = (int)N_s.unwrap(), S = (int)S_s.unwrap(), BT = (int)bt;
  CHECK_HOST(S == T * topk && R1_s.unwrap() == 2 * I) << "gguf_moe_pf: shapes";
  // Q8_0, IQ4_NL and Q2_0 down rows may end inside a super-block, after a whole block of theirs
  const int i_block = type2 == 8 || type2 == 20 ? 32 : type2 == 42 ? 64 : 256;
  CHECK_HOST(K % 256 == 0 && I % i_block == 0 && N % BN == 0) << "gguf_moe_pf: K, I, N % 256";
  CHECK_HOST(BT == 32 || BT == 64) << "gguf_moe_pf: bt 32 or 64";
  CHECK_HOST(MT_s.unwrap() >= (S + BT - 1) / BT + E) << "gguf_moe_pf: tiles scratch too small";
  auto bytes = [](int64_t ty) -> int64_t {
    switch (ty) {
      case 12: return 144; case 13: return 176; case 14: return 210;
#define SB(T) case T: return gguf_iq::sb_bytes<T>();
      SB(8) SB(20) SB(16) SB(17) SB(18) SB(19) SB(21) SB(121) SB(22) SB(23) SB(29) SB(42)
#undef SB
      default: return 0;
    }
  };
  // Q6R (114): 210 bytes a super-block, row rounded up to 16 (432 for I = 512, 224 for I = 256)
  const int64_t b2 = type2 == 114 ? (210 * (I / 256) + 15) / 16 * 16 : I / 32 * bytes(type2) / 8;
  CHECK_HOST(bytes(type1) && type1 != 42 && b2) << "gguf_moe_pf: unsupported expert type";
  CHECK_HOST(B1_s.unwrap() == K / 256 * bytes(type1) && B2_s.unwrap() == b2 && (type2 != 114 || I == 512 || I == 256))
      << "gguf_moe_pf: packed row size";
  if (T == 0) return;
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const auto* W1 = static_cast<const uint8_t*>(w1.data_ptr());
  const auto* W2 = static_cast<const uint8_t*>(w2.data_ptr());
  const auto* ID = static_cast<const int32_t*>(ids.data_ptr());
  const auto* WT = static_cast<const float*>(wts.data_ptr());
  auto* L = static_cast<int32_t*>(list.data_ptr());
  auto* P = static_cast<int32_t*>(pos.data_ptr());
  auto* TL = static_cast<int4*>(tiles.data_ptr());
  auto* NT = static_cast<int32_t*>(ntiles.data_ptr());
  auto* H = static_cast<float*>(h.data_ptr());
  auto* Y = static_cast<float*>(y.data_ptr());
  auto* O = static_cast<__half*>(out.data_ptr());
  const int rb1 = (int)B1_s.unwrap(), rb2 = (int)B2_s.unwrap();
  const long eb1 = (long)R1_s.unwrap() * rb1, eb2 = (long)N * rb2;
  prep_kernel<<<1, 1024, 3 * E * sizeof(int), st>>>(ID, S, E, BT, L, P, TL, NT);
  const int maxT = (S + BT - 1) / BT + E;
  const dim3 g1(maxT, (I + 127) / 128), g2(maxT, N / BN);
  switch (type1) {
#define G1(T) case T: launch_gemm<T, 0, __half>(BT, h16, g1, st, X, K, W1, eb1, rb1, L, TL, NT, WT, H, I, K, I, topk); break;
    G1(12) G1(13) G1(14) G1(8) G1(20) G1(16) G1(17) G1(18) G1(19) G1(21) G1(121) G1(22) G1(23) G1(29)
#undef G1
  }
  switch (type2) {
#define G2(T) case T: launch_gemm<T, 1, float>(BT, h16, g2, st, H, I, W2, eb2, rb2, L, TL, NT, WT, Y, N, I, I, topk); break;
    G2(12) G2(13) G2(114) G2(8) G2(20) G2(16) G2(17) G2(18) G2(19) G2(21) G2(121) G2(22) G2(23) G2(29) G2(42)
#undef G2
  }
  sum_kernel<<<T, 256, 0, st>>>(Y, P, O, N, topk);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
