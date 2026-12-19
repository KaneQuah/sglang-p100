// C entry points over Project Neo's kernels (MIT, Copyright (c) 2026 JahadTK). Device pointers in, one stream, no sync.
#include "ops.h"
#include "matvec.h"
#include "scratch.h"
#include "qtypes.h"
#include "gemm.h"
#include "kvs.h"
#include "q8l.cuh"
#include <algorithm>
#include <cstdio>
#include <cuda_fp16.h>
#include <exception>
namespace solo { extern thread_local bool ls_keep_parts; }
using namespace solo;
static Scratch g_s;
#define TRY(...) try { set_current_scratch(&g_s); __VA_ARGS__; return 0; } catch (const std::exception& e) { fprintf(stderr, "neo_ops: %s\n", e.what()); return -1; }
static DW dw(uint32_t t, int64_t K, int64_t M, int64_t E, const void* d, size_t rb) { DW w; w.type = t; w.K = K; w.M = M; w.E = E; w.d = (const uint8_t*)d; w.row_bytes = rb; return w; }
__global__ void k_glu(const float* __restrict__ g, float* __restrict__ h, int S, int I) {  // silu(gate) * up, 4 rows a block
    for (int r = blockIdx.x * 4; r < min((int)blockIdx.x * 4 + 4, S); ++r)
        for (int i = threadIdx.x; i < I; i += 256) { const float a = g[(long)r * 2 * I + i]; h[(long)r * I + i] = a / (1.f + expf(-a)) * g[(long)r * 2 * I + I + i]; }
}
// x -> fp32; ids < 0 (padded rows) -> expert 0 with weight 0
__global__ void k_moe_in(const __half* __restrict__ x, float* __restrict__ xf, const int* __restrict__ ids, const float* __restrict__ wt, int* __restrict__ ido,
                         float* __restrict__ wo, int T, int K, int NU) {
    const int t = blockIdx.x, i0 = threadIdx.x;
    if (t >= T) return;
    for (int i = i0; i < K / 4; i += 256) {
        const uint2 r = __ldg((const uint2*)(x + (long)t * K) + i); const float2 a = __half22float2(*(const half2*)&r.x), b = __half22float2(*(const half2*)&r.y);
        ((float4*)(xf + (long)t * K))[i] = make_float4(a.x, a.y, b.x, b.y);
    }
    if (i0 < NU) { const int s = t * NU + i0, e = ids[s]; ido[s] = e < 0 ? 0 : e; wo[s] = e < 0 ? 0.f : wt[s]; }
}
__global__ void k_h2f(const __half* __restrict__ x, float* __restrict__ xf, int T, int K) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < K / 4; i += 256) {
        const uint2 r = __ldg((const uint2*)(x + (long)t * K) + i); const float2 a = __half22float2(*(const half2*)&r.x), b = __half22float2(*(const half2*)&r.y);
        ((float4*)(xf + (long)t * K))[i] = make_float4(a.x, a.y, b.x, b.y);
    }
}
__global__ void k_f2h(const float* __restrict__ y, __half* __restrict__ o, int T, int K) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < K / 4; i += 256) {
        const float4 a = __ldg((const float4*)(y + (long)t * K) + i); const half2 p = __floats2half2_rn(a.x, a.y), q = __floats2half2_rn(a.z, a.w);
        ((uint2*)(o + (long)t * K))[i] = make_uint2(*(const unsigned*)&p, *(const unsigned*)&q);
    }
}
// Shared expert + router around the routed experts, Q8_0R rows ([K int8 | K / 32 fp16 scales]), fp16 activations; after Neo's
// k_q8l_shared_gu / k_q8l_shared_down (same lane pattern, the dot is theirs).
__device__ __forceinline__ void q8r_load(const uint8_t* row, int K, int c, int lane, Q8Lw& w) {
    w.q = q8l_ld128(row + 512 * c + 16 * lane); w.d = q8l_ld16(row + K + 2 * (16 * c + (lane >> 1)));
}
__device__ __forceinline__ void h16(const __half* p, float (&v)[16]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 r = __ldg((const uint4*)p + i); const uint32_t u[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(*(const half2*)&u[j]); v[8 * i + 2 * j] = f.x; v[8 * i + 2 * j + 1] = f.y; }
    }
}
__device__ __forceinline__ float wsum(float a) {
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}
// warps: 512 gate/up rows -> h = silu(g) u; the shared gate; NR router rows; one that widens x to fp32
__global__ void __launch_bounds__(128) k_block_in(const uint8_t* __restrict__ W, size_t rb, const __half* __restrict__ wsg, const __half* __restrict__ wr,
                                                  const __half* __restrict__ x, float* __restrict__ xf, float* __restrict__ h, float* __restrict__ sg, float* __restrict__ rlog) {
    constexpr int K = 2048, M = 512, NR = 256;
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5), t = blockIdx.y;
    const __half* xt = x + (size_t)t * K;
    if (r > M + NR + 1) return;
    if (r >= M) {
        const __half* w = r == M ? wsg : wr + (size_t)(r - M - 1) * K;
        float a = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float xv[16], wv[16]; h16(xt + 512 * c + 16 * lane, xv);
            if (r == M + NR + 1) { float4* o = (float4*)(xf + (size_t)t * K + 512 * c + 16 * lane); for (int i = 0; i < 4; ++i) o[i] = make_float4(xv[4 * i], xv[4 * i + 1], xv[4 * i + 2], xv[4 * i + 3]); continue; }
            h16(w + 512 * c + 16 * lane, wv);
#pragma unroll
            for (int i = 0; i < 16; ++i) a = fmaf(wv[i], xv[i], a);
        }
        if (r == M + NR + 1) return;
        a = wsum(a);
        if (lane == 0) { if (r == M) sg[t] = a; else rlog[(size_t)t * NR + r - M - 1] = a; }
        return;
    }
    Q8Lw wg[4], wu[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) { q8r_load(W + (size_t)r * rb, K, c, lane, wg[c]); q8r_load(W + (size_t)(r + M) * rb, K, c, lane, wu[c]); }
    float ag = 0.f, au = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) { float xv[16]; h16(xt + 512 * c + 16 * lane, xv); ag += q8l_dot(wg[c], xv); au += q8l_dot(wu[c], xv); }
    const float g = wsum(ag), u = wsum(au);
    if (lane == 0) h[(size_t)t * M + r] = g / (1.f + expf(-g)) * u;
}
// out = moe + sigmoid(sg) (down @ h), fp16
__global__ void __launch_bounds__(128) k_block_out(const uint8_t* __restrict__ W, size_t rb, const float* __restrict__ h, const float* __restrict__ sg,
                                                   const float* __restrict__ moe, __half* __restrict__ out) {
    constexpr int K = 512, M = 2048, R = 4;
    const int lane = threadIdx.x & 31, i0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R, t = blockIdx.y;
    Q8Lw w[R]; float a[R], xv[16];
#pragma unroll
    for (int r = 0; r < R; ++r) q8r_load(W + (size_t)(i0 + r) * rb, K, 0, lane, w[r]);
    q8l_x(h + (size_t)t * K, 0, lane, false, xv);
#pragma unroll
    for (int r = 0; r < R; ++r) a[r] = wsum(q8l_dot(w[r], xv));
    if (lane < R) { float v = a[0];
#pragma unroll
        for (int r = 1; r < R; ++r) if (lane == r) v = a[r];
        out[(size_t)t * M + i0 + lane] = __float2half_rn(moe[(size_t)t * M + i0 + lane] + v / (1.f + expf(-sg[t]))); }
}
extern "C" {
int neo_block_in(const void* W, long rb, const __half* wsg, const __half* wr, const __half* x, float* xf, float* h, float* sg, float* rlog, int T, void* st) {
    TRY(k_block_in<<<dim3(193, T), 128, 0, (cudaStream_t)st>>>((const uint8_t*)W, rb, wsg, wr, x, xf, h, sg, rlog)) }
int neo_block_out(const void* W, long rb, const float* h, const float* sg, const float* moe, __half* out, int T, void* st) {
    TRY(k_block_out<<<dim3(128, T), 128, 0, (cudaStream_t)st>>>((const uint8_t*)W, rb, h, sg, moe, out)) }
int neo_h2f(const __half* x, float* xf, const int* ids, const float* wt, int* ido, float* wo, int T, int K, int NU, void* st) {
    TRY(k_moe_in<<<T, 256, 0, (cudaStream_t)st>>>(x, xf, ids, wt, ido, wo, T, K, NU)) }
int neo_f2h(const float* y, __half* o, int T, int K, void* st) { TRY(k_f2h<<<T, 256, 0, (cudaStream_t)st>>>(y, o, T, K)) }
int neo_init() { TRY(matvec_init(); hc_tail_init()) }
int neo_q8l_type() { return (int)T_Q8L; }
int neo_hc_tail(const void* di, int M, const void* up, float* res, const float* out, const float* inj_in, const float* nw, float* xn,
                float* mixed, float* inj_out, int mode, int T, float eps, void* st) {
    TRY(if (!hc_tail(dw(T_Q8L, 8192, M, 1, di, 8192 / 256 * 272), dw(T_Q8L, 256, 8192, 1, up, 272), res, out, inj_in, nw, xn, mixed, inj_out,
                     mode, T, 2048, eps, (cudaStream_t)st)) return 1)
}
int neo_gemm_init(int max_T) { TRY(gemm_init(max_T, nullptr)) }
// in place; returns the new type, 0 if the layout does not apply
int neo_repack(int t, void* d, long K, long rows, void* st) {
    try {
        set_current_scratch(&g_s); cudaStream_t s = (cudaStream_t)st;
        if (t == T_IQ3_S) return (int)i3l_repack((uint8_t*)d, K, rows, s);
        if (d2l_of(t)) return (int)d2l_repack(t, (uint8_t*)d, K, rows, s);
        return (int)ls_repack(t, (uint8_t*)d, K, rows, s);
    } catch (const std::exception& e) { fprintf(stderr, "neo_repack: %s\n", e.what()); return -1; }
}
int neo_gemm(int t, const void* w, long rb, long K, long M, const float* x, float* y, int T, int reuse, void* st) {
    TRY(gemm(dw(t, K, M, 1, w, rb), x, y, T, (int)M, 0, (cudaStream_t)st, reuse != 0))
}
// the expert block; w1 = [2, E, I, rb1] (all gates, then all ups). eg, eu, h [S, I], yp [S, N], out [T, N]
int neo_moe(int t1, const void* w1, long rb1, int t2, const void* w2, long rb2, int K, int I, const int* ids, const float* wt, const float* x,
            int* pairs, int* toks, void* tiles_, int* nt, float* eg, float* eu, float* h, float* yp, float* out, int T, int NU, int tiny, void* st_) {
    TRY(cudaStream_t st = (cudaStream_t)st_; GTile* tiles = (GTile*)tiles_; const int E = 256;
        DW g = dw(t1, K, I, E, w1, rb1), u = dw(t1, K, I, E, (const uint8_t*)w1 + rb1 * I * E, rb1), d = dw(t2, I, K, E, w2, rb2);
        const bool ec = gemm_c_expert(g) && gemm_c_expert(d); const int bt = T >= 768 ? (ec ? 64 : 32) : 16;
        const bool sm = tiny && gemm_small_ok(g) && gemm_small_ok(d); const int moff = moe_mix_off(T, NU, E, bt);
        if (sm) moe_build_tiles_mixed(ids, T, NU, E, bt, 8, pairs, toks, tiles, nt, st); else moe_build_tiles(ids, T, NU, E, bt, pairs, toks, tiles, nt, st);
        auto gt = [&](const DW& w, const float* a, int lda, const int* xr, float* y, int ldy, int xn, bool prep) {
            gemm_tiles(w, a, lda, xr, y, ldy, pairs, tiles, nt, moff, 0, st, bt, 1, nullptr, 0, xn, prep);
            if (sm) gemm_tiles(w, a, lda, xr, y, ldy, pairs, tiles + moff, nt + 1, E, 0, st, 8, 1, nullptr, 0, xn, false); };
        gt(g, x, K, toks, eg, I, T, true); gt(u, x, K, toks, eu, I, T, false); silu_mul(eg, eu, h, T * NU * I, st); gt(d, h, I, pairs, yp, K, T * NU, true);
        moe_combine(yp, wt, out, T, NU, K, st))
}
// decode: mode 0 = one launch each for gate/up and down, mode 1 = tokens grouped by expert
int neo_moe_step(int t1, const void* w1, long rb1, int t2, const void* w2, long rb2, int K, int I, const int* ids, const float* wt, const float* x,
                 int* pairs, int* toks, void* tiles_, int* nt, float* eg, float* eu, float* h, float* yp, float* out, int T, int NU, int grouped, void* st_) {
    TRY(cudaStream_t st = (cudaStream_t)st_; GTile* tiles = (GTile*)tiles_; const int E = 256, mt = std::min(E, T * NU);
        DW g = dw(t1, K, I, E, w1, rb1), u = dw(t1, K, I, E, (const uint8_t*)w1 + rb1 * I * E, rb1), d = dw(t2, I, K, E, w2, rb2);
        if (!grouped) { moe_gate_up(g, u, x, ids, h, T, NU, st); moe_down(d, h, ids, wt, out, T, NU, st); return 0; }
        moe_build_tiles(ids, T, NU, E, 16, pairs, toks, tiles, nt, st); moe_gate_up_g(g, u, x, pairs, toks, tiles, nt, mt, eg, eu, st);
        silu_mul(eg, eu, h, T * NU * I, st); moe_down_g(d, h, pairs, tiles, nt, mt, yp, st); moe_combine(yp, wt, out, T, NU, K, st))
}
// cells = pool slots; k, v [slots][n_kv][256] fp16, or 272-byte q8 rows
int neo_attend(const float* q, void* k, void* v, int int8, float* out, float* part, const int* dpos, int T, int n_head, int n_kv, float scale,
               const int* cells, const int* ncell, int lmax, int nch, void* st) {
    TRY(KVView kv; kv.k = k; kv.v = v; kv.int8 = int8 != 0; qsa_attend(q, kv, out, part, lmax, dpos, T, n_head, n_kv, scale, (cudaStream_t)st, cells, ncell, lmax, nch))
}
// fp16 x [T, K] -> fp16 y [T, M] through fp32 scratch; T <= 16: the mat-vec kernels, else the prompt GEMM
int neo_dense(int t, const void* w, long rb, long K, long M, const __half* x, float* xf, float* yf, __half* y, int T, void* st_) {
    TRY(cudaStream_t st = (cudaStream_t)st_; DW W = dw(t, K, M, 1, w, rb);
        if (x) k_h2f<<<T, 256, 0, st>>>(x, xf, T, (int)K);
        if (T <= 16) { const int C = matvec_max_cols(); for (int s = 0; s < T; s += C) matvec(W, xf + (long)s * K, yf + (long)s * M, std::min(C, T - s), (int)M, 0, st); }
        else gemm(W, xf, yf, T, (int)M, 0, st, false);
        if (y) k_f2h<<<T, 256, 0, st>>>(yf, y, T, (int)M))
}
// T <= 8: the split-K sums of a lane-sliced matrix, not added up: part [K / 2048, T, M] fp32
int neo_dense_parts(int t, const void* w, long rb, long K, long M, const __half* x, float* xf, float* part, int T, void* st_) {
    TRY(cudaStream_t st = (cudaStream_t)st_; DW W = dw(t, K, M, 1, w, rb);
        if (T > 8 || K < 4096 || K % 2048) return 1;
        if (x) k_h2f<<<T, 256, 0, st>>>(x, xf, T, (int)K);
        struct Keep { float* p; size_t n; Keep(float* q, size_t m) : p(g_s.part), n(g_s.part_n) { g_s.part = q; g_s.part_n = m; ls_keep_parts = true; }
                      ~Keep() { g_s.part = p; g_s.part_n = n; ls_keep_parts = false; } } keep(part, (size_t)(K / 2048) * T * M);
        matvec(W, xf, nullptr, T, (int)M, 0, st))
}
int neo_max_cols() { return matvec_max_cols(); }
}
