// Whole Qwen MoE block for a verify window of 1-8 rows on a P100, GGUF K-quant experts whose rows are split over
// two cards (256 gate and up rows here, 256-wide down rows). Three launches:
//
//   in      router logits, this card's shared-expert gate|up rows, the shared expert's gate   (gguf_moe_window_neo.cuh)
//   route   softmax top-8 of each row                                                         (gguf_moe_window_neo.cuh)
//   stream  routed gate|up, routed down with the routing weights, the shared expert's down, and their sum
//
// In `stream` every block works through one list, first gate|up rows, then pairs of down rows. A warp asks for its
// next row right before it multiplies the one that has arrived, so the memory does not rest between the steps, and
// a word of h says by itself that it has been written, so no block waits for all others.
//
// Covers: Q4_K or Q5_K gate and up, Q5_K or Q6_K (rows of 224 bytes) down, 256 experts, 2,048 columns, and a card
// with exactly 56 SMs, because the blocks wait for each other and take one SM each. gguf_moe_window_neo.cuh takes
// every other case, and more rows.
//
// `stream` and its helpers are 404 Engine's k_moe_z (https://github.com/junkgpulab/404-engine, commit 373bc238,
// engine-q4e/src/q4e_moe_z.cuh and the files it includes), adapted to fp16 activations and to this tree's weight
// layouts; the comments below are theirs unless they name this tree's layouts:
//
//   MIT License
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//   Copyright (c) 2026 Megla123 (the Tesla P100 port; see NOTICE.md)
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
//   to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of
//   the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//   THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
//   IN THE SOFTWARE.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

#include "gguf_moe_window_neo.cuh"

namespace sglang {
namespace gguf_moe_stream {

constexpr int N = 2048, LEAP_T = 8, SMS = 56;     // columns; most rows a launch takes; blocks
constexpr int T_Q4_K = 12, T_Q5_K = 13, T_Q6_KX = 114;
constexpr unsigned XNONE = 0xFFFFFFFFu;           // a word nobody has written yet (a NaN no operation of the card makes)
constexpr unsigned FLOW_TRIES = 1u << 25;         // half a minute: a block is missing
constexpr float XP_24 = 16777216.f, XP_44 = 17592186044416.f, XP_48 = 281474976710656.f;   // 2^24, 2^44, 2^48
template <int TY> struct KSB { static constexpr int B = TY == T_Q4_K ? 144 : 176; };       // bytes of a superblock

struct Args {
    const uint8_t *w1, *w2;         // [256][gate rows 0..255, up rows 0..255][8 superblocks]; [256][2048][176 or 224]
    const uint8_t* sdn;             // shared expert's down: [2048][256 int8 | 8 fp16 | ..]
    const int* sel;                 // [T][8] experts
    const float *wt, *hsh, *sg;     // [T][8] routing weights; [T][256] shared h; [T] shared gate, -1 for a padding row
    const __half* x;                // [T][2048]
    float* h;                       // [2][LEAP_T][2048], all XNONE at first: a launch fills one half and clears the other
    __half* out;                    // [T][2048]
    unsigned* mf;                   // [64], 0 at first: launches made, a word a block (0..55); the two groups' counters (56, 57); where
                                    // they stand at the start of an even and of an odd launch (58, 59: group 0; 60, 61: group 1)
    int T, sdn_rb;                  // rows; bytes a row of sdn
};

__device__ __forceinline__ bool come(const uint4& u) { return u.x != XNONE && u.y != XNONE && u.z != XNONE && u.w != XNONE; }
__device__ __forceinline__ float4 as_f4(const uint4& u) {
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

// two integers below 1024, in v's halves, as floats times 2^-24 (f16 subnormals; an HADD2.F32 each)
__device__ __forceinline__ float2 xp_h2(uint32_t v) { return __half22float2(*(const __half2*) &v); }
// the same with bias's low half added first (0x8020: -32, 0x8080: -128), exact: an f16 add that ptxas can put into the widening HADD2.F32 (as q4e_g3.cuh's)
__device__ __forceinline__ float2 xp_h2b(uint32_t v, uint32_t bias) {
    const __half2 a = *(const __half2*) &v;
    const __half b = __low2half(*(const __half2*) &bias);
    return make_float2(__half2float(__hadd(__low2half(a), b)), __half2float(__hadd(__high2half(a), b)));
}

// (a & 0x0F0F0F0F) | (b & 0xF0F0F0F0), one LOP3
__device__ __forceinline__ uint32_t xp_sel(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(0x0F0F0F0Fu));
    return r;
}
// four more products of a sum, in order
__device__ __forceinline__ float xp_mac(float a, const float4& w, const float4& x) {
    a = fmaf(w.x, x.x, a);
    a = fmaf(w.y, x.y, a);
    a = fmaf(w.z, x.z, a);
    return fmaf(w.w, x.w, a);
}

// what a lane (quarter q) needs to cut its scales out of a header: pk the bytes 2 q', 2 q' + 1 (q' = q & 1) of two words; q >= 2: 4 + 2 bits, q < 2: 6 bits
struct XpCut {
    uint32_t pk, ma, mb;
    int sh;
};
__device__ __forceinline__ XpCut xp_cut(int q) {
    XpCut c;
    c.pk = q & 1 ? 0x7632u : 0x5410u, c.ma = q & 2 ? 0x0F0F0F0Fu : 0u, c.mb = q & 2 ? 0x30303030u : 0x3F3F3F3Fu, c.sh = q & 2;
    return c;
}
// a Q4_K / Q5_K quarter put together: d (sc0 a0 + sc1 a1) - dm (m0 s0 + m1 s1), fused as nvcc fuses kq_dot's (read from its SASS). a0, a1: the low and high
// nibbles' sums, s0, s1: the input's, all times 2^24
__device__ __forceinline__ float xp_end(const uint4& hd, const XpCut& c, float a0, float a1, float s0, float s1) {
    const uint32_t y = __byte_perm(hd.y, hd.z, c.pk), w = __byte_perm(hd.w, hd.w >> 4, c.pk);
    const uint32_t v = (w & c.ma) | ((y >> c.sh) & c.mb);   // bytes: sc0 sc1 m0 m1
    const float2 e = xp_h2(v & 0x00FF00FFu), f = xp_h2((v >> 8) & 0x00FF00FFu), d = xp_h2(hd.x);   // (sc0, m0), (sc1, m1), (d, dm)
    const float sa = fmaf(e.x, a0, __fmul_rn(f.x, a1)), sm = fmaf(e.y, s0, __fmul_rn(f.y, s1));   // (__fmul_rn: a product nvcc may not fuse into a later sum)
    return fmaf(d.x, sa, -__fmul_rn(d.y, sm));
}

// a ticket from a counter on the card. Not an atomic add: ptxas gathers the lanes' adds to one address (VOTE, ATOM, SHFL.IDX; also from an inline atom.add), and that shuffle waits for
// the counter's way to the L2 and back. An inc up to 2^31 - 1, then 0, it leaves alone (up to 2^32 - 1 it makes an add of)
__device__ __forceinline__ int xp_ticket(unsigned* c) {
    unsigned r;
    asm volatile("atom.global.inc.u32 %0, [%1], 0x7FFFFFFF;" : "=r"(r) : "l"(c));
    return (int) r;
}

// the same address, but known only when v has landed (z: 0). (A MEMBAR does not hold a load back that ptxas knows to be of memory nobody writes)
template <class T>
__device__ __forceinline__ const T* m2_after(const T* p, uint32_t v, uint32_t z) {
    const uint64_t a = (uint64_t) p;
    return (const T*) ((a & 0xFFFFFFFF00000000ull) | (uint64_t) ((uint32_t) a | (v & z)));
}
// (ptxas takes such an address for one of any memory and makes the slower LD of it: so by hand)
template <int OFF>
__device__ __forceinline__ int4 m2_ld4(const void* p) {
    int4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4 + %5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "n"(OFF));
    return v;
}
template <int OFF>
__device__ __forceinline__ uint2 m2_ld2(const void* p) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2 + %3];" : "=r"(v.x), "=r"(v.y) : "l"(p), "n"(OFF));
    return v;
}
// a word that another block writes: asked for anew every time. (28 Dec, on the card: ptxas took __ldcv out of a loop that did nothing but ask, pause and ask again, so it looked at the same
// old words for ever)
__device__ __forceinline__ uint4 m2_cv(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned m2_cv(const unsigned* p) {
    unsigned v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned m2_clock() {   // (clock() reads both halves and looks whether the upper one has moved: 12 instructions)
    unsigned c;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(c));
    return c;
}
// f(0), f(1), .., f(K - 1) with the number as a type
template <int K, int I = 0, class F>
__device__ __forceinline__ void m2_each(F f) {
    if constexpr (I < K) f(std::integral_constant<int, I>{}), m2_each<K, I + 1>(f);
}

__device__ __forceinline__ void m2_pause(unsigned clocks) {
    const unsigned t0 = m2_clock();
#pragma unroll 1
    while (m2_clock() - t0 < clocks) {}
}

template <int OFF>
__device__ __forceinline__ uint32_t m5_ld1(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1 + %2];" : "=r"(v) : "l"(p), "n"(OFF));
    return v;
}
// stands here until v has come, and gives 0 (z: 0). ptxas counts the loads that are under way and lets a use wait until few enough are left (DEPBAR.LE SB5, n); behind a load that only some warps
// make (an if, a predicate) it can not know the count and lets everybody wait for the new load too. So: outside of any if, and for all that has been asked for before, ahead of such a load. And
// everybody must need the 0 for something (the place of x), or ptxas moves the wait into the if
__device__ __forceinline__ uint32_t m5_here(int v, uint32_t z) {
    uint32_t r;
    asm volatile("and.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(z));
    return r;
}

__device__ __forceinline__ uint32_t my_ld2b(const void* p) {   // 2 bytes
    uint32_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t my_of(const int4& v, int i) { return (uint32_t) (i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w); }
// silu(v) o with the bits of nvcc's v / d (correctly rounded: the same sum of steps), without its slow way unless a lane needs it
__device__ __forceinline__ float my_silu(float v) {
    const float d = 1.f + __expf(-v);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.f), r);
    float q = __fmul_rn(v, r);
    q = fmaf(fmaf(-d, q, v), r, q);
    q = fmaf(fmaf(-d, q, v), r, q);
    const float a = fabsf(v);
    if (__builtin_expect(!(d < 0x1p90f && a > 0x1p-30f && a < 0x1p90f), 0)) q = v / d;
    return q;
}

struct MoezPlan { int T0, NB0; };   // the first group's tokens and blocks
inline MoezPlan moez_plan(int T, int blocks) {
    MoezPlan p; p.T0 = T <= 4 ? T : (T + 1) / 2, p.NB0 = T <= 4 ? blocks : (blocks * p.T0 + T / 2) / T;
    return p;
}
constexpr int MZ_SL = 32 * 68 + 288;   // floats a token in shared memory: x, later h (32 pieces of 64 with their sums); the shared expert's h
__host__ __device__ constexpr int moez_slots(int T0) { return T0 <= 2 ? 2 * T0 : T0; }   // up to two tokens a group: h beside x
inline size_t moez_sm(const MoezPlan& p) { return (size_t) moez_slots(p.T0) * MZ_SL * 4; }
// byte K of v, signed, as a float: the one pattern ptxas makes I2F.F32.S8 with a byte selector of. It goes out in the same clock as an FFMA (bench/mb_pair: a word of 8 nibbles 17.8 clocks of half an
// SM with four of them, 22.5 with HADD2.F32 for all; with eight 32: the converter needs 4 clocks for each)
template <int K>
__device__ __forceinline__ float mz_i2f(uint32_t v) {
    int t;
    float f;
    asm("bfe.s32 %0, %1, %2, 8;" : "=r"(t) : "r"(v), "n"(8 * K));
    asm("cvt.rn.f32.s32 %0, %1;" : "=f"(f) : "r"(t));
    return f;
}
template <int TY> constexpr float MZ_XL = TY == T_Q6_KX ? XP_24 / 4.f : XP_24;   // what the inputs of the low nibbles are staged with
// xp_dec's eight values: l from the low nibbles as they are (Q6_K: times 4), h as there
template <int TY>
__device__ __forceinline__ void mz_dec(uint32_t u, uint32_t hb, int q2, float4& l, float4& h) {
    uint32_t v;
    if constexpr (TY == T_Q4_K) {
        v = u & 0x0F0F0F0Fu;
        const uint32_t w = u >> 8;
        const float2 c = xp_h2(u & 0x00F000F0u), d = xp_h2(w & 0x00F000F0u);
        h = make_float4(c.x, d.x, c.y, d.y);
    } else if constexpr (TY == T_Q5_K) {
        const uint32_t p = hb >> q2, t = xp_sel(u >> 4, p << 3);
        v = xp_sel(u, p << 4) & 0x1F1F1F1Fu;
        const float2 c = xp_h2(t & 0x001F001Fu), d = xp_h2((t >> 8) & 0x001F001Fu);
        h = make_float4(c.x, d.x, c.y, d.y);
    } else {   // 6 bits b in the upper part of a byte, the highest turned: 4 (b - 32)
        static_assert(TY == T_Q6_KX, "Q4_K, Q5_K or Q6_KX");
        const uint32_t p = hb >> q2, t = xp_sel(u >> 4, p);
        v = ((xp_sel(u, p << 4) << 2) & 0xFCFCFCFCu) ^ 0x80808080u;
        const float2 c = xp_h2b(t & 0x003F003Fu, 0x80208020u), d = xp_h2b((t >> 8) & 0x003F003Fu, 0x80208020u);
        h = make_float4(c.x, d.x, c.y, d.y);
    }
    l = make_float4(mz_i2f<0>(v), mz_i2f<1>(v), mz_i2f<2>(v), mz_i2f<3>(v));
}
// the list's order for 1 .. 4 tokens: which token and which of its chunks comes when. g: chunks of 16 rows of each of its 8 picks (token << 4 | chunk), d: of 32 pairs of down rows (token << 5 |
// chunk); a token is S1 / S2 steps behind the one before it. gl: the list's place behind a token's last gate | up row
struct MzOrd { uint8_t g[4][64], d[4][128]; uint16_t gl[4][4]; };
constexpr MzOrd mz_ord(int S1, int S2) {
    MzOrd o{};
    for (int T = 1; T <= 4; ++T) {
        int v = 0;
        for (int s = 0; v < 16 * T; ++s)
            for (int t = 0; t < T; ++t)
                if (s - S1 * t >= 0 && s - S1 * t < 16) {
                    o.g[T - 1][v++] = (uint8_t) (t << 4 | (s - S1 * t));
                    if (s - S1 * t == 15) o.gl[T - 1][t] = (uint16_t) (128 * v);
                }
        v = 0;
        for (int s = 0; v < 32 * T; ++s)
            for (int t = 0; t < T; ++t)
                if (s - S2 * t >= 0 && s - S2 * t < 32) o.d[T - 1][v++] = (uint8_t) (t << 5 | (s - S2 * t));
    }
    return o;
}
#ifndef MZ_S1
#define MZ_S1 1
#define MZ_S2 4
#endif
__constant__ MzOrd mz_o = mz_ord(MZ_S1, MZ_S2);
__device__ __forceinline__ void mz_until(volatile int* p, int v) {   // until a word of shared memory is v
#pragma unroll 1
    while (*p != v) {}
}

// See Args. TS: the first group's tokens (the second one has as many or one less)
template <int TYG, int TYD, int TS, int RW = 16>
__global__ void __launch_bounds__((RW + 1) * 32) stream_kernel(const Args a_, MoezPlan pn, unsigned zero) {
    const uint8_t *G = a_.w1, *Dw = a_.w2, *shq = a_.sdn;
    const int* sel = a_.sel;
    const float *wsel = a_.wt, *shh = a_.hsh, *gs = a_.sg;
    const __half* x = a_.x;
    float* h = a_.h;
    __half* y = a_.out;
    unsigned* mf = a_.mf;
    const int T = a_.T, srb = a_.sdn_rb;
    static_assert(TYG == T_Q4_K || TYG == T_Q5_K, "gate | up of Q4_K or Q5_K");
    static_assert(TYD == T_Q6_KX || TYD == T_Q5_K, "down of Q6_KX or Q5_K");
    static_assert(RW >= 16 && RW <= 19 && TS >= 1 && TS <= 4, "16 warps stage x of up to 4 tokens");
    constexpr bool ONE = TS == 1;
    constexpr bool G5 = TYG == T_Q5_K, D6 = TYD == T_Q6_KX;
    constexpr int NR = 8 * 256, NP = N / 2;                                                                  // a token's gate | up rows, its pairs of down rows
    constexpr int B = KSB<TYG>::B, RB = (N / 256) * B, QO = B - 128, DB = D6 ? 224 : KSB<TYD>::B;            // bytes: a superblock, a gate row, the low bits' place, a down row
    constexpr uint32_t UP = 256 * RB, EB = (uint32_t) N * DB;                                                 // an expert's up rows lie behind its gate rows; a down expert
    constexpr float XL = MZ_XL<TYG>, XH = TYG == T_Q4_K ? XP_44 : XP_48, DL = MZ_XL<TYD>;
    extern __shared__ __align__(16) float xs[];
    __shared__ int ps[32], cur[32], fs[4], fh[4], fp, nst;   // cur: a warp's place in the list
    __shared__ float ws[32], gsh[4];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, sb = lane >> 2, q = lane & 3, bk = blockIdx.x;
    const bool gp = bk >= pn.NB0;
    const int t0 = gp ? pn.T0 : 0, Tg = gp ? T - pn.T0 : pn.T0, b = gp ? bk - pn.NB0 : bk, nb = gp ? (int) gridDim.x - pn.NB0 : pn.NB0;
    const int hs = pn.T0 <= 2 ? pn.T0 : 0;   // h of token t stands in slot t + hs
    // where float4 v (of 512) of x / of h goes in its slot
    auto put_x = [&](int s, int v, const uint2& r) {   // four fp16
        const float2 u = __half22float2(*(const __half2*) &r.x), t = __half22float2(*(const __half2*) &r.y);
        const float f = v & 8 ? XH : XL;   // a piece's values 0..31 meet low nibbles, 32..63 high ones
        *(float4*) (xs + s * MZ_SL + 68 * (v >> 4) + 4 * (v & 15)) = make_float4(u.x * f, u.y * f, t.x * f, t.y * f);
    };
    auto put_h = [&](int s, int v, const uint4& u) {   // (stage68's places; Q6_K in its own order)
        const int i = 4 * v;
        int piece, half;
        if constexpr (D6) piece = 4 * (i >> 8) + 2 * ((i >> 7) & 1) + ((i >> 5) & 1), half = (i >> 6) & 1;
        else piece = i >> 6, half = (i >> 5) & 1;
        const float4 f = as_f4(u);
        const float g = half ? XP_48 : DL;
        *(float4*) (xs + s * MZ_SL + 68 * piece + 32 * half + (i & 31)) = make_float4(f.x * g, f.y * g, f.z * g, f.w * g);
    };
    const int GU = Tg * NR, ALL = GU + Tg * NP, FIX = nb * RW;   // the list: gate | up rows, down pairs; a round of all warps
    const XpCut cut = xp_cut(q);

    if (w == RW) {   // ================ the warp that serves the others
        const int l8 = min(lane, 8 * Tg - 1);
        const int e = (int) m5_ld1<0>(sel + 8 * t0 + l8);
        const uint32_t a = m5_ld1<0>(wsel + 8 * t0 + l8), c = m5_ld1<0>(gs + t0 + min(lane, Tg - 1));
        const unsigned m0 = m5_ld1<0>(mf + bk);
        const uint2 bs = m2_ld2<0>(mf + 58 + 2 * gp);
        if (lane < 4) fs[lane] = 0, fh[lane] = 0;
        cur[lane] = lane < RW ? 0 : GU;
        if (lane == 0) nst = 0, fp = 0;
        __syncthreads();
        ps[lane] = e, ws[lane] = __uint_as_float(a);
        if (lane < 4) gsh[lane] = __uint_as_float(c);
        auto flag = [&](int* f) {
            __syncwarp();
            if (lane == 0) *(volatile int*) f = 1;
        };
        flag(&fp);
        float* const hn = h + (!(m0 & 1u) ? (size_t) LEAP_T * N : 0);
        auto sums = [&](int s, float lo, float hi) {   // the sums of 32 staged values each, in order (the mins'), times 2^24
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float* const p = xs + s * MZ_SL + 68 * lane + 32 * k;
                float v = 0.f;
#pragma unroll
                for (int l = 0; l < 32; l += 4) {
                    const float4 z = *(const float4*) (p + l);
                    v += z.x;
                    v += z.y;
                    v += z.z;
                    v += z.w;
                }
                xs[s * MZ_SL + 68 * lane + 64 + k] = v * (k ? hi : lo);
            }
        };
#pragma unroll 1
        for (int s = 0; s < Tg; ++s) {
            sums(s, XP_24 / XL, XP_24 / XH);
            flag(fs + s);
        }
        {   // the other buffer of h is for the next launch: 4,096 times 16 bytes, 74 a block
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i = bk * 74 + lane + 32 * k;
                if (lane + 32 * k < 74 && i < LEAP_T * N / 4) ((uint4*) (h + (m0 & 1u ? (size_t) LEAP_T * N : 0)))[i] = make_uint4(XNONE, XNONE, XNONE, XNONE);
            }
            if (lane == 0) mf[bk] = m0 + 1u;
            if (lane == 0 && b == 0) mf[58 + 2 * gp + (m0 & 1u ? 0 : 1)] = ((m0 & 1u ? bs.y : bs.x) + (unsigned) (ALL - FIX)) & 0x7FFFFFFFu;   // where the counter will stand then
            if (lane == 0 && b == 0 && !gp && pn.NB0 == (int) gridDim.x) mf[60 + (m0 & 1u ? 0 : 1)] = m2_cv(mf + 60 + (m0 & 1u));   // one group: the other one's counter stays where it is
        }
        {
            int4 v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = m2_ld4<0>(shh + (size_t) (t0 + min(k >> 1, Tg - 1)) * 256 + 128 * (k & 1) + 4 * lane);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (k < 2 * Tg)
                    *(float4*) (xs + (k >> 1) * MZ_SL + 32 * 68 + 4 * (lane + 32 * (k & 1)) + 4 * ((lane + 32 * (k & 1)) >> 3)) =
                        make_float4(__int_as_float(v[k].x) * XP_24, __int_as_float(v[k].y) * XP_24, __int_as_float(v[k].z) * XP_24, __int_as_float(v[k].w) * XP_24);
        }
#pragma unroll 1
        for (int s = 0; s < Tg; ++s) {
            if (ONE) {
                mz_until(&nst, 16);
            } else {
#pragma unroll 1
                while (!hs && !__all_sync(0xffffffffu, ((volatile int*) cur)[lane] >= mz_o.gl[Tg - 1][s])) {}   // (h beside x: nobody to wait for)
                uint4 w4[16];
                const uint4* const p = (const uint4*) (hn + (size_t) (t0 + s) * N) + lane;
#pragma unroll 1
                for (unsigned n = 0;; ++n) {
                    bool ok = true;
#pragma unroll
                    for (int j = 0; j < 16; ++j) w4[j] = m2_cv(p + 32 * j);
#pragma unroll
                    for (int j = 0; j < 16; ++j) ok = ok && come(w4[j]);
                    if (__all_sync(0xffffffffu, ok)) break;
                    if (n == FLOW_TRIES) __trap();
                    m2_pause(200u);
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) put_h(s + hs, 32 * j + lane, w4[j]);
            }
            if constexpr (!D6) sums(s + hs, XP_24 / DL, XP_24 / XP_48);
            flag(fh + s);
        }
        return;
    }

    // ================ the row warps
    auto gid = [&](int n) {   // item n of the list as token << 11 | pick << 8 | row
        const int v = mz_o.g[Tg - 1][n >> 7], o = n & 127;
        return (v >> 4) << 11 | (o >> 4) << 8 | (v & 15) << 4 | (o & 15);
    };
    auto did = [&](int i) {   // pair i of its second part as token << 10 | pair
        const int v = mz_o.d[Tg - 1][i >> 5];
        return (v >> 5) << 10 | (v & 31) << 5 | (i & 31);
    };
    int n = b * RW + w, id = gid(n);   // the item in hand
    int e8 = (int) m5_ld1<0>(sel + 8 * (t0 + (id >> 11)) + (lane & 7));
    const unsigned m0 = m5_ld1<0>(mf + bk);
    const uint2 bs = m2_ld2<0>(mf + 58 + 2 * gp);
    uint2 v4[TS];
#pragma unroll
    for (int t = 0; t < TS; ++t) v4[t] = m2_ld2<0>(x + (size_t) (t0 + min(t, Tg - 1)) * N + 4 * min(tid, 511));
    e8 += m5_here((int) (v4[0].x | v4[TS > 1].x | v4[TS > 2 ? 2 : 0].x | v4[TS - 1].x) | (int) m0 | (int) bs.x | e8, zero);   // (else ptxas asks for what is not needed yet behind the wait for e8, and it comes in behind the first rows)
    auto place = [&](int n, int e) { return (uint32_t) (e * 512 + (n & 255)) * (uint32_t) RB; };   // of row n, of expert e
    const uint8_t *gh = G + sb * B, *uh = gh + UP;
    int4 W[2][2], HH[2][2];   // [row][half]: low bits, high bits (gate, up; then down's two rows)
    uint4 hd[2];
    uint32_t at = place(id, __shfl_sync(0xffffffffu, e8, (id >> 8) & 7));
    auto u4 = [](const int4& v) { return make_uint4(v.x, v.y, v.z, v.w); };
    auto row = [&](auto rr, const uint8_t* p, const uint8_t* ph, uint32_t f) {   // row R: its low bits at p, its header at ph (Q5_K: the high bits behind that)
        constexpr int R = decltype(rr)::value;
        const uint8_t* const a = m2_after(ph, f, zero);
        p = m2_after(p, f, zero);
        hd[R] = u4(m2_ld4<0>(a));
        if constexpr (G5) HH[R][0] = m2_ld4<16>(a), HH[R][1] = m2_ld4<32>(a);
        W[R][0] = m2_ld4<0>(p), W[R][1] = m2_ld4<16>(p);
    };
    const std::integral_constant<int, 0> c_0;
    const std::integral_constant<int, 1> c_1;
    row(c_0, gh + at + QO + 32 * q, gh + at, 0u);
    if (w < 16)
#pragma unroll
        for (int t = 0; t < TS; ++t) put_x(min(t, Tg - 1), tid, v4[t]);
    const unsigned base = m0 & 1u ? bs.y : bs.x;
    unsigned* const cnt = mf + 56 + gp;
    const unsigned from = base - (unsigned) FIX;   // ticket k: item FIX + k - from. The second item: as if it had been drawn
    unsigned tk = from + (unsigned) n;
    auto next = [&](uint32_t f) {   // the item drawn one item ago; and (if that is one) a ticket for the one behind it, in front of the loads that come now. f: 0, there when all of the warp's loads are
        const int i = FIX + (int) ((__shfl_sync(0xffffffffu, tk, f) - from) & 0x7FFFFFFFu);
        if (lane == 0 && i < ALL) tk = (unsigned) xp_ticket((unsigned*) m2_after(cnt, f, zero));
        __syncwarp();
        return i;
    };
    float* const hn = h + (!(m0 & 1u) ? (size_t) LEAP_T * N : 0) + (size_t) t0 * N;
    __syncthreads();
    // ---- down's places: pair i of the group's list is rows 2 m and 2 m + 1 of token i >> 10 (m = i & 1023); a lane: pick lane >> 2, quarter lane & 3
    const uint32_t ol = (D6 ? 0 : 48) + 32 * q, ob = D6 ? 128 + 16 * (q & 2) : 0, ov = 192 + 4 * (q & 2);   // in a row: low bits, high bits (Q5_K: the header, the high bits behind it), scales
    const uint8_t *const qs = shq + 8 * lane, *const ds = shq + 256 + 2 * sb;
    const uint8_t *er = nullptr;   // the pair's rows in the lane's expert
    int i = 0;   // the pair in hand: token << 10 | pair
    auto expert = [&](int i) {
        const uint8_t* const ex = Dw + (size_t) ((uint32_t) ps[((i >> 10) & 3) * 8 + sb] * EB);
        er = ex + (uint32_t) (i & (NP - 1)) * (uint32_t) (2 * DB);
    };
    int ss = -1, sh = -1;   // the tokens whose sums, h this warp has seen to be there
    // ---- gate | up: h[t][k][r] = silu(gate row r of pick k . x[t]) (up row r . x[t])
#pragma unroll 1
    for (;;) {
        const int tt = id >> 11, q2 = 2 * q, now = id;
        const float* const xq = xs + tt * MZ_SL + 68 * lane;
        const bool up = lane >= 16;
        float g2[2];   // the gate row's and the up row's quarter
        bool more = false;
        m2_each<2>([&](auto pp) {
            constexpr int P = decltype(pp)::value;
            const uint32_t f = m5_here(W[P][0].x | W[P][1].x | (int) hd[P].x | (G5 ? HH[P][0].x | HH[P][1].x : 0), zero);
            const uint4 h4 = hd[P];
            if constexpr (P == 0) {
                row(c_1, uh + at + QO + 32 * q, uh + at, f);
            } else {
                if (ss < 0) mz_until(&fp, 1);
                n = next(f), more = n < GU;
                id = more ? gid(n) : 0;
                at = place(id, ps[(id >> 8) & 31]);
                const uint8_t *p = gh + at + QO + 32 * q, *ph = gh + at;
                if (!more) {
                    i = n < ALL ? did(n - GU) : 0;
                    expert(i);
                    p = er + ol, ph = er + ob;   // (Q6_KX: the first of its high bits in the header's place)
                }
                row(c_0, p, ph, f);
            }
            const float* const xf = xq + (int) f;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float4 xa = *(const float4*) (xf + 4 * l), xb = *(const float4*) (xf + 32 + 4 * l);
                float4 c, d;
                mz_dec<TYG>(my_of(W[P][l >> 2], l & 3), G5 ? my_of(HH[P][l >> 2], l & 3) : 0u, q2, c, d);
                a0 = xp_mac(a0, c, xa), a1 = xp_mac(a1, d, xb);
            }
            if (tt > ss) mz_until(fs + tt, 1), ss = tt;
            g2[P] = xp_end(h4, cut, a0, a1, xq[64], xq[65]);
        });
        const float ga = g2[0], ua = g2[1];
        if (lane == 0) ((volatile int*) cur)[w] = n;
        // warp_sum's tree for both at once: lanes 0..15 end with the gate's sum, 16..31 with up's
        float v = up ? ua : ga;
        v += __shfl_xor_sync(0xffffffffu, up ? ga : ua, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float o = __shfl_xor_sync(0xffffffffu, v, 16), r = my_silu(v) * o;
        if (lane == 0) hn[now] = r;
        if (!more) break;
    }
    // ---- down: y[t][r] = sum over the picks k of wsel[t][k] (row r of pick k . h[t][k]), plus sigmoid(gs) (the shared expert's row r . shh[t])
    int2 sw[2];
    uint32_t sd[2] = {0u, 0u}, dd[2] = {0u, 0u};
    uint2 sv[2];
    auto drow = [&](auto rr, bool low, uint32_t f) {   // row R of the pair at er (low: its low bits and the first load of its header or high bits too)
        constexpr int R = decltype(rr)::value;
        const uint8_t *p = m2_after(er + ol, f, zero), *c = m2_after(er + ob, f, zero);
        if (low) W[R][0] = m2_ld4<R * DB>(p), W[R][1] = m2_ld4<R * DB + 16>(p);
        if constexpr (D6) {
            if (low) HH[R][0] = m2_ld4<R * DB>(c);
            HH[R][1] = m2_ld4<R * DB + 16>(c), sv[R] = m2_ld2<R * DB>(m2_after(er + ov, f, zero));
            dd[R] = my_ld2b(m2_after(er + 208 + R * DB, f, zero));
        } else {
            if (low) hd[R] = u4(m2_ld4<R * DB>(c));
            if (low || !G5) HH[R][0] = m2_ld4<R * DB + 16>(c), HH[R][1] = m2_ld4<R * DB + 32>(c);
        }
        const int m = i & (NP - 1);
        const size_t so = (size_t) (2 * m + R) * srb;
        const uint2 e = m2_ld2<0>(m2_after(qs + so, f, zero));   // the shared expert's row
        sw[R] = make_int2((int) e.x, (int) e.y);
        sd[R] = my_ld2b(m2_after(ds + so, f, zero));
    };
    if constexpr (D6) HH[0][0] = make_int4((int) hd[0].x, (int) hd[0].y, (int) hd[0].z, (int) hd[0].w);   // (it came in the header's place)
    drow(c_0, false, 0u);
    if (ONE && w < 16) {   // h: this warp's sixteenth
        uint4 u;
        const uint4* const p = (const uint4*) hn + tid;
#pragma unroll 1
        for (unsigned c = 0;; ++c) {
            u = m2_cv(p);
            if (__all_sync(0xffffffffu, come(u))) break;
            if (c == FLOW_TRIES) __trap();
            m2_pause(100u);
        }
        put_h(hs, tid, u);
        __syncwarp();
        if (lane == 0) atomicAdd(&nst, 1);
    }
#pragma unroll 1
    while (n < ALL) {
        const int tt = i >> 10, pair = i, q2 = D6 ? 2 * (q & 1) : 2 * q;
        const float *const xq = xs + (tt + hs) * MZ_SL + 68 * lane, *const sp = xs + tt * MZ_SL + 32 * 68 + 8 * lane + 4 * sb;
        const bool odd = lane >= 16, sh8 = (lane & 8) != 0;   // odd: the half of the warp that ends with row 2 m + 1
        const float wk = ws[tt * 8 + sb];
        float v[2], s[2];
        m2_each<2>([&](auto pp) {
            constexpr int P = decltype(pp)::value;
            const uint32_t f = m5_here(W[P][0].x | W[P][1].x | HH[P][0].x | HH[P][1].x | sw[P].x | (int) (sd[P] | (D6 ? sv[P].x : hd[P].x) | (D6 ? dd[P] : 0u)), zero);
            const uint4 h4 = D6 ? make_uint4(0u, 0u, 0u, 0u) : hd[P];
            const uint2 s2 = D6 ? sv[P] : make_uint2(0u, 0u);
            const uint32_t e = (uint32_t) sw[P].x ^ 0x80808080u, d = (uint32_t) sw[P].y ^ 0x80808080u, sc = sd[P];
            if constexpr (P == 0) {
                drow(c_1, true, f);
                if (tt > sh) mz_until(fh + tt, 1), sh = tt;
            } else {
                n = next(f), i = n < ALL ? did(n - GU) : 0;
                expert(i);
                drow(c_0, true, f);
            }
            {   // the lane's 8 int8 of the shared expert's row
                const float4 x0 = *(const float4*) (sp + (int) f), x1 = *(const float4*) (sp + (int) f + 4);
                const float2 e0 = xp_h2b(e & 0x00FF00FFu, 0x80808080u), e1 = xp_h2b((e >> 8) & 0x00FF00FFu, 0x80808080u);
                const float2 f0 = xp_h2b(d & 0x00FF00FFu, 0x80808080u), f1 = xp_h2b((d >> 8) & 0x00FF00FFu, 0x80808080u);
                float z = xp_mac(0.f, make_float4(e0.x, e1.x, e0.y, e1.y), x0);
                z = xp_mac(z, make_float4(f0.x, f1.x, f0.y, f1.y), x1);
                s[P] = fmaf(xp_h2(sc).x, z, 0.f);
            }
            const float* const xf = xq + (int) f;
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float4 xa = *(const float4*) (xf + 4 * l), xb = *(const float4*) (xf + 32 + 4 * l);
                const int z = D6 ? l >> 2 : 0;   // Q6_K: 16 values a scale
                float4 c, g;
                mz_dec<TYD>(my_of(W[P][l >> 2], l & 3), my_of(HH[P][l >> 2], l & 3), q2, c, g);
                a[z] = xp_mac(a[z], c, xa), a[2 + z] = xp_mac(a[2 + z], g, xb);
            }
            if constexpr (D6) {   // (moe_down_run's)
                const uint32_t k = __byte_perm(s2.x, s2.y, cut.pk) ^ 0x80808080u;
                const float2 p = xp_h2b(k & 0x00FF00FFu, 0x80808080u), c = xp_h2b((k >> 8) & 0x00FF00FFu, 0x80808080u);   // (c0, c2), (c1, c3)
                v[P] = __fmul_rn(wk, __fmul_rn(xp_h2(dd[P]).x, fmaf(c.y, a[3], fmaf(p.y, a[2], fmaf(p.x, a[0], __fmul_rn(c.x, a[1]))))));
            } else {
                v[P] = __fmul_rn(wk, xp_end(h4, cut, a[0], a[2], xq[64], xq[65]));
            }
        });
        // warp_sum's tree for all at once: lanes 0..7 end with row 2 m's experts, 8..15 with its shared expert, 16..23 and 24..31 with row 2 m + 1's
        float p = odd ? v[1] : v[0];
        p += __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 16);
        float e = odd ? s[1] : s[0];
        e += __shfl_xor_sync(0xffffffffu, odd ? s[0] : s[1], 16);
        const float give = sh8 ? p : e;
        p = sh8 ? e : p;
        p += __shfl_xor_sync(0xffffffffu, give, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        float r = 0.f + p;
        r = fmaf(gsh[tt], __shfl_xor_sync(0xffffffffu, p, 8), r);
        if ((lane & 15) == 0) y[(size_t) t0 * N + 2 * pair + (lane >> 4)] = __float2half(gsh[tt] < 0.f ? 0.f : r);
    }
}

// words of state a card keeps between launches: h, then mf
constexpr int kH = 2 * LEAP_T * N, kState = kH + 64;

inline bool takes(int64_t t1, int64_t t2) { return (t1 == T_Q4_K || t1 == T_Q5_K) && (t2 == T_Q5_K || t2 == T_Q6_KX); }

template <int TYG, int TYD>
inline void launch(const Args& a, cudaStream_t st) {
    const MoezPlan p = moez_plan(a.T, SMS);
    const size_t sm = moez_sm(p);
    if (p.T0 == 1) stream_kernel<TYG, TYD, 1><<<SMS, 17 * 32, sm, st>>>(a, p, 0u);
    else if (p.T0 == 2) stream_kernel<TYG, TYD, 2><<<SMS, 17 * 32, sm, st>>>(a, p, 0u);
    else if (p.T0 == 3) stream_kernel<TYG, TYD, 3><<<SMS, 17 * 32, sm, st>>>(a, p, 0u);
    else stream_kernel<TYG, TYD, 4><<<SMS, 17 * 32, sm, st>>>(a, p, 0u);
}

}  // namespace gguf_moe_stream

/// words of state gguf_moe_stream_run needs: the first gguf_moe_stream_ones() all ones at first, the others 0
inline int64_t gguf_moe_stream_state() { return gguf_moe_stream::kState; }
inline int64_t gguf_moe_stream_ones() { return gguf_moe_stream::kH; }

/// gguf_moe_window_run for 1-8 rows on a card with 56 SMs: the same arguments, without the numbers of blocks of gu and dn.
/// scr: gguf_moe_window_scratch() words; state: see above, kept between calls and used by one stream at a time.
inline void gguf_moe_stream_run(tvm::ffi::TensorView x, tvm::ffi::TensorView rw, tvm::ffi::TensorView sgw, tvm::ffi::TensorView sgu, tvm::ffi::TensorView sdn,
                                tvm::ffi::TensorView w1, tvm::ffi::TensorView w2, tvm::ffi::TensorView ntok, tvm::ffi::TensorView scr, tvm::ffi::TensorView state,
                                tvm::ffi::TensorView out, int64_t type1, int64_t type2, int64_t use_ntok, int64_t blocks_in) {
  using namespace host;
  namespace win = gguf_moe_window;
  using namespace gguf_moe_stream;
  auto device = SymbolicDevice{};
  const auto f16 = DLDataType{kDLFloat, 16, 1};
  const auto u8 = DLDataType{kDLUInt, 8, 1};
  const auto i32 = DLDataType{kDLInt, 32, 1};
  auto T_ = SymbolicSize{"T"}, S = SymbolicSize{"scratch"}, St = SymbolicSize{"state"}, SU = SymbolicSize{"su"}, SD = SymbolicSize{"sd"};
  CHECK_HOST(takes(type1, type2)) << "gguf_moe_stream: types " << type1 << " / " << type2;
  TensorMatcher({T_, N}).with_dtype(f16).with_device(device).verify(x);
  TensorMatcher({T_, N}).with_dtype(f16).with_device(device).verify(out);
  TensorMatcher({win::kNE, N}).with_dtype(f16).with_device(device).verify(rw);
  TensorMatcher({N}).with_dtype(f16).with_device(device).verify(sgw);
  TensorMatcher({2 * win::kSI, SU}).with_dtype(u8).with_device(device).verify(sgu);
  TensorMatcher({N, SD}).with_dtype(u8).with_device(device).verify(sdn);
  TensorMatcher({win::kNE, 512, 8 * (type1 == T_Q4_K ? 144 : 176)}).with_dtype(u8).with_device(device).verify(w1);
  TensorMatcher({win::kNE, N, type2 == T_Q5_K ? 176 : 224}).with_dtype(u8).with_device(device).verify(w2);
  TensorMatcher({S}).with_dtype(i32).with_device(device).verify(scr);
  TensorMatcher({St}).with_dtype(i32).with_device(device).verify(state);
  const int T = (int)T_.unwrap();
  CHECK_HOST(T >= 1 && T <= LEAP_T && S.unwrap() >= win::Scr::total && St.unwrap() >= kState) << "gguf_moe_stream: 1-8 rows";
  CHECK_HOST(SD.unwrap() >= 272 && sdn.stride(0) % 16 == 0) << "gguf_moe_stream: shared expert's down rows";
  auto* I = static_cast<int*>(scr.data_ptr());
  auto* F = reinterpret_cast<float*>(I);
  auto* Z = static_cast<unsigned*>(state.data_ptr());
  const auto st = LaunchKernel::resolve_device(device.unwrap());
  const int* nt = use_ntok ? static_cast<const int*>(ntok.data_ptr()) : nullptr;
  const auto* X = static_cast<const __half*>(x.data_ptr());
  const win::In p{X, static_cast<const __half*>(rw.data_ptr()), static_cast<const __half*>(sgw.data_ptr()), static_cast<const uint8_t*>(sgu.data_ptr()),
                  (long)sgu.stride(0), F + win::Scr::lg, F + win::Scr::hsh, F + win::Scr::sg, T};
  int* sel = I + win::Scr::order;  // the window kernel's list of pairs is not needed here
  win::in_kernel<<<dim3((int)blocks_in, (T + 3) / 4), 256, 0, st>>>(p);
  win::route_kernel<true><<<1, max(T, 4) * 32, 0, st>>>(p.lg, nt, T, F + win::Scr::wt, sel, nullptr, nullptr, p.sg);
  const Args a{static_cast<const uint8_t*>(w1.data_ptr()), static_cast<const uint8_t*>(w2.data_ptr()), static_cast<const uint8_t*>(sdn.data_ptr()), sel,
               F + win::Scr::wt, p.hsh, p.sg, X, reinterpret_cast<float*>(Z), static_cast<__half*>(out.data_ptr()), Z + kH, T, (int)sdn.stride(0)};
  if (type1 == T_Q4_K) {
    if (type2 == T_Q5_K) launch<T_Q4_K, T_Q5_K>(a, st);
    else launch<T_Q4_K, T_Q6_KX>(a, st);
  } else {
    if (type2 == T_Q5_K) launch<T_Q5_K, T_Q5_K>(a, st);
    else launch<T_Q5_K, T_Q6_KX>(a, st);
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
