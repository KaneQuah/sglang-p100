// Qwen4's hyper-connection step for 1-4 rows on a P100 in one launch: the combine of what a half layer gave, the mix, and
// the first products of the next half layer.
//
//   new[t, s, j] = res[t, s, j] + 2 sigmoid(inj[t, s] / 4) y[t, j]                                 (hc_combine_inj_pascal_run)
//   xn           = new / rms(new[t, s]) * nw
//   d[t, r]      = silu(dot(xn[t], down[r]) / 4)   r < 256;   new_inj[t, i] = dot(xn[t], down[256 + i])
//   mixed[t, j]  = mean_s sigmoid(dot(d[t], up[s, j])) xn[t, s, j]                                (hc_fused_pascal_q8_run)
//   and then     rows of one or two Q8_0R matrices times mixed                                    (q8r_mvg)
//   or           the MoE block's router logits, picks, shared gate|up rows and shared gate        (gguf_moe_window's in, route)
//
// The separate launches each wait for their rows before they multiply and for the last block before the next one starts.
// Here a block asks for the rows of the next step while it still works on this one, and a word says by itself that it has
// been written. A block owns 64 of every 512 columns and a seventh of the rows of `down`.
//
// Covers: 4 streams of 2,048 columns, low rank 256, Q8_0 weights with fp32 scales (srt/pascal/hc_mix.py, pack_fused), and
// a card with exactly 56 SMs, because the blocks wait for each other and take one SM each. hc_mix_pascal.cuh takes every
// other case, and more rows.
//
// This is 404 Engine's k_w_mix5 (https://github.com/junkgpulab/404-engine, commit 373bc238, engine-q4e/src/q4e_mix5.cuh
// and the files it includes) without its exchange between the cards, adapted to fp16 activations, a residual that gets a
// new place, and this tree's weight layouts. License: ../pascal_flow.cuh. Comments in its long lines are theirs.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

#include "../pascal_flow.cuh"

namespace sglang {
namespace hc_step_pascal {

using namespace pascal_flow;

constexpr int HC = 4, N = 2048, D = HC * N, LR = 256, MAXT = 4;                       // streams, columns, all columns, low rank, most rows
constexpr int WB = 20, NB = 56, R8 = 8, G = NB / R8, MD = LR + HC, PW = MD * 128;     // warps, blocks, ranges of columns, groups of rows, rows of down, words of a token's parts
constexpr int O_L = N, O_S = O_L + G * LR, O_D = O_S + G * HC * 64, TW = O_D + 512;   // a token's words: mixed [2048], silu(d) [7][256], sums of squares [7][4][64], (token 0) blocks that are through [8][64]
constexpr int NE = 256, NS = 256;                                                     // experts; rows of the shared expert's gate, and of its up
static_assert(TW == 48 * 128, "hc_step: the shares");
// clocks a warp stands before it looks for words for the first time (its own block has just written its part, and a word takes 500 clocks and more to get there), and between two looks
constexpr unsigned POLL_FIRST = 250, POLL_NEXT = 250;

// words of state a card keeps between launches. All ones at first: p [MAXT][PW], the parts of d's rows [260][lane 32][stream 4], cleared by the one warp that reads them; w [2][MAXT][TW]: launch n
// writes half n & 1 and clears the other (its readers have ended); lg [MAXT][NE], router logits, cleared by their reader. Then 0 at first: mf [NB], 16 x launches made + the last one's tokens
struct State {
    static constexpr int p = 0, w = p + MAXT * PW, lg = w + 2 * MAXT * TW, mf = lg + MAXT * NE, total = mf + 64;
};

struct Mix {
    const __half *y, *res;           // [T][N], [T][D]
    const float *inj, *nw;           // [T][HC], [D]
    const int8_t *dq, *uq;           // [MD][D], [D][LR]
    const float *dsc, *usc;          // [MD][D / 32], [D][LR / 32]
    __half *new_res, *mixed;         // [T][D] (null: the residual stays as it is), [T][N]
    float* new_inj;                  // [T][HC]
    unsigned *p, *w, *mf;            // State
    float eps;
};
// What follows. Rows are Q8_0R: N int8, then N / 32 fp16 scales
struct Next {
    const uint8_t* q[2];             // M rows of q[0], q[1] (n0 of them in q[0], an even number); or the shared expert's gate rows, then its up rows, in q[0]
    long rb[2];                      // bytes from a row to the next
    __half* out[2];                  // [T][n0], [T][M - n0]
    int M, n0, wn;                   // wn: how many of a block's warps share the rows
    const __half *rw, *sgw;          // router [NE][N] (null: not a MoE block) and the shared expert's gate [N]
    unsigned* lg;                    // State
    float *sg, *wt, *hsh;            // [T], [T][8], [T][NS]
    int* sel;                        // [T][8]
    const int* ntok;                 // rows from *ntok on are padding (null: none)
};

// 4 signed bytes as floats, each in one issue slot (I2F with a byte selector: a unit of its own, 4 clocks each). Few products a weight: the top byte by SHR, IADD and FADD
template <int K>
__device__ __forceinline__ float i8f(uint32_t w) {
    float f;
    asm("{\n\t.reg .b32 t;\n\tbfe.s32 t, %1, %2, 8;\n\tcvt.rn.f32.s32 %0, t;\n\t}" : "=f"(f) : "r"(w), "n"(8 * K));
    return f;
}
template <bool FEW>
__device__ __forceinline__ float4 s8x4(uint32_t w) {
    if constexpr (FEW) return make_float4(i8f<0>(w), i8f<1>(w), i8f<2>(w), __int_as_float(((int) w >> 24) + 0x4B400000) - 12582912.f);
    else return make_float4(i8f<0>(w), i8f<1>(w), i8f<2>(w), i8f<3>(w));
}
__device__ __forceinline__ void fma4(float& s, const float4& f, const float4& x) {
    s = fmaf(f.x, x.x, s);
    s = fmaf(f.y, x.y, s);
    s = fmaf(f.z, x.z, s);
    s = fmaf(f.w, x.w, s);
}
__device__ __forceinline__ uint32_t word(const int4& q, int k) { return (uint32_t) (k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w); }
__device__ __forceinline__ float h2f(uint32_t u) { return __half22float2(*(const __half2*) &u).x; }
__device__ __forceinline__ float4 h4f(uint2 u) {
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 f4i(const int4& v) { return make_float4(__int_as_float(v.x), __int_as_float(v.y), __int_as_float(v.z), __int_as_float(v.w)); }
// a value as a word that somebody waits for (a NaN with XNONE's bits becomes the card's own NaN: nobody waits for ever)
__device__ __forceinline__ unsigned bits(float v) {
    const unsigned u = __float_as_uint(v);
    return u == XNONE ? 0x7FFFFFFFu : u;
}

// asks for the K words of 16 bytes until all of the warp's have come
template <int K, class F>
__device__ __forceinline__ void poll(uint4 (&u)[K], F ask) {
    m2_pause(POLL_FIRST);
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
        ask(u);
        bool ok = true;
#pragma unroll
        for (int j = 0; j < K; ++j) ok = ok && come(u[j]);
        if (__all_sync(0xffffffffu, ok)) break;
        if (n == FLOW_TRIES) __trap();
        m2_pause(POLL_NEXT);
    }
}
// sigmoid of K numbers, 1.f / d the quick way nvcc has for every d below 2^126, and all K at once. (Its own code asks and jumps for each)
template <int K>
__device__ __forceinline__ void sigmoid(const float (&x)[K], float (&y)[K]) {
    float d[K];
    bool big = false;
#pragma unroll
    for (int i = 0; i < K; ++i) d[i] = 1.f + __expf(-x[i]);
#pragma unroll
    for (int i = 0; i < K; ++i) {
        float r;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d[i]));
        y[i] = fmaf(r, -fmaf(d[i], r, -1.f), r);
        big = big || !(d[i] < 0x1p126f);
    }
    if (__builtin_expect(__any_sync(0xffffffffu, big), 0))
#pragma unroll
        for (int i = 0; i < K; ++i) y[i] = 1.f / d[i];
}
__device__ __forceinline__ int ticket(int* tk, int lane) {
    unsigned n = 0;
    if (lane == 0) n = atomicInc((unsigned*) tk, 0x7FFFFFFFu);
    return (int) __shfl_sync(0xffffffffu, n, 0);
}
// both rows' sums over the warp: row 0's at lane 0, row 1's at lane 16
template <int TT>
__device__ __forceinline__ void pair_sums(const float (&a)[2][TT], int lane, float (&s)[TT]) {
    const bool h = lane & 16;
#pragma unroll
    for (int t = 0; t < TT; ++t) s[t] = (h ? a[1][t] : a[0][t]) + __shfl_xor_sync(0xffffffffu, h ? a[0][t] : a[1][t], 16);
#pragma unroll
    for (int o = 8; o; o >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[t] += __shfl_xor_sync(0xffffffffu, s[t], o);
}

// The eight largest of 256 softmax values, of equal ones the lowest index first, and each divided by their sum: each lane sorts its own eight, then pairs of lanes keep the best eight of both, five
// times. A key: the value's bits (never negative) above 255 - index. lt: this lane's logits, 32 words apart
__device__ __forceinline__ void cx(uint2& a, uint2& b) {   // a: the larger key. (x: 255 - index, y: the value)
    const bool c = a.y > b.y || (a.y == b.y && a.x >= b.x);
    const uint2 u = a, v = b;
    a.x = c ? u.x : v.x, a.y = c ? u.y : v.y, b.x = c ? v.x : u.x, b.y = c ? v.y : u.y;
}
__device__ __forceinline__ void picks(unsigned* lt, int lane, bool padding, int* sel, float* wt) {
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {   // (first a rehearsal on made-up numbers: it brings the code in while the logits are made)
        float v[8];
        if (pass) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned u = m2_cv(lt + 32 * j);
#pragma unroll 1
                for (unsigned n = 0; u == XNONE; ++n) {
                    if (n == 1u << 27) __trap();
                    u = m2_cv(lt + 32 * j);
                }
                lt[32 * j] = XNONE;
                v[j] = __uint_as_float(u);
                if (v[j] != v[j]) v[j] = -1e30f;
            }
        } else {
            const float f = 0.01f * (float) (lane + 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = f + (float) j;
        }
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, v[j]);
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            s += v[j];
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        uint2 k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = make_uint2(255u - (lane + 32 * j), __float_as_uint(v[j] / s));
        // Batcher's merge exchange for eight
        cx(k[0], k[4]), cx(k[1], k[5]), cx(k[2], k[6]), cx(k[3], k[7]);
        cx(k[0], k[2]), cx(k[1], k[3]), cx(k[4], k[6]), cx(k[5], k[7]);
        cx(k[2], k[4]), cx(k[3], k[5]);
        cx(k[0], k[1]), cx(k[2], k[3]), cx(k[4], k[5]), cx(k[6], k[7]);
        cx(k[1], k[4]), cx(k[3], k[6]);
        cx(k[1], k[2]), cx(k[3], k[4]), cx(k[5], k[6]);
#pragma unroll 1
        for (int o = 16; o; o >>= 1) {
            uint2 p[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) p[j].x = __shfl_xor_sync(0xffffffffu, k[j].x, o), p[j].y = __shfl_xor_sync(0xffffffffu, k[j].y, o);
#pragma unroll
            for (int j = 0; j < 8; ++j) {   // the larger of k[j] and the other's 7 - j: the best eight of both, rising and then falling
                const uint2 q = p[7 - j];
                const bool c = k[j].y > q.y || (k[j].y == q.y && k[j].x >= q.x);
                k[j].x = c ? k[j].x : q.x, k[j].y = c ? k[j].y : q.y;
            }
            cx(k[0], k[4]), cx(k[1], k[5]), cx(k[2], k[6]), cx(k[3], k[7]);
            cx(k[0], k[2]), cx(k[1], k[3]), cx(k[4], k[6]), cx(k[5], k[7]);
            cx(k[0], k[1]), cx(k[2], k[3]), cx(k[4], k[5]), cx(k[6], k[7]);
        }
        float ws = 0.f, pv = 0.f;
        unsigned pi = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float m = __uint_as_float(k[j].y);
            ws += m;
            if (lane == j) pv = m, pi = k[j].x;
        }
        if (pass && lane < 8) sel[lane] = padding ? 0 : (int) (255u - pi), wt[lane] = padding ? 0.f : pv / ws;
    }
}

// How a warp asks for rows: all loads of a warp share one counter, and whoever uses one waits for all it has asked for by then. So rows come in units of 1 KB a warp (two rows, 16 bytes a lane of
// each), and the next unit is asked for when the one before has come (m2_after), just before its dots
template <int TT, bool FEW = (TT < 3)>
__global__ void __launch_bounds__(WB * 32) step_kernel(const Mix a_, const Next na, unsigned zero) {
    static_assert(TT >= 1 && TT <= MAXT, "hc_step: 1 to 4 rows");
    constexpr int KP = N + N / 8, XP = 68, XS = 16 * XP, LP = LR + LR / 8, NW = WB * NB, NR = NE + 1, TS = 12;   // TS: the first of the 8 warps that stage x
    constexpr int KS = (16 * TT + WB - 1) / WB;   // pieces of mixed (512 bytes) a warp stages at most
    static_assert(2 * TT <= TS && 2 * WB * G >= MD + G, "hc_step: the warps' shares");
    static_assert(NW >= TT * MD && (TT * KP + 4) * 4 <= 48 * 1024 && XS + LP <= KP, "hc_step: rows of d, shared memory");
    static_assert((WB - 1) * NB >= NR + NS, "hc_step: the last warp has no item of a MoE block");
    extern __shared__ __align__(16) float xs[];   // x [TT][stream 4][chunk 4][XP], behind it silu(d) [TT][LP]; then mixed [TT][KP]
    __shared__ int tk;
    __shared__ unsigned hf;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x, m = b & (R8 - 1), g = b >> 3;
    const bool rt = na.rw != nullptr, cb = w < 2 * TT, sg = w >= TS, idle = !cb && !sg;
    const uint4 none = make_uint4(XNONE, XNONE, XNONE, XNONE);

    // ---- A. the inputs at this block's columns, the others asleep. Warps 2 t, 2 t + 1: token t, 4 columns a lane
    const int t0 = w >> 1, qi = (w & 1) * 32 + lane, col = 512 * (qi >> 4) + 64 * m + 4 * (qi & 15);
    int4 sig;
    uint2 sy, sro[HC];
    unsigned m0;
    if (cb) {
        const __half* const pr = a_.res + t0 * D + col;
        sy = m2_ld2<0>(a_.y + t0 * N + col);
        sro[0] = m2_ld2<0>(pr), sro[1] = m2_ld2<N * 2>(pr), sro[2] = m2_ld2<N * 4>(pr), sro[3] = m2_ld2<N * 6>(pr);
        sig = m2_ld4<0>(a_.inj + t0 * HC);
        m0 = m5_ld1<0>(a_.mf + b);
    }
    __syncthreads();

    // ---- d: a warp two rows of all four streams; a lane stream ds, half dh of the chunks, 16 columns of a chunk in each of two chunks (units)
    const int ds = lane >> 3, dh = (lane >> 2) & 1, di4 = lane & 3, r0 = g + G * 2 * w, r1 = r0 + G;
    int4 dq[2][2];
    uint2 dw;
    auto ask_d = [&](auto pace) {
        const int a0 = min(r0, MD - 1), a1 = min(r1, MD - 1);
        const int8_t* const p = a_.dq + 1024 * dh + 64 * m + 16 * di4;
        const int8_t *const p0 = p + (size_t) (a0 * HC + ds) * N, *const p1 = p + (size_t) (a1 * HC + ds) * N;
        dw = m2_ld2<0>((const uint2*) a_.dsc + ((di4 >> 1 ? a1 : a0) * HC + ds) * (N >> 6) + 8 * (2 * dh + (di4 & 1)) + m);   // two scales: this range's two blocks of 32 columns in one chunk
        dq[0][0] = m2_ld4<0>(p0);
        if constexpr (decltype(pace)::value) {
            dq[1][0] = m2_ld4<0>(m2_after(p1, (uint32_t) dq[0][0].x, zero));
            dq[0][1] = m2_ld4<512>(m2_after(p0, (uint32_t) dq[1][0].x, zero));
            dq[1][1] = m2_ld4<512>(m2_after(p1, (uint32_t) dq[0][1].x, zero));
        } else dq[1][0] = m2_ld4<0>(p1), dq[0][1] = m2_ld4<512>(p0), dq[1][1] = m2_ld4<512>(p1);
    };
    const std::integral_constant<int, 0> c_0;
    const std::integral_constant<int, 1> c_1;

    // ---- up's rows for two columns of mixed: 16 lanes a column (cl), a lane a pair of streams (pr) and a part of 32 (pt)
    const int cl = lane >> 4, pr = (lane >> 3) & 1, pt = lane & 7, st = 2 * pr + (pt & 1), up = g + G * w;
    const bool hu = up < N / R8 / 2;
    const int uc = 2 * (hu ? up : 0) + cl, ucol = 512 * (uc >> 6) + 64 * m + (uc & 63);
    int4 uq[2][2];
    uint2 usc;   // two scales: lanes pt and pt ^ 1 hold those of parts pt & 6 and pt | 1, the even one of the pair's first stream, the odd one of its second
    auto ask_up = [&](auto h, uint32_t v) {   // a unit, once v has come
        constexpr int H = decltype(h)::value;
        const int8_t* const p = m2_after(a_.uq + (size_t) (2 * pr * N + ucol) * LR + 32 * pt, v, zero);
        uq[0][H] = m2_ld4<16 * H>(p), uq[1][H] = m2_ld4<16 * H + N * LR>(p);
        if (H == 0) usc = m2_ld2<0>(m2_after((const uint2*) a_.usc + (size_t) (st * N + ucol) * (LR >> 6) + (pt >> 1), v, zero));
    };

    // ---- B. the combine and the sums of squares of its eight chunks of 32 columns a stream; meanwhile rows of down for the warps that have no part in the next two steps
    const int ss = (w - TS) >> 1, sq = ((w - TS) & 1) * 32 + lane;   // the 8 warps that stage x: a stream and 4 columns a lane
    int4 snv;
    if (cb) {
        if (tid == 0) hf = m0;
        const float4 ig = f4i(sig), y = h4f(sy);
        const float gx[HC] = {ig.x * (1.f / HC), ig.y * (1.f / HC), ig.z * (1.f / HC), ig.w * (1.f / HC)};
        float gt[HC];
        sigmoid(gx, gt);
        const float f[4] = {y.x * 2.f, y.y * 2.f, y.z * 2.f, y.w * 2.f};
        float4 q[HC];
        float z[HC][4];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4 r = h4f(sro[s]);
            q[s] = make_float4(fmaf(f[0], gt[s], r.x), fmaf(f[1], gt[s], r.y), fmaf(f[2], gt[s], r.z), fmaf(f[3], gt[s], r.w));
            z[s][0] = q[s].x * q[s].x, z[s][1] = q[s].y * q[s].y, z[s][2] = q[s].z * q[s].z, z[s][3] = q[s].w * q[s].w;
        }
        // lanes 4, 2, 1 apart; every step a lane keeps half of what it has
        const bool h4 = lane & 4, h2 = lane & 2, h1 = lane & 1;
        float a[2][4], c[4], d[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) a[i][e] = (h4 ? z[2 + i][e] : z[i][e]) + __shfl_xor_sync(0xffffffffu, h4 ? z[i][e] : z[2 + i][e], 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) c[e] = (h2 ? a[1][e] : a[0][e]) + __shfl_xor_sync(0xffffffffu, h2 ? a[0][e] : a[1][e], 2);
#pragma unroll
        for (int e = 0; e < 2; ++e) d[e] = (h1 ? c[2 * e + 1] : c[2 * e]) + __shfl_xor_sync(0xffffffffu, h1 ? c[2 * e] : c[2 * e + 1], 1);
        const float v = d[0] + d[1], v2 = v + __shfl_xor_sync(0xffffffffu, v, 1);
        unsigned* const Wc = a_.w + (size_t) ((m0 >> 4) & 1u) * MAXT * TW;
        if (!h1) Wc[t0 * TW + O_S + g * HC * 64 + (2 * h4 + h2) * 64 + 16 * (qi >> 4) + 2 * m + ((qi >> 3) & 1)] = bits(v2);
#pragma unroll
        for (int s = 0; s < HC; ++s) *(float4*) (xs + t0 * XS + (4 * s + (qi >> 4)) * XP + 4 * (qi & 15) + 4 * ((qi & 15) >> 3)) = q[s];
        if (g == t0 && a_.new_res != nullptr) {
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                uint2 o;
                ((__half2*) &o)[0] = __floats2half2_rn(q[s].x, q[s].y), ((__half2*) &o)[1] = __floats2half2_rn(q[s].z, q[s].w);
                *(uint2*) (a_.new_res + t0 * D + s * N + col) = o;
            }
        }
    } else {
        if (sg) snv = m2_ld4<0>(a_.nw + ss * N + 512 * (sq >> 4) + 64 * m + 4 * (sq & 15));
        ask_d(c_1);
    }
    if (tid == 0) tk = na.wn;
    __syncthreads();   // the new residual of this block's columns is in shared memory, their sums of squares are on their way
    const unsigned mh = hf;
    unsigned* const W = a_.w + (size_t) ((mh >> 4) & 1u) * MAXT * TW;

    // ---- C. the norms and x: a warp half a stream, all tokens: 8 lanes a token, a chunk of 256 columns each
    if (sg) {
        const unsigned* const ps = W + O_S + (g * HC + ss) * 64 + 8 * (lane & 7);
        uint4 pv[2];
        poll(pv, [&](uint4 (&v)[2]) {
            const uint4* const p = (const uint4*) (ps + min(lane >> 3, TT - 1) * TW);
            v[0] = m2_cv(p), v[1] = m2_cv(p + 1);
        });
        const float4 nv = f4i(snv), x = as_f4(pv[0]), y = as_f4(pv[1]);
        const float v = ((x.x + y.x) + (x.z + y.z)) + ((x.y + y.y) + (x.w + y.w));
        float a = v;
#pragma unroll
        for (int o = 4; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        const float q = rsqrtf(a / N + a_.eps);
        float rq[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) rq[t] = __shfl_sync(0xffffffffu, q, 8 * t);
        float4* const p = (float4*) (xs + (4 * ss + (sq >> 4)) * XP + 4 * (sq & 15) + 4 * ((sq & 15) >> 3));
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float4 r = p[t * (XS / 4)];
            p[t * (XS / 4)] = make_float4(r.x * rq[t] * nv.x, r.y * rq[t] * nv.y, r.z * rq[t] * nv.z, r.w * rq[t] * nv.w);
        }
    } else if (cb) {   // (behind the others' loads for the sums)
        m2_pause(120), ask_d(c_0);
    } else if (hu) {
        ask_up(c_0, (uint32_t) dq[1][1].x);
        ask_up(c_1, (uint32_t) uq[1][0].x);
    }
    __syncthreads();   // x is there

    // ---- D. down's dots
    {
        const uint32_t f0 = m5_here(dq[0][0].x | dq[1][0].x | dq[0][1].x | dq[1][1].x | (int) (dw.x | dw.y), zero);
        const float* const xb = xs + (4 * ds + 2 * dh) * XP + 16 * di4 + 4 * (di4 >> 1) + (int) f0;
        float acc[2][2][TT];
        m2_each<2>([&](auto jj) {
            constexpr int j = decltype(jj)::value;
            if (hu && !idle) ask_up(jj, f0);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) acc[i][j][t] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 f[2] = {s8x4<FEW>(word(dq[0][j], k)), s8x4<FEW>(word(dq[1][j], k))};
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x4 = *(const float4*) (xb + t * XS + j * XP + 4 * k);
#pragma unroll
                    for (int i = 0; i < 2; ++i) fma4(acc[i][j][t], f[i], x4);
                }
            }
        });
        // a = fmaf(scale, sum, a) over the four chunks in turn: the lanes of chunks 0, 1 hand theirs to the lanes of 2, 3
        float* const po = (float*) a_.p + (r0 * 32 + 4 * m + di4) * HC + ds;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float s[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, dw.x, (lane & 28) + 2 * i + j), hi = __shfl_sync(0xffffffffu, dw.y, (lane & 28) + 2 * i + j);
                s[j] = __uint_as_float(di4 >> 1 ? hi : lo);
            }
            const bool out = dh && (i ? r1 : r0) < MD;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float h = __shfl_xor_sync(0xffffffffu, fmaf(s[1], acc[i][1][t], s[0] * acc[i][0][t]), 4);
                const float v = fmaf(s[1], acc[i][1][t], fmaf(s[0], acc[i][0][t], h));
                if (out) ((unsigned*) po)[t * PW + i * G * 128] = bits(v);
            }
        }
    }
    __syncthreads();   // (this block's parts are on their way)

    // ---- E. d: a (token, row) a warp: the sum over the 32 parts, every step a lane keeps half of what it has; the four streams; silu. The last four rows: the next inject
    if (const int n = w * NB + b; n < TT * MD) {
        const int t = n / MD, r = n - t * MD;
        uint4* const pl = (uint4*) (a_.p + t * PW) + r * 32 + lane;
        uint4 u[1];
        poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pl); });
        const float4 v = as_f4(u[0]);
        const bool h16 = lane & 16, h8 = lane & 8;
        const float a0 = (h16 ? v.z : v.x) + __shfl_xor_sync(0xffffffffu, h16 ? v.x : v.z, 16), a1 = (h16 ? v.w : v.y) + __shfl_xor_sync(0xffffffffu, h16 ? v.y : v.w, 16);
        float c = (h8 ? a1 : a0) + __shfl_xor_sync(0xffffffffu, h8 ? a0 : a1, 8);
#pragma unroll
        for (int o = 4; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        const float l = ((c + __shfl_sync(0xffffffffu, c, 8)) + __shfl_sync(0xffffffffu, c, 16)) + __shfl_sync(0xffffffffu, c, 24);
        if (r < LR) {
            const float y = my_silu(l * (1.f / HC));   // (lanes 0 .. 7 hold the same l)
            if (lane < G) W[t * TW + O_L + lane * LR + r] = bits(y);
        } else if (lane == 0) a_.new_inj[t * HC + r - LR] = l;
        *pl = none;
    }
    // ---- the next step's rows. Item w NB + b: a pair of rows, or a router row / a pair of the shared expert's gate and up
    int it = w * NB + b;
    const bool hn = rt ? it < NR + NS : w < na.wn, rr = rt && it < NR;
    int4 nq[2][4];     // two rows, 64 columns a lane: 16 of every 512
    uint32_t sn[2], sc[2];   // their scales, two a lane: the next pair's, this one's
    auto ask_pair = [&](auto u, int i, uint32_t v, bool real) {   // unit u (a chunk of 512 columns) of item i's two rows, with unit 0 the scales of both. Not real: the matrix's first words for all lanes
        constexpr int U = decltype(u)::value;
        const uint8_t *p0 = na.q[0], *p1 = p0;
        if (real) {
            const int r = rt ? i - NR : 2 * i, k = !rt && r >= na.n0;
            const long rb = k ? na.rb[1] : na.rb[0];   // (an index would put the arguments on the stack)
            p0 = (k ? na.q[1] : na.q[0]) + (r - (k ? na.n0 : 0)) * rb, p1 = p0 + (rt ? NS : 1) * rb;
        }
        const int at = real ? lane : 0;
        nq[0][U] = m2_ld4<512 * U>(m2_after(p0 + 16 * at, v, zero)), nq[1][U] = m2_ld4<512 * U>(m2_after(p1 + 16 * at, v, zero));
        if (U == 0) sn[0] = m5_ld1<N>(m2_after(p0 + 4 * at, v, zero)), sn[1] = m5_ld1<N>(m2_after(p1 + 4 * at, v, zero));
    };
    auto ask_next = [&](auto u, uint32_t v) {   // unit u of this warp's first item
        constexpr int U = decltype(u)::value;
        if (rr) {
            const uint2* const pw = m2_after((const uint2*) (it < NE ? na.rw + (size_t) it * N : na.sgw) + lane, v, zero);
            const uint2 a = m2_ld2<1024 * U>(pw), c = m2_ld2<1024 * U + 256>(pw), d = m2_ld2<1024 * U + 512>(pw), e = m2_ld2<1024 * U + 768>(pw);
            nq[U >> 1][2 * (U & 1)] = make_int4((int) a.x, (int) a.y, (int) c.x, (int) c.y), nq[U >> 1][2 * (U & 1) + 1] = make_int4((int) d.x, (int) d.y, (int) e.x, (int) e.y);
        } else ask_pair(u, it, v, true);
    };
    __syncthreads();   // (this block's d too)
    if (w >= WB - 2 * TT) {
        const int tl = (w - (WB - 2 * TT)) >> 1;
        const uint4* const pl = (const uint4*) (W + tl * TW + O_L + g * LR) + qi;
        uint4 u[1];
        poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pl); });
        *(uint4*) (xs + TT * XS + tl * LP + 4 * qi + 4 * (qi >> 3)) = u[0];
    }
    __syncthreads();   // silu(d) is there

    // ---- G. mixed at two columns
    if (hu) {
        const uint32_t f0 = m5_here(uq[0][0].x | uq[1][0].x | uq[0][1].x | uq[1][1].x | (int) (usc.x | usc.y), zero);
        const float* const lv = xs + TT * XS + 36 * pt + (int) f0;
        float acc[2][TT];
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[e][t] = 0.f;
        if (hn) ask_next(c_0, f0);
        m2_each<2>([&](auto hh) {
            constexpr int h = decltype(hh)::value;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 f[2] = {s8x4<FEW>(word(uq[0][h], k)), s8x4<FEW>(word(uq[1][h], k))};
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x4 = *(const float4*) (lv + t * LP + 16 * h + 4 * k);
#pragma unroll
                    for (int e = 0; e < 2; ++e) fma4(acc[e][t], f[e], x4);
                }
            }
        });
        // the eight parts' tree; every step a lane keeps half of what it has: first one of the two streams, then of the tokens. K4 tokens a lane are left
        constexpr int I2 = (TT + 1) / 2, K4 = (I2 + 1) / 2;
        const bool b0 = pt & 1, b1 = pt & 2, b2 = pt & 4;
        const float own = __uint_as_float(b0 ? usc.y : usc.x), other = __uint_as_float(__shfl_xor_sync(0xffffffffu, b0 ? usc.x : usc.y, 1));
        float pp[2][TT], v1[TT], v2[I2], v3[K4], gt[K4], tm[K4], y[K4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float sf = (pt & 1) == e ? own : other;
#pragma unroll
            for (int t = 0; t < TT; ++t) pp[e][t] = sf * acc[e][t];
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) v1[t] = (b0 ? pp[1][t] : pp[0][t]) + __shfl_xor_sync(0xffffffffu, b0 ? pp[0][t] : pp[1][t], 1);
#pragma unroll
        for (int i = 0; i < I2; ++i) {
            const float lo = v1[2 * i], hi = v1[2 * i + 1 < TT ? 2 * i + 1 : 2 * i];
            v2[i] = (b1 ? hi : lo) + __shfl_xor_sync(0xffffffffu, b1 ? lo : hi, 2);
        }
#pragma unroll
        for (int k = 0; k < K4; ++k) {
            const float lo = v2[2 * k], hi = v2[2 * k + 1 < I2 ? 2 * k + 1 : 2 * k];
            v3[k] = (b2 ? hi : lo) + __shfl_xor_sync(0xffffffffu, b2 ? lo : hi, 4);
        }
        sigmoid(v3, gt);
        const float* const xc = xs + (4 * st + (uc >> 6)) * XP + (uc & 63) + 4 * ((uc & 63) >> 5);   // (x: the new residual times the norm times this column's weight)
        auto tok = [&](int k) { return min(2 * min(2 * k + (int) b2, I2 - 1) + (int) b1, TT - 1); };
#pragma unroll
        for (int k = 0; k < K4; ++k) tm[k] = xc[tok(k) * XS], y[k] = tm[k] * gt[k];
#pragma unroll
        for (int e = 1; e < HC; ++e)
#pragma unroll
            for (int k = 0; k < K4; ++k) {
                const float q = fmaf(tm[k], gt[k], __shfl_up_sync(0xffffffffu, y[k], e == 2 ? 7 : 1));
                if (st == e) y[k] = q;
            }
        if (st == HC - 1)
#pragma unroll
            for (int k = 0; k < K4; ++k) {
                const float q = y[k] * (1.f / HC);
                const int t = tok(k);
                W[t * TW + ucol] = bits(q);
                a_.mixed[t * N + ucol] = __float2half(q);
            }
    } else if (hn) ask_next(c_0, 0u);
    __syncthreads();   // this block's words of mixed are on their way, everybody is through with x and silu(d)
    if (w == 0) {      // one warp looks for the blocks that are through
        if (lane < G) W[O_D + lane * 64 + b] = 0u;
        const uint4* const pd = (const uint4*) (W + O_D + g * 64) + min(lane, NB / 4 - 1);
        uint4 u[1];
        poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pd); });
    }
    __syncthreads();

    // ---- H. all of mixed
    {
        uint4 u[KS];
        auto src = [&](int k) { const int n = w + k * WB; return (const uint4*) (W + (n >> 4) * TW) + (n & 15) * 32 + lane; };
        auto got = [&](int k) { return w + k * WB < 16 * TT; };
#pragma unroll
        for (int k = 0; k < KS; ++k) u[k] = got(k) ? m2_cv(src(k)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (unsigned n = 0;; ++n) {
            bool ok = true;
#pragma unroll
            for (int k = 0; k < KS; ++k) ok = ok && come(u[k]);
            if (__all_sync(0xffffffffu, ok)) break;
            if (n == FLOW_TRIES) __trap();
#pragma unroll
            for (int k = 0; k < KS; ++k)
                if (got(k)) u[k] = m2_cv(src(k));
        }
#pragma unroll
        for (int k = 0; k < KS; ++k)
            if (got(k)) {
                const int n = w + k * WB, c = 4 * ((n & 15) * 32 + lane);
                *(uint4*) (xs + (n >> 4) * KP + c + 4 * (c >> 5)) = u[k];
            }
    }
    __syncthreads();   // mixed is there

    // ---- I. the next step: with the dots of unit j unit j + 1 is asked for
    if (rr) {   // a router row
        float v[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) v[t] = 0.f;
        const float* const xb = xs + 4 * lane + 4 * (lane >> 3);
        m2_each<4>([&](auto cc) {
            constexpr int c = decltype(cc)::value;
            const uint32_t f0 = m5_here(nq[c >> 1][2 * (c & 1)].x | nq[c >> 1][2 * (c & 1)].z | nq[c >> 1][2 * (c & 1) + 1].x | nq[c >> 1][2 * (c & 1) + 1].z, zero);
            const float* const xc = xb + (int) f0;
            if constexpr (c < 3) ask_next(std::integral_constant<int, c + 1>{}, f0);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int4 q = nq[c >> 1][2 * (c & 1) + (u >> 1)];
                const float4 f = h4f(u & 1 ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y));
#pragma unroll
                for (int t = 0; t < TT; ++t) fma4(v[t], f, *(const float4*) (xc + t * KP + 576 * c + 144 * u));
            }
        });
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int t = 0; t < TT; ++t) v[t] += __shfl_xor_sync(0xffffffffu, v[t], o);
        if (lane == 0) {
            const int tn = it == NE && na.ntok != nullptr ? *na.ntok : TT;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (it < NE) na.lg[t * NE + it] = bits(__half2float(__float2half(v[t])));   // the separate router's logits are fp16
                else na.sg[t] = t < tn ? 1.f / (1.f + __expf(-v[t])) : -1.f;
            }
        }
    } else if (hn) {
        const float* const xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll 1
        for (;;) {
            int nx = 0;
            bool more = false;
            if (!rt) nx = ticket(&tk, lane) * NB + b, more = 2 * nx < na.M;
            float a[2][TT], v[TT];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
            m2_each<4>([&](auto jj) {
                constexpr int j = decltype(jj)::value;
                const uint32_t f0 = m5_here(nq[0][j].x | nq[1][j].x | (j ? 0 : (int) (sn[0] | sn[1])), zero);
                const float* const xj = xb + (int) f0;
                if (j == 0) sc[0] = sn[0], sc[1] = sn[1];
                if constexpr (j < 3) ask_pair(std::integral_constant<int, j + 1>{}, it, f0, true);
                const int4 q0 = nq[0][j], q1 = nq[1][j];
                if constexpr (j == 3) ask_pair(c_0, nx, f0, more);
                float acc[2][TT];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 f[2] = {s8x4<FEW>(word(q0, k)), s8x4<FEW>(word(q1, k))};
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float4 x4 = *(const float4*) (xj + 576 * j + t * KP + 4 * k);
#pragma unroll
                        for (int i = 0; i < 2; ++i) fma4(acc[i][t], f[i], x4);
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float sf = h2f(__shfl_sync(0xffffffffu, sc[i], 8 * j + (lane >> 2)) >> ((lane & 2) << 3));
#pragma unroll
                    for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sf, acc[i][t], a[i][t]);
                }
            });
            pair_sums<TT>(a, lane, v);
            if (rt) {
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float uv = __shfl_sync(0xffffffffu, v[t], 16);
                    if (lane == 0) na.hsh[t * NS + it - NR] = my_silu(v[t]) * uv;
                }
                break;
            }
            if ((lane & 15) == 0) {
                const int r = 2 * it + (lane >> 4), k = r >= na.n0, n0 = k ? na.n0 : 0, n = k ? na.M - na.n0 : na.n0;
#pragma unroll
                for (int t = 0; t < TT; ++t) (k ? na.out[1] : na.out[0])[(size_t) t * n + r - n0] = __float2half(v[t]);
            }
            if (!more) break;
            it = nx;
        }
    }
    if (rt && w == WB - 1 && b >= NB - TT) {
        const int t = NB - 1 - b;
        picks(na.lg + t * NE + lane, lane, na.ntok != nullptr && t >= *na.ntok, na.sel + 8 * t, na.wt + 8 * t);
    }

    // ---- J. the other half's words are cleared: the launch before this one was their last reader
    {
        uint4* const old = (uint4*) (a_.w + (size_t) (~(mh >> 4) & 1u) * MAXT * TW);
        const int no = (int) (mh & 15u) * (TW / 128);
#pragma unroll 1
        for (int k = w * NB + b; k < no; k += NW) old[k * 32 + lane] = none;
        if (tid == WB * 32 - 1) a_.mf[b] = ((mh >> 4) + 1u) * 16u + TT;
    }
}

template <int TT>
inline void launch(const Mix& m, const Next& n, cudaStream_t st) {
    step_kernel<TT><<<NB, WB * 32, (TT * (N + N / 8) + 4) * 4, st>>>(m, n, 0u);
}

}  // namespace hc_step_pascal

/// words of state hc_step_pascal_run needs: the first hc_step_pascal_ones() all ones at first, the others 0
inline int64_t hc_step_pascal_state() { return hc_step_pascal::State::total; }
inline int64_t hc_step_pascal_ones() { return hc_step_pascal::State::mf; }

namespace hc_step_pascal {

inline Mix mix_args(int& T, DLDevice& dev, tvm::ffi::TensorView y, tvm::ffi::TensorView res, tvm::ffi::TensorView inj, tvm::ffi::TensorView nw,
                    tvm::ffi::TensorView dq, tvm::ffi::TensorView dsc, tvm::ffi::TensorView uq, tvm::ffi::TensorView usc, tvm::ffi::TensorView state,
                    tvm::ffi::TensorView new_res, tvm::ffi::TensorView mixed, tvm::ffi::TensorView new_inj, double eps) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  auto T_ = SymbolicSize{"T"};
  TensorMatcher({T_, N}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(y);
  TensorMatcher({T_, D}).with_dtype<fp16_t>().with_device(device).ensure_alignment(8).verify(res).verify(new_res);
  TensorMatcher({T_, HC}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(inj);
  TensorMatcher({T_, HC}).with_dtype<float>().with_device(device).verify(new_inj);
  TensorMatcher({T_, N}).with_dtype<fp16_t>().with_device(device).verify(mixed);
  TensorMatcher({D}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(nw);
  TensorMatcher({MD, D}).with_dtype<int8_t>().with_device(device).ensure_alignment(16).verify(dq);
  TensorMatcher({MD, D / 32}).with_dtype<float>().with_device(device).ensure_alignment(8).verify(dsc);
  TensorMatcher({D, LR}).with_dtype<int8_t>().with_device(device).ensure_alignment(16).verify(uq);
  TensorMatcher({D, LR / 32}).with_dtype<float>().with_device(device).ensure_alignment(8).verify(usc);
  TensorMatcher({State::total}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(state);
  T = (int)T_.unwrap();
  dev = device.unwrap();
  CHECK_HOST(T >= 1 && T <= MAXT) << "hc_step: 1 to 4 rows, got " << T;
  CHECK_HOST(new_inj.data_ptr() != inj.data_ptr()) << "hc_step: inj and new_inj share memory";
  auto* S = static_cast<unsigned*>(state.data_ptr());
  auto* out = new_res.data_ptr() == res.data_ptr() ? nullptr : static_cast<__half*>(new_res.data_ptr());
  return Mix{static_cast<const __half*>(y.data_ptr()), static_cast<const __half*>(res.data_ptr()), static_cast<const float*>(inj.data_ptr()),
             static_cast<const float*>(nw.data_ptr()), static_cast<const int8_t*>(dq.data_ptr()), static_cast<const int8_t*>(uq.data_ptr()),
             static_cast<const float*>(dsc.data_ptr()), static_cast<const float*>(usc.data_ptr()), out, static_cast<__half*>(mixed.data_ptr()),
             static_cast<float*>(new_inj.data_ptr()), S + State::p, S + State::w, S + State::mf, (float)eps};
}

inline void launch_rows(int T, const Mix& m, const Next& n, DLDevice dev) {
  const auto st = host::LaunchKernel::resolve_device(dev);
  if (T == 1) launch<1>(m, n, st);
  else if (T == 2) launch<2>(m, n, st);
  else if (T == 3) launch<3>(m, n, st);
  else launch<4>(m, n, st);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace hc_step_pascal

/// Combine, mix and the products with the rows of q0 and q1 (Q8_0R; none of both: 0 rows). new_res = res: no combine (y and inj zeros).
/// y, mixed [T, 2048], res, new_res [T, 8192], out0, out1 [T, rows] fp16; inj, new_inj [T, 4] fp32; nw .. usc: pack_fused's; 1 <= T <= 4.
inline void hc_step_pascal_dense(tvm::ffi::TensorView y, tvm::ffi::TensorView res, tvm::ffi::TensorView inj, tvm::ffi::TensorView nw, tvm::ffi::TensorView dq,
                                 tvm::ffi::TensorView dsc, tvm::ffi::TensorView uq, tvm::ffi::TensorView usc, tvm::ffi::TensorView state,
                                 tvm::ffi::TensorView new_res, tvm::ffi::TensorView mixed, tvm::ffi::TensorView new_inj, tvm::ffi::TensorView q0,
                                 tvm::ffi::TensorView q1, tvm::ffi::TensorView out0, tvm::ffi::TensorView out1, double eps) {
  using namespace host;
  using namespace hc_step_pascal;
  int T;
  DLDevice dev;
  const Mix m = mix_args(T, dev, y, res, inj, nw, dq, dsc, uq, usc, state, new_res, mixed, new_inj, eps);
  Next n{};
  const tvm::ffi::TensorView q[2] = {q0, q1}, o[2] = {out0, out1};
  for (int k = 0; k < 2; ++k) {
    const int rows = (int)o[k].size(1);
    if (rows > 0) TensorMatcher({T, rows}).with_dtype<fp16_t>().verify(o[k]);
    CHECK_HOST(rows % 2 == 0) << "hc_step: an odd number of rows";
    CHECK_HOST(rows == 0 || (q[k].dim() == 2 && q[k].size(0) >= rows && q[k].size(1) >= N + N / 16 && q[k].stride(0) % 16 == 0 && q[k].stride(1) == 1))
        << "hc_step: a Q8_0R matrix of 2,048 columns";
    n.q[k] = static_cast<const uint8_t*>(q[k].data_ptr());
    n.rb[k] = rows ? (long)q[k].stride(0) : 0;
    n.out[k] = static_cast<__half*>(o[k].data_ptr());
    n.M += rows;
    if (k == 0) n.n0 = rows;
  }
  CHECK_HOST(n.n0 > 0 || n.M == 0) << "hc_step: q0 comes first";
  n.wn = min(n.M > 5376 ? 20 : 16, n.M / (2 * NB));  // 404 Engine's best for 6,176 and 4,608 rows
  CHECK_HOST(n.M == 0 || n.wn > 0) << "hc_step: fewer than " << 2 * NB << " rows";
  launch_rows(T, m, n, dev);
}

/// Combine, mix and the start of a MoE block: sg, wt, sel, hsh as gguf_moe_window's in and route<PICKS> kernels write them. rw [256, 2048],
/// sgw [2048] fp16; sgu [512, *] Q8_0R; ntok: rows that are not padding (use_ntok = 0: all). The other arguments: hc_step_pascal_dense.
inline void hc_step_pascal_moe(tvm::ffi::TensorView y, tvm::ffi::TensorView res, tvm::ffi::TensorView inj, tvm::ffi::TensorView nw, tvm::ffi::TensorView dq,
                               tvm::ffi::TensorView dsc, tvm::ffi::TensorView uq, tvm::ffi::TensorView usc, tvm::ffi::TensorView state,
                               tvm::ffi::TensorView new_res, tvm::ffi::TensorView mixed, tvm::ffi::TensorView new_inj, tvm::ffi::TensorView rw,
                               tvm::ffi::TensorView sgw, tvm::ffi::TensorView sgu, tvm::ffi::TensorView ntok, tvm::ffi::TensorView sg,
                               tvm::ffi::TensorView wt, tvm::ffi::TensorView sel, tvm::ffi::TensorView hsh, double eps, int64_t use_ntok) {
  using namespace host;
  using namespace hc_step_pascal;
  int T;
  DLDevice dev;
  const Mix m = mix_args(T, dev, y, res, inj, nw, dq, dsc, uq, usc, state, new_res, mixed, new_inj, eps);
  TensorMatcher({NE, N}).with_dtype<fp16_t>().ensure_alignment(8).verify(rw);
  TensorMatcher({N}).with_dtype<fp16_t>().ensure_alignment(8).verify(sgw);
  TensorMatcher({2 * NS, N + N / 16}).with_dtype<uint8_t>().with_strides({sgu.stride(0), 1}).ensure_alignment(16).verify(sgu);
  TensorMatcher({T}).with_dtype<float>().verify(sg);
  TensorMatcher({T * 8}).with_dtype<float>().verify(wt);
  TensorMatcher({T * 8}).with_dtype<int32_t>().verify(sel);
  TensorMatcher({T * NS}).with_dtype<float>().verify(hsh);
  if (use_ntok) TensorMatcher({1}).with_dtype<int32_t>().verify(ntok);
  Next n{};
  n.q[0] = n.q[1] = static_cast<const uint8_t*>(sgu.data_ptr());
  n.rb[0] = n.rb[1] = (long)sgu.stride(0);
  n.rw = static_cast<const __half*>(rw.data_ptr());
  n.sgw = static_cast<const __half*>(sgw.data_ptr());
  n.lg = static_cast<unsigned*>(state.data_ptr()) + State::lg;
  n.sg = static_cast<float*>(sg.data_ptr());
  n.wt = static_cast<float*>(wt.data_ptr());
  n.sel = static_cast<int*>(sel.data_ptr());
  n.hsh = static_cast<float*>(hsh.data_ptr());
  n.ntok = use_ntok ? static_cast<const int*>(ntok.data_ptr()) : nullptr;
  launch_rows(T, m, n, dev);
}

}  // namespace sglang
