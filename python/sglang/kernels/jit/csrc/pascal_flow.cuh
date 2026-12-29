// What kernels of this directory share whose blocks hand each other their results without a grid barrier: a word holds
// XNONE until its value lands on it, and a warp asks for its weights before its input is there. One block an SM.
//
// 404 Engine's (https://github.com/junkgpulab/404-engine, commit 373bc238, engine-q4e/src); the comments are theirs:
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

#include <cstdint>
#include <type_traits>

namespace sglang {
namespace pascal_flow {

constexpr unsigned XNONE = 0xFFFFFFFFu;           // a word nobody has written yet (a NaN no operation of the card makes)
constexpr unsigned FLOW_TRIES = 1u << 25;         // half a minute: a block is missing
__device__ __forceinline__ bool come(const uint4& u) { return u.x != XNONE && u.y != XNONE && u.z != XNONE && u.w != XNONE; }
__device__ __forceinline__ float4 as_f4(const uint4& u) {
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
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

}  // namespace pascal_flow
}  // namespace sglang
