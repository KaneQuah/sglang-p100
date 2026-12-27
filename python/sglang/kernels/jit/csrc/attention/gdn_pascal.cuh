#pragma once

// Gated DeltaNet decode / target-verify step for GPUs without tensor cores
// (Pascal), one kernel for what is otherwise 3 (decode) or 5 (verify) Triton
// launches: QKVZ/BA unpack, causal conv1d update (width 4) + SiLU, q/k L2 norm,
// gates, the delta-rule recurrence over T tokens, and the gated RMSNorm
// (o = rms(o) * w * sigmoid(z) or * silu(z)).
//
// Inputs are the raw projections: qkvz rows [q(H*K) | k(H*K) | v(HV*V) | z(HV*V)],
// ba rows [b(HV) | a(HV)], row = n * T + t. State pool [slot][HV][V][K] fp32.
//
// CTA = (v-head hv, split s of VS) x request n; NW warps, each warp RW = V/VS/NW
// state rows, a lane holds 4 consecutive K values of each row (float4), so the
// whole state tile is loaded up front and the dot products are warp butterflies.
//
// Decode (VER false, T == 1): state and conv state are updated in place. The q/k conv
// channels of a k-head are read by all (HV/H)*VS CTAs of that group, so the
// last CTA to finish reading (atomic ticket, reset to 0) writes them; v
// channels are private to the CTA that owns those state rows.
// Verify (VER true, any T incl. 1: adaptive spec's steps=0 verifies one token and
// still commits through the per-step buffers): per-token states go to inter[inter_idx[n]][t] and per-token conv
// windows to iconv (strided view; the dedup layout aliases windows, the stores
// are idempotent); the pool state and conv state are left untouched (the accept
// commit scatters the chosen step).
// VS > 1: rms needs all V values, so CTAs write fp16-rounded o to scratch and
// the last CTA of the head (second ticket) applies the norm.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace sglang {
namespace gdn_pascal {

constexpr int kK = 128;  // head_k_dim
constexpr int kV = 128;  // head_v_dim
constexpr int kMaxT = 16;

struct Params {
  const __half* qkvz;
  const float* qkvz32;  // fp32 in and out instead (F32 kernels)
  float* out32;
  int64_t qkvz_row;
  const __half* ba;
  int64_t ba_row;
  void* conv;  // ConvT
  int64_t cs_seq, cs_dim, cs_tok;
  const float* convw;  // [qkv_dim][4]
  const float* convb;  // [qkv_dim] or null
  const float* A_log;
  const float* dt_bias;
  float* ssm;
  int64_t ssm_seq;
  const int32_t* slots;
  float* inter;
  int64_t inter_seq, inter_step;
  const int32_t* inter_idx;
  void* iconv;  // ConvT
  int64_t ic_seq, ic_step, ic_dim, ic_win;
  const float* normw;  // [V]
  __half* out;         // [N*T][HV*V]
  float* scratch;      // [N*T][HV*V] (VS > 1)
  int32_t* tick_qk;    // [N*H]
  int32_t* tick_o;     // [N*HV]
  float eps, scale;
  int H, HV;
  int round_beta;
  int gate_silu;
  int out_tiled;  // write v-head hv at (hv % r) * H + hv / r (out_proj loaded shard-tiled)
  // lossless verify: per-step (u, k, g) tuples instead of full states
  float *tu, *tk, *tg;
  int64_t tu_seq, tu_step, tk_seq, tk_step, tg_seq, tg_step;
  int tuples;
};

template <typename T>
__device__ __forceinline__ float to_f(T x);
template <>
__device__ __forceinline__ float to_f<float>(float x) { return x; }
template <>
__device__ __forceinline__ float to_f<__half>(__half x) { return __half2float(x); }
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 x) {
  return __uint_as_float(((unsigned)__bfloat16_as_ushort(x)) << 16);
}
template <typename T>
__device__ __forceinline__ T from_f(float x);
template <>
__device__ __forceinline__ float from_f<float>(float x) { return x; }
template <>
__device__ __forceinline__ __half from_f<__half>(float x) { return __float2half_rn(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) {
  unsigned u = __float_as_uint(x);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu)) return __ushort_as_bfloat16((unsigned short)((u >> 16) | 0x40));
  u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
  return __ushort_as_bfloat16((unsigned short)(u >> 16));
}

__device__ __forceinline__ float round_h(float x) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

template <bool F32>
__device__ __forceinline__ float rd_qkvz(const Params& p, int64_t i) {
  return F32 ? p.qkvz32[i] : __half2float(p.qkvz[i]);
}

// Conv of one channel over T tokens; returns the fp16-rounded SiLU outputs.
template <int T, typename ConvT, bool F32>
__device__ __forceinline__ void conv_channel(const Params& p, int64_t slot, int n, int ch, float* outs, float* seq) {
  const ConvT* cs = static_cast<const ConvT*>(p.conv) + slot * p.cs_seq + (int64_t)ch * p.cs_dim;
  seq[0] = to_f<ConvT>(cs[0]);
  seq[1] = to_f<ConvT>(cs[p.cs_tok]);
  seq[2] = to_f<ConvT>(cs[2 * p.cs_tok]);
#pragma unroll
  for (int t = 0; t < T; ++t) seq[3 + t] = rd_qkvz<F32>(p, (int64_t)(n * T + t) * p.qkvz_row + ch);
  const float4 w = *reinterpret_cast<const float4*>(p.convw + 4 * ch);
  const float b = p.convb ? p.convb[ch] : 0.f;
#pragma unroll
  for (int t = 0; t < T; ++t) {
    float acc = b;
    acc += seq[t] * w.x;
    acc += seq[t + 1] * w.y;
    acc += seq[t + 2] * w.z;
    acc += seq[t + 3] * w.w;
    outs[t] = round_h(acc / (1.f + expf(-acc)));
  }
}

template <int NW, int VS, int T, bool VER, typename ConvT, bool F32>
__global__ void __launch_bounds__(NW * 32) gdn_step_kernel(const Params p) {
  constexpr int R = kV / VS;      // state rows of this CTA
  constexpr int RW = R / NW;      // rows per warp
  constexpr bool kVerify = VER;
  static_assert(VER || T == 1, "decode is one token");
  static_assert(RW >= 1 && R % NW == 0, "rows");
  constexpr int TW = (T + NW - 1) / NW;  // tokens a warp normalizes: warp, warp + NW ..
  const int hv = blockIdx.x / VS, split = blockIdx.x % VS, n = blockIdx.y;
  const int ratio = p.HV / p.H, kh = hv / ratio;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = split * R;  // first state row (v index) of this CTA
  const int HVV = p.HV * kV;

  const int ohv = p.out_tiled ? (hv % (p.HV / p.H)) * p.H + hv / (p.HV / p.H) : hv;  // out head slot
  const int64_t slot = p.slots[n];
  if (slot < 0) {  // padded row: same skip in every CTA of the row, tickets untouched
    for (int i = tid; i < T * R; i += NW * 32) {
      const int t = i / R, r = i % R;
      const int64_t o = (int64_t)(n * T + t) * HVV + ohv * kV + r0 + r;
      if (F32) p.out32[o] = 0.f;
      else p.out[o] = __float2half_rn(0.f);
    }
    return;
  }

  __shared__ __align__(16) float qs[T][kK];
  __shared__ __align__(16) float ks[T][kK];
  __shared__ float vs[T][R];
  __shared__ float os[T][kV];
  __shared__ float red[2 * kMaxT][NW];
  __shared__ float gate_g[T], gate_b[T], gate_lg[T];
  __shared__ int s_last;

  const int qoff = kh * kK, koff = p.H * kK + kh * kK, voff = 2 * p.H * kK + hv * kV + r0;
  const int64_t icidx = kVerify ? (int64_t)p.inter_idx[n] : -1;

  // State tile loads go out first; their latency hides behind the conv phase.
  const int rbase = r0 + warp * RW;  // absolute v row
  float* hp = p.ssm + slot * p.ssm_seq + (int64_t)hv * kV * kK + (int64_t)rbase * kK + lane * 4;
  float4 h[RW];
#pragma unroll
  for (int j = 0; j < RW; ++j) h[j] = *reinterpret_cast<const float4*>(hp + j * kK);

  // z (output gate) of the tokens this warp normalizes in phase 3, and the norm weight
  float zf[TW][4], nwf[4];
#pragma unroll
  for (int j = 0; j < TW; ++j) {
    const int t = warp + j * NW;
    const int64_t z = (int64_t)(n * T + t) * p.qkvz_row + 2 * p.H * kK + HVV + hv * kV + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) zf[j][i] = t < T ? rd_qkvz<F32>(p, z + i) : 0.f;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) nwf[i] = p.normw[lane * 4 + i];

  // Phase 1: conv for the q, k channels of the k-head and the v rows of this CTA.
  for (int c = tid; c < 2 * kK + R; c += NW * 32) {
    const int ch = c < kK ? qoff + c : (c < 2 * kK ? koff + c - kK : voff + c - 2 * kK);
    float o[T], seq[3 + T];
    conv_channel<T, ConvT, F32>(p, slot, n, ch, o, seq);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (c < kK) qs[t][c] = o[t];
      else if (c < 2 * kK) ks[t][c - kK] = o[t];
      else vs[t][c - 2 * kK] = o[t];
    }
    const bool is_v = c >= 2 * kK;
    if (kVerify) {
      // q/k windows are shared by the group: the first CTA of it writes them.
      if (icidx >= 0 && (is_v || (hv % ratio == 0 && split == 0))) {
        ConvT* w = static_cast<ConvT*>(p.iconv) + icidx * p.ic_seq + (int64_t)ch * p.ic_dim;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          ConvT* wt = w + t * p.ic_step;
          wt[0] = from_f<ConvT>(seq[t + 1]);
          wt[p.ic_win] = from_f<ConvT>(seq[t + 2]);
          wt[2 * p.ic_win] = from_f<ConvT>(seq[t + 3]);
        }
      }
    } else if (is_v) {
      ConvT* cs = static_cast<ConvT*>(p.conv) + slot * p.cs_seq + (int64_t)ch * p.cs_dim;
      cs[0] = from_f<ConvT>(seq[1]);
      cs[p.cs_tok] = from_f<ConvT>(seq[2]);
      cs[2 * p.cs_tok] = from_f<ConvT>(seq[3]);
    }
  }
  if (tid < T) {
    const int t = tid;
    const __half* bar = p.ba + (int64_t)(n * T + t) * p.ba_row;
    const float bb = __half2float(bar[hv]);
    const float x = __half2float(bar[p.HV + hv]) + p.dt_bias[hv];
    const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
    const float lg = -expf(p.A_log[hv]) * sp;
    gate_lg[t] = lg;
    gate_g[t] = expf(lg);
    float beta = 1.f / (1.f + expf(-bb));
    if (p.round_beta) beta = round_h(beta);
    gate_b[t] = beta;
  }
  __syncthreads();

  if (!kVerify) {
    // Decode: the last CTA of the k-head group writes the shared q/k conv state.
    if (tid == 0) {
      const int id = n * p.H + kh;
      const int old = atomicAdd(&p.tick_qk[id], 1);
      const bool last = old == ratio * VS - 1;
      if (last) p.tick_qk[id] = 0;
      s_last = last;
    }
    // (no fence needed: every other CTA finished its reads before its ticket)
  }

  // q/k L2 norm (fp32 sums of the fp16-rounded conv outputs)
  for (int vec = warp; vec < 2 * T; vec += NW) {
    const float* x = vec < T ? qs[vec] : ks[vec - T];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += x[lane * 4 + i] * x[lane * 4 + i];
    s = warp_sum(s);
    if (lane == 0) red[vec][0] = s;
  }
  __syncthreads();
  // Phase 2: recurrence. Lane owns K values [4 lane, 4 lane + 4) of RW rows.

#pragma unroll
  for (int t = 0; t < T; ++t) {
    const float qn = p.scale / sqrtf(red[t][0] + 1e-6f);
    const float kn = 1.f / sqrtf(red[T + t][0] + 1e-6f);
    float4 q = *reinterpret_cast<const float4*>(&qs[t][lane * 4]);
    float4 k = *reinterpret_cast<const float4*>(&ks[t][lane * 4]);
    q.x *= qn; q.y *= qn; q.z *= qn; q.w *= qn;
    k.x *= kn; k.y *= kn; k.z *= kn; k.w *= kn;
    const float g = gate_g[t], beta = gate_b[t];
    float kv[RW];
#pragma unroll
    for (int j = 0; j < RW; ++j) {
      h[j].x *= g; h[j].y *= g; h[j].z *= g; h[j].w *= g;
      kv[j] = h[j].x * k.x + h[j].y * k.y + h[j].z * k.z + h[j].w * k.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int j = 0; j < RW; ++j) kv[j] += __shfl_xor_sync(0xffffffffu, kv[j], o);
    float ov[RW];
    float kvs[RW];
#pragma unroll
    for (int j = 0; j < RW; ++j) {
      kvs[j] = kv[j];
      const float u = (vs[t][warp * RW + j] - kv[j]) * beta;
      h[j].x += u * k.x; h[j].y += u * k.y; h[j].z += u * k.z; h[j].w += u * k.w;
      ov[j] = h[j].x * q.x + h[j].y * q.y + h[j].z * q.z + h[j].w * q.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int j = 0; j < RW; ++j) ov[j] += __shfl_xor_sync(0xffffffffu, ov[j], o);
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < RW; ++j) os[t][warp * RW + j] = round_h(ov[j]);
    }
    if (kVerify && icidx >= 0 && p.tuples) {
      // u for this warp's rows, normalized k and log gate once per (step, v-head)
      if (lane == 0) {
        float* up = p.tu + icidx * p.tu_seq + t * p.tu_step + (int64_t)hv * kV + rbase;
#pragma unroll
        for (int j = 0; j < RW; ++j) up[j] = (vs[t][warp * RW + j] - kvs[j]) * beta;
      }
      if (split == 0 && warp == 0) {
        *reinterpret_cast<float4*>(p.tk + icidx * p.tk_seq + t * p.tk_step + (int64_t)hv * kK + lane * 4) = k;
        if (lane == 0) p.tg[icidx * p.tg_seq + t * p.tg_step + hv] = gate_lg[t];
      }
    } else if (kVerify && icidx >= 0) {
      float* ip = p.inter + icidx * p.inter_seq + t * p.inter_step + (int64_t)hv * kV * kK + (int64_t)rbase * kK + lane * 4;
#pragma unroll
      for (int j = 0; j < RW; ++j) *reinterpret_cast<float4*>(ip + j * kK) = h[j];
    }
  }
  if (!kVerify) {
#pragma unroll
    for (int j = 0; j < RW; ++j) *reinterpret_cast<float4*>(hp + j * kK) = h[j];
  }
  if (!kVerify && s_last) {
    for (int c = tid; c < 2 * kK; c += NW * 32) {
      const int ch = c < kK ? qoff + c : koff + c - kK;
      ConvT* cs = static_cast<ConvT*>(p.conv) + slot * p.cs_seq + (int64_t)ch * p.cs_dim;
      const ConvT s1 = cs[p.cs_tok], s2 = cs[2 * p.cs_tok];
      cs[0] = s1;
      cs[p.cs_tok] = s2;
      cs[2 * p.cs_tok] = from_f<ConvT>(rd_qkvz<F32>(p, (int64_t)n * p.qkvz_row + ch));
    }
  }

  __syncthreads();

  // Phase 3: gated RMSNorm over the V values of each token.
  const float* osrc;  // [T][kV] values for the whole head
  int64_t ostride;
  if (VS == 1) {
    osrc = &os[0][0];
    ostride = kV;
  } else {
    for (int i = tid; i < T * R; i += NW * 32) {
      const int t = i / R, r = i % R;
      p.scratch[(int64_t)(n * T + t) * HVV + hv * kV + r0 + r] = os[t][r];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int id = n * p.HV + hv;
      const int old = atomicAdd(&p.tick_o[id], 1);
      const bool last = old == VS - 1;
      if (last) p.tick_o[id] = 0;
      s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int i = tid; i < T * kV; i += NW * 32) {
      const int t = i / kV, r = i % kV;
      os[t][r] = __ldcg(p.scratch + (int64_t)(n * T + t) * HVV + hv * kV + r);
    }
    __syncthreads();
    osrc = &os[0][0];
    ostride = kV;
  }
#pragma unroll
  for (int j = 0; j < TW; ++j) {
    const int t = warp + j * NW;
    if (t >= T) break;
    const float* x = osrc + t * ostride;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += x[lane * 4 + i] * x[lane * 4 + i];
    s = warp_sum(s);
    const float rstd = rsqrtf(s / (float)kV + p.eps);
    const int64_t y = (int64_t)(n * T + t) * HVV + ohv * kV;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = lane * 4 + i;
      const float zz = zf[j][i];
      const float gz = p.gate_silu ? zz / (1.f + expf(-zz)) : 1.f / (1.f + expf(-zz));
      const float o = x[c] * rstd * nwf[i] * gz;
      if (F32) p.out32[y + c] = o;
      else p.out[y + c] = __float2half_rn(o);
    }
  }
}

}  // namespace gdn_pascal

// conv_dtype: 0 fp16, 1 bf16, 2 fp32. ints: [N, T, H, HV, nw, vs, round_beta, gate_silu]
// gate_silu bits: 0 silu gate, 1 out_tiled, 2 verify (needed for T == 1; T > 1 is always verify)
inline void gdn_pascal_step(
    tvm::ffi::TensorView qkvz,
    tvm::ffi::TensorView ba,
    tvm::ffi::TensorView conv,
    tvm::ffi::TensorView convw,
    tvm::ffi::TensorView A_log,
    tvm::ffi::TensorView dt_bias,
    tvm::ffi::TensorView ssm,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView inter_idx,
    tvm::ffi::TensorView iconv,
    tvm::ffi::TensorView normw,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView scratch,
    tvm::ffi::TensorView tickets,
    tvm::ffi::TensorView tu,
    tvm::ffi::TensorView tk,
    tvm::ffi::TensorView tg,
    int64_t tuples,
    int64_t N,
    int64_t T,
    int64_t H,
    int64_t HV,
    int64_t nw,
    int64_t vs,
    int64_t conv_dtype,
    int64_t round_beta,
    int64_t gate_silu,
    double eps,
    double scale) {
  using namespace host;
  using namespace gdn_pascal;
  Params p;
  p.qkvz = static_cast<const __half*>(qkvz.data_ptr());
  p.qkvz32 = qkvz.dtype().bits == 32 ? static_cast<const float*>(qkvz.data_ptr()) : nullptr;
  p.out32 = out.dtype().bits == 32 ? static_cast<float*>(out.data_ptr()) : nullptr;
  p.qkvz_row = qkvz.stride(0);
  p.ba = static_cast<const __half*>(ba.data_ptr());
  p.ba_row = ba.stride(0);
  p.conv = conv.data_ptr();
  p.cs_seq = conv.stride(0);
  p.cs_dim = conv.stride(1);
  p.cs_tok = conv.stride(2);
  p.convw = static_cast<const float*>(convw.data_ptr());
  p.convb = nullptr;
  p.A_log = static_cast<const float*>(A_log.data_ptr());
  p.dt_bias = static_cast<const float*>(dt_bias.data_ptr());
  p.ssm = static_cast<float*>(ssm.data_ptr());
  p.ssm_seq = ssm.stride(0);
  p.slots = static_cast<const int32_t*>(slots.data_ptr());
  p.inter = static_cast<float*>(inter.data_ptr());
  p.inter_seq = inter.stride(0);
  p.inter_step = inter.dim() > 1 ? inter.stride(1) : 0;
  p.inter_idx = static_cast<const int32_t*>(inter_idx.data_ptr());
  p.iconv = iconv.data_ptr();
  p.ic_seq = iconv.stride(0);
  p.ic_step = iconv.dim() > 3 ? iconv.stride(1) : 0;
  p.ic_dim = iconv.dim() > 3 ? iconv.stride(2) : 0;
  p.ic_win = iconv.dim() > 3 ? iconv.stride(3) : 0;
  p.normw = static_cast<const float*>(normw.data_ptr());
  p.out = static_cast<__half*>(out.data_ptr());
  p.scratch = static_cast<float*>(scratch.data_ptr());
  p.tick_qk = static_cast<int32_t*>(tickets.data_ptr());
  p.tick_o = p.tick_qk + tickets.size(0) / 2;
  p.eps = (float)eps;
  p.scale = (float)scale;
  p.H = (int)H;
  p.HV = (int)HV;
  p.round_beta = (int)round_beta;
  p.gate_silu = (int)(gate_silu & 1);
  p.out_tiled = (int)((gate_silu >> 1) & 1);
  const bool verify = T > 1 || ((gate_silu >> 2) & 1);
  p.tuples = (int)tuples;
  p.tu = static_cast<float*>(tu.data_ptr());
  p.tk = static_cast<float*>(tk.data_ptr());
  p.tg = static_cast<float*>(tg.data_ptr());
  p.tu_seq = tu.stride(0);
  p.tu_step = tu.dim() > 1 ? tu.stride(1) : 0;
  p.tk_seq = tk.stride(0);
  p.tk_step = tk.dim() > 1 ? tk.stride(1) : 0;
  p.tg_seq = tg.stride(0);
  p.tg_step = tg.dim() > 1 ? tg.stride(1) : 0;
  CHECK_HOST(N * HV <= tickets.size(0) / 2) << "too many rows for the ticket buffer";
  CHECK_HOST(T >= 1 && T <= kMaxT);
  CHECK_HOST((p.qkvz32 != nullptr) == (p.out32 != nullptr)) << "gdn step: input and output of one type";
  const auto stream = LaunchKernel::resolve_device(qkvz.device());
  const dim3 grid((unsigned)(HV * vs), (unsigned)N);
#define GDN_L(NW_, VS_, T_, V_, CT)                                     \
  if constexpr (T_ <= 8 ? NW_ >= T_ : NW_ * VS_ == 32 && NW_ >= 8) {      \
    if (p.qkvz32) gdn_step_kernel<NW_, VS_, T_, V_, CT, true><<<grid, NW_ * 32, 0, stream>>>(p); \
    else gdn_step_kernel<NW_, VS_, T_, V_, CT, false><<<grid, NW_ * 32, 0, stream>>>(p); \
  } else {                                                              \
    CHECK_HOST(false) << "gdn step: no kernel of " << NW_ << " warps for " << T_ << " rows"; \
  }                                                                     \
  break;
#define GDN_T(NW_, VS_, CT)                    \
  switch (T) {                                 \
    case 1:                                    \
      if (verify) { GDN_L(NW_, VS_, 1, true, CT) } else { GDN_L(NW_, VS_, 1, false, CT) } \
    case 2: GDN_L(NW_, VS_, 2, true, CT)        \
    case 3: GDN_L(NW_, VS_, 3, true, CT)        \
    case 4: GDN_L(NW_, VS_, 4, true, CT)        \
    case 5: GDN_L(NW_, VS_, 5, true, CT)        \
    case 6: GDN_L(NW_, VS_, 6, true, CT)        \
    case 7: GDN_L(NW_, VS_, 7, true, CT)        \
    case 8: GDN_L(NW_, VS_, 8, true, CT)        \
    case 16: GDN_L(NW_, VS_, 16, true, CT)      \
    default: CHECK_HOST(false) << "gdn step: no kernel for " << T << " rows"; \
  }
#define GDN_CFG(CT)                                                   \
  if (nw == 4 && vs == 1) { GDN_T(4, 1, CT) }                         \
  else if (nw == 8 && vs == 1) { GDN_T(8, 1, CT) }                    \
  else if (nw == 16 && vs == 1) { GDN_T(16, 1, CT) }                  \
  else if (nw == 4 && vs == 2) { GDN_T(4, 2, CT) }                    \
  else if (nw == 8 && vs == 2) { GDN_T(8, 2, CT) }                    \
  else if (nw == 4 && vs == 4) { GDN_T(4, 4, CT) }                    \
  else if (nw == 16 && vs == 2) { GDN_T(16, 2, CT) }                  \
  else if (nw == 8 && vs == 4) { GDN_T(8, 4, CT) }                    \
  else if (nw == 4 && vs == 8) { GDN_T(4, 8, CT) }                    \
  else { CHECK_HOST(false) << "unsupported nw/vs " << nw << "/" << vs; }
  if (conv_dtype == 0) {
    GDN_CFG(__half)
  } else if (conv_dtype == 1) {
    GDN_CFG(__nv_bfloat16)
  } else {
    GDN_CFG(float)
  }
#undef GDN_CFG
#undef GDN_T
#undef GDN_L
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
