// src/qwen35/q36_engine.cu - strata-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Strata's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/lora_corr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/nemotron_attn.hpp"
#include "strata/kernels/nemotron_mamba.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/engine.hpp"
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <sys/mman.h>   // the MoE expert residency's MADV_WILLNEED / MADV_COLD hints
#endif
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

namespace K = strata::kernels;
namespace MMQ = strata::prefill::mmq;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "strata-q36: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kThreads = 256;
// Debug: force the T > 1 ("v1") arms of the corrections/pairs at one row, one bit per specialization, to bisect
// T=1 vs verify-window bitwise equivalence (STRATA_Q36_T1_V1, 0 = every T=1 fusion on).
static const unsigned g_t1v1 = ([] { const char* v = std::getenv("STRATA_Q36_T1_V1"); return v ? (unsigned) std::strtoul(v, nullptr, 0) : 0u; })();
constexpr int kChunkCells = 256;   // attention split-K chunk

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

/// The q8_1 activation block (native_mmvq's Q81Block layout): fp16 scale and sum, then 32 int8.
struct __align__(4) Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "the q8_1 block is 36 bytes");

// native_mmvq.cu's warp_max / warp_sum: the same XOR tree, so a block's scale and sum are the same bits.
__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps, Q81Block* hq) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * r * w[i];
        hr[i] = v;
        if (hq != nullptr) {   // the experts, the shared expert and both correction A passes read q8_1(h)
            const float amax = warp_max32(fabsf(v));
            const float sum = warp_sum32(v);
            const float d = K::q8_1_finite(amax / 127.0f);
            const int8_t q = K::q8_1_quant(v, d, amax);
            const size_t b = (size_t) blockIdx.x * (n / 32) + i / 32;
            hq[b].qs[i % 32] = q;
            if (i % 32 == 0) hq[b].ds = K::q8_1_ds(d, sum);
        }
    }
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared + the correction branch (an extra addend, the fork's
/// `cur += branch`; null without corrections); then, with `wn`, h = rms(x) * wn (the next layer's attention norm).
/// Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps, const float* branch, Q81Block* hq) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        if (branch != nullptr) acc += branch[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * r * wn[i];
        h[(size_t) t * n + i] = v;
        if (hq != nullptr) {   // the next layer's mixer quantizes exactly this h: stage its q8_1 image here, blocks
            const float amax = warp_max32(fabsf(v));
            const float sum = warp_sum32(v);
            const float d = K::q8_1_finite(amax / 127.0f);
            const int8_t q = K::q8_1_quant(v, d, amax);
            const size_t b = (size_t) t * (n / 32) + i / 32;
            hq[b].qs[i % 32] = q;
            if (i % 32 == 0) hq[b].ds = K::q8_1_ds(d, sum);
        }
    }
}
/// dst[t][ld_dst] += src[t][n]: the correction branch's B output into its destination (y or the router logits,
/// whose row stride is n + 1 in the one-row decode where the shared expert's gate shares the row).
__global__ void k_corr_add(float* dst, const float* src, int ld_dst, int n, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t t = i / n, o = i % n;
    dst[t * ld_dst + o] += src[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
// ---- Nemotron 3.5 (nemotron_h_moe): the mamba-2 block's projections and the latent MoE (the elementwise parts)
__global__ void k_mul_scalar(float* y, const float* s, int n) {   // y *= s[0] (the NVFP4 per-tensor scale)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s[0];
}
__global__ void k_relu_sqr(float* y, int n) {   // LLM_FFN_RELU_SQR
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float v = y[i]; y[i] = v > 0.0f ? v * v : 0.0f; }
}
__global__ void k_axpy(float* y, const float* x, float a, int n) {   // y += a * x (the expert weights)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
__global__ void k_accum_sq(const float* x, float* acc, int n) {   // the imatrix's per-channel activation energy
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&acc[i], x[i] * x[i]);
}

/// The GDN layer's alpha/beta and the conv in one launch (T = 1): k_gdn_ab's rows with four warps a block (the
/// same per-row float4 dot and XOR tree - only which block computes a row changes), then k_conv_seq's blocks
/// (its body unchanged, the block index shifted).  Bitwise the two kernels; the caller runs them separately for
/// every other T.
__global__ void __launch_bounds__(128) k_gdn_ab_conv(const float* Wa, const float* Wb, const float* x, const float* dt,
                                                     const float* ssm_a, float* alpha, float* beta, int n_in, int HV,
                                                     float* hist, const float* qkv, const float* w, float* h, int C,
                                                     int qk_heads, float eps, int T, bool write, int ab_blocks) {
    if ((int) blockIdx.x < ab_blocks) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int o = (int) blockIdx.x * 4 + warp;
        if (o >= 2 * HV) return;
        const bool isb = o >= HV;
        const int r = isb ? o - HV : o;
        const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
        const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
        float acc = 0.f;
        for (int i = lane; i < n_in / 4; i += 32) {
            const float4 a = wr[i], b = xr[i];
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane != 0) return;
        if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
        else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
        return;
    }
    __shared__ float part[4];
    const int bx = (int) blockIdx.x - ab_blocks;
    const int c = bx * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = bx < qk_heads;
    for (int t = 0; t < T; ++t) {
        const float xv = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + xv * w3;
        v0 = v1;
        v1 = v2;
        v2 = xv;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write) return;   // a verify window: the history is commit()'s to move
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// The ablation arm's top-k stand-in: ids 0..k-1 with uniform weights (timing only; STRATA_Q36_SKIP_TK).
__global__ void k_topk_dummy(int32_t* ids, float* wts, int k) {
    const int i = threadIdx.x;
    if (i < k) { ids[blockIdx.x * k + i] = i; wts[blockIdx.x * k + i] = 1.0f / (float) k; }
}
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache, the gate kept.
/// grid (H + HKV, T), block 256 (HD <= 256).
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, float* kc, float* vc, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int ctx, float base, float eps) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = *pos0 + t;
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        kc[((size_t) kh * ctx + pos) * HD + i] = v;
        vc[((size_t) kh * ctx + pos) * HD + i] = vx[((size_t) t * HKV + kh) * HD + i];
    }
}

/// Split-K attention, one block per (chunk of 256 cells, query row): query row qi = t * H + h (t from t0) sees the
/// cells [0, *pos0 + t].  Writes the chunk's partial accumulator, max and sum; chunks past the query's cells write
/// nothing (the merge stops before them).  grid (n_chunk, n_rows), block 256, HD == 256.
__global__ void k_attn_part(const float* q, const float* kc, const float* vc, const int32_t* pos0, int t0, int H,
                            int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = *pos0 + t + 1;
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    __syncthreads();
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos) {
        const float* kp = kc + ((size_t) kvh * ctx + p) * HD;
        float a = 0.f;
        for (int i = 0; i < HD; ++i) a += qs[i] * kp[i];
        s = a * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const float* vp = vc + ((size_t) kvh * ctx + p0) * HD + j;
    for (int k = 0; k < n; ++k) acc += sc[k] * vp[(size_t) k * HD];
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}
/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out,
                             Q81Block* hq = nullptr) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = *pos0 + t + 1;
    const int nc = (npos + kChunkCells - 1) / kChunkCells;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    const float av = num / den * sigm(gate[gi]);
    out[gi] = av;
    if (hq != nullptr) {   // the q8_1 image of the attention output, the standalone quantizer's bits
        float amax = fabsf(av), sum = av;
        for (int o2 = 16; o2 > 0; o2 >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o2));
            sum += __shfl_xor_sync(0xffffffffu, sum, o2);
        }
        const float dd = K::q8_1_finite(amax / 127.0f);
        const int8_t q = K::q8_1_quant(av, dd, amax);
        const size_t bl = gi / 32;
        hq[bl].qs[d % 32] = q;
        if (d % 32 == 0) hq[bl].ds = K::q8_1_ds(dd, sum);
    }
}

/// The MTP drafter's input: x = [rms(h) | rms(e)], no weight and eps 1e-6 (moe/mtp.py's MTPHead).
__global__ void k_sidecar_prep(const float* __restrict__ h, const float* __restrict__ e, float* __restrict__ x, int n) {
    __shared__ float shf[kThreads];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float a = h[i]; s += a * a; }
    const float rh = rsqrtf(block_sum(s, shf) / (float) n + 1e-6f);
    s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float b = e[i]; s += b * b; }
    const float re = rsqrtf(block_sum(s, shf) / (float) n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) { x[i] = h[i] * rh; x[n + i] = e[i] * re; }
}

/// Exact GELU (F.gelu's default, the erf form), in place.
__global__ void k_gelu_exact(float* __restrict__ z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = 0.5f * z[i] * (1.0f + erff(z[i] * 0.70710678118654752440f));
}

/// The expert group tables and the q8_1 staging of h moved to the expert kernels next to the launches that read
/// them: `native_group_quant_kernel` in iq_kernels.cu (the q36 router tail runs the tables in its own launch at
/// one row, `group_tables` there).
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
/// The prompt attention's FP16 operands: cells [0, P) of each KV head's K / V (cache rows ctx apart) into compact
/// [kvh][P][HD] halves.  grid1(HKV * P * HD).
__global__ void k_kv_f16(const float* kc, const float* vc, __half* k16, __half* v16, int ctx, int P, int HD, int HKV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    const size_t src = (size_t) kvh * ctx * HD + rest;
    k16[i] = __float2half(kc[src]);
    v16[i] = __float2half(vc[src]);
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
__global__ void k_attn_softmax16(const float* S, __half* S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void k_gate_mul(float* att, const float* gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = 0; t < T; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write) return;   // a verify window: the history is commit()'s to move
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 Q81Block* hq = nullptr) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            const float yv = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
            y[(size_t) t * ZV + head * S + col] = yv;
            if (hq != nullptr) {   // the q8_1 image of y, the standalone quantizer's bits (the warp's trees)
                float amax = fabsf(yv), sum = yv;
                for (int o2 = 16; o2 > 0; o2 >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o2));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o2);
                }
                const float d = K::q8_1_finite(amax / 127.0f);
                const int8_t q = K::q8_1_quant(yv, d, amax);
                const size_t bl = ((size_t) t * ZV + head * S + col) / 32;
                hq[bl].qs[col % 32] = q;
                if (col % 32 == 0) hq[bl].ds = K::q8_1_ds(d, sum);
            }
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
        __syncthreads();
        if (rg == 0) {
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) t * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (zz / (1.0f + __expf(-zz)));
}

// ------------------------------------------------------------------------------------------------ the model
struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
    // the embedded corrections (the Scion release; absent from base files).  `corr_*` is this layer's output
    // projection (ssm_out on GDN layers, attn_output on attention layers), `moe_corr_*` the MoE block output
    // and `router_corr_*` the router delta; a = [in, rank], b = [rank, out].  The projection and MoE factors
    // are type 43 (the g128 34-byte block, loaded as PQ2_0), the router pairs f16.
    Mat corr_a, corr_b;
    Mat moe_corr_a, moe_corr_b;
    Mat router_corr_a, router_corr_b;
    // ------------------------------------------------------------------------------------ Nemotron 3.5 (nemotron_h_moe)
    // A block is exactly one of mamba-2 (`nem` 0), attention (1) or a latent MoE (2), never two; `attn` is set for
    // the attention blocks and the mamba/MoE blocks' driver is chosen by `nem`.  The routed experts of a MoE block
    // work on `moe_latent` (not n_embd) and have no gate, and every MoE block carries its OWN expert count and FF
    // width (`nem_n_expert`, `nem_ff`) - the header's expert_count is only the upper bound.
    int nem = -1;
    // mamba-2: ssm_in -> (z | xBC | dt) -> conv -> selective scan -> ssm_out
    Mat nem_in, nem_out;
    const float *nem_in_scale = nullptr, *nem_out_scale = nullptr;   // the NVFP4 per-tensor scales
    const float *nem_conv = nullptr, *nem_conv_b = nullptr, *nem_dt_b = nullptr;
    const float *nem_a = nullptr, *nem_d = nullptr, *nem_norm = nullptr;
    // latent MoE: the router on the pre-latent input, squared-ReLU experts, sigmoid gating with exp_probs_b
    int nem_n_expert = 0;
    int nem_used = 0;   // this block's experts per token (the per-layer recipe)
    int64_t nem_ff = 0;
    const float* exp_probs_b = nullptr;
    Mat latent_down, latent_up, nem_up_shexp, nem_down_shexp;
    int nem_up_type = -1, nem_down_type = -1;   // the routed expert tensors' GGUF types (the layout is built at load)
    const uint8_t *nem_src_u = nullptr, *nem_src_d = nullptr;   // the GGUF expert tensors (the mapped file stays open)
    size_t nem_src_usz = 0, nem_src_dsz = 0;
};

struct Model {
    strata::core::ModelGeometry g;
    std::shared_ptr<strata::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    bool nemotron = false;                     // Nemotron 3.5: mamba-2 / attention / latent MoE blocks (per `Layer::nem`)
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<std::tuple<const uint8_t*, uint8_t*, size_t>> packed;
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    // the k=1 MTP drafter (moe/mtp_sidecar_export.py's GGUF: mtp.fc1/fc2, f16 upcast to f32 here): its output goes
    // through the target's own output_norm/output, its inputs are hlast and the decided token's embedding
    bool sc_loaded = false;
    int sc_width = 0;
    float *sc_fc1 = nullptr, *sc_fc2 = nullptr;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    bool nem_weights_norm = true;    // Nemotron 3.5's MoE: renormalise the top-k weights...
    float nem_weights_scale = 1.0f;  // ...and the post-norm scale (Bolt: 5.0)
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
};

constexpr size_t kMmqTail = 4096;
size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = __half2float(__ushort_as_half((unsigned short) (src[2 * i] | (src[2 * i + 1] << 8))));
    else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = __half2float(__ushort_as_half((unsigned short) (q[0] | (q[1] << 8))));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else {
        std::fprintf(stderr, "strata-q36: %s is %s, expected F32, BF16, F16 or Q8_0\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp, const std::string& sidecar) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    if (m.g.family != strata::ModelFamily::Qwen35Moe && m.g.family != strata::ModelFamily::NemotronHMoe) {
        err = "strata-q36 runs Qwen3.6-35B-A3B (qwen35moe) and Nemotron 3.5 (nemotron_h_moe) files only";
        return false;
    }
    size_t checked = 0;
    if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    const auto& g = m.g;
    const bool nem = g.family == strata::ModelFamily::NemotronHMoe;
    m.nemotron = nem;
    if (nem) {
        // Nemotron 3.5: mamba-2 + attention (head 128) + a latent MoE; the experts' per-layer counts and FF widths
        // are the blocks' own, so only the shapes the kernels fix are checked here
        if (g.head_dim != 128 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.ssm_dt_rank <= 0 ||
            g.moe_latent <= 0 || g.moe_latent % 256 != 0 || g.n_expert > 4096) {
            err = "a Nemotron geometry this driver's kernels do not take (head 128, state 128, conv 4, a latent of whole "
                  "256 blocks, <= 512 experts)";
            return false;
        }
    } else if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)";
        return false;
    }
    const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    if (nem) {
        if (const strata::MetaValue* v = gm.meta().get(p + "expert_weights_scale")) m.nem_weights_scale = (float) v->num();
        if (const strata::MetaValue* v = gm.meta().get(p + "expert_weights_norm")) m.nem_weights_norm = v->num() != 0.0;
    }
    uint64_t bytes = 0;
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "strata-q36: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(s).tensor_data(*t));
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "strata-q36: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // STRATA_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(gm.shard(s).tensor_data(*t), packed.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            m.packed.emplace_back(d, pd, (size_t) nb);
            bytes += nb;
        }
        return w;
    };
    // a matrix the iq kernels take (NVFP4 / type 40, the mamba-2 ssm_in / ssm_out) as well as the native ones:
    // a raw device copy of the GGUF blocks, like `mat` but without the native-MMVQ filter
    auto mat_any = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type) && !K::iq_supported(w.type)) {
            std::fprintf(stderr, "strata-q36: %s is %s, which neither the native MMVQ nor the iq kernels take\n",
                         name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    // the embedded corrections (optional): a raw device copy per factor.  Type 43 is the same 34-byte g128
    // block as PQ2_0, so it is loaded as 142 (the fork's own import rule) and multiplies the q8_1 image; the
    // router pairs stay f16 and take x's f16 rounding.  Absent tensors leave a zero Mat and the branch is off.
    // STRATA_Q36_NO_CORR=1 is the measurement arm: the base model's path, no correction kernels at all.
    const bool no_corr = std::getenv("STRATA_Q36_NO_CORR") != nullptr;
    if (no_corr) std::fprintf(stderr, "strata-q36: STRATA_Q36_NO_CORR: the embedded corrections are skipped\n");
    auto corr = [&](const std::string& name) -> Mat {
        if (no_corr) return {};
        size_t s = 0;
        const strata::TensorInfo* t = gm.find(name, &s);
        if (t == nullptr) return {};
        Mat w;
        w.type = (int) t->type == 43 ? 142 : (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        return w;
    };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0;
    if (nem) m.has_mtp = false;   // Super's NextN/MTP block is validated by the layout but not run yet (no draft path)
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        if (nem) {
            // Nemotron 3.5: attn_norm on every block, then the block's own kind.  The per-layer expert count is the
            // router tensor's own ne[1] (240..496 in Bolt), never the header's global expert_count.
            Layer& n = m.layers[(size_t) l];
            n.nem = (int) g.nem_kind[(size_t) l];
            n.attn = n.nem == strata::core::ModelGeometry::kNemAttn;
            n.attn_norm = f32(L(l, "attn_norm.weight"));
            if (n.nem == strata::core::ModelGeometry::kNemMamba) {
                n.nem_in = mat_any(L(l, "ssm_in.weight"));
                n.nem_out = mat_any(L(l, "ssm_out.weight"));
                size_t sc = 0;   // the per-tensor scales exist only for NVFP4 SSM weights (Bolt), not a K-quant (Super)
                n.nem_in_scale = gm.find(L(l, "ssm_in.scale"), &sc) ? f32(L(l, "ssm_in.scale")) : nullptr;
                n.nem_out_scale = gm.find(L(l, "ssm_out.scale"), &sc) ? f32(L(l, "ssm_out.scale")) : nullptr;
                n.nem_conv = f32(L(l, "ssm_conv1d.weight"));
                n.nem_conv_b = f32(L(l, "ssm_conv1d.bias"));
                n.nem_dt_b = f32(L(l, "ssm_dt.bias"));
                n.nem_a = f32(L(l, "ssm_a"));
                n.nem_d = f32(L(l, "ssm_d"));
                n.nem_norm = f32(L(l, "ssm_norm.weight"));
            } else if (n.nem == strata::core::ModelGeometry::kNemAttn) {
                n.wq = mat_any(L(l, "attn_q.weight"));
                n.wk = mat_any(L(l, "attn_k.weight"));
                n.wv = mat_any(L(l, "attn_v.weight"));
                n.wo = mat_any(L(l, "attn_output.weight"));
            } else {   // a latent MoE block: no mixer, and no gate on the experts
                size_t sr = 0;
                const strata::TensorInfo* tr = find(L(l, "ffn_gate_inp.weight"), sr);
                n.nem_n_expert = (int) tr->shape[1];
                n.nem_used = g.nem_used[(size_t) l];
                n.router = f32(L(l, "ffn_gate_inp.weight"));
                n.exp_probs_b = f32(L(l, "exp_probs_b.bias"));
                n.latent_down = mat_any(L(l, "ffn_latent_down.weight"));
                n.latent_up = mat_any(L(l, "ffn_latent_up.weight"));
                n.nem_up_shexp = mat_any(L(l, "ffn_up_shexp.weight"));
                n.nem_down_shexp = mat_any(L(l, "ffn_down_shexp.weight"));
                size_t su = 0, sd = 0;
                const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
                const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
                n.nem_ff = (int64_t) td->shape[0];   // [ff, latent, n_exp]: this block's own expert FF width
                // Bolt's experts are IQ2_XXS, which the grouped native path has no `down` kernel for: they go through
                // iq_mmvq / native expert kernels that take the iq formats (type 40 NVFP4 the same way), so gate on iq.
                if (!K::iq_supported((int) tu->type) || !K::iq_supported((int) td->type)) {
                    err = L(l, "the latent experts are ") + tu->type_name() + "/" + td->type_name() +
                          ", which the iq kernels do not take";
                    return false;
                }
                n.nem_up_type = (int) tu->type;
                n.nem_down_type = (int) td->type;
                n.nem_src_u = gm.shard(su).tensor_data(*tu);
                n.nem_src_d = gm.shard(sd).tensor_data(*td);
                n.nem_src_usz = (size_t) n.nem_ff * K::iq_row_bytes(n.nem_up_type, g.moe_latent);
                n.nem_src_dsz = (size_t) g.moe_latent * K::iq_row_bytes(n.nem_down_type, n.nem_ff);
            }
            continue;
        }
        const bool is_mtp = l == g.n_layers;
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || strata::core::is_qsa_layer(g, l);
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        if (!y.attn) {
            y.qkv = mat(L(l, "attn_qkv.weight"));
            y.zg = mat(L(l, "attn_gate.weight"));
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.alpha = f32(L(l, "ssm_alpha.weight"));
            y.beta = f32(L(l, "ssm_beta.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSTRATA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
        // the embedded corrections: the MoE block output and the router delta on every layer, the output
        // projection on the layer's kind (ssm_out on GDN layers, attn_output on attention layers)
        y.moe_corr_a = corr(L(l, "ffn_moe_out.weight.lora_a"));
        y.moe_corr_b = corr(L(l, "ffn_moe_out.weight.lora_b"));
        y.router_corr_a = corr(L(l, "ffn_gate_inp.weight.lora_a"));
        y.router_corr_b = corr(L(l, "ffn_gate_inp.weight.lora_b"));
        if (!y.attn) {
            y.corr_a = corr(L(l, "ssm_out.weight.lora_a"));
            y.corr_b = corr(L(l, "ssm_out.weight.lora_b"));
        } else {
            y.corr_a = corr(L(l, "attn_output.weight.lora_a"));
            y.corr_b = corr(L(l, "attn_output.weight.lora_b"));
        }
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
    }
    m.out_norm = f32("output_norm.weight");
    m.head = mat("output.weight");
    {
        size_t s = 0;
        const strata::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.embd = d;
        bytes += nb;
    }
    // ---------------------------------------------------------------- the k=1 MTP drafter (optional)
    if (!sidecar.empty()) {
        auto sc = std::make_shared<strata::GgufModel>(strata::GgufModel::open(sidecar));
        size_t s1 = 0, s2 = 0;
        const strata::TensorInfo* t1 = sc->find("mtp.fc1.weight", &s1);
        const strata::TensorInfo* t2 = sc->find("mtp.fc2.weight", &s2);
        if (t1 == nullptr || t2 == nullptr || t1->type != 1 || t2->type != 1) {
            err = "the MTP sidecar needs mtp.fc1.weight / mtp.fc2.weight (f16)";
            return false;
        }
        const int64_t two_n = t1->shape[0], width = t1->shape[1];
        if (two_n != 2 * g.n_embd || t2->shape[0] != width || t2->shape[1] != g.n_embd) {
            err = "the MTP sidecar's shapes do not match the model ([2*n_embd, width] and [width, n_embd])";
            return false;
        }
        std::vector<float> h1((size_t) two_n * (size_t) width), h2((size_t) width * (size_t) g.n_embd);
        const uint16_t* p1 = (const uint16_t*) sc->shard(s1).tensor_data(*t1);
        const uint16_t* p2 = (const uint16_t*) sc->shard(s2).tensor_data(*t2);
        for (size_t i = 0; i < h1.size(); ++i) h1[i] = strata::kernels::f32_from_f16(p1[i]);
        for (size_t i = 0; i < h2.size(); ++i) h2[i] = strata::kernels::f32_from_f16(p2[i]);
        CK(cudaMalloc(&m.sc_fc1, h1.size() * 4));
        CK(cudaMalloc(&m.sc_fc2, h2.size() * 4));
        CK(cudaMemcpy(m.sc_fc1, h1.data(), h1.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.sc_fc2, h2.data(), h2.size() * 4, cudaMemcpyHostToDevice));
        m.sc_width = (int) width;
        m.sc_loaded = true;
        bytes += h1.size() * 4 + h2.size() * 4;
        std::fprintf(stderr, "strata-q36: MTP sidecar loaded (hidden %d, width %d, %.0f MiB) from %s\n",
                     (int) g.n_embd, (int) width, (double) (h1.size() + h2.size()) * 4 / (1 << 20), sidecar.c_str());
    }
    std::fprintf(stderr, "strata-q36: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first)
    float *sc_x = nullptr, *sc_z = nullptr, *sc_out = nullptr, *sc_hn = nullptr, *sc_e = nullptr;   // the drafter
    int32_t* sc_tok = nullptr;
    void *q8, *xq, *escr;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S, kc, vc;   // per layer; the MTP block's K / V at index n_layers
    // Nemotron 3.5 (m->nemotron): the block driver's buffers, the per-attention-layer K / V, the routed experts'
    // staged weights, and the gating's host staging.  x, h, eparts, logits are shared with the qwen path.
    float *nem_proj = nullptr, *nem_xbc = nullptr, *nem_ym = nullptr, *nem_out = nullptr, *nem_att = nullptr;
    float *nem_q = nullptr, *nem_k = nullptr, *nem_v = nullptr;
    float *nem_lat = nullptr, *nem_hff = nullptr, *nem_dout = nullptr, *nem_expsum = nullptr;
    float *nem_shexp = nullptr, *nem_shout = nullptr, *nem_logits = nullptr;
    std::vector<float*> nem_kc, nem_vc;   // [attention layer][ctx][HKV * HD]
    /// Per MoE layer, the resident experts: `slots` slots of one expert's [up | down] at `ebytes`, an id->slot map
    /// (LRU), so a decode step only copies the experts it has not kept.  Correctness is unaffected (a slot is a
    /// straight copy), it only removes the PCIe traffic.
    struct NemCache {
        int slots = 0;
        size_t ebytes = 0;
        uint8_t* pool = nullptr;
        std::vector<int> id_to_slot, slot_id;
        std::vector<long long> age;
        long long tick = 0;
    };
    std::vector<NemCache> nem_cache;
    /// The prune simulation (measurement): `STRATA_Q36_NEM_KEEP=<file>` holds, per MoE block, the kept expert ids
    /// ([layer i32][n i32][ids i32 x n]); a pruned expert is never selected.  The weights are still there - this
    /// measures the quality of the routing a pruned file would have, without rewriting the file.
    /// STRATA_Q36_NEM_IMATRIX=<file>: accumulate, per MoE block, the input-activation energy - the latent
    /// feeding `ffn_up_exps` and the squared-ReLU FF feeding `ffn_down_exps` - the importance matrix an expert
    /// re-quant wants (the legacy `.dat` layout `llama-quantize` reads: sums divided by the call count).
    float* nem_imx = nullptr;
    int nem_imx_stride = 0;
    std::vector<long long> nem_imx_tok;
    /// Host-side expert residency (CachyLLama's MoE residency, work/scion/docs): keep the hot experts' mmap pages
    /// in RAM with MADV_WILLNEED and release the cold ones with MADV_COLD (non-destructive, valid for the model's
    /// MAP_SHARED mapping), so a model larger than RAM does not turn every expert gather into a disk fault.  A
    /// per-MoE-block recency+frequency cache sizes the hot set (STRATA_Q36_NEM_RESIDENT, default 64).
    struct NemRes {
        int cap = 0;
        std::vector<int> id_slot, slot_id;       // [n_expert] / [cap]
        std::vector<long long> last, freq, loaded;   // [cap]
        long long tick = 0;
        long long hits = 0, misses = 0, evicts = 0;
    };
    std::vector<NemRes> nem_res;
    bool nem_res_on = false;
    static void madv_range(const void* p, size_t n, int advice) {
#if defined(__linux__)
        const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1), e = ((uintptr_t) p + n + pg - 1) & ~(pg - 1);
        if (e > a) (void) madvise((void*) a, (size_t) (e - a), advice);
#else
        (void) p; (void) n; (void) advice;
#endif
    }
    /// Marks the block's selected experts hot: on a miss, evict the lowest recency+frequency slot (MADV_COLD) and
    /// WILLNEED the new expert's pages.  Advisory only - the kernel decides physical residency.
    void nem_res_touch(size_t l, const Layer& L, const std::vector<int>& ids, int Kp) {
        NemRes& R = nem_res[l];
        if (R.cap <= 0) return;
        ++R.tick;
        for (int k = 0; k < Kp; ++k) {
            const int e = ids[(size_t) k];
            if (e < 0 || (size_t) e >= R.id_slot.size()) continue;
            int s = R.id_slot[(size_t) e];
            if (s < 0) {
                ++R.misses;
                int victim = -1;
                double best = 1e300;
                for (int i = 0; i < R.cap; ++i) {
                    if (R.slot_id[(size_t) i] < 0) { victim = i; break; }
                    const double rec = 1.0 / (1.0 + (double) (R.tick - R.last[(size_t) i]));
                    const double frq = (double) R.freq[(size_t) i] / (1.0 + (double) (R.tick - R.loaded[(size_t) i]));
                    const double sc = 0.5 * rec + 0.5 * frq;
                    if (sc < best) { best = sc; victim = i; }
                }
                if (victim < 0) victim = 0;
                if (R.slot_id[(size_t) victim] >= 0) {
                    const int oe = R.slot_id[(size_t) victim];
                    madv_range(L.nem_src_u + (size_t) oe * L.nem_src_usz, L.nem_src_usz, MADV_COLD);
                    madv_range(L.nem_src_d + (size_t) oe * L.nem_src_dsz, L.nem_src_dsz, MADV_COLD);
                    R.id_slot[(size_t) oe] = -1;
                    ++R.evicts;
                }
                s = victim;
                R.slot_id[(size_t) s] = e;
                R.id_slot[(size_t) e] = s;
                R.loaded[(size_t) s] = R.tick;
                R.freq[(size_t) s] = 0;
                madv_range(L.nem_src_u + (size_t) e * L.nem_src_usz, L.nem_src_usz, MADV_WILLNEED);
                madv_range(L.nem_src_d + (size_t) e * L.nem_src_dsz, L.nem_src_dsz, MADV_WILLNEED);
            } else {
                ++R.hits;
            }
            R.last[(size_t) s] = R.tick;
            R.freq[(size_t) s] += 1;
        }
    }
    void nem_res_stats() {
        if (!nem_res_on) return;
        long long h = 0, m = 0, ev = 0;
        for (const NemRes& R : nem_res) { h += R.hits; m += R.misses; ev += R.evicts; }
        std::fprintf(stderr, "strata-q36: Nemotron: expert residency: touches %lld, policy hit rate %.1f%%, evictions %lld\n",
                     h + m, (h + m) ? 100.0 * (double) h / (double) (h + m) : 0.0, ev);
    }
    std::vector<std::vector<uint8_t>> nem_keep;
    bool nem_keep_loaded = false;    void nem_keep_load() {
        nem_keep_loaded = true;
        const char* p = std::getenv("STRATA_Q36_NEM_KEEP");
        if (p == nullptr) return;
        FILE* f = std::fopen(p, "rb");
        if (f == nullptr) return;
        nem_keep.assign(m->layers.size(), {});
        while (true) {
            int32_t l = 0, n = 0;
            if (std::fread(&l, 4, 1, f) != 1 || std::fread(&n, 4, 1, f) != 1) break;
            std::vector<int32_t> ids((size_t) std::max(n, 0));
            if (n > 0 && std::fread(ids.data(), 4, (size_t) n, f) != (size_t) n) break;
            if (l < 0 || (size_t) l >= nem_keep.size()) continue;
            const Layer& L = m->layers[(size_t) l];
            nem_keep[(size_t) l].assign((size_t) L.nem_n_expert, 0);
            for (int32_t e : ids) if (e >= 0 && e < L.nem_n_expert) nem_keep[(size_t) l][(size_t) e] = 1;
        }
        std::fclose(f);
    }
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    strata::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores / probabilities, kAttScoreFloats floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][<= 257]
    __half* att_p16 = nullptr;         // the probabilities in FP16 (kAttScoreFloats halves)
    __half *k16 = nullptr, *v16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands
    size_t kAttScoreFloats = (size_t) 64 << 20;   // 256 MB (16 M floats when the experts' fit is close)
    // the prompt's MMQ experts
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    // the embedded corrections' scratch: the A pass's output t [tmax][rank], the branch [tmax][N], their q8_1
    // images, and the f16 round-trip scratch the f16 router pairs use (lora_corr_apply)
    float *corr_t = nullptr, *corr = nullptr;
    void *corr_xq = nullptr, *corr_tq = nullptr;
    uint16_t *corr_x16 = nullptr, *corr_t16 = nullptr;
    // STRATA_Q36_DECODE_TIME=1: T=1 decode timing.  Events around each replay (the headline number) and, in
    // the eager arm (--no-graph), a per-layer class split: mixer / out-projection correction / router+topk /
    // routed experts / shared+combine.  stderr, a 64-step window average.
    bool time_decode = false;
    cudaEvent_t ev_step[2] = {};
    cudaEvent_t ev_head[2] = {};
    double t_head_ms = 0;
    std::vector<cudaEvent_t> ev_cls;   // [layer][class][start/stop]
    static constexpr int kTimeCls = 14;
    double t_step_ms = 0, t_cls_ms[kTimeCls] = {};
    long long t_steps = 0;
    bool use_graph = true;
    // The drafter's training pairs, dumped off this box's own decode path: (the hidden at pos - 1, the token this
    // step processes, the token the engine chose from it, pos).  moe/mtp_release_train.py's convention exactly, so
    // the head can train on the engine's hiddens and its own greedy - llama.cpp's probes are a different numerical
    // realization of the same model and a head fitted to those loses ~20 acceptance points at runtime.
    // Opt-in, measurement/training only: STRATA_Q36_MTP_PROBE=<file>.  A pos jump marks a prompt, so the
    // assembler can cut windows where a request ended.
    std::FILE* mtp_probe = nullptr;
    float* probe_h = nullptr;
    float* probe_hd = nullptr;   // device: the pending pair's hidden (a window overwrites hmain before it is used)
    int32_t probe_tok = 0;
    int64_t probe_pos = 0;
    bool probe_have = false;
    long long probe_n = 0;
    // The ablation arm (measurement only: the outputs change, the node costs are read off the step).  Each flag
    // drops one correction / router node (or swaps top-k for a trivial fill) so the graph replay's difference to
    // the full arm is that node's own cost.
    bool skip_xa = false, skip_xb = false, skip_ma = false, skip_mb = false, skip_tk = false, skip_rt = false;
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only)

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        int32_t* slot_of_d = nullptr;
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(STRATA_Q36_CPU_POOL)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
#endif
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
            if (!row_ids[li].empty())
                for (int e = 0; e < n * Kp; ++e) hy[li].score[(size_t) row_ids[li][(size_t) e]] += 1.0;
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        if (pos % kRebalanceEvery == 0) {
            CK(cudaStreamSynchronize(st));
            rebalance(8);
        }
    }

    void init(const Model& model, int ctx_, int tmax_) {
        m = &model;
        ctx = ctx_;
        tmax = std::max(tmax_, kVerify);
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        if (const char* pf = std::getenv("STRATA_Q36_MTP_PROBE")) {   // before the buffer pool: probe_hd is in it
            mtp_probe = std::fopen(pf, "wb");
            if (!mtp_probe) {
                std::fprintf(stderr, "strata-q36: cannot write the MTP probe %s\n", pf);
                std::exit(1);
            }
        }
        x = dalloc(T * N); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N); hlast = dalloc(N);
        if (mtp_probe) probe_hd = dalloc(N);
        if (m->sc_loaded) {
            sc_x = dalloc(2 * N); sc_z = dalloc((size_t) m->sc_width); sc_out = dalloc(N); sc_hn = dalloc(N);
            sc_e = dalloc(N); sc_tok = dalloc_t<int32_t>(1);
        }
        qkv = dalloc(T * C); hc = dalloc(T * C); z = dalloc(T * g.ssm_value_dim);
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads); gdn_y = dalloc(T * g.ssm_value_dim);
        qg = dalloc(T * 2 * g.n_head * g.head_dim); kx = dalloc(T * g.n_head_kv * g.head_dim);
        vx = dalloc(T * g.n_head_kv * g.head_dim); q = dalloc(T * g.n_head * g.head_dim);
        gate = dalloc(T * g.n_head * g.head_dim); att = dalloc(T * g.n_head * g.head_dim);
        logits_r = dalloc(T * (g.n_expert + 1));
        eparts = dalloc(T * Kp * N); moe_out = dalloc(T * N);
        sg = dalloc(T * g.n_ff_shexp); su = dalloc(T * g.n_ff_shexp); shh = dalloc(T * g.n_ff_shexp); sy = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        corr_t = dalloc(T * (size_t) strata::kernels::kLoraCorrMaxRank);
        corr = dalloc(T * N);
        CK(cudaMalloc(&corr_xq, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&corr_tq, K::native_q8_1_bytes((int) strata::kernels::kLoraCorrMaxRank, 1) * T));
        corr_x16 = dalloc_t<uint16_t>(std::min<size_t>(T, (size_t) strata::kernels::kLoraCorrRoundRows) * N);
        corr_t16 = dalloc_t<uint16_t>(T * (size_t) strata::kernels::kLoraCorrMaxRank);
        time_decode = std::getenv("STRATA_Q36_DECODE_TIME") != nullptr;
        skip_xa = std::getenv("STRATA_Q36_SKIP_XA") != nullptr;   // the out correction's A pass
        skip_xb = std::getenv("STRATA_Q36_SKIP_XB") != nullptr;   // ... its B pass
        skip_ma = std::getenv("STRATA_Q36_SKIP_MA") != nullptr;   // the mixed pair's A (the MoE and router deltas)
        skip_mb = std::getenv("STRATA_Q36_SKIP_MB") != nullptr;   // ... its B
        skip_tk = std::getenv("STRATA_Q36_SKIP_TK") != nullptr;   // top-k, swapped for a trivial ids fill
        skip_rt = std::getenv("STRATA_Q36_SKIP_RT") != nullptr;   // the router's f32 product
        if (time_decode) {
            CK(cudaEventCreate(&ev_step[0]));
            CK(cudaEventCreate(&ev_step[1]));
            CK(cudaEventCreate(&ev_head[0]));
            CK(cudaEventCreate(&ev_head[1]));
            ev_cls.resize((m->layers.size() + 1) * kTimeCls * 2);
            for (auto& e : ev_cls) CK(cudaEventCreate(&e));
        }
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cuBLAS handle failed\n");
            std::exit(1);
        }
        att_s = dalloc(kAttScoreFloats);
        sk_part = dalloc((size_t) kSplitK * T * (g.n_expert + 1));
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        k16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        v16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        use_mmq = MMQ::built() && std::getenv("STRATA_Q36_NO_MMQ") == nullptr;
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L);
        if (m->has_mtp) use_mmq = use_mmq && mmq_ok(m->mtp);
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx = std::make_unique<MMQ::Context>();
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            ident = dalloc_t<int32_t>((size_t) ne);
            rinv = dalloc_t<int32_t>((size_t) ne);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ne, st);
            CK(cudaMalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(cudaMalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            mq_gu = dalloc((size_t) ne * 2 * FF);
            mq_h = dalloc((size_t) ne * FF);
        }
        std::fprintf(stderr, "strata-q36: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            if (!gemm.init(st, big, gerr)) {
                std::fprintf(stderr, "strata-q36: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        CK(cudaMalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, 64));   // 64 query tokens per attention batch
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        for (const Layer& L : m->layers) {
            if (L.attn) {
                conv.push_back(nullptr);
                S.push_back(nullptr);
                kc.push_back(dalloc((size_t) g.n_head_kv * ctx * g.head_dim));
                vc.push_back(dalloc((size_t) g.n_head_kv * ctx * g.head_dim));
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                conv.push_back(dalloc(C * (g.ssm_d_conv - 1)));
                S.push_back(dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size));
                kc.push_back(nullptr);
                vc.push_back(nullptr);
                v_qkv.push_back(dalloc((size_t) kVerify * C));
                v_hc.push_back(dalloc((size_t) kVerify * C));
                v_alpha.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
            }
        }
        if (m->has_mtp || m->sc_loaded) {   // the MTP block's or the drafter's logits/pick buffers (T rows of N/A)
            if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers)
            conv.push_back(nullptr);
            S.push_back(nullptr);
            kc.push_back(dalloc((size_t) g.n_head_kv * ctx * g.head_dim));
            vc.push_back(dalloc((size_t) g.n_head_kv * ctx * g.head_dim));
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
            }
            if (m->sc_loaded && !m->has_mtp) {   // the drafter's own: logits row and pick (the head call reads them)
                logits_m = dalloc((size_t) g.n_vocab);
                pick_m = dalloc_t<int32_t>(1);
            }
        }
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        if (m->nemotron) {
            // Nemotron 3.5: the mamba-2 / attention / latent-MoE driver's buffers, the per-attention K / V and the
            // routed experts' staging (one slot per top-k entry, the caller's chosen experts' weights copied in).
            const int64_t DI = g.ssm_value_dim, DS = g.ssm_state_size, NG = g.ssm_k_heads, DTR = g.ssm_dt_rank;
            const int64_t ch = DI + 2 * NG * DS, LAT = g.moe_latent;
            int64_t max_ff = 1, max_ne = 1;
            for (const Layer& L : m->layers)
                if (L.nem == strata::core::ModelGeometry::kNemMoe) {
                    max_ff = std::max(max_ff, L.nem_ff);
                    max_ne = std::max(max_ne, (int64_t) L.nem_n_expert);
                }
            nem_proj = dalloc((size_t) (2 * DI + 2 * NG * DS + DTR));
            nem_xbc = dalloc((size_t) ch);
            nem_ym = dalloc((size_t) DI);
            nem_out = dalloc((size_t) N);
            nem_att = dalloc((size_t) g.n_head * g.head_dim);
            nem_q = dalloc((size_t) g.n_head * g.head_dim);
            nem_k = dalloc((size_t) g.n_head_kv * g.head_dim);
            nem_v = dalloc((size_t) g.n_head_kv * g.head_dim);
            nem_lat = dalloc((size_t) LAT);
            nem_hff = dalloc((size_t) max_ff);
            nem_dout = dalloc((size_t) LAT);
            nem_expsum = dalloc((size_t) LAT);
            nem_shexp = dalloc((size_t) g.n_ff_shexp);
            nem_shout = dalloc((size_t) N);
            nem_logits = dalloc((size_t) max_ne);
            nem_kc.assign(m->layers.size(), nullptr);
            nem_vc.assign(m->layers.size(), nullptr);
            for (size_t l = 0; l < m->layers.size(); ++l)
                if (m->layers[l].attn) {
                    nem_kc[l] = dalloc((size_t) g.n_head_kv * (size_t) ctx * g.head_dim);
                    nem_vc[l] = dalloc((size_t) g.n_head_kv * (size_t) ctx * g.head_dim);
                }
            // The resident expert cache: each MoE layer gets as many slots as its share of the free VRAM allows
            // (LRU), so a decode step only gathers the experts it has not kept.  A slot is a straight copy of one
            // expert's [up | down], so the outputs do not depend on the cache.  STRATA_Q36_NEM_NO_CACHE=1: gather
            // every selected expert each step (the pre-cache behavior).
            nem_cache.assign(m->layers.size(), NemCache{});
            {
                const bool no_cache = std::getenv("STRATA_Q36_NEM_NO_CACHE") != nullptr;
                int n_moe = 0;
                size_t total = 0;
                for (const Layer& L : m->layers)
                    if (L.nem == strata::core::ModelGeometry::kNemMoe) {
                        ++n_moe;
                        total += (L.nem_src_usz + L.nem_src_dsz) * (size_t) L.nem_n_expert;
                    }
                size_t fr2 = 0, tot2 = 0;
                CK(cudaMemGetInfo(&fr2, &tot2));
                const size_t reserve = (size_t) ((std::getenv("STRATA_Q36_NEM_CACHE_RESERVE_GIB")
                                                      ? std::atof(std::getenv("STRATA_Q36_NEM_CACHE_RESERVE_GIB"))
                                                      : 4.0) * (double) (1ull << 30));
                const size_t budget = no_cache || fr2 <= reserve ? 0 : fr2 - reserve;
                const double frac = total ? std::min(1.0, (double) budget / (double) total) : 0.0;
                size_t used = 0;
                if (n_moe > 0 && total > 0)
                    for (size_t l = 0; l < m->layers.size(); ++l) {
                        const Layer& L = m->layers[l];
                        if (L.nem != strata::core::ModelGeometry::kNemMoe) continue;
                        const size_t eb = L.nem_src_usz + L.nem_src_dsz;
                        int s = (int) (frac * (double) L.nem_n_expert);
                        if (s < L.nem_used) s = L.nem_used;      // the Kp current experts must never evict each other
                        if (s > L.nem_n_expert) s = L.nem_n_expert;
                        NemCache& C = nem_cache[l];
                        C.slots = s;
                        C.ebytes = eb;
                        CK(cudaMalloc(&C.pool, (size_t) s * eb));
                        C.id_to_slot.assign((size_t) L.nem_n_expert, -1);
                        C.slot_id.assign((size_t) s, -1);
                        C.age.assign((size_t) s, 0);
                        used += (size_t) s * eb;
                    }
                std::fprintf(stderr, "strata-q36: Nemotron: %lld channels, %lld d_in_proj, latent %lld, max FF %lld;"
                             " expert cache %.2f of %.2f GiB resident (%.0f%%), the rest gathered per layer\n",
                             (long long) ch, (long long) (2 * DI + 2 * NG * DS + DTR), (long long) LAT,
                             (long long) max_ff, (double) used / (1 << 30), (double) total / (1 << 30),
                             total ? 100.0 * (double) used / (double) total : 0.0);
            }
            if (std::getenv("STRATA_Q36_NEM_IMATRIX")) {
                nem_imx_stride = (int) (LAT + max_ff);
                CK(cudaMalloc(&nem_imx, (size_t) nem_imx_stride * m->layers.size() * 4));
                CK(cudaMemset(nem_imx, 0, (size_t) nem_imx_stride * m->layers.size() * 4));
                nem_imx_tok.assign(m->layers.size(), 0);
            }
            if (const char* rn = std::getenv("STRATA_Q36_NEM_RESIDENT")) {
                nem_res_on = true;
                const int cap_req = std::max(1, std::atoi(rn));
                nem_res.assign(m->layers.size(), NemRes{});
                for (size_t l = 0; l < m->layers.size(); ++l) {
                    const Layer& L = m->layers[l];
                    if (L.nem != strata::core::ModelGeometry::kNemMoe) continue;
                    NemRes& R = nem_res[l];
                    R.cap = std::min<int>(L.nem_n_expert, cap_req);
                    R.id_slot.assign((size_t) L.nem_n_expert, -1);
                    R.slot_id.assign((size_t) R.cap, -1);
                    R.last.assign((size_t) R.cap, 0);
                    R.freq.assign((size_t) R.cap, 0);
                    R.loaded.assign((size_t) R.cap, 0);
                }
                std::fprintf(stderr, "strata-q36: Nemotron: expert residency on (%d per MoE block)\n", cap_req);
            }
        }
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                     m->has_mtp ? ", MTP block loaded" : "", (double) fr / (1 << 30));
    }

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        const auto& g = m->g;
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
        CK(cudaStreamSynchronize(st));
        pos = 0;
    }

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y = W x with the out projection's correction A pass in the same launch (T = 1): mm()'s prep, then the
    /// fused [mmvq rows + g128 A rows] (native_mmvq_corr_aq) - the caller runs the B pass next.  False where
    /// the pair is not available; the caller falls back to mm() + corr_branch_staged().
    bool mm_fused_corr_a(const Mat& w, const float* xin, float* out, const Mat& a, bool staged = false) {
        if (a.type != 142 || a.n_in != w.n_in) return false;
        if (!staged) prep(xin, w.n_in, 1, q8);
        return K::native_mmvq_corr_aq(w.type, w.d, q8, out, w.n_in, w.n_out, a.d, a.n_out, corr_tq, st);
    }
    /// y1 = W1 x, y2 = W2 x in one launch at one row (the two applications' shared activation); falls back to
    /// the two calls where the pair is not available.
    void mm_pair(const Mat& w1, float* y1, const Mat& w2, float* y2, int T) {
        if (T == 1 && !(g_t1v1 & 32u) && w1.n_in == w2.n_in &&
            K::native_mmvq_pair1(w1.type, w1.d, w1.n_out, w2.d, w2.n_out, xq, y1, y2, w1.n_in, st))
            return;
        apply(w1, xq, y1, T);
        apply(w2, xq, y2, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("STRATA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* q) {
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) n * T), kThreads, 0, st>>>(xin, x16, (int64_t) n * T);
        else quant(xin, n, T, q);
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (T > kGemmT) gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        else mmq(w, q, out, T);
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) { K::native_quantize_q8_1(xin, q, n * T, 1, st); }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }

    /// dst [T][n_out] = B (A x): one g128 correction branch (the out-projection and the MoE block output).
    /// The factors are type 43, the PQ2_0 block - the same 34 bytes per 128 as the experts - so both passes run
    /// on the q8_1 image of their input, the fork's mul_mat path for that container.  A single row (the decode
    /// step) folds the two quantizations into the passes (quant x, A+q, B+add); a batch keeps the staged chain.
    void corr_branch(const Mat& a, const Mat& b, int T, const float* x, float* dst, bool accumulate) {
        quant(x, a.n_in, T, corr_xq);
        if (T == 1) {
            K::iq_corr_g128_aq(a.d, corr_xq, a.n_in, a.n_out, corr_tq, st);
            K::iq_corr_g128_b(b.d, corr_tq, b.n_in, b.n_out, dst, accumulate ? 1 : 0, st);
            return;
        }
        K::iq_mmvq(142, a.d, corr_xq, corr_t, a.n_in, a.n_out, T, st);
        quant(corr_t, b.n_in, T, corr_tq);
        if (accumulate) {
            K::iq_mmvq(142, b.d, corr_tq, corr, b.n_in, b.n_out, T, st);
            k_corr_add<<<grid1((int64_t) T * b.n_out), kThreads, 0, st>>>(dst, corr, b.n_out, b.n_out,
                                                                          (int64_t) T * b.n_out);
            return;
        }
        K::iq_mmvq(142, b.d, corr_tq, dst, b.n_in, b.n_out, T, st);
    }
    /// out [T][ld_out] += B (A x): the branch through `corr`, then the f32 add (the fork's ggml_add).
    void corr_add(const Mat& a, const Mat& b, int T, const float* x, float* out, int ld_out) {
        if (T == 1) {   // fused: the B pass adds straight into the destination row
            corr_branch(a, b, T, x, out, true);
            return;
        }
        corr_branch(a, b, T, x, corr, false);
        k_corr_add<<<grid1((int64_t) T * b.n_out), kThreads, 0, st>>>(out, corr, ld_out, b.n_out,
                                                                      (int64_t) T * b.n_out);
    }
    /// The g128 branch from an already staged q8_1 image of x: the native expert path quantizes h for the
    /// experts themselves, and the MoE branch reads the same h - the same blocks, one node fewer.
    void corr_branch_staged(const Mat& a, const Mat& b, int T, const void* xq_staged, float* dst, bool accumulate) {
        if (T == 1) {
            if (!skip_xa) K::iq_corr_g128_aq(a.d, xq_staged, a.n_in, a.n_out, corr_tq, st);
            if (!skip_xb) K::iq_corr_g128_b(b.d, corr_tq, b.n_in, b.n_out, dst, accumulate ? 1 : 0, st);
            return;
        }
        K::iq_mmvq(142, a.d, xq_staged, corr_t, a.n_in, a.n_out, T, st);
        quant(corr_t, b.n_in, T, corr_tq);
        if (accumulate) {   // the multi-column B writes, so the add is a second pass (corr_add's own pattern)
            K::iq_mmvq(142, b.d, corr_tq, corr, b.n_in, b.n_out, T, st);
            k_corr_add<<<grid1((int64_t) T * b.n_out), kThreads, 0, st>>>(dst, corr, b.n_out, b.n_out,
                                                                          (int64_t) T * b.n_out);
            return;
        }
        K::iq_mmvq(142, b.d, corr_tq, dst, b.n_in, b.n_out, T, st);
    }
    /// The router delta (f16 pairs): logits [T][ld_logits] += B (A x) with the repo's f16 round-trip rule
    /// (the fork's F16 matmul rule).  A single row runs the fused pair; a batch the staged lora_corr_apply.
    void corr_router(const Layer& L, int T, const float* x, int ld_logits) {
        const auto& g = m->g;
        if (T == 1) {
            strata::kernels::lora_corr_router((const uint16_t*) L.router_corr_a.d, (const uint16_t*) L.router_corr_b.d,
                                              x, corr_t16, logits_r, (int) g.n_embd, (int) L.router_corr_a.n_out,
                                              (int) g.n_expert, st);
            return;
        }
        const int64_t n = (int64_t) T * g.n_expert;
        CK(cudaMemsetAsync(corr, 0, (size_t) n * 4, st));
        strata::kernels::lora_corr_apply((const uint16_t*) L.router_corr_a.d, (const uint16_t*) L.router_corr_b.d,
                                         x, corr_x16, corr_t16, corr, T, (int) g.n_embd, (int) L.router_corr_a.n_out,
                                         (int) g.n_expert, st);
        k_corr_add<<<grid1(n), kThreads, 0, st>>>(logits_r, corr, ld_logits, (int) g.n_expert, n);
    }

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout, bool& xq_staged) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        const bool tt = time_decode && T == 1 && !graph_mode;   // the class split is the eager arm only
        auto tick = [&](int cls, bool start) {
            if (tt) cudaEventRecord(ev_cls[((size_t) li * kTimeCls + cls) * 2 + (start ? 0 : 1)], st);
        };
        tick(0, true);   // the mixer: attention / GDN through its out projection
        // the previous layer's k_moe_out wrote this mixer input and staged its q8_1 image (single-row windows):
        // the quantize is already done then
        const bool xq_hot = xq_staged && T <= kGemmT;
        xq_staged = false;
        bool tail_fused = false;   // the router tail's launch carries the deltas, top-k and the group tables
        bool gdn_y_staged = false; // k_gdn_seq staged q8_1 of its output for the out projection
        bool att_staged = false;   // k_attn_merge staged q8_1 of its output for the out projection
        if (!L.attn) {
            float* qkv_b = verify ? v_qkv[li] : qkv;
            float* hc_b = verify ? v_hc[li] : hc;
            float* al_b = verify ? v_alpha[li] : alpha;
            float* be_b = verify ? v_beta[li] : beta;
            if (!xq_hot) prep(h, N, T, xq);
            mm_pair(L.qkv, qkv_b, L.zg, z, T);
            tick(0, false);
            tick(1, true);   // alpha/beta and the conv in one launch at one row
            if (T == 1) {
                const int ab_blocks = (2 * HV + 3) / 4;
                k_gdn_ab_conv<<<ab_blocks + C / 128, 128, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N, HV,
                                                                   conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                                   !verify, ab_blocks);
                tick(1, false);
                tick(2, true);   // the conv rides in class 1's launch at one row
                tick(2, false);
            } else {
            if (T <= kGemmT) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                      HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            tick(1, false);
            tick(2, true);   // the conv
            // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
            // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
            // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
            // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
            // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
            tick(2, false);
            }
            tick(3, true);   // the delta rule and the norm
            if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                  be_b, gdn_y, HK, HV, T);
                k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
            } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                // (and it stages q8_1 of its own output at one row to T <= kGemmT: the out projection's prep)
                k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                       T, !verify, (T <= kGemmT) ? (Q81Block*) q8 : nullptr);
                gdn_y_staged = T <= kGemmT;
            }
            tick(3, false);
            tick(4, true);   // the out projection, the correction's A pass folded in at one row
            const bool corr_a_done = T == 1 && L.corr_a.d && !skip_xa && !(g_t1v1 & 4u) &&
                                     mm_fused_corr_a(L.ssm_out, gdn_y, y, L.corr_a, gdn_y_staged && !(g_t1v1 & 64u));
            if (!corr_a_done) mm(L.ssm_out, gdn_y, y, T);
            tick(4, false);
            tick(5, true);   // the out-projection correction
            if (L.corr_a.d) {
                if (corr_a_done) {
                    if (!skip_xb) K::iq_corr_g128_b(L.corr_b.d, corr_tq, L.corr_b.n_in, L.corr_b.n_out, y, 1, st);
                } else if (T <= kGemmT) corr_branch_staged(L.corr_a, L.corr_b, T, q8, y, true);
                else corr_add(L.corr_a, L.corr_b, T, gdn_y, y, N);
            }
            tick(5, false);
        } else {
            if (!xq_hot) prep(h, N, T, xq);
            apply(L.wq, xq, qg, T);
            mm_pair(L.wk, kx, L.wv, vx, T);
            tick(0, false);
            tick(1, true);   // the attention prep (rope, q/k norms, the cache write)
            k_attn_prep<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, kc[li], vc[li], H,
                                                              HKV, HD, m->n_rot, dpos, ctx, m->rope_base, m->eps);
            tick(1, false);
            tick(2, true);   // the scores / values (either path) and the output gate
            if (T > kGemmT) {
                // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
                // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
                // FP16 probabilities; the queries in slices whose scores fit
                const int P = (int) p0 + T;
                const int ldp = (P + 7) / 8 * 8;
                const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
                const int G = H / HKV;
                const float one = 1.0f, zero = 0.0f;
                k_kv_f16<<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kc[li], vc[li], k16, v16, ctx, P, HD, HKV);
                k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Kh = k16 + (size_t) kvh * P * HD;
                        const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                        float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, Kh, CUDA_R_16F, HD,
                                                       0, Qh, CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp,
                                                       (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                    }
                    k_attn_softmax16<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                       1.0f / sqrtf((float) HD));
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Vh = v16 + (size_t) kvh * P * HD;
                        const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                        float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, Vh, CUDA_R_16F, HD,
                                                       0, Sh, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                       H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention values GEMM failed\n");
                            std::exit(1);
                        }
                    }
                }
                k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
            } else {
                // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
                // context, past-the-end chunks return at once)
                const int rows_per = att_rows / H;
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    const int nc = graph_mode ? n_chunk
                                              : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                    k_attn_part<<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, kc[li], vc[li], dpos, t0, H, HKV, ctx,
                                                                         1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl);
                    k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att,
                                                        (T <= kGemmT) ? (Q81Block*) q8 : nullptr);
                }
                att_staged = T <= kGemmT;
            }
            tick(2, false);
            tick(3, true);   // GDN-only class: nothing on an attention layer (an empty pair keeps the read valid)
            tick(3, false);
            tick(4, true);   // the out projection, the correction's A pass folded in at one row
            const bool corr_a_done = T == 1 && L.corr_a.d && !skip_xa && !(g_t1v1 & 4u) &&
                                     mm_fused_corr_a(L.wo, att, y, L.corr_a, att_staged && !(g_t1v1 & 64u));
            if (!corr_a_done) mm(L.wo, att, y, T);
            tick(4, false);
            tick(5, true);   // the out-projection correction
            if (L.corr_a.d) {
                if (corr_a_done) {
                    if (!skip_xb) K::iq_corr_g128_b(L.corr_b.d, corr_tq, L.corr_b.n_in, L.corr_b.n_out, y, 1, st);
                } else if (T <= kGemmT) corr_branch_staged(L.corr_a, L.corr_b, T, q8, y, true);
                else corr_add(L.corr_a, L.corr_b, T, att, y, N);
            }
            tick(5, false);
        }
        tick(6, true);   // the post-attention norm, the router logits and the mixed A pass in one launch
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps, (T <= kGemmT) ? (Q81Block*) xq : nullptr);
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        const bool one = T == 1;
        const bool mixed_ok = one && !(g_t1v1 & 1u) && L.moe_corr_a.d && L.router_corr_a.d && L.moe_corr_a.n_in == N &&
                              L.moe_corr_b.n_out == N;
        bool mixed_a_fused = false;
        if (mixed_ok && !(g_t1v1 & 16u) && !skip_rt && !skip_ma)
            mixed_a_fused = K::native_gemv_corr_mixed_a(L.router_ext, h, logits_r, N, (int) g.n_expert + 1,
                                                       L.moe_corr_a.d, xq, L.moe_corr_a.n_in, L.moe_corr_a.n_out, corr_tq,
                                                       L.router_corr_a.d, (int) g.n_embd, (int) L.router_corr_a.n_out, corr_t16, st);
        if (!mixed_a_fused) {
            if (one) {
                if (!skip_rt) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, 1);
            } else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        }
        tick(6, false);
        tick(7, true);   // the router delta (f16) and the MoE delta (g128): one mixed pair at one row
        bool mixed = false;
        // at one row the deltas' B pass, top-k and the group tables are one launch: it wants the deltas'
        // inputs (mixed A's outputs), the native expert path's tables and the 256 x 8 router
        const bool hy_here = lhy(li) && (T <= hybrid_t || !main_hybrid);
        tail_fused = mixed_ok && one && !(g_t1v1 & 2u) && !skip_mb && !skip_tk && !hy_here &&
                     K::native_router_tail_ok(L.moe_corr_b.n_in, L.moe_corr_b.n_out, L.router_corr_b.n_in,
                                              (int) g.n_expert, (int) g.n_expert, (int) Kp);
        if (mixed_ok) {
            if (!mixed_a_fused && !skip_ma)
                K::iq_corr_mixed_a(L.moe_corr_a.d, xq, L.moe_corr_a.n_in, L.moe_corr_a.n_out, corr_tq,
                                   L.router_corr_a.d, h, (int) g.n_embd, (int) L.router_corr_a.n_out, corr_t16, st);
            if (!tail_fused && !skip_mb)
                K::iq_corr_mixed_b(L.moe_corr_b.d, corr_tq, L.moe_corr_b.n_in, L.moe_corr_b.n_out, corr,
                                   L.router_corr_b.d, corr_t16, (int) L.router_corr_b.n_in, (int) g.n_expert, logits_r, st);
            mixed = true;
        } else if (L.router_corr_a.d) {
            corr_router(L, T, h, one ? (int) g.n_expert + 1 : (int) g.n_expert);
        }
        tick(7, false);
        tick(8, true);   // the router tail at one row (the deltas, top-k and the tables) or just top-k
        if (tail_fused)
            K::native_router_tail(L.moe_corr_b.d, corr_tq, L.moe_corr_b.n_in, L.moe_corr_b.n_out, corr,
                                  L.router_corr_b.d, corr_t16, L.router_corr_b.n_in, (int) g.n_expert, logits_r, ids,
                                  ewts, (int) g.n_expert, (int) Kp, L.blobs, L.stride, (int) (T * Kp), grp_ptr,
                                  grp_start, n_groups, ent_dst, ent_tok, st);
        else if (skip_tk) k_topk_dummy<<<T, kThreads, 0, st>>>(ids, ewts, Kp);
        else K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        tick(8, false);
        tick(9, true);   // the routed experts
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = lhy(li) && (T <= hybrid_t || !main_hybrid);
        bool native_experts = false;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && use_mmq) {
            // a prompt chunk: the experts on llama.cpp's MMQ (int8, the weights read once per expert): the entries
            // sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down into rows the
            // combine reads through entry -> sorted row
            const int ne = (int) g.n_expert;
            CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
            k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt);
            k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
            k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
            CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
            if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (lhy(li))
                for (int x = 0; x < ne; ++x) hy[li].score[(size_t) x] += h_cnt[li * g.n_expert + x];
            const int64_t maxr = hpin[10];
            const uint8_t* wbase = lhy(li) ? stream_take((int) li) : L.blobs;
            MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
            MMQ::Product gu;
            gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
            gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.total_rows = n_ent; gu.max_rows = maxr;
            gu.dst = mq_gu; gu.ld_dst = 2 * FF;
            mctx->run(gu, st);
            MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
            MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
            MMQ::Product dn;
            dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
            dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
            dn.total_rows = n_ent; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
            mctx->run(dn, st);
            if (lhy(li)) stream_done();
            prow = rinv;
        } else {
            // the group tables (and, past the first row, the q8_1 image of h: k_add_rms staged it for T <= 8);
            // at one row the router tail's launch already built them
            if (!tail_fused) {
                const unsigned qblocks = (T <= kGemmT) ? 0 : (unsigned) (((int64_t) N * T + kThreads - 1) / kThreads);
                K::native_group_quant(ids, (int) n_ent, Kp, (int) g.n_expert, L.blobs, L.stride, grp_ptr, grp_start,
                                      n_groups, ent_dst, ent_tok, h, (Q81Block*) xq, (int) (N * T), (int) qblocks, st);
            }
            tick(9, false);
            tick(10, true);
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st, 0, one);
            tick(10, false);
            native_experts = true;
        }
        if (!native_experts) {
            tick(9, false);   // the other arms' setup and compute in one span
            tick(10, true);
        }
        tick(10, false);
        tick(11, true);   // the shared expert's gate/up pair
        // the shared expert, scaled by sigmoid(w . h)
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
        mm_pair(L.sh_gate, sg, L.sh_up, su, T);
        tick(11, false);
        tick(12, true);   // SwiGLU and the shared down in one launch at one column (the two calls otherwise)
        if (T <= kGemmT) {
            if (!(T == 1 && !(g_t1v1 & 8u) &&
                  K::native_mmvq_swiglu_q8_0(L.sh_down.d, sg, su, sy, (int) FS, L.sh_down.n_out, 1, st))) {
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);
                mmq(L.sh_down, q8, sy, T);
            }
        } else {
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!one) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (hy_rows) moe_hybrid_cpu(li, T);   // the CPU pool's experts (while the GPU runs the rest), merged
        tick(12, false);
        // the MoE block's correction branch (from the normalized FFN input, the same addend the fork adds to
        // the block output), then the combine, the shared expert's gate, the residual add and the next norm
        tick(13, true);   // the MoE-branch correction, the combine and the next norm
        if (L.moe_corr_a.d && !mixed) {
            // the native expert path staged q8_1(h) in `xq` for the shared expert: the MoE branch reads the
            // same h, so its own quantize is the same blocks - reuse them, one node fewer
            if (native_experts && L.moe_corr_a.n_in == N) corr_branch_staged(L.moe_corr_a, L.moe_corr_b, T, xq, corr, false);
            else corr_branch(L.moe_corr_a, L.moe_corr_b, T, h, corr, false);
        }
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, sy, one ? logits_r + g.n_expert : sgate, 1, wn, hout,
                                          N, m->eps, L.moe_corr_a.d ? corr : nullptr,
                                          (wn != nullptr && T <= kGemmT) ? (Q81Block*) xq : nullptr);
        xq_staged = wn != nullptr && T <= kGemmT;   // xq now holds q8_1(hout) for the next layer's mixer
        tick(13, false);
    }

    // ---- Nemotron 3.5 (nemotron_h_moe): mamba-2 / attention (NoPE) / latent MoE, one token at a time.  The routed
    // experts are gathered per layer from the mapped file into device staging (a 22 GB model on a 19 GiB card).
    /// y [n_out] = iq(W) x [n_in]: x's q8_1 image, then the kernel the type asks for - the native MMVQ for the
    /// K/i-quants it takes (incl. Q6_K, which the iq_mmvq dispatch lacks), the iq kernels for the QAT formats it
    /// does not (NVFP4, PTQ1_0).
    void nem_mm_iq(const Mat& w, const float* xin, float* out, int n_in, int n_out) {
        quant(xin, n_in, 1, q8);
        if (K::native_mmvq_supported(w.type)) K::native_mmvq(w.type, w.d, q8, out, n_in, n_out, 1, st);
        else K::iq_mmvq(w.type, w.d, q8, out, n_in, n_out, 1, st);
    }
    void nem_layer_mamba(const Layer& L, size_t l, float* xres, const float* h) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        strata::kernels::NemMambaShape sh;
        sh.d_inner = g.ssm_value_dim; sh.d_state = g.ssm_state_size; sh.n_head = g.ssm_dt_rank;
        sh.n_group = g.ssm_k_heads; sh.d_conv = g.ssm_d_conv;
        const int DIP = (int) strata::kernels::nem_d_in_proj(sh);
        const int DI = (int) g.ssm_value_dim;
        nem_mm_iq(L.nem_in, h, nem_proj, N, DIP);
        if (L.nem_in_scale) k_mul_scalar<<<grid1(DIP), kThreads, 0, st>>>(nem_proj, L.nem_in_scale, DIP);
        strata::kernels::nem_mamba2_block(sh, nem_proj, L.nem_conv, L.nem_conv_b, L.nem_dt_b, L.nem_a, L.nem_d,
                                          L.nem_norm, nem_xbc, conv[l], S[l], nem_ym, 1, (float) g.rms_eps, st);
        nem_mm_iq(L.nem_out, nem_ym, nem_out, DI, N);
        if (L.nem_out_scale) k_mul_scalar<<<grid1(N), kThreads, 0, st>>>(nem_out, L.nem_out_scale, N);
        k_add<<<grid1(N), kThreads, 0, st>>>(xres, nem_out, N);
    }
    void nem_layer_attn(const Layer& L, size_t l, float* xres, const float* h, int64_t pos) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        const int qn = H * HD, kn = HKV * HD;
        quant(h, N, 1, q8);
        mmq(L.wq, q8, nem_q, 1);
        mmq(L.wk, q8, nem_k, 1);
        mmq(L.wv, q8, nem_v, 1);
        K::nem_kv_write(nem_k, nem_v, nem_kc[l], nem_vc[l], (int) pos, HKV, HD, st);
        const float scale = 1.0f / std::sqrt((float) HD);
        K::nem_attn_one(nem_q, nem_kc[l], nem_vc[l], (int) pos, H, HKV, HD, scale, nem_att, st);
        quant(nem_att, qn, 1, q8);
        mmq(L.wo, q8, nem_out, 1);
        k_add<<<grid1(N), kThreads, 0, st>>>(xres, nem_out, N);
    }
    void nem_layer_moe(const Layer& L, size_t l, float* xres, const float* h) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, LAT = (int) g.moe_latent, Kp = L.nem_used, ne = L.nem_n_expert;
        const int ff = (int) L.nem_ff, FS = (int) g.n_ff_shexp;
        // the router on the pre-latent input; the gating on the host (probs = sigmoid; selection = probs + exp_probs_b;
        // top-Kp by selection; weights = the unbiased probs[selected]; /= sum (clamped); *= scale)
        f32mm(L.router, h, nem_logits, N, ne, 1);
        std::vector<float> lg((size_t) ne), pb((size_t) ne);
        // the router runs on the non-blocking stream: the host reads must be stream-ordered (a null-stream cudaMemcpy
        // would read the previous layer's logits)
        CK(cudaMemcpyAsync(lg.data(), nem_logits, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(pb.data(), L.exp_probs_b, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        std::vector<float> probs((size_t) ne), sel((size_t) ne);
        if (!nem_keep_loaded) nem_keep_load();
        const std::vector<uint8_t>* keep = (size_t) l < nem_keep.size() ? &nem_keep[(size_t) l] : nullptr;
        for (int e = 0; e < ne; ++e) {
            probs[e] = 1.0f / (1.0f + expf(-lg[e]));
            sel[e] = probs[e] + pb[e];
            if (keep != nullptr && !keep->empty() && !(*keep)[(size_t) e]) sel[e] = -1e30f;   // the prune simulation
        }
        std::vector<int> ids((size_t) Kp);
        std::vector<float> wts((size_t) Kp);
        for (int k = 0; k < Kp; ++k) {
            int best = -1; float bv = -1e30f;
            for (int e = 0; e < ne; ++e) {
                bool used = false;
                for (int j = 0; j < k; ++j) if (ids[(size_t) j] == e) { used = true; break; }
                if (!used && sel[e] > bv) { bv = sel[e]; best = e; }
            }
            ids[(size_t) k] = best; wts[(size_t) k] = probs[(size_t) best];
        }
        if (m->nem_weights_norm) {
            float sum = 0.0f;
            for (int k = 0; k < Kp; ++k) sum += wts[(size_t) k];
            if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
            for (int k = 0; k < Kp; ++k) wts[(size_t) k] /= sum;
        }
        if (m->nem_weights_scale != 0.0f && m->nem_weights_scale != 1.0f)
            for (int k = 0; k < Kp; ++k) wts[(size_t) k] *= m->nem_weights_scale;
        // the routing probe (measurement): STRATA_Q36_NEM_ROUTE=<file> appends this block's chosen experts per token,
        // as [layer i32][top-k i32][ids i32 x k][weights f32 x k] - the input a prune map is built from
        if (const char* rp = std::getenv("STRATA_Q36_NEM_ROUTE")) {
            static FILE* rf = std::fopen(rp, "ab");
            if (rf) {
                const int32_t l32 = (int32_t) l, k32 = Kp;
                std::fwrite(&l32, 4, 1, rf);
                std::fwrite(&k32, 4, 1, rf);
                std::fwrite(ids.data(), 4, (size_t) Kp, rf);
                std::fwrite(wts.data(), 4, (size_t) Kp, rf);
                std::fflush(rf);
            }
        }
        // the experts on the latent, from the resident cache (gathering only the misses): up -> relu^2 -> down -> weight
        if (nem_res_on) nem_res_touch(l, L, ids, Kp);   // page the selected experts in (host residency) before the gathers
        quant(h, N, 1, q8);
        mmq(L.latent_down, q8, nem_lat, 1);
        quant(nem_lat, LAT, 1, xq);   // the experts' shared input (q8 is reused for the up outputs)
        if (nem_imx != nullptr) {   // the up experts' input energy (once per token)
            k_accum_sq<<<grid1(LAT), kThreads, 0, st>>>(nem_lat, nem_imx + (size_t) l * nem_imx_stride, (int) LAT);
            ++nem_imx_tok[l];
        }
        CK(cudaMemsetAsync(nem_expsum, 0, (size_t) LAT * 4, st));
        NemCache& C = nem_cache[l];
        int slot_of[64];
        for (int k = 0; k < Kp; ++k) {   // first pass: bring every selected expert home (the copies batched, stream-ordered)
            const int e = ids[(size_t) k];
            int slot = C.id_to_slot[(size_t) e];
            if (slot < 0) {   // a miss: evict the least recently used slot and copy this expert's [up | down] in
                int victim = 0;
                for (int s = 1; s < C.slots; ++s)
                    if (C.age[(size_t) s] < C.age[(size_t) victim]) victim = s;
                if (C.slot_id[(size_t) victim] >= 0) C.id_to_slot[(size_t) C.slot_id[(size_t) victim]] = -1;
                slot = victim;
                C.id_to_slot[(size_t) e] = slot;
                C.slot_id[(size_t) slot] = e;
                uint8_t* up = C.pool + (size_t) slot * C.ebytes;
                CK(cudaMemcpyAsync(up, L.nem_src_u + (size_t) e * L.nem_src_usz, L.nem_src_usz,
                                   cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(up + L.nem_src_usz, L.nem_src_d + (size_t) e * L.nem_src_dsz, L.nem_src_dsz,
                                   cudaMemcpyHostToDevice, st));
            }
            C.age[(size_t) slot] = ++C.tick;
            slot_of[k] = slot;
        }
        for (int k = 0; k < Kp; ++k) {   // second pass: up -> relu^2 -> down -> weight, summed
            const uint8_t* up = C.pool + (size_t) slot_of[k] * C.ebytes;
            const uint8_t* dn = up + L.nem_src_usz;
            K::iq_mmvq(L.nem_up_type, up, xq, nem_hff, LAT, ff, 1, st);
            k_relu_sqr<<<grid1(ff), kThreads, 0, st>>>(nem_hff, ff);
            if (nem_imx != nullptr)   // the down experts' input energy (per selected expert)
                k_accum_sq<<<grid1(ff), kThreads, 0, st>>>(nem_hff, nem_imx + (size_t) l * nem_imx_stride + LAT, ff);
            quant(nem_hff, ff, 1, q8);
            K::iq_mmvq(L.nem_down_type, dn, q8, nem_dout, ff, LAT, 1, st);
            k_axpy<<<grid1(LAT), kThreads, 0, st>>>(nem_expsum, nem_dout, wts[(size_t) k], LAT);
        }
        quant(nem_expsum, LAT, 1, q8);
        mmq(L.latent_up, q8, nem_out, 1);
        // the shared expert (relu^2, on the pre-latent input), added to the routed output, then the residual.
        // up/down_shexp are IQ2_XXS (the native MMVQ does not decode them): the iq path.
        nem_mm_iq(L.nem_up_shexp, h, nem_shexp, N, FS);
        k_relu_sqr<<<grid1(FS), kThreads, 0, st>>>(nem_shexp, FS);
        nem_mm_iq(L.nem_down_shexp, nem_shexp, nem_shout, FS, N);
        k_add<<<grid1(N), kThreads, 0, st>>>(nem_out, nem_shout, N);
        k_add<<<grid1(N), kThreads, 0, st>>>(xres, nem_out, N);
    }
    /// Writes the accumulated expert imatrix in the legacy `.dat` layout `llama-quantize` reads (sums, divided by
    /// the call count): per expert tensor, `[len][name][ncall][nval][sums]`.
    void nem_imatrix_dump() {
        if (nem_imx == nullptr) return;
        CK(cudaStreamSynchronize(st));
        std::vector<float> h((size_t) nem_imx_stride * m->layers.size());
        CK(cudaMemcpy(h.data(), nem_imx, h.size() * 4, cudaMemcpyDeviceToHost));
        const char* p = std::getenv("STRATA_Q36_NEM_IMATRIX");
        FILE* f = p ? std::fopen(p, "wb") : nullptr;
        if (f == nullptr) return;
        int32_t n_entries = 0;
        for (const Layer& L : m->layers) if (L.nem == strata::core::ModelGeometry::kNemMoe) ++n_entries;
        n_entries *= 2;
        std::fwrite(&n_entries, 4, 1, f);
        const char* names[2] = {"ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.nem != strata::core::ModelGeometry::kNemMoe) continue;
            const int32_t nval[2] = {(int32_t) m->g.moe_latent, (int32_t) L.nem_ff};
            for (int r = 0; r < 2; ++r) {
                const std::string nm = "blk." + std::to_string(l) + "." + names[r];
                const int32_t len = (int32_t) nm.size(), ncall = (int32_t) nem_imx_tok[l];
                std::fwrite(&len, 4, 1, f);
                std::fwrite(nm.data(), 1, nm.size(), f);
                std::fwrite(&ncall, 4, 1, f);
                std::fwrite(&nval[r], 4, 1, f);
                std::fwrite(h.data() + (size_t) l * nem_imx_stride + (r ? nval[0] : 0), 4, (size_t) nval[r], f);
            }
        }
        std::fclose(f);
        std::fprintf(stderr, "strata-q36: Nemotron: expert imatrix dumped to %s (%d entries)\n", p, (int) n_entries);
    }
    void forward_nem(int T, int64_t p0, int heads) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        for (int r = 0; r < T; ++r) {
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok + r, 1, N, x, st);
            for (size_t l = 0; l < m->layers.size(); ++l) {
                const Layer& L = m->layers[l];
                k_rms<<<1, kThreads, 0, st>>>(x, L.attn_norm, h, N, m->eps);
                if (L.nem == strata::core::ModelGeometry::kNemMamba) nem_layer_mamba(L, l, x, h);
                else if (L.nem == strata::core::ModelGeometry::kNemAttn) nem_layer_attn(L, l, x, h, p0 + r);
                else nem_layer_moe(L, l, x, h);
            }
            k_rms<<<1, kThreads, 0, st>>>(x, m->out_norm, hmain + (size_t) r * N, N, m->eps);
        }
        if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        if (m->nemotron) { forward_nem(T, p0, heads); return; }
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && T > hybrid_t && use_mmq) {
            std::vector<int> seq;
            for (size_t l = 0; l < m->layers.size(); ++l)
                if (lhy(l)) seq.push_back((int) l);
            stream_begin(seq);
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);   // later layers: from k_moe_out
        bool xq_staged = false;   // layer 0's h is fresh; each layer stages the next one's q8_1 image
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,
                  last ? hmain : h, xq_staged);
        }
        if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        const bool th = time_decode && n == 1 && !use_graph;
        if (th) cudaEventRecord(ev_head[0], st);
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
        if (th) cudaEventRecord(ev_head[1], st);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && use_mmq) stream_begin({(int) m->layers.size()});
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        bool xq_staged = false;
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp, xq_staged);
        if (draft) head_rows(hmtp + (size_t) (T - 1) * N, 1, logits_m, pick_m);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    void stream_begin(const std::vector<int>& seq) {
        stream_seq = seq;
        stream_pos = 0;
        for (int i = 0; i < 2 && i < (int) seq.size(); ++i) stream_kick(i);
    }
    void stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i % 2, after its last reader
        const int b = i % 2;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  STRATA_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        static const bool all = std::getenv("STRATA_Q36_STREAM_ALL") != nullptr;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
        // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
        if (all || 2 * L.n_slots < ne) {
            CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
        } else {
            for (int x = 0; x < ne;) {
                const bool dev = H.slot_of[(size_t) x] >= 0;
                int y = x + 1;
                if (dev)   // consecutive slots holding consecutive experts
                    while (y < ne && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
                else
                    while (y < ne && H.slot_of[(size_t) y] < 0) ++y;
                const size_t n = (size_t) (y - x) * L.stride;
                if (dev)
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride,
                                       n, cudaMemcpyDeviceToDevice, cst));
                else
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.hblobs + (size_t) x * L.stride, n,
                                       cudaMemcpyHostToDevice, cst));
                x = y;
            }
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "strata-q36: the expert stream is out of step (layer %d)\n", li);
            std::exit(1);
        }
        const int b = stream_pos % 2;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % 2;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + 2 < (int) stream_seq.size()) stream_kick(stream_pos + 2);
        ++stream_pos;
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(ev_route, st));
        k_group_hy<<<1, kThreads, 0, st>>>(ids, (int) n_ent, Kp, (int) g.n_expert, hy[li].slot_of_d, L.blobs, L.stride,
                                           grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
        quant(h, N, T, xq);   // the experts' and the shared expert's input
        K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
    }
    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T) {
#if defined(STRATA_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        while (cudaEventQuery(ev_route) == cudaErrorNotReady) {
        }
        const auto t0 = Clock::now();
        // the missed entries per expert (up to MAXT tokens per job)
        jobs.clear();
        std::vector<char> quantized((size_t) T, 0);
        int n_miss = 0;
        std::map<int, size_t> open;   // expert -> its job with room
        const bool defer = rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (!defer) H.score[(size_t) x] += 1.0;
            h_miss[e] = H.slot_of[(size_t) x] < 0;
            if (!h_miss[e]) continue;
            ++n_miss;
            const int t = e / Kp;
            if (!quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(x);
            if (it == open.end() || jobs[it->second].nt == C::MAXT) {
                C::ExpertJobMulti j;
                j.blob = L.hblobs + (size_t) x * L.stride;
                jobs.push_back(j);
                it = open.insert_or_assign(x, jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = jobs[it->second];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = cpu_out + (size_t) e * N;
            ++j.nt;
        }
        hy_cpu += n_miss;
        hy_gpu += n_ent - n_miss;
        if (n_miss == 0) return;
        pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
        k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
#else
        (void) li;
        (void) T;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    void rebalance(int max_swaps) {
        static const bool off = std::getenv("STRATA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        for (size_t li = 0; li < hy.size() && left > 0; ++li) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = L.n_slots;
            if (S <= 0 || S >= ne) continue;
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top S, lowest score first: the slots to give away
            std::vector<int> victims;
            for (int s = 0; s < S; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < S && left > 0; ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int y = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) y] >= H.score[(size_t) x]) { vi = victims.size(); break; }
                    // y must not be in the top S itself
                    ++vi;
                    H.slot_of[(size_t) y] = -1;
                    H.slot_of[(size_t) x] = s;
                    H.exp_in_slot[(size_t) s] = x;
                    CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) x * L.stride, L.L.bytes,
                                       cudaMemcpyHostToDevice, st));
                    --left;
                    ++hy_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            for (double& v : H.score) v *= 0.5;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
    }

    void shrink_att(size_t floats) {
        CK(cudaDeviceSynchronize());
        CK(cudaFree(att_s));
        CK(cudaFree(att_p16));
        kAttScoreFloats = floats;
        att_s = dalloc(kAttScoreFloats);
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        CK(cudaDeviceSynchronize());
    }
    void reset_graphs() {
        for (cudaGraphExec_t* g : {&g1, &gm1})
            if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
        for (auto& g : gv)
            if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
    }

    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) { body(); return; }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(gx, st));
    }

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).
    template <class F> void process(const int32_t* toks, int64_t n, F on_chunk) {
        const int N = (int) m->g.n_embd;
        if (n == 1) {
            CK(cudaStreamSynchronize(st));   // the pinned staging is free again
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            rows_deferred = true;
            if (time_decode) cudaEventRecord(ev_step[0], st);
            graph_run(g1, [&] { forward(1, pos, 1, use_graph, false); });
            if (time_decode) {
                cudaEventRecord(ev_step[1], st);
                CK(cudaEventSynchronize(ev_step[1]));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, ev_step[0], ev_step[1]));
                t_step_ms += ms;
                if (!use_graph) {
                    for (size_t l = 0; l < m->layers.size(); ++l)
                        for (int c = 0; c < kTimeCls; ++c) {
                            float cm = 0;
                            CK(cudaEventElapsedTime(&cm, ev_cls[(l * kTimeCls + c) * 2],
                                                    ev_cls[(l * kTimeCls + c) * 2 + 1]));
                            t_cls_ms[c] += cm;
                        }
                    float hm = 0;
                    CK(cudaEventElapsedTime(&hm, ev_head[0], ev_head[1]));
                    t_head_ms += hm;
                }
                if (++t_steps % 64 == 0) {
                    static const char* kNames[kTimeCls] = {"mix-qkv",  "mix-ab",   "mix-conv", "mix-rec", "mix-out",
                                                           "out-corr", "router", "corr-mix", "topk", "exp-setup",
                                                           "experts", "shared", "sh-down",  "moe+combine"};
                    std::fprintf(stderr, "strata-q36: decode %lld steps: %.2f ms/step (T=1)", t_steps,
                                 t_step_ms / 64.0);
                    if (!use_graph)
                        for (int c = 0; c < kTimeCls; ++c)
                            std::fprintf(stderr, " | %s %.2f", kNames[c], t_cls_ms[c] / 64.0);
                    if (!use_graph) std::fprintf(stderr, " | head+embed %.2f", t_head_ms / 64.0);
                    std::fprintf(stderr, "\n");
                    t_step_ms = 0;
                    t_head_ms = 0;
                    for (double& v : t_cls_ms) v = 0;
                }
            }
            rows_deferred = false;
            if (mtp_probe && !warming) mtp_probe_dump(toks[0], hlast);
            CK(cudaMemcpyAsync(hlast, hmain, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += 1;
            after_rows(1);
            on_chunk(1);
            return;
        }
        for (int64_t i = 0; i < n; i += tmax) {
            const int T = (int) std::min<int64_t>(tmax, n - i);
            CK(cudaStreamSynchronize(st));
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            forward(T, pos, i + T == n ? 1 : 0, false, false);
            if (m->has_mtp && mtp_d > 0) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                if (T > 1)
                    CK(cudaMemcpyAsync(mtp_seed() + N, hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(T, pos, mtp_seed(), false, false);
            }
            CK(cudaMemcpyAsync(hlast, hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += T;
            CK(cudaStreamSynchronize(st));
            on_chunk(i + T);
        }
        if (m->hybrid) rebalance(hybrid_swaps_after_prompt);
    }
    int hybrid_swaps_after_prompt = 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return moe_out; }

    /// The k=1 drafter's token: the sidecar head over (hlast, the decided token's embedding), through the target's
    /// own output_norm and head (moe/mtp.py's MTPHead and mtp_logits).
    int32_t sidecar_draft(int32_t x_tok) {
        const int N = (int) m->g.n_embd;
        CK(cudaMemcpyAsync(sc_tok, &x_tok, 4, cudaMemcpyHostToDevice, st));
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, sc_tok, 1, N, sc_e, st);
        k_sidecar_prep<<<1, kThreads, 0, st>>>(hlast, sc_e, sc_x, N);
        k_gemv_f32<<<dim3(rows8(m->sc_width), 1), kThreads, 0, st>>>(m->sc_fc1, sc_x, sc_z, 2 * N, m->sc_width);
        k_gelu_exact<<<grid1(m->sc_width), kThreads, 0, st>>>(sc_z, m->sc_width);
        k_gemv_f32<<<dim3(rows8(N), 1), kThreads, 0, st>>>(m->sc_fc2, sc_z, sc_out, m->sc_width, N);
        k_rms<<<1, kThreads, 0, st>>>(sc_out, m->out_norm, sc_hn, N, 1e-6f);   // the trainer's own rms eps
        head_rows(sc_hn, 1, logits_m, pick_m);
        CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (std::getenv("STRATA_Q36_SC_DEBUG")) {
            float hh[3] = {}, ee[3] = {}, oo[3] = {};
            CK(cudaMemcpy(hh, hlast, 12, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ee, sc_e, 12, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(oo, sc_out, 12, cudaMemcpyDeviceToHost));
            std::fprintf(stderr, "sc: tok %d | h %.5f %.5f %.5f | e %.5f %.5f %.5f | out %.5f %.5f %.5f | draft %d\n",
                         x_tok, hh[0], hh[1], hh[2], ee[0], ee[1], ee[2], oo[0], oo[1], oo[2], hpin[2]);
        }
        return hpin[2];
    }

    /// One speculative step with D MTP drafts (greedy): `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks) {
        const int N = (int) m->g.n_embd;
        if (main_hybrid) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        if (m->sc_loaded) D = std::min(D, 1);   // the sidecar is a k=1 head: no state to chain through
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        CK(cudaStreamSynchronize(st));
        drafts.assign((size_t) D, 0);
        if (m->sc_loaded) {
            // the drafter recomputes from hlast each step (no redo rows): its token, then the shared verify window
            if (D > 0) drafts[0] = sidecar_draft(x_tok);
            if (const char* fv = std::getenv("STRATA_Q36_SC_FORCE"); fv != nullptr && D > 0) drafts[0] = std::atoi(fv);
        } else {
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
        for (int i = 0; i < (int) fix.size(); ++i) hpin[16 + i] = fix[(size_t) i];
        hpin[16 + fix.size()] = x_tok;
        hpin[1] = (int32_t) (pos - (int64_t) fix.size());
        CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        float* seeds = mtp_seed();
        if (!fix.empty())
            CK(cudaMemcpyAsync(seeds, hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        forward_mtp(T0, pos - (int64_t) fix.size(), seeds, D > 0, false);
        if (D > 0) {
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[0] = hpin[2];
        }
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        for (int d = 1; d < D; ++d) {   // chained: (the block's own output, the last draft) at the next position
            hpin[0] = drafts[(size_t) d - 1];
            hpin[1] = (int32_t) (pos + d);
            CK(cudaMemcpyAsync(tok_m, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(seeds, hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            last_row = 0;
            if (mtp_graph) graph_run(gm1, [&] { forward_mtp(1, pos + d, seeds, true, use_graph); });
            else forward_mtp(1, pos + d, seeds, true, false);
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[(size_t) d] = hpin[2];
        }
        }
        // the verify window
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        graph_run(gv[T], [&] { forward(T, pos, T, use_graph, true); });
        rows_deferred = false;
        CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        int a = 0;
        while (a < D && hpin[2 + a] == drafts[(size_t) a]) ++a;
        if (std::getenv("STRATA_Q36_SC_DEBUG"))
            std::fprintf(stderr, "sc: verify draft %d vs pick %d (pos %lld, accepted %d)\n", drafts.empty() ? -1 : drafts[0],
                         hpin[2], (long long) pos, a);
        for (int i = 0; i <= a; ++i) picks[i] = hpin[2 + i];
        // The drafter's pairs, from the path it actually reads.  A window advances a + 1 positions, so the *next*
        // draft call is seeded from row a's hidden and the token picks[a] - and its target is that next window's
        // own picks[0], one window later.  So the pair is held here and written when the next window reports its
        // picks; a rejected row's hidden belongs to a token the stream did not take, so row a is the only one
        // that forms a pair.  (The T = 1 arm below has its target in the same step, hence no holding.)
        if (mtp_probe && !warming) {
            if (probe_have) mtp_probe_dump(probe_tok, picks[0], probe_hd, probe_pos);
            CK(cudaMemcpyAsync(probe_hd, hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            probe_tok = picks[a];
            probe_pos = pos + a + 1;
            probe_have = true;
        }
        commit(a + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        pos += a + 1;
        after_rows(a + 1);
        return a;
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        warming = true;
        const int32_t filler = 198;   // a newline: any token works
        // the warm-up's three passes together never write past the context: the per-layer K/V caches (and the
        // FP16 prompt copies) hold `ctx` cells, so with a --max-context below the prompt chunk the first pass is
        // min(tmax, ctx - (kGemmT + 1) - 1) tokens and the two smaller passes fit after it.
        const int64_t room = std::max<int64_t>(1, ctx - (kGemmT + 1) - 1);
        const int64_t wn = std::min<int64_t>(tmax, room);
        std::vector<int32_t> toks((size_t) wn, filler);
        process(toks.data(), wn, [](int64_t) {});
        if (wn > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0 && (m->has_mtp || m->sc_loaded)) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
        }
        CK(cudaStreamSynchronize(st));
        warming = false;
        for (Hy& H : hy) std::fill(H.score.begin(), H.score.end(), 0.0);
        hy_cpu = hy_gpu = hy_swaps = 0;
        hy_cpu_ms = 0;
        reset();
        std::fprintf(stderr, "strata-q36: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        CK(cudaMemcpyAsync(hpin + 2, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[2];
    }
    /// One drafter training record (see mtp_probe): the hidden the step was seeded from (at pos - 1), the token it
    /// processed, the token the engine's own head then chose, and pos.
    void mtp_probe_dump(int32_t tok, int32_t newtok, const float* h, int64_t at) {
        const int N = (int) m->g.n_embd;
        if (!probe_h) probe_h = (float*) std::malloc((size_t) N * 4);
        int32_t rec[2] = {tok, newtok};
        CK(cudaMemcpyAsync(probe_h, h, (size_t) N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        std::fwrite(probe_h, 4, (size_t) N, mtp_probe);
        std::fwrite(rec, 4, 2, mtp_probe);
        std::fwrite(&at, 8, 1, mtp_probe);
        if (++probe_n % 128 == 0) std::fflush(mtp_probe);
    }
    void mtp_probe_dump(int32_t tok, const float* h) {   // the T = 1 step: the pick is already in `pick`
        mtp_probe_dump(tok, greedy(), h, pos);
    }
    void host_logits(std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

// ------------------------------------------------------------------------------------------------ expert placement
/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.
bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) 768 << 20;
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  STRATA_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += std::get<2>(pk);
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    const size_t slack = ((size_t) 512 << 20) + (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // reserve + scores
    const bool mtp_cpu_ok = m.has_mtp && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr;
    if (slots <= 0 && vram_gib < 0 && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        std::getenv("STRATA_Q36_KEEP_PACKED") == nullptr) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
        }
        m.packed.clear();
        E.reset_graphs();
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (STRATA_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  STRATA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (Layer& L : m.layers) total_main += L.stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t att_save = (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6;   // att_s (4 B) + att_p16 (2 B)
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(cudaMemGetInfo(&fr, &tot));
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "strata-q36: the experts nearly fit: the attention scores buffer at 64 MB and the VRAM "
                         "reserve at 256 MiB (instead of 768) so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n");
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            blob.assign(L->L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "strata-q36: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        return true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.use_mmq ? E.tmax : E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    const size_t staging = E.use_mmq && E.main_hybrid ? 2 * (max_layer + kMmqTail) : 0;
    size_t slot_bytes = budget2 > staging ? budget2 - staging : 0;
    if (slot_bytes + staging + ((size_t) 256 << 20) > fr) slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
    // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
    int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
    if (mtp_only) {   // the main layers all, the MTP block what is left
        const size_t left = budget2 > total_main ? budget2 - total_main : 0;
        S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
    }
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies)
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kMmqTail;
    uint8_t* arena = nullptr;
    bool pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    if (!pinned) {
        (void) cudaGetLastError();
        arena = (uint8_t*) std::malloc(host);
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    E.hy.resize(all.size());
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kMmqTail));
            std::vector<uint8_t> blob(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            L.n_slots = (int) ne;
            continue;
        }
        L.hblobs = arena + off;
        off += L.stride * (size_t) ne + kMmqTail;
        std::memset(L.hblobs, 0, L.stride * (size_t) ne + kMmqTail);
        for (int64_t e = 0; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) e * L.stride);
        L.n_slots = S;
        if (S > 0) {
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) {
            H.slot_of[(size_t) s] = s;
            H.exp_in_slot[(size_t) s] = s;
        }
        H.score.assign((size_t) ne, 0.0);
        CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    CK(cudaMalloc(&E.ecpu, T * Kp * N * 4));
    CK(cudaMalloc(&E.d_miss, T * Kp * 4));
    E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
    if (staging) {
        CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            CK(cudaMalloc(&E.stage[b], max_layer + kMmqTail));
            CK(cudaMemset(E.stage[b], 0, max_layer + kMmqTail));
            CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
    }
    E.pool = std::make_unique<C::ExpertPool>(threads);
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr, "strata-q36: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "strata-q36: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ sampling
struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ serve
int serve(Engine& E) {
    std::printf("READY %d stop\n", E.ctx);
    std::fflush(stdout);
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") { stop.store(true); continue; }
            std::lock_guard<std::mutex> lk(mu);
            lines.push_back(l);
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    });
    reader.detach();
    std::vector<int32_t> live;   // the tokens whose state the engine holds (cell i = live[i])
    std::vector<float> lg;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return eof || !lines.empty(); });
            if (lines.empty()) return 0;
            line = lines.front();
            lines.pop_front();
        }
        if (line.empty()) continue;
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        char* p = nullptr;
        const long long max_new = std::strtoll(line.c_str() + 4, &p, 10);
        Sampling smp;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty()) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            continue;
        }
        if ((int64_t) ids.size() + max_new > E.ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            continue;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); continue; }
        stop.store(false);
        // the held state continues when the request extends it (the recurrent state cannot step back)
        size_t reuse = 0;
        if (live.size() < ids.size() && std::equal(live.begin(), live.end(), ids.begin())) reuse = live.size();
        else {
            E.reset();
            live.clear();
        }
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        E.process(ids.data() + reuse, fresh, [&](int64_t done) {
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
        });
        live.insert(live.end(), ids.begin() + (long) reuse, ids.end());
        const double prompt_ms = ms_since(t0);
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist = ids;
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // greedy requests with the MTP block: speculative steps of mtp_d drafts (verified, so the text is the greedy
        // text); sampled ones one token at a time
        const bool spec = E.mtp_d > 0 && !smp.needs_logits();
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = smp.needs_logits() ? -1 : E.greedy();
        bool done = false;
        while (!done) {
            if (smp.needs_logits()) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            auto emit = [&](int t) {   // false: the answer ends here
                std::printf("T %d\n", t);
                std::fflush(stdout);
                ++produced;
                hist.push_back(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (spec && E.pos + E.mtp_d + 1 <= E.ctx) {
                const int a = E.spec_step(nx, fix, E.mtp_d, drafts, picks);
                offered += E.mtp_d;
                accepted += a;
                live.push_back(nx);
                fix.assign(drafts.begin(), drafts.begin() + a);
                for (int i = 0; i < a; ++i) {
                    live.push_back(drafts[(size_t) i]);
                    if (!emit(drafts[(size_t) i])) { done = true; break; }
                }
                nx = picks[a];
                continue;
            }
            if (E.pos + 1 > E.ctx) break;
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            live.push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = E.greedy();
        }
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
    }
}

}  // namespace

int strata::qwen35::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, sidecar_path;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0;
    bool serve_mode = false, graph = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-q36: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--mtp-sidecar") sidecar_path = next();   // the k=1 drafter's GGUF (moe/mtp_sidecar_export.py)
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "strata-q36: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--expert-vram") expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-q36: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-q36: --model is required\n"); return 2; }
#if !defined(_WIN32)
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // every kernel loaded with the context, not in the first prompt
    setenv("STRATA_Q8_PACKED", "1", 0);   // the packed Q8_0 decode copy unless STRATA_Q8_PACKED is set otherwise
    setenv("STRATA_MMQ_KQ", "1", 0);      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
#else
    if (std::getenv("STRATA_MMQ_KQ") == nullptr) _putenv_s("STRATA_MMQ_KQ", "1");
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#endif
    if (mtp_d < 0 || mtp_d > 7) { std::fprintf(stderr, "strata-q36: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (chunk < 0 || chunk > 4096 || ctx < 256) { std::fprintf(stderr, "strata-q36: bad --chunk / --max-context\n"); return 2; }
    Model m;
    std::string err;
    try {
        if (!load(model, m, err, mtp_d > 0, sidecar_path)) { std::fprintf(stderr, "strata-q36: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-q36: %s\n", e.what());
        return 1;
    }
    if (m.nemotron) {
        // Nemotron 3.5: one token at a time (the routed experts are gathered per layer from the mapped file, so the
        // 22 GB model runs on a 19 GiB card); no decode graphs and no MTP for now.
        graph = false;
        std::fprintf(stderr, "strata-q36: Nemotron: top_k %lld, weights_scale %g, weights_norm %d, eps %g,"
                     " %lld layers\n", (long long) m.top_k, m.nem_weights_scale, (int) m.nem_weights_norm,
                     m.g.rms_eps, (long long) m.g.n_layers);
    }
    Engine E;
    E.use_graph = graph;
    if (chunk == 0) {
        // auto: 512 with every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += std::get<2>(pk);
        fr += packed;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30);
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * (double) (1ull << 30));
        chunk = fits ? 512 : 2048;
        if (std::getenv("STRATA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "strata-q36: chunk rule: free %.2f GiB (with %.2f packed), main experts %.2f GiB\n",
                         fr / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0);
    }
    E.init(m, ctx, chunk);
    if (!m.nemotron && !place_experts(m, E, expert_vram, cpu_threads, hybrid_rows, expert_slots, err)) {
        std::fprintf(stderr, "strata-q36: %s\n", err.c_str());
        return 1;
    }
    struct Report {
        Engine& E;
        ~Report() {
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr, "strata-q36: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
        }
    } report{E};
    E.reset();
    E.mtp_d = (m.has_mtp || m.sc_loaded) ? mtp_d : 0;
    if (warm && !m.nemotron) E.warmup();
    if (serve_mode) return serve(E);
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
        }
        return 0;
    }
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "strata-q36: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    if (std::getenv("STRATA_Q36_NEM_IMATRIX")) {   // the calibration run: dump the expert imatrix and stop
        E.nem_res_stats();
        E.nem_imatrix_dump();
        return 0;
    }
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            const int a = E.spec_step(nx, fix, E.mtp_d, drafts, picks);
            offered += E.mtp_d;
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}
