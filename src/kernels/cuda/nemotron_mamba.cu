// src/kernels/cuda/nemotron_mamba.cu - the mamba-2 block (see strata/kernels/nemotron_mamba.hpp).  Three kernels:
// the depthwise causal conv, the selective scan, and the SwiGLU + grouped RMS norm.  Straightforward and exact
// first; the engine calls it per layer with the caller's ssm_in / ssm_out projections around it.
#include "strata/kernels/nemotron_mamba.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float nem_silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float nem_softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

/// The depthwise causal conv over the xBC channels, with a (d_conv - 1)-row state (updated in place), bias, SiLU.
/// One thread per channel, the tokens sequential (the state carries).  `proj`'s xBC starts at column d_inner.
__global__ void k_nem_conv(const float* __restrict__ proj, const float* __restrict__ w,
                           const float* __restrict__ b, float* __restrict__ xbc, float* __restrict__ state,
                           int channels, int d_conv, int d_inner, int d_in_proj, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* wc = w + c * d_conv;   // ssm_conv1d.weight is [d_conv, channels], tap-fastest: element (k, c) at c*d_conv + k
    for (int t = 0; t < T; ++t) {
        const float* row = proj + (size_t) t * d_in_proj + d_inner;
        float acc = 0.0f;
        for (int k = 0; k < d_conv - 1; ++k) acc += state[(size_t) k * channels + c] * wc[k];
        const float xin = row[c];
        acc += xin * wc[d_conv - 1];
        xbc[(size_t) t * channels + c] = nem_silu(acc + b[c]);
        for (int k = 0; k < d_conv - 2; ++k) state[(size_t) k * channels + c] = state[(size_t) (k + 1) * channels + c];
        state[(size_t) (d_conv - 2) * channels + c] = xin;
    }
}

/// The selective scan + the per-head D skip: one block per head, one thread per head_dim index i (the d_state
/// vector stays in registers/L1 across the token loop).
__global__ void k_nem_scan(const float* __restrict__ xbc, const float* __restrict__ proj,
                           const float* __restrict__ dt_b, const float* __restrict__ A, const float* __restrict__ D,
                           float* __restrict__ state, float* __restrict__ y, int head_dim, int n_head, int n_group,
                           int d_state, int channels, int d_inner, int d_in_proj, int T) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    if (i >= head_dim) return;
    const int g = h / (n_head / n_group);   // repeat_interleave: the group head h belongs to
    float* st = state + (size_t) i * d_state + (size_t) h * d_state * head_dim;
    const int dt_off = 2 * d_inner + 2 * n_group * d_state;
    for (int t = 0; t < T; ++t) {
        const float* xrow = xbc + (size_t) t * channels;
        const float dtsp = nem_softplus(proj[(size_t) t * d_in_proj + dt_off + h] + dt_b[h]);
        const float dA = expf(dtsp * A[h]);
        const int xi = h * head_dim + i;
        const float xv = xrow[xi] * dtsp;
        const float* B = xrow + d_inner + (size_t) g * d_state;
        const float* C = xrow + d_inner + (size_t) (n_group + g) * d_state;
        float sum = 0.0f;
        for (int sq = 0; sq < d_state; ++sq) {
            const float stv = st[sq] * dA + B[sq] * xv;
            st[sq] = stv;
            sum += stv * C[sq];
        }
        y[(size_t) t * d_inner + xi] = sum + xrow[xi] * D[h];
    }
}

/// y = silu(z) * y (z is the ssm_in's first d_inner columns), then the grouped RMS norm: d_inner/n_group at a
/// time, the norm weight per group (GGUF [d_inner/n_group, n_group], flattened).
__global__ void k_nem_gate_norm(const float* __restrict__ z, int z_stride, const float* __restrict__ yin,
                                const float* __restrict__ norm, float* __restrict__ y, int d_inner, int n_group,
                                float eps, int T) {
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int ng = d_inner / n_group;
    const int base = g * ng;
    const float* zt = z + (size_t) t * z_stride + base;
    const float* yt = yin + (size_t) t * d_inner + base;
    float* ot = y + (size_t) t * d_inner + base;
    const float* w = norm + base;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < ng; j += blockDim.x) {
        const float zz = zt[j];
        const float v = nem_silu(zz) * yt[j];
        ot[j] = v;
        acc += v * v;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) sh[0] = rsqrtf(sh[0] / (float) ng + eps);
    __syncthreads();
    const float scale = sh[0];
    for (int j = threadIdx.x; j < ng; j += blockDim.x) ot[j] *= scale * w[j];
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "nemotron_mamba: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void nem_mamba2_block(const NemMambaShape& s, const float* proj, const float* conv_w, const float* conv_b,
                      const float* dt_b, const float* A, const float* D, const float* norm, float* xbc,
                      float* conv_state, float* ssm_state, float* y, int64_t T, float eps, void* stream) {
    if (T <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int channels = (int) nem_conv_channels(s);
    const int d_inner = (int) s.d_inner, d_in_proj = (int) nem_d_in_proj(s);
    const int head_dim = (int) (s.d_inner / s.n_head);
    k_nem_conv<<<(channels + 255) / 256, 256, 0, st>>>(proj, conv_w, conv_b, xbc, conv_state, channels,
                                                       (int) s.d_conv, d_inner, d_in_proj, (int) T);
    k_nem_scan<<<(unsigned) s.n_head, head_dim, 0, st>>>(xbc, proj, dt_b, A, D, ssm_state, y, head_dim,
                                                         (int) s.n_head, (int) s.n_group, (int) s.d_state, channels,
                                                         d_inner, d_in_proj, (int) T);
    const dim3 grid((unsigned) s.n_group, (unsigned) T);
    k_nem_gate_norm<<<grid, 256, 0, st>>>(proj, d_in_proj, y, norm, y, d_inner, (int) s.n_group, eps, (int) T);
    check_launch("nem_mamba2_block");
}

}  // namespace strata::kernels
