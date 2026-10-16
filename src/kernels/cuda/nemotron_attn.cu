// src/kernels/cuda/nemotron_attn.cu - Nemotron 3.5's attention (see strata/kernels/nemotron_attn.hpp).
#include "strata/kernels/nemotron_attn.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

__global__ void k_nem_kv_write(const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ kc,
                               float* __restrict__ vc, int pos, int n_head_kv, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = n_head_kv * head_dim;
    if (i < n) { kc[(size_t) pos * n + i] = k[i]; vc[(size_t) pos * n + i] = v[i]; }
}

/// One query head, `head_dim` threads: the q.k dot over the cache with a block reduction, the softmax in thread 0,
/// then the P V row.  One block per query head.
__global__ void __launch_bounds__(128) k_nem_attn(const float* __restrict__ q, const float* __restrict__ kc,
                                                  const float* __restrict__ vc, int pos, int n_head, int n_head_kv,
                                                  int head_dim, float scale, float* __restrict__ out) {
    const int hh = blockIdx.x;
    const int kh = hh / (n_head / n_head_kv);
    const int hd = threadIdx.x;
    extern __shared__ float sh[];   // the scores [pos + 1]
    __shared__ float red[128];
    const float qv = q[hh * head_dim + hd];
    for (int t = 0; t <= pos; ++t) {
        red[hd] = qv * kc[((size_t) t * n_head_kv + kh) * head_dim + hd];
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (hd < s) red[hd] += red[hd + s];
            __syncthreads();
        }
        if (hd == 0) sh[t] = red[0] * scale;
        __syncthreads();
    }
    if (hd == 0) {
        float mx = -INFINITY;
        for (int t = 0; t <= pos; ++t) mx = fmaxf(mx, sh[t]);
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t) { sh[t] = expf(sh[t] - mx); sum += sh[t]; }
        const float inv = 1.0f / sum;
        for (int t = 0; t <= pos; ++t) sh[t] *= inv;
    }
    __syncthreads();
    float acc = 0.0f;
    for (int t = 0; t <= pos; ++t) acc += sh[t] * vc[((size_t) t * n_head_kv + kh) * head_dim + hd];
    out[hh * head_dim + hd] = acc;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "nemotron_attn: %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace

void nem_kv_write(const float* k, const float* v, float* kc, float* vc, int pos, int n_head_kv, int head_dim,
                  void* stream) {
    const int n = n_head_kv * head_dim;
    k_nem_kv_write<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(k, v, kc, vc, pos, n_head_kv, head_dim);
    check("nem_kv_write");
}

void nem_attn_one(const float* q, const float* kc, const float* vc, int pos, int n_head, int n_head_kv, int head_dim,
                  float scale, float* out, void* stream) {
    k_nem_attn<<<n_head, head_dim, (size_t) (pos + 1 + 128) * 4, (cudaStream_t) stream>>>(q, kc, vc, pos, n_head,
                                                                                         n_head_kv, head_dim, scale,
                                                                                         out);
    check("nem_attn_one");
}

}  // namespace strata::kernels
