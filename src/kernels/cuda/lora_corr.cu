// src/kernels/cuda/lora_corr.cu - the two passes of one runtime correction branch: t = A x, out += B t.
//
// One WARP per (row, output) pair, lanes striding the reduction axis - the same shape as bf16_gemv's warp
// kernel, so the reduction order is fixed and decode, prefill and verify produce bitwise the same correction
// for the same numbers.  A is [rank, n_in] and B is [n_out, rank], both raw f16 rows.
#include "strata/kernels/lora_corr.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__global__ void lora_a_kernel(const uint16_t* __restrict__ a, const float* __restrict__ x, float* __restrict__ t,
                              int64_t n_rows, int64_t n_in, int64_t rank) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * WARPS + warp;
    if (i >= n_rows * rank) return;
    const int64_t tok = i / rank, r = i % rank;
    const uint16_t* row = a + (size_t) r * n_in;
    const float* xr = x + (size_t) tok * n_in;
    float acc = 0.0f;
    for (int64_t k = lane; k < n_in; k += 32)
        acc += f32_from_f16(f16_from_f32(xr[k])) * f32_from_f16(row[k]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) t[(size_t) tok * rank + r] = acc;
}

__global__ void lora_b_kernel(const uint16_t* __restrict__ b, const float* __restrict__ t, float* __restrict__ out,
                              int64_t n_rows, int64_t rank, int64_t n_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * WARPS + warp;
    if (i >= n_rows * n_out) return;
    const int64_t tok = i / n_out, o = i % n_out;
    const uint16_t* row = b + (size_t) o * rank;
    const float* tr = t + (size_t) tok * rank;
    float acc = 0.0f;
    for (int64_t k = lane; k < rank; k += 32)
        acc += f32_from_f16(f16_from_f32(tr[k])) * f32_from_f16(row[k]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[(size_t) tok * n_out + o] += acc;
}

}  // namespace

void lora_corr_apply(const uint16_t* a, const uint16_t* b, const float* x, float* t, float* out, int64_t n_rows,
                     int64_t n_in, int64_t rank, int64_t n_out, void* stream) {
    if (a == nullptr || b == nullptr || n_rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    const int64_t pa = n_rows * rank, pb = n_rows * n_out;
    lora_a_kernel<<<(unsigned) ((pa + WARPS - 1) / WARPS), THREADS, 0, s>>>(a, x, t, n_rows, n_in, rank);
    check("lora_corr_apply/a");
    lora_b_kernel<<<(unsigned) ((pb + WARPS - 1) / WARPS), THREADS, 0, s>>>(b, t, out, n_rows, rank, n_out);
    check("lora_corr_apply/b");
}

}  // namespace strata::kernels
