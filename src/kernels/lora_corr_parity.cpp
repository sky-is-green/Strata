// src/kernels/lora_corr_parity.cpp - the runtime correction branches' kernels against a host reference
// that reproduces the warp reduction exactly: every blk.N.<site>.weight.lora_{a,b} pair in the GGUF is
// applied to three synthetic activation rows (f32), and `out += B (A x)` must match the reference BIT FOR
// BIT - the same lane-stride accumulation and the same 16/8/4/2/1 tree, so a reordered reduction (which
// would break decode/prefill/verify agreement) fails rather than skims past a tolerance.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/lora_corr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// The kernel's A pass, host side: t[tok][r] = sum_k f16(x[k]) * a[r][k], one warp per (tok, r), lanes striding
// by 32, then the shuffle tree.  (f16_from_f32/f32_from_f16 are the repo's own bit-exact converters, the ones
// the kernel uses too.)
std::vector<float> ref_a(const std::vector<uint16_t>& a, const std::vector<float>& x, int64_t n_rows, int64_t n_in,
                         int64_t rank) {
    std::vector<float> t((size_t) (n_rows * rank));
    for (int64_t tok = 0; tok < n_rows; ++tok) {
        for (int64_t r = 0; r < rank; ++r) {
            const uint16_t* arow = a.data() + (size_t) r * n_in;
            const float* xr = x.data() + (size_t) tok * n_in;
            float acc[32];
            for (int l = 0; l < 32; ++l) acc[l] = 0.0f;
            for (int64_t k = 0; k < n_in; ++k)
                acc[k % 32] += strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(xr[k])) *
                               strata::kernels::f32_from_f16(arow[k]);
            for (int off = 16; off > 0; off >>= 1)
                for (int l = 0; l < off; ++l) acc[l] += acc[l + off];
            t[(size_t) (tok * rank + r)] = acc[0];
        }
    }
    return t;
}

// The kernel's B pass: out[tok][o] += sum_k f16(t[k]) * b[o][k].
void ref_b_add(const std::vector<uint16_t>& b, const std::vector<float>& t, std::vector<float>& out, int64_t n_rows,
               int64_t rank, int64_t n_out) {
    for (int64_t tok = 0; tok < n_rows; ++tok) {
        for (int64_t o = 0; o < n_out; ++o) {
            float acc[32];
            for (int l = 0; l < 32; ++l) acc[l] = 0.0f;
            const uint16_t* brow = b.data() + (size_t) o * rank;
            const float* tr = t.data() + (size_t) tok * rank;
            for (int64_t k = 0; k < rank; ++k)
                acc[k % 32] += strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(tr[k])) *
                               strata::kernels::f32_from_f16(brow[k]);
            for (int off = 16; off > 0; off >>= 1)
                for (int l = 0; l < off; ++l) acc[l] += acc[l + off];
            out[(size_t) (tok * n_out + o)] += acc[0];
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: lora_corr_parity <gguf-with-lora-corrections>\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    constexpr int64_t NT = 3;
    cudaStream_t s;
    cudaStreamCreate(&s);
    int failures = 0, tested = 0;
    for (const auto& t : gguf.tensors()) {
        const std::string name = t.name;
        const std::string suf = ".lora_a";
        if (name.size() < suf.size() || name.compare(name.size() - suf.size(), suf.size(), suf) != 0) continue;
        const std::string bname = name.substr(0, name.size() - suf.size()) + ".lora_b";
        const auto* bt = gguf.find(bname);
        if (bt == nullptr || t.type != 1 /*F16*/ || bt->type != 1 || t.shape.size() != 2 || bt->shape.size() != 2) {
            std::printf("%s: not an F16 a/b pair\n", name.c_str());
            ++failures;
            continue;
        }
        const int64_t n_in = t.shape[0], rank = t.shape[1], n_out = bt->shape[1];
        if (bt->shape[0] != rank) {
            std::printf("%s: b shape [%lld, %lld] does not pair with rank %lld\n", bname.c_str(),
                        (long long) bt->shape[0], (long long) bt->shape[1], (long long) rank);
            ++failures;
            continue;
        }
        if (rank > strata::kernels::kLoraCorrMaxRank) {
            std::printf("%s: rank %lld over the scratch\n", name.c_str(), (long long) rank);
            ++failures;
            continue;
        }
        const uint8_t* ab = gguf.tensor_data(t);
        const uint8_t* bb = gguf.tensor_data(*bt);
        std::vector<uint16_t> a((size_t) (n_in * rank)), b((size_t) (rank * n_out));
        std::memcpy(a.data(), ab, a.size() * 2);
        std::memcpy(b.data(), bb, b.size() * 2);
        std::vector<float> x((size_t) (NT * n_in)), want((size_t) (NT * n_out), 0.5f);
        for (int64_t k = 0; k < NT * n_in; ++k)
            x[(size_t) k] = 0.03f * std::sin(0.07f * (float) k) + 0.002f * (float) (k % 5 - 2);

        const std::vector<float> tref = ref_a(a, x, NT, n_in, rank);
        ref_b_add(b, tref, want, NT, rank, n_out);

        void *da = nullptr, *db = nullptr, *dx = nullptr, *dt = nullptr, *dout = nullptr;
        cudaMalloc(&da, a.size() * 2);
        cudaMalloc(&db, b.size() * 2);
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dt, (size_t) (NT * rank) * 4);
        cudaMalloc(&dout, (size_t) (NT * n_out) * 4);
        cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        std::vector<float> init((size_t) (NT * n_out), 0.5f), got;
        cudaMemcpy(dout, init.data(), init.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::lora_corr_apply((const uint16_t*) da, (const uint16_t*) db, (const float*) dx,
                                         (float*) dt, (float*) dout, NT, n_in, rank, n_out, s);
        cudaStreamSynchronize(s);
        got.resize((size_t) (NT * n_out));
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
        size_t differ = 0;
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            differ += std::memcmp(&got[i], &want[i], 4) != 0;
            max_err = std::max(max_err, (double) std::fabs(got[i] - want[i]));
        }
        std::printf("lora %-48s in %5lld rank %lld out %lld: %zu of %zu differ, max|err| %.3e\n", name.c_str(),
                    (long long) n_in, (long long) rank, (long long) n_out, differ, got.size(), max_err);
        if (differ) ++failures;
        cudaFree(da); cudaFree(db); cudaFree(dx); cudaFree(dt); cudaFree(dout);
        ++tested;
    }
    cudaStreamDestroy(s);
    std::printf("lora_corr_parity: %d pairs tested, %d failures\n", tested, failures);
    return failures ? 1 : 0;
}
