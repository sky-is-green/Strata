// tests/hip/nemotron_mamba.cpp - Nemotron 3.5's mamba-2 block (strata/kernels/nemotron_mamba.hpp) against a
// double-precision host reference, on a REAL mamba layer's weights from the Bolt file.  The block: the depthwise
// causal conv, the selective scan with the per-head D skip, the SwiGLU gate and the grouped RMS norm.  The
// ssm_in / ssm_out projections are not part of this test (they are the iq kernels'); `proj` is generated.
//
//   nemotron_mamba [--model FILE] [--layer N] [--dump DIR]
//
// --dump writes proj [T][d_in_proj] and the GPU y [T][d_inner] (f32) so tools/nemotron/mamba_parity.py can check
// the same run against a numpy reference.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/nemotron_attn.hpp"
#include "strata/kernels/nemotron_mamba.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {
const char* kDefaultModel = "/home/penis/models/nemotron-bolt/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf";

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "nemotron_mamba: %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.empty() ? 1 : h.size() * sizeof(T)), "cudaMalloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

std::vector<float> read_f32(const strata::GgufModel& gm, const std::string& name) {
    size_t s = 0;
    const strata::TensorInfo* t = gm.find(name, &s);
    if (t == nullptr) { std::fprintf(stderr, "nemotron_mamba: missing %s\n", name.c_str()); std::exit(2); }
    if (t->type != 0) { std::fprintf(stderr, "nemotron_mamba: %s is %s, expected F32\n", name.c_str(), t->type_name()); std::exit(2); }
    std::vector<float> v((size_t) t->elements());
    std::memcpy(v.data(), gm.shard(s).tensor_data(*t), v.size() * 4);
    return v;
}

double dsilu(double v) { return v / (1.0 + std::exp(-v)); }
double dsoftplus(double v) { return v > 20.0 ? v : std::log1p(std::exp(v)); }

/// The whole block, double precision, mirroring src/kernels/cuda/nemotron_mamba.cu.
std::vector<double> host_block(const strata::kernels::NemMambaShape& sh, const std::vector<float>& proj,
                               const std::vector<float>& conv_w, const std::vector<float>& conv_b,
                               const std::vector<float>& dt_b, const std::vector<float>& A,
                               const std::vector<float>& D, const std::vector<float>& norm,
                               std::vector<double>& conv_state, std::vector<double>& ssm_state, int T, double eps) {
    const int d_inner = (int) sh.d_inner, d_state = (int) sh.d_state, n_head = (int) sh.n_head;
    const int n_group = (int) sh.n_group, d_conv = (int) sh.d_conv;
    const int head_dim = d_inner / n_head, channels = (int) strata::kernels::nem_conv_channels(sh);
    const int d_in_proj = (int) strata::kernels::nem_d_in_proj(sh);
    const int dt_off = 2 * d_inner + 2 * n_group * d_state;
    std::vector<double> xbc((size_t) T * channels), y((size_t) T * d_inner);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < channels; ++c) {
            double acc = 0.0;
            for (int k = 0; k < d_conv - 1; ++k) acc += conv_state[(size_t) k * channels + c] * conv_w[(size_t) c * d_conv + k];
            const double xin = proj[(size_t) t * d_in_proj + d_inner + c];
            acc += xin * conv_w[(size_t) c * d_conv + (d_conv - 1)];
            xbc[(size_t) t * channels + c] = dsilu(acc + conv_b[c]);
            for (int k = 0; k < d_conv - 2; ++k) conv_state[(size_t) k * channels + c] = conv_state[(size_t) (k + 1) * channels + c];
            conv_state[(size_t) (d_conv - 2) * channels + c] = xin;
        }
        for (int h = 0; h < n_head; ++h) {
            const int g = h / (n_head / n_group);
            const double dtsp = dsoftplus(proj[(size_t) t * d_in_proj + dt_off + h] + dt_b[h]);
            const double dA = std::exp(dtsp * A[h]);
            for (int i = 0; i < head_dim; ++i) {
                const int xi = h * head_dim + i;
                const double xv = xbc[(size_t) t * channels + xi] * dtsp;
                double sum = 0.0;
                for (int sq = 0; sq < d_state; ++sq) {
                    const size_t idx = (size_t) sq + (size_t) i * d_state + (size_t) h * d_state * head_dim;
                    const double stv = ssm_state[idx] * dA +
                                       xbc[(size_t) t * channels + d_inner + (size_t) g * d_state + sq] * xv;
                    ssm_state[idx] = stv;
                    sum += stv * xbc[(size_t) t * channels + d_inner + (size_t) (n_group + g) * d_state + sq];
                }
                y[(size_t) t * d_inner + xi] = sum + xbc[(size_t) t * channels + xi] * D[h];
            }
        }
        const int ng = d_inner / n_group;
        for (int g = 0; g < n_group; ++g) {
            double ss = 0.0;
            std::vector<double> v(ng);
            for (int j = 0; j < ng; ++j) {
                const int idx = g * ng + j;
                v[j] = dsilu(proj[(size_t) t * d_in_proj + idx]) * y[(size_t) t * d_inner + idx];
                ss += v[j] * v[j];
            }
            const double scale = 1.0 / std::sqrt(ss / ng + eps);
            for (int j = 0; j < ng; ++j) {
                const int idx = g * ng + j;
                y[(size_t) t * d_inner + idx] = v[j] * scale * norm[idx];
            }
        }
    }
    return y;
}
}  // namespace

int main(int argc, char** argv) {
    std::string model = kDefaultModel, dump;
    int layer = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer = std::atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else { std::fprintf(stderr, "usage: nemotron_mamba [--model FILE] [--layer N] [--dump DIR]\n"); return 2; }
    }
    if (!dump.empty()) std::filesystem::create_directories(dump);
    {
        FILE* f = std::fopen(model.c_str(), "rb");
        if (f == nullptr) {
            std::printf("nemotron_mamba: SKIP (%s is not on disk)\n", model.c_str());
            return 77;
        }
        std::fclose(f);
    }
    strata::GgufModel gm = strata::GgufModel::open(model);
    strata::core::ModelGeometry g;
    int64_t top_k = 0;
    std::string err;
    if (!strata::core::geometry_from_gguf(gm.meta(), g, top_k, err)) {
        std::fprintf(stderr, "nemotron_mamba: %s\n", err.c_str());
        return 2;
    }
    if (layer < 0 || layer >= g.n_layers || g.nem_kind[(size_t) layer] != strata::core::ModelGeometry::kNemMamba) {
        std::fprintf(stderr, "nemotron_mamba: block %d is not mamba-2 (the recipe says %d)\n", layer,
                     layer < (int) g.nem_kind.size() ? (int) g.nem_kind[(size_t) layer] : -1);
        return 2;
    }
    strata::kernels::NemMambaShape sh;
    sh.d_inner = g.ssm_value_dim;
    sh.d_state = g.ssm_state_size;
    sh.n_head = g.ssm_dt_rank;
    sh.n_group = g.ssm_k_heads;
    sh.d_conv = g.ssm_d_conv;
    const std::string L = "blk." + std::to_string(layer) + ".";
    const std::vector<float> conv_w = read_f32(gm, L + "ssm_conv1d.weight");
    const std::vector<float> conv_b = read_f32(gm, L + "ssm_conv1d.bias");
    const std::vector<float> dt_b = read_f32(gm, L + "ssm_dt.bias");
    const std::vector<float> A = read_f32(gm, L + "ssm_a");
    const std::vector<float> D = read_f32(gm, L + "ssm_d");
    const std::vector<float> norm = read_f32(gm, L + "ssm_norm.weight");
    const int channels = (int) strata::kernels::nem_conv_channels(sh);
    const int d_in_proj = (int) strata::kernels::nem_d_in_proj(sh);
    const int d_inner = (int) sh.d_inner;
    std::printf("nemotron_mamba: block %d: d_inner %d, d_state %d, n_head %d, n_group %d, d_conv %d, channels %d,"
                " d_in_proj %d, eps %g\n", layer, d_inner, (int) sh.d_state, (int) sh.n_head, (int) sh.n_group,
                (int) sh.d_conv, channels, d_in_proj, g.rms_eps);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int failures = 0;
    const int lens[] = {1, 2, 4, 16};
    for (int T : lens) {
        std::vector<float> proj((size_t) T * d_in_proj);
        for (float& v : proj) v = nd(rng) * 0.5f;
        // a nonzero initial state to exercise the recurrence
        std::vector<float> cs0((size_t) strata::kernels::nem_conv_state_floats(sh));
        std::vector<float> ss0((size_t) strata::kernels::nem_ssm_state_floats(sh));
        for (float& v : cs0) v = nd(rng) * 0.1f;
        for (float& v : ss0) v = nd(rng) * 0.1f;

        float* d_proj = dev(proj);
        float* d_cw = dev(conv_w);
        float* d_cb = dev(conv_b);
        float* d_dtb = dev(dt_b);
        float* d_A = dev(A);
        float* d_D = dev(D);
        float* d_norm = dev(norm);
        float* d_cs = dev(cs0);
        float* d_ss = dev(ss0);
        float* d_xbc = nullptr;
        ck(cudaMalloc(&d_xbc, (size_t) T * channels * 4), "xbc");
        float* d_y = nullptr;
        ck(cudaMalloc(&d_y, (size_t) T * d_inner * 4), "y");
        strata::kernels::nem_mamba2_block(sh, d_proj, d_cw, d_cb, d_dtb, d_A, d_D, d_norm, d_xbc, d_cs, d_ss, d_y, T,
                                          (float) g.rms_eps, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> y((size_t) T * d_inner), cs((size_t) cs0.size()), ss((size_t) ss0.size());
        ck(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "y");
        ck(cudaMemcpy(cs.data(), d_cs, cs.size() * 4, cudaMemcpyDeviceToHost), "cs");
        ck(cudaMemcpy(ss.data(), d_ss, ss.size() * 4, cudaMemcpyDeviceToHost), "ss");

        std::vector<double> csr(cs0.begin(), cs0.end()), ssr(ss0.begin(), ss0.end());
        const std::vector<double> yr = host_block(sh, proj, conv_w, conv_b, dt_b, A, D, norm, csr, ssr, T, g.rms_eps);
        double max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < yr.size(); ++i) {
            max_abs = std::max(max_abs, std::abs((double) y[i] - yr[i]));
            max_ref = std::max(max_ref, std::abs(yr[i]));
        }
        double smax = 0.0;
        for (size_t i = 0; i < ssr.size(); ++i) smax = std::max(smax, std::abs((double) ss[i] - ssr[i]));
        const double rel = max_ref > 0 ? max_abs / max_ref : max_abs;
        const bool ok = rel < 2e-4 && smax < 2e-4;
        std::printf("  T=%-3d y max|diff| %.3e (rel %.3e, |ref|max %.3e), ssm_state max|diff| %.3e  %s\n", T, max_abs,
                    rel, max_ref, smax, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
        if (!dump.empty() && T == 16) {
            auto wr = [&](const std::string& name, const std::vector<float>& v) {
                FILE* fp = std::fopen((dump + "/" + name).c_str(), "wb");
                if (fp == nullptr) { std::fprintf(stderr, "nemotron_mamba: cannot write %s/%s\n", dump.c_str(), name.c_str()); std::exit(2); }
                std::fwrite(v.data(), 4, v.size(), fp);
                std::fclose(fp);
            };
            wr("proj.f32", proj);
            wr("y_gpu.f32", y);
            wr("y_host.f32", std::vector<float>(yr.begin(), yr.end()));   // the C++ host reference, for cross-checking
            wr("conv_state0.f32", cs0);   // the initial states, so the numpy reference reproduces this exact run
            wr("ssm_state0.f32", ss0);
            std::printf("  dumped proj.f32 + y_gpu.f32 + the initial states (T=%d)\n", T);
        }
        cudaFree(d_proj); cudaFree(d_cw); cudaFree(d_cb); cudaFree(d_dtb); cudaFree(d_A); cudaFree(d_D);
        cudaFree(d_norm); cudaFree(d_cs); cudaFree(d_ss); cudaFree(d_xbc); cudaFree(d_y);
    }
    // ---- the attention (NoPE) against a host reference: synthetic q / k / v cache
    {
        const int H = 32, HKV = 2, HD = 128, ctx = 32, pos = 17;
        std::mt19937 r3(9);
        std::normal_distribution<float> nd3(0.0f, 1.0f);
        std::vector<float> q((size_t) H * HD), kc((size_t) ctx * HKV * HD), vc((size_t) ctx * HKV * HD), got((size_t) H * HD);
        for (float& v : q) v = nd3(r3);
        for (float& v : kc) v = nd3(r3);
        for (float& v : vc) v = nd3(r3);
        cudaStream_t stx = nullptr;
        ck(cudaStreamCreate(&stx), "stx");
        float* dq = dev(q);
        float* dkc = dev(kc);
        float* dvc = dev(vc);
        float* dout = nullptr;
        ck(cudaMalloc(&dout, (size_t) H * HD * 4), "dout");
        strata::kernels::nem_attn_one(dq, dkc, dvc, pos, H, HKV, HD, 1.0f / std::sqrt((float) HD), dout, stx);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(got.data(), dout, (size_t) H * HD * 4, cudaMemcpyDeviceToHost), "got");
        double maxd = 0.0;
        for (int hh = 0; hh < H; ++hh) {
            const int kh = hh / (H / HKV);
            std::vector<double> s((size_t) pos + 1);
            double mx = -1e30;
            for (int t = 0; t <= pos; ++t) {
                double d = 0.0;
                for (int i = 0; i < HD; ++i) d += (double) q[(size_t) hh * HD + i] * kc[((size_t) t * HKV + kh) * HD + i];
                s[(size_t) t] = d / std::sqrt((double) HD);
                mx = std::max(mx, s[(size_t) t]);
            }
            double sum = 0.0;
            for (double& v : s) { v = std::exp(v - mx); sum += v; }
            for (double& v : s) v /= sum;
            for (int i = 0; i < HD; ++i) {
                double acc = 0.0;
                for (int t = 0; t <= pos; ++t) acc += s[(size_t) t] * vc[((size_t) t * HKV + kh) * HD + i];
                maxd = std::max(maxd, std::abs(acc - got[(size_t) hh * HD + i]));
            }
        }
        const bool ok = maxd < 1e-4;
        std::printf("  attention (NoPE, pos %d): GPU vs host, max|diff| %.3e  %s\n", pos, maxd, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
        cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(dout);
    }
    // ---- the NVFP4 matmul (iq_mmvq(40)): the mamba-2 ssm_in / ssm_out path, against a host f32 matmul of the
    // dequantized weights with the SAME q8_1 activation image (so the only difference left is the kernel's decode).
    {
        size_t st = 0;
        const strata::TensorInfo* t = gm.find("blk.0.ssm_in.weight", &st);
        const int n_in = (int) t->shape[0], rows = 64;
        const size_t n = (size_t) rows * n_in;
        std::vector<float> wf(n), xh(n_in);
        cudaStream_t stx = nullptr;
        ck(cudaStreamCreate(&stx), "stx");
        std::mt19937 r2(3);
        std::normal_distribution<float> nd2(0.0f, 1.0f);
        for (float& v : xh) v = nd2(r2);
        float* dw = nullptr;
        ck(cudaMalloc(&dw, n * 4), "dw");
        const size_t rb = strata::kernels::iq_row_bytes((int) t->type, n_in);
        uint8_t* dwraw = nullptr;
        ck(cudaMalloc(&dwraw, rb * rows), "dwraw");
        ck(cudaMemcpy(dwraw, gm.shard(st).tensor_data(*t), rb * rows, cudaMemcpyHostToDevice), "dwraw cpy");
        strata::kernels::iq_dequant_f32((int) t->type, dwraw, (int64_t) n, dw, stx);
        ck(cudaMemcpy(wf.data(), dw, n * 4, cudaMemcpyDeviceToHost), "wf");
        float* dx = dev(xh);
        void* dq = nullptr;
        ck(cudaMalloc(&dq, strata::kernels::native_q8_1_bytes(n_in, 1)), "dq");
        strata::kernels::native_quantize_q8_1(dx, dq, n_in, 1, stx);
        std::vector<uint8_t> qb(strata::kernels::native_q8_1_bytes(n_in, 1));
        ck(cudaMemcpy(qb.data(), dq, qb.size(), cudaMemcpyDeviceToHost), "qb");
        std::vector<float> xd(n_in);
        for (size_t b = 0; b < xd.size() / 32; ++b) {   // q8_1: fp16 d, fp16 s, 32 int8
            const uint16_t du = (uint16_t) (qb[b * 36] | (qb[b * 36 + 1] << 8));
            __half hd;
            std::memcpy(&hd, &du, 2);
            const float d = __half2float(hd);
            for (int j = 0; j < 32; ++j) xd[b * 32 + j] = d * (float) (int8_t) qb[b * 36 + 4 + j];
        }
        float* dy = nullptr;
        ck(cudaMalloc(&dy, rows * 4), "dy");
        strata::kernels::iq_mmvq((int) t->type, dwraw, dq, dy, n_in, rows, 1, stx);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> got(rows);
        ck(cudaMemcpy(got.data(), dy, rows * 4, cudaMemcpyDeviceToHost), "got");
        double maxd = 0.0, maxr = 0.0;
        for (int o = 0; o < rows; ++o) {
            double acc = 0.0;
            for (int i = 0; i < n_in; ++i) acc += (double) wf[(size_t) o * n_in + i] * xd[i];
            maxd = std::max(maxd, std::abs(acc - got[o]));
            maxr = std::max(maxr, std::abs(acc));
        }
        const bool ok = maxd < 2e-3 * maxr;
        std::printf("  NVFP4 mm (ssm_in, first %d rows): iq_mmvq(40) vs host, max|diff| %.3e (rel %.3e)  %s\n", rows, maxd,
                    maxd / maxr, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
        cudaFree(dw); cudaFree(dwraw); cudaFree(dx); cudaFree(dq); cudaFree(dy);
    }
    // ---- the IQ2_XXS expert matmul (iq_mmvq(16)): blk.1's ffn_up_exps, against a host f32 matmul of the dequantized
    // weights with the same q8_1 image.
    {
        size_t st = 0;
        const strata::TensorInfo* t = gm.find("blk.1.ffn_up_exps.weight", &st);
        const int n_in = (int) t->shape[0], rows = 256;   // latent -> ff
        const size_t n = (size_t) rows * n_in;
        std::vector<float> wf(n), xh(n_in);
        cudaStream_t stx = nullptr;
        ck(cudaStreamCreate(&stx), "stx");
        std::mt19937 r2(11);
        std::normal_distribution<float> nd2(0.0f, 1.0f);
        for (float& v : xh) v = nd2(r2);
        float* dw = nullptr;
        ck(cudaMalloc(&dw, n * 4), "dw");
        const size_t rb = strata::kernels::iq_row_bytes((int) t->type, n_in);
        uint8_t* dwraw = nullptr;
        ck(cudaMalloc(&dwraw, rb * rows), "dwraw");
        ck(cudaMemcpy(dwraw, gm.shard(st).tensor_data(*t), rb * rows, cudaMemcpyHostToDevice), "dwraw cpy");
        strata::kernels::iq_dequant_f32((int) t->type, dwraw, (int64_t) n, dw, stx);
        ck(cudaMemcpy(wf.data(), dw, n * 4, cudaMemcpyDeviceToHost), "wf");
        float* dx = dev(xh);
        void* dq = nullptr;
        ck(cudaMalloc(&dq, strata::kernels::native_q8_1_bytes(n_in, 1)), "dq");
        strata::kernels::native_quantize_q8_1(dx, dq, n_in, 1, stx);
        std::vector<uint8_t> qb(strata::kernels::native_q8_1_bytes(n_in, 1));
        ck(cudaMemcpy(qb.data(), dq, qb.size(), cudaMemcpyDeviceToHost), "qb");
        std::vector<float> xd(n_in);
        for (size_t b = 0; b < xd.size() / 32; ++b) {
            const uint16_t du = (uint16_t) (qb[b * 36] | (qb[b * 36 + 1] << 8));
            __half hd;
            std::memcpy(&hd, &du, 2);
            const float d = __half2float(hd);
            for (int j = 0; j < 32; ++j) xd[b * 32 + j] = d * (float) (int8_t) qb[b * 36 + 4 + j];
        }
        float* dy = nullptr;
        ck(cudaMalloc(&dy, rows * 4), "dy");
        strata::kernels::iq_mmvq((int) t->type, dwraw, dq, dy, n_in, rows, 1, stx);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> got(rows);
        ck(cudaMemcpy(got.data(), dy, rows * 4, cudaMemcpyDeviceToHost), "got");
        double maxd = 0.0, maxr = 0.0;
        for (int o = 0; o < rows; ++o) {
            double acc = 0.0;
            for (int i = 0; i < n_in; ++i) acc += (double) wf[(size_t) o * n_in + i] * xd[i];
            maxd = std::max(maxd, std::abs(acc - got[o]));
            maxr = std::max(maxr, std::abs(acc));
        }
        const bool ok = maxd < 2e-3 * maxr;
        std::printf("  IQ2_XXS mm (blk.1 up_exps, %d rows): iq_mmvq(16) vs host, max|diff| %.3e (rel %.3e)  %s\n", rows,
                    maxd, maxd / maxr, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
        cudaFree(dw); cudaFree(dwraw); cudaFree(dx); cudaFree(dq); cudaFree(dy);
    }
    std::printf(failures ? "FAILED (%d)\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}