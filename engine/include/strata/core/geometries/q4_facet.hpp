// include/strata/core/geometries/q4_facet.hpp - Facet-Qwen4-35B-A4B: the q4_lite shape with 12 routed experts per token.
// Facet is the released IQ family of Qwen4-35B-A4B (top-12); the base Qwen4-35B-A3B shape (q4_lite) routes top-8.
// Everything else (hidden 2048, 40 trunk layers, 16:2 heads, 32 GDN value heads, 256 experts, ff 512, hc low rank 256,
// the in-file MTP tail) is q4_lite's.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "q4_facet";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 12;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    // Facet-Qwen4-35B-A4B ships its single MTP layer inside the model file as blk.40 (nextn_predict_layers=1).
    // The trunk is 40 layers; the MTP block is loaded separately (or dropped by qwen4_split_gguf.py).
    g.n_mtp_layers = 1;
    return g;
}();

}  // namespace strata::core
