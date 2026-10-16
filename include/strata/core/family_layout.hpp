// include/strata/core/family_layout.hpp - per model family: the geometry read from a GGUF's metadata, and the
// tensor layout table (every tensor of a layer, by name and GGUF shape) checked against a model file's directory.
//
// Header-only and GPU-free: the engine, the tools and the unit tests (tests/core/model_family_test.cpp) share it.
//
//   * geometry_from_gguf: fills core::ModelGeometry from "<arch>.*" keys.  For qwen4exp the keys a file does not
//     carry keep Flash-Next's values (the struct defaults, which every published qwen4exp file matches); for
//     qwen35moe every key is required (check_architecture_qwen35moe).
//   * compiled_geometry_mismatch: the first field where a geometry differs from the shapes this engine's kernels
//     are built for (the expert count and top-k are run-time values and are not compared).
//   * layer_tensors / global_tensors: the layout tables.  Names are GGUF names (blk.N.<suffix>), shapes are in
//     GGUF order (dim 0 contiguous), as tools/gguf_reader.py prints them.
//   * check_gguf_layout: every table entry present with its shape, inside its file, of a type with a known block
//     size; and, for a family whose table is complete (qwen35moe), no blk.* tensor the table does not name.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/geometry.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace strata::core {

/// Fills `g` (and `top_k`, the experts per token) from the metadata shard `meta`.  False with `err` when the
/// architecture guard refuses the file or a key has an impossible value.
inline bool geometry_from_gguf(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k, std::string& err) {
    err = strata::check_architecture(meta);
    if (!err.empty()) return false;
    const strata::ModelFamily family = strata::model_family(meta);
    const std::string p = std::string(strata::model_family_arch(family)) + ".";
    g = ModelGeometry{};
    g.family = family;
    // a key the file carries replaces the default; `required` keys were checked present by the guard
    auto num = [&](const char* key, int64_t& dst) {
        if (const strata::MetaValue* v = meta.get(p + key))
            if (v->is_num()) dst = (int64_t) v->u;
    };
    int64_t block_count = g.n_layers, key_length = g.head_dim, value_length = -1;
    num("block_count", block_count);
    num("embedding_length", g.n_embd);
    num("attention.head_count", g.n_head);
    num("attention.head_count_kv", g.n_head_kv);
    num("attention.key_length", key_length);
    num("attention.value_length", value_length);
    num("expert_count", g.n_expert);
    top_k = 10;
    num("expert_used_count", top_k);
    g.n_expert_used = top_k;
    num("expert_feed_forward_length", g.n_ff);
    num("expert_shared_feed_forward_length", g.n_ff_shexp);
    num("ssm.conv_kernel", g.ssm_d_conv);
    num("ssm.state_size", g.ssm_state_size);
    num("ssm.group_count", g.ssm_k_heads);
    num("ssm.time_step_rank", g.ssm_v_heads);
    num("ssm.inner_size", g.ssm_value_dim);
    num("full_attention_interval", g.qsa_interval);
    g.head_dim = key_length;
    if (const strata::MetaValue* v = meta.get(p + "attention.layer_norm_rms_epsilon"))
        if (v->is_num()) g.rms_eps = v->num();
    if (family == strata::ModelFamily::Qwen35Moe) {
        num("nextn_predict_layers", g.n_mtp_layers);
        g.hc = g.hc_lr = 0;                 // a plain pre-norm residual
        g.idx_q_heads = g.idx_key_dim = 0;  // dense attention, no sparse indexer
    } else if (family == strata::ModelFamily::NemotronHMoe) {
        num("ssm.time_step_rank", g.ssm_dt_rank);
        num("moe_latent_size", g.moe_latent);
        num("nextn_predict_layers", g.n_mtp_layers);   // Super ships a NextN/MTP block (Bolt does not)
        g.hc = g.hc_lr = 0;                 // a plain pre-norm residual
        g.idx_q_heads = g.idx_key_dim = 0;  // dense attention, no sparse indexer
        g.qsa_interval = 0;                 // no fixed GDN/attention pattern: nem_kind below is the truth
    } else {
        num("hyper_connection.count", g.hc);
        num("hyper_connection.low_rank", g.hc_lr);
        num("attention.indexer.head_count", g.idx_q_heads);
        num("attention.indexer.key_length", g.idx_key_dim);
    }
    g.n_layers = block_count - g.n_mtp_layers;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens"))
        if (v->type == strata::MetaType::ARRAY && v->count > 0) g.n_vocab = (int64_t) v->count;

    char buf[256];
    auto bad = [&](const char* what) {
        std::snprintf(buf, sizeof buf, "%s: %s", meta.path().c_str(), what);
        err = buf;
        return false;
    };
    if (family == strata::ModelFamily::NemotronHMoe) {
        // The per-layer recipe.  The block kind is the DENSE `feed_forward_length` (a mamba-2 or attention block
        // has 0) together with `attention.head_count_kv` (0 = mamba-2 or MoE, non-zero = attention).  Bolt's
        // "puzzle" carries the MoE top-k and FF width as per-layer arrays; Super's uniform recipe (120B-A12B) as
        // scalars.  The NextN/MTP blocks (Super) are classified with the trunk; their top-k/FF come from the same
        // key (a single entry).  The expert count itself is the router tensor's own shape - never these arrays.
        const strata::MetaValue* kv = meta.get(p + "attention.head_count_kv");
        const strata::MetaValue* dff = meta.get(p + "feed_forward_length");
        const strata::MetaValue* eff = meta.get(p + "expert_feed_forward_length");
        const strata::MetaValue* used = meta.get(p + "expert_used_count");
        if (kv == nullptr || dff == nullptr || eff == nullptr || used == nullptr) return bad("a per-layer key is missing");
        if (kv->type != strata::MetaType::ARRAY || kv->count != block_count)
            return bad("attention.head_count_kv must be an array of block_count entries");
        if (dff->type != strata::MetaType::ARRAY || dff->count != block_count)
            return bad("feed_forward_length must be an array of block_count entries");
        auto at = [&](const strata::MetaValue* v, int64_t i) -> int64_t {   // a per-layer array or a uniform scalar
            return v->type == strata::MetaType::ARRAY ? (int64_t) v->items[(size_t) i].num() : (int64_t) v->num();
        };
        const int64_t nall = block_count;   // the trunk plus any NextN/MTP blocks
        g.nem_kind.assign((size_t) g.n_layers, ModelGeometry::kNemMoe);
        g.nem_used.assign((size_t) nall, 0);
        g.nem_ff.assign((size_t) nall, 0);
        int64_t kv_heads = 0, max_used = 0, max_ff = 0;
        for (int64_t i = 0; i < nall; ++i) {
            const int64_t kvi = (int64_t) kv->items[(size_t) i].num();
            const int64_t dffi = (int64_t) dff->items[(size_t) i].num();
            const int64_t ffi = at(eff, i);
            const int64_t ui = at(used, i);
            if (dffi == 0) {
                if (kvi == 0) {
                    if (i < g.n_layers) g.nem_kind[(size_t) i] = ModelGeometry::kNemMamba;
                } else {
                    if (i < g.n_layers) g.nem_kind[(size_t) i] = ModelGeometry::kNemAttn;
                    if (kv_heads == 0) kv_heads = kvi;
                    else if (kv_heads != kvi) return bad("the attention layers disagree on attention.head_count_kv");
                }
            } else {
                if (ui <= 0 || ui > 255 || ffi <= 0 || ffi > 65535)
                    return bad("an expert_used_count / expert_feed_forward_length entry is out of range");
                g.nem_used[(size_t) i] = (uint8_t) ui;
                g.nem_ff[(size_t) i] = (uint16_t) ffi;
                max_used = std::max(max_used, ui);
                max_ff = std::max(max_ff, ffi);
            }
        }
        if (kv_heads != 0) g.n_head_kv = kv_heads;   // the generic read above saw an array and kept the default
        g.n_expert_used = max_used;
        g.n_ff = max_ff;
        top_k = g.n_expert_used;   // the generic read saw an array and kept 10; the per-layer values are in nem_used
        int64_t n_moe = 0;
        for (uint8_t k : g.nem_kind) n_moe += (k == ModelGeometry::kNemMoe);
        if (n_moe == 0) return bad("no MoE block in the recipe");
    }
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.n_expert <= 0 ||
        top_k <= 0 || top_k > g.n_expert || g.n_ff <= 0 || g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 ||
        g.ssm_v_heads <= 0 || g.ssm_d_conv <= 0 || g.qsa_interval < 0 || (g.qsa_interval > 0 && g.qsa_interval < 2))
        return bad("a geometry key is zero or out of range");
    if (value_length >= 0 && value_length != key_length) return bad("attention.key_length != attention.value_length");
    if (family == strata::ModelFamily::NemotronHMoe) {
        // mamba-2: inner_size = dt_rank * head_dim with head_dim = inner_size / dt_rank, and the B/C groups divide it
        if (g.ssm_value_dim % g.ssm_v_heads || g.ssm_value_dim % g.ssm_k_heads)
            return bad("ssm.inner_size is not a multiple of ssm.time_step_rank / ssm.group_count");
    } else if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads) {
        return bad("ssm.inner_size != ssm.state_size * ssm.time_step_rank");
    }
    if (g.ssm_v_heads % g.ssm_k_heads) return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
    if (g.n_head % g.n_head_kv) return bad("attention.head_count is not a multiple of attention.head_count_kv");
    if (g.qsa_interval > 0 && g.n_layers % g.qsa_interval)
        return bad("the layer count is not a multiple of full_attention_interval");
    return true;
}

/// The first geometry field that differs from the shapes this engine's kernels are built for (ModelGeometry's
/// defaults, Flash-Next's), as "<what> is <got>, this engine's kernels are built for <want>"; empty when none.
/// n_expert and top-k are run-time sizes (the Coder ships 256 experts) and n_vocab is the embedding's business.
inline std::string compiled_geometry_mismatch(const ModelGeometry& g) {
    const ModelGeometry c;
    if (g.family != c.family)
        return std::string("the model is ") + strata::model_family_title(g.family) + ", this engine's kernels are built "
               "for " + strata::model_family_title(c.family);
    struct F {
        const char* what;
        int64_t got, want;
    };
    const F fields[] = {
        {"embedding_length", g.n_embd, c.n_embd},
        {"the layer count", g.n_layers, c.n_layers},
        {"full_attention_interval", g.qsa_interval, c.qsa_interval},
        {"ssm.state_size", g.ssm_state_size, c.ssm_state_size},
        {"ssm.group_count", g.ssm_k_heads, c.ssm_k_heads},
        {"ssm.time_step_rank", g.ssm_v_heads, c.ssm_v_heads},
        {"ssm.conv_kernel", g.ssm_d_conv, c.ssm_d_conv},
        {"the GDN conv channels", g.ssm_conv_channels, c.ssm_conv_channels},
        {"ssm.inner_size", g.ssm_value_dim, c.ssm_value_dim},
        {"attention.head_count", g.n_head, c.n_head},
        {"attention.head_count_kv", g.n_head_kv, c.n_head_kv},
        {"attention.key_length", g.head_dim, c.head_dim},
        {"attention.indexer.head_count", g.idx_q_heads, c.idx_q_heads},
        {"attention.indexer.key_length", g.idx_key_dim, c.idx_key_dim},
        {"hyper_connection.count", g.hc, c.hc},
        {"hyper_connection.low_rank", g.hc_lr, c.hc_lr},
        {"expert_feed_forward_length", g.n_ff, c.n_ff},
        {"expert_shared_feed_forward_length", g.n_ff_shexp, c.n_ff_shexp},
        {"the in-file MTP layers", g.n_mtp_layers, c.n_mtp_layers},
    };
    for (const F& f : fields)
        if (f.got != f.want) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", f.what,
                          (long long) f.got, (long long) f.want);
            return buf;
        }
    return {};
}

enum class LayerKind { Gdn, Attention, Mtp, Mamba, Moe };

/// A block's kind.  The Qwen families derive it from `full_attention_interval` (Gdn / Attention, and the trailing
/// in-file MTP block); Nemotron 3.5 carries its own per-layer recipe (`nem_kind`): a block is mamba-2, attention
/// or a latent MoE, never two of them.  `g.nem_kind` may be empty for a geometry built by hand, in which case a
/// Nemotron layer falls back to MoE (the layout test then still needs the recipe to have been read).
inline LayerKind layer_kind(const ModelGeometry& g, int64_t layer) {
    if (layer >= g.n_layers) return LayerKind::Mtp;
    if (g.family == strata::ModelFamily::NemotronHMoe && (size_t) layer < g.nem_kind.size()) {
        switch (g.nem_kind[(size_t) layer]) {
        case ModelGeometry::kNemMamba: return LayerKind::Mamba;
        case ModelGeometry::kNemAttn: return LayerKind::Attention;
        default: return LayerKind::Moe;
        }
    }
    return is_qsa_layer(g, layer) ? LayerKind::Attention : LayerKind::Gdn;
}

/// One tensor of the layout table: its name (a blk.N. suffix for a layer's, the full name for a global one) and
/// its GGUF shape.
struct TensorWant {
    std::string name;
    std::vector<int64_t> shape;
};

/// Nemotron 3.5's per-block tensor table.  Every block carries `attn_norm`; then the block is mamba-2, attention
/// or a latent MoE (the recipe in `g.nem_kind`).  MoE tensors name the per-layer expert count as -1 (any): it is
/// the router tensor's own shape that decides it (240..496 in Bolt, never the header's global expert_count).
inline std::vector<TensorWant> nemotron_layer_tensors(const ModelGeometry& g, int64_t layer) {
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd;
    const int64_t DI = g.ssm_value_dim, D = g.ssm_state_size, NG = g.ssm_k_heads, DTR = g.ssm_dt_rank;
    const int64_t DIP = 2 * DI + 2 * NG * D + DTR;   // d_in_proj, the ssm_in width
    const int64_t XBC = DI + 2 * NG * D;             // the conv's channel count
    const int64_t LAT = g.moe_latent > 0 ? g.moe_latent : N;
    const int64_t FS = g.n_ff_shexp;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    add("attn_norm.weight", {N});
    if (kind == LayerKind::Mamba) {
        add("ssm_in.weight", {N, DIP});
        add("ssm_conv1d.weight", {g.ssm_d_conv, XBC});
        add("ssm_conv1d.bias", {XBC});
        add("ssm_dt.bias", {DTR});
        add("ssm_a", {1, DTR});
        add("ssm_d", {1, DTR});
        add("ssm_norm.weight", {DI / NG, NG});
        add("ssm_out.weight", {DI, N});
        // `ssm_in.scale` / `ssm_out.scale` exist only for the NVFP4 SSM weights (Bolt); a K-quant SSM (Super) has
        // none, so they are optional (optional_layer_tensors below)
    } else if (kind == LayerKind::Attention) {
        add("attn_q.weight", {N, g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
    } else if (kind == LayerKind::Moe) {
        const int64_t FF = (size_t) layer < g.nem_ff.size() ? (int64_t) g.nem_ff[(size_t) layer] : g.n_ff;
        add("ffn_gate_inp.weight", {N, -1});       // [n_embd, n_expert_layer]: the expert count is the tensor's
        add("exp_probs_b.bias", {-1});             // the gating bias, one entry per (per-layer) expert
        add("ffn_latent_down.weight", {N, LAT});
        add("ffn_latent_up.weight", {LAT, N});
        add("ffn_up_exps.weight", {LAT, FF, -1});  // [latent, ff, n_expert_layer]
        add("ffn_down_exps.weight", {FF, LAT, -1});
        add("ffn_up_shexp.weight", {N, FS});
        add("ffn_down_shexp.weight", {FS, N});
    } else if (kind == LayerKind::Mtp) {
        // the NextN/MTP block (Super) folds an attention sub-layer and a latent-MoE sub-layer into one block, with
        // the input fusion (nextn.eh_proj over concat(enorm(embedding), hnorm(hidden)) and shared_head_norm)
        const int64_t FF = (size_t) layer < g.nem_ff.size() ? (int64_t) g.nem_ff[(size_t) layer] : g.n_ff;
        add("attn_q.weight", {N, g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("post_attention_norm.weight", {N});
        add("ffn_gate_inp.weight", {N, -1});
        add("exp_probs_b.bias", {-1});
        add("ffn_latent_down.weight", {N, LAT});
        add("ffn_latent_up.weight", {LAT, N});
        add("ffn_up_exps.weight", {LAT, FF, -1});
        add("ffn_down_exps.weight", {FF, LAT, -1});
        add("ffn_up_shexp.weight", {N, FS});
        add("ffn_down_shexp.weight", {FS, N});
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.shared_head_norm.weight", {N});
    }
    return t;
}

/// Every tensor of layer `layer` (kind from `layer_kind`), by family.
inline std::vector<TensorWant> layer_tensors(const ModelGeometry& g, int64_t layer) {
    if (g.family == strata::ModelFamily::NemotronHMoe) return nemotron_layer_tensors(g, layer);
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FF = g.n_ff, FS = g.n_ff_shexp;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    // MoE, every layer (the MTP block's too)
    add("ffn_gate_inp.weight", {N, NE});
    add("ffn_gate_inp_shexp.weight", {N});
    add("ffn_gate_shexp.weight", {N, FS});
    add("ffn_up_shexp.weight", {N, FS});
    add("ffn_down_shexp.weight", {FS, N});
    add("ffn_gate_exps.weight", {N, FF, NE});
    add("ffn_up_exps.weight", {N, FF, NE});
    add("ffn_down_exps.weight", {FF, N, NE});
    if (g.has_hyper_connections()) {
        // gated residual (Flash-Next): `gr_read` transposes, so the file's orientation is [hc_dim, hc_lr] / [hc_lr, hc_dim]
        const int64_t H = g.hc_dim();
        add("hc_attn_down.weight", {H, g.hc_lr});
        add("hc_attn_up.weight", {g.hc_lr, H});
        add("hc_attn_inject.weight", {H, g.hc});
        add("hc_attn_norm.weight", {H});
        add("hc_ffn_down.weight", {H, g.hc_lr});
        add("hc_ffn_up.weight", {g.hc_lr, H});
        add("hc_ffn_inject.weight", {H, g.hc});
        add("hc_ffn_norm.weight", {H});
    } else {
        // plain pre-norm residual (qwen35moe): x += mixer(rms(x)); x += moe(rms(x))
        add("attn_norm.weight", {N});
        add("post_attention_norm.weight", {N});
    }
    if (kind == LayerKind::Gdn) {
        add("attn_qkv.weight", {N, g.ssm_conv_channels});
        add("attn_gate.weight", {N, g.ssm_value_dim});
        add("ssm_out.weight", {g.ssm_value_dim, N});
        add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
        add("ssm_alpha.weight", {N, g.ssm_v_heads});
        add("ssm_beta.weight", {N, g.ssm_v_heads});
        add("ssm_a", {g.ssm_v_heads});
        add("ssm_dt.bias", {g.ssm_v_heads});
        add("ssm_norm.weight", {g.ssm_state_size});
    } else {
        // attention (query + output gate in attn_q), also the MTP block's
        add("attn_q.weight", {N, 2 * g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        if (g.has_indexer() && kind == LayerKind::Attention) {
            // `q_proj` is the QUERY count, `k_proj` the KEY width (round 194: they are different numbers)
            add("indexer.q_proj.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.k_proj.weight", {N, g.idx_key_dim});
            add("indexer.q_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.weight", {g.idx_key_dim});
        }
    }
    if (kind == LayerKind::Mtp) {
        // the GGUF-native MTP block: eh_proj over concat(enorm(embedding), hnorm(hidden))
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.shared_head_norm.weight", {N});
    }
    return t;
}

/// Tensors a layer MAY carry: present in the Scion container (embedded correction branches), absent in the
/// base qwen35moe files.  They are shape-checked and named when present, never required.
inline std::vector<TensorWant> optional_layer_tensors(const ModelGeometry& g, int64_t layer) {
    if (g.family == strata::ModelFamily::NemotronHMoe) {
        // the per-tensor SSM scales exist only when the ssm_in / ssm_out weights are NVFP4 (Bolt); a K-quant SSM
        // (Super's Q6_K) carries its scales in the blocks and has no such tensors
        std::vector<TensorWant> t;
        if (layer_kind(g, layer) == LayerKind::Mamba) {
            t.push_back({"ssm_in.scale", {1}});
            t.push_back({"ssm_out.scale", {1}});
        }
        return t;
    }
    if (g.family != strata::ModelFamily::Qwen35Moe) return {};
    const int64_t N = g.n_embd, NE = g.n_expert, R = 512, RR = 256;   // the release's correction ranks
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    add("ffn_moe_out.weight.lora_a", {N, R});
    add("ffn_moe_out.weight.lora_b", {R, N});
    add("ffn_gate_inp.weight.lora_a", {N, RR});
    add("ffn_gate_inp.weight.lora_b", {RR, NE});
    const LayerKind kind = layer_kind(g, layer);
    if (kind == LayerKind::Gdn) {
        add("ssm_out.weight.lora_a", {g.ssm_value_dim, R});
        add("ssm_out.weight.lora_b", {R, N});
    } else if (kind == LayerKind::Attention) {
        add("attn_output.weight.lora_a", {g.n_head * g.head_dim, R});
        add("attn_output.weight.lora_b", {R, N});
    }
    return t;
}

/// The tensors outside the layers, by family.  (Flash-Next's output_norm, PLE and n-gram tables are not listed:
/// the published files place them differently, and their loaders check them.)
inline std::vector<TensorWant> global_tensors(const ModelGeometry& g) {
    std::vector<TensorWant> t;
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
    if (g.has_hyper_connections()) {
        t.push_back({"output_hc_down.weight", {g.hc_dim(), g.hc_lr}});
        t.push_back({"output_hc_up.weight", {g.hc_lr, g.hc_dim()}});
        t.push_back({"output_hc_norm.weight", {g.hc_dim()}});
    } else {
        t.push_back({"output_norm.weight", {g.n_embd}});
    }
    return t;
}

/// Whether the family's table names every blk.* tensor its files carry (then an unnamed one is an error).
inline bool layout_table_complete(const ModelGeometry& g) {
    return g.family == strata::ModelFamily::Qwen35Moe || g.family == strata::ModelFamily::NemotronHMoe;
}

/// Checks the model `m` (all shards) against the layout table of `g`.  `checked` counts the tensors found.
inline bool check_gguf_layout(const strata::GgufModel& m, const ModelGeometry& g, std::string& err,
                              size_t* checked = nullptr) {
    std::set<std::string> named;
    size_t n = 0;
    auto check = [&](const std::string& name, const std::vector<int64_t>& shape) {
        named.insert(name);
        size_t s = 0;
        const strata::TensorInfo* t = m.find(name, &s);
        if (!t) {
            err = "missing " + name;
            return false;
        }
        bool same = t->shape.size() == shape.size();
        // a negative wanted dim is a wildcard: Nemotron's per-layer expert count lives in the tensor, not the table
        for (size_t i = 0; same && i < shape.size(); ++i) same = shape[i] < 0 || t->shape[i] == (uint64_t) shape[i];
        if (!same) {
            std::string got, want;
            for (uint64_t d : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
            err = name + " is [" + got + "], the " + strata::model_family_title(g.family) + " layout wants [" + want + "]";
            return false;
        }
        if (!m.in_bounds(*t, s)) {
            err = name + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
            return false;
        }
        ++n;
        return true;
    };
    for (const TensorWant& w : global_tensors(g))
        if (!check(w.name, w.shape)) return false;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const TensorWant& w : layer_tensors(g, l))
            if (!check("blk." + std::to_string(l) + "." + w.name, w.shape)) return false;
    // the optional corrections: checked and named when the file carries them, not required otherwise
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const TensorWant& w : optional_layer_tensors(g, l)) {
            const std::string name = "blk." + std::to_string(l) + "." + w.name;
            if (m.find(name) == nullptr) continue;
            if (!check(name, w.shape)) return false;
        }
    if (layout_table_complete(g)) {
        for (size_t s = 0; s < m.size(); ++s)
            for (const strata::TensorInfo& t : m.shard(s).tensors())
                if (!named.count(t.name)) {
                    err = t.name + " is not in the " + std::string(strata::model_family_title(g.family)) + " layout";
                    return false;
                }
    }
    if (checked) *checked = n;
    return true;
}

}  // namespace strata::core
