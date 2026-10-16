// include/strata/kernels/nemotron_attn.hpp - Nemotron 3.5's attention: NoPE (no rope, no q/k norm, no query gate,
// scale 1/sqrt(head_dim)), GQA, causal.  The projections (attn_q/k/v/output, Q8_0) are the caller's; this module is
// the cache write and the single-query-row attention.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Writes one query row's K / V into the cache (layout [ctx][n_head_kv][head_dim]).
void nem_kv_write(const float* k, const float* v, float* kc, float* vc, int pos, int n_head_kv, int head_dim,
                  void* stream);

/// One query row's attention over cache cells 0..pos: q [n_head][head_dim], out [n_head][head_dim].
void nem_attn_one(const float* q, const float* kc, const float* vc, int pos, int n_head, int n_head_kv, int head_dim,
                  float scale, float* out, void* stream);

}  // namespace strata::kernels
