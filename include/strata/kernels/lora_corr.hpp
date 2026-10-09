// include/strata/kernels/lora_corr.hpp - the runtime correction branches of the Scion releases.
//
// The release GGUF carries an embedded adapter (`adapter.embedded = true`, rank 512, `adapter.lora.alpha = 0`
// -> scale 1.0, applied at scale 1.0 by the fork) as 96 LoRA pairs on three [block] outputs:
//
//   blk.N.ffn_moe_out.weight.lora_{a,b}   the MoE block output, from the normalized FFN input   (all layers)
//   blk.N.ssm_out.weight.lora_{a,b}       the GDN output projection, from its input activation  (36 layers)
//   blk.N.attn_output.weight.lora_{a,b}   the attention output projection, from its input        (12 layers)
//
// Applying one branch is `out += B (A x)` with A [rank, n_in] and B [n_out, rank], both raw f16; the
// activations are f32 and reach the kernels exactly as the reference's f32 tensors did.  The A pass rounds
// x to f16 and the B pass rounds t to f16, which is what llama.cpp's F16 matmuls do with an f32 input;
// accumulation is f32 in both passes.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// The largest rank the engine's correction scratch is sized for (the release ships 512; the validator
/// refuses anything larger rather than reading past the scratch).
constexpr int64_t kLoraCorrMaxRank = 512;

/// `t` = [n_rows][rank] scratch; `out` = [n_rows][n_out] and receives `+= B (A x)`; `x` = [n_rows][n_in].
/// Runs the two passes on `stream`.  A null `a` or `b` is a no-op (a pack without corrections).
void lora_corr_apply(const uint16_t* a, const uint16_t* b, const float* x, float* t, float* out, int64_t n_rows,
                     int64_t n_in, int64_t rank, int64_t n_out, void* stream);

}  // namespace strata::kernels
