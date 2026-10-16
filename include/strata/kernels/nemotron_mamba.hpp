// include/strata/kernels/nemotron_mamba.hpp - Nemotron 3.5's mamba-2 block: the new math beside GDN.  The
// projections (ssm_in / ssm_out, NVFP4) are the caller's (the iq kernels); this module is the block's arithmetic:
//
//   proj = ssm_in h                      (the caller)   {d_in_proj} = z {d_inner} | xBC {channels} | dt {n_head}
//   xBC  = silu(depthwise causal conv(xBC) + conv_b)     channels = d_inner + 2 * n_group * d_state
//   x, B, C = split xBC                                  x {head_dim, n_head}, B/C {d_state, n_group}
//   dt  += dt_b;  dt_sp = softplus(dt);  dA = exp(dt_sp * A)
//   per head h (group g = h / (n_head / n_group)), per dim i:
//       state[i,h] = state[i,h] * dA + B[:,g] * (x[i,h] * dt_sp)
//       y[i,h]     = sum_state state[i,h] * C[:,g]  +  x[i,h] * D[h]
//   y = silu(z) * y;  grouped RMS norm over d_inner/n_group per group, times ssm_norm
//   cur = ssm_out y                      (the caller)
//
// Shapes (Nemotron 3.5 / Bolt): d_conv 4, d_state 128, n_head (= ssm.time_step_rank = dt_rank) 128, n_group 8,
// d_inner (= ssm.inner_size) 8192 (head_dim = d_inner / n_head = 64).  The state is fp32 and per sequence:
// conv (d_conv - 1) * channels + ssm d_state * d_inner floats per layer (~4 MB).
#pragma once

#include <cstdint>

namespace strata::kernels {

struct NemMambaShape {
    int64_t d_inner = 0;   // ssm.inner_size
    int64_t d_state = 0;   // ssm.state_size
    int64_t n_head = 0;    // ssm.time_step_rank (dt_rank; the scan's heads)
    int64_t n_group = 0;   // ssm.group_count
    int64_t d_conv = 0;    // ssm.conv_kernel
};

/// The conv's channels: d_inner + 2 * n_group * d_state (x | B | C).
inline int64_t nem_conv_channels(const NemMambaShape& s) { return s.d_inner + 2 * s.n_group * s.d_state; }
/// The ssm_in width: 2 * d_inner + 2 * n_group * d_state + n_head (z | xBC | dt).
inline int64_t nem_d_in_proj(const NemMambaShape& s) { return 2 * s.d_inner + 2 * s.n_group * s.d_state + s.n_head; }
/// Floats in the FP32 conv state: (d_conv - 1) * channels.
inline int64_t nem_conv_state_floats(const NemMambaShape& s) { return (s.d_conv - 1) * nem_conv_channels(s); }
/// Floats in the FP32 ssm state: d_state * d_inner.
inline int64_t nem_ssm_state_floats(const NemMambaShape& s) { return s.d_state * s.d_inner; }

/// The mamba-2 block for T tokens, fp32 activations, device pointers (all row-major):
///   proj       [T][d_in_proj]  the ssm_in projection (z | xBC | dt)
///   conv_w     [d_conv][channels], conv_b [channels], dt_b [n_head], A [1][n_head], D [1][n_head],
///   norm       [d_inner]  (the grouped weight, GGUF [d_inner/n_group, n_group], flattened: element (j, g) at j+g*ng)
///   xbc        [T][channels]  scratch
///   conv_state [(d_conv-1)][channels], ssm_state [d_state][head_dim][n_head]  updated in place
///   y          [T][d_inner]   the block output (after the grouped RMS norm)
void nem_mamba2_block(const NemMambaShape& s, const float* proj, const float* conv_w, const float* conv_b,
                      const float* dt_b, const float* A, const float* D, const float* norm, float* xbc,
                      float* conv_state, float* ssm_state, float* y, int64_t T, float eps, void* stream);

}  // namespace strata::kernels
