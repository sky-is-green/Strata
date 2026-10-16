#!/usr/bin/env python3
"""tools/nemotron/mamba_parity.py - Nemotron 3.5's mamba-2 block in numpy, against the GPU block.

    python tools/nemotron/mamba_parity.py --model BOLT --layer 0 --dump DIR

Independent of the CUDA kernels: it reads one mamba layer's F32 weights from the GGUF with tools/gguf_reader.py
(the weights are F32; the ssm_in / ssm_out projections are not part of this block) and recomputes the block in
float64 over the same `proj` and initial states that `hip_nemotron_mamba --dump DIR` wrote, then compares with its
`y_gpu.f32`.  This is the check that a shared indexing bug in the C++ kernel and its C++ host reference cannot pass:
the GGUF memory order (dim 0 fastest) is read here directly.

DIR must hold: proj.f32 [T][d_in_proj], conv_state0.f32 [(d_conv-1)][channels], ssm_state0.f32 (d_state*d_inner),
y_gpu.f32 [T][d_inner].
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gguf_reader as G  # noqa: E402


def flat_f32(f: G.GGUFFile, name: str) -> np.ndarray:
    """One F32 tensor as a float64 vector in GGUF flat order (dim 0 fastest)."""
    t = next((t for t in f.tensors if t.name == name), None)
    if t is None:
        raise SystemExit(f"mamba_parity: missing {name}")
    if t.type_name != "F32":
        raise SystemExit(f"mamba_parity: {name} is {t.type_name}, expected F32")
    mm = np.memmap(f.path, dtype="<f4", mode="r", offset=f.data_start + t.offset, shape=(t.elements,))
    return np.array(mm, dtype=np.float64)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def reference(proj: np.ndarray, conv_w: np.ndarray, conv_b: np.ndarray, dt_b: np.ndarray, A: np.ndarray,
              D: np.ndarray, norm: np.ndarray, conv_state: np.ndarray, ssm_state: np.ndarray,
              d_inner: int, d_state: int, n_head: int, n_group: int, d_conv: int, eps: float) -> np.ndarray:
    T = proj.shape[0]
    head_dim = d_inner // n_head
    channels = d_inner + 2 * n_group * d_state
    d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head
    dt_off = 2 * d_inner + 2 * n_group * d_state
    assert proj.shape == (T, d_in_proj)

    # ssm_conv1d.weight is [d_conv, channels] with dim 0 (the tap) fastest: element (k, c) at c*d_conv + k.
    wc = conv_w.reshape(channels, d_conv).T                                  # [k, c]
    cs = conv_state.reshape(d_conv - 1, channels).copy()
    xbc = np.empty((T, channels))
    for t in range(T):
        xin = proj[t, d_inner:d_inner + channels]                            # xBC
        acc = (cs * wc[:d_conv - 1]).sum(0) + xin * wc[d_conv - 1] + conv_b
        xbc[t] = silu(acc)
        cs = np.concatenate([cs[1:], xin[None]], axis=0)

    # the scan: state [n_head, head_dim, d_state]; x, B, C per head / group
    st = ssm_state.reshape(n_head, head_dim, d_state).copy()
    g_of_h = np.arange(n_head) // (n_head // n_group)
    y = np.empty((T, d_inner))
    for t in range(T):
        xt = xbc[t]
        x = xt[:d_inner].reshape(n_head, head_dim)                           # [h, i]
        B = xt[d_inner:d_inner + n_group * d_state].reshape(n_group, d_state)
        C = xt[d_inner + n_group * d_state:d_inner + 2 * n_group * d_state].reshape(n_group, d_state)
        dtsp = softplus(proj[t, dt_off:dt_off + n_head] + dt_b)              # [h]
        dA = np.exp(dtsp * A)
        Bg = B[g_of_h]
        Cg = C[g_of_h]
        xv = x * dtsp[:, None]                                               # [h, i]
        st = st * dA[:, None, None] + Bg[:, None, :] * xv[:, :, None]
        y[t] = ((st * Cg[:, None, :]).sum(-1) + x * D[:, None]).reshape(d_inner)

    # SwiGLU gate + the grouped RMS norm
    ng = d_inner // n_group
    for t in range(T):
        yt = silu(proj[t, :d_inner]) * y[t]
        for g in range(n_group):
            seg = slice(g * ng, (g + 1) * ng)
            scale = 1.0 / np.sqrt((yt[seg] ** 2).sum() / ng + eps)
            yt[seg] = yt[seg] * scale * norm[seg]
        y[t] = yt
    return y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--dump", required=True, help="the directory hip_nemotron_mamba --dump wrote")
    a = ap.parse_args()
    f = G.GGUFFile(pathlib.Path(a.model))
    m = f.metadata
    d_inner = m["nemotron_h_moe.ssm.inner_size"]
    d_state = m["nemotron_h_moe.ssm.state_size"]
    n_head = m["nemotron_h_moe.ssm.time_step_rank"]
    n_group = m["nemotron_h_moe.ssm.group_count"]
    d_conv = m["nemotron_h_moe.ssm.conv_kernel"]
    eps = m.get("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-6)
    L = f"blk.{a.layer}."
    conv_w = flat_f32(f, L + "ssm_conv1d.weight")
    conv_b = flat_f32(f, L + "ssm_conv1d.bias")
    dt_b = flat_f32(f, L + "ssm_dt.bias")
    A = flat_f32(f, L + "ssm_a")
    D = flat_f32(f, L + "ssm_d")
    norm = flat_f32(f, L + "ssm_norm.weight")

    d = pathlib.Path(a.dump)
    proj = np.fromfile(d / "proj.f32", dtype="<f4").astype(np.float64)
    d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head
    T = proj.size // d_in_proj
    proj = proj.reshape(T, d_in_proj)
    y_gpu = np.fromfile(d / "y_gpu.f32", dtype="<f4").astype(np.float64).reshape(T, d_inner)
    cs0 = np.fromfile(d / "conv_state0.f32", dtype="<f4").astype(np.float64)
    ss0 = np.fromfile(d / "ssm_state0.f32", dtype="<f4").astype(np.float64)

    y_ref = reference(proj, conv_w, conv_b, dt_b, A, D, norm, cs0, ss0, d_inner, d_state, n_head, n_group, d_conv,
                      eps)
    max_abs = np.abs(y_gpu - y_ref).max()
    max_ref = np.abs(y_ref).max()
    rel = max_abs / max_ref if max_ref > 0 else max_abs
    print(f"mamba_parity: block {a.layer}, T {T}, |y|max {max_ref:.4e}: GPU vs numpy max|diff| {max_abs:.3e} "
          f"(rel {rel:.3e})")
    ok = rel < 2e-5
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
