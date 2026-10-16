#!/usr/bin/env python3
"""Teacher-forced KL over every dumped step - the only drift number worth quoting.

Usage: drift_kl.py [DIR]
  DIR must hold `orig.f32` (the reference) plus one `<tag>.f32` per comparison model, each a raw sequence of
  float32 logits for K+1 teacher-forced positions (see drift.sh).  DUMP_VOCAB sets the vocab width
  (default 131072).

Report the MEDIAN and the flip count, never the mean: the mean is dominated by a handful of confident token
flips, and a single-token reading reverses the verdict outright (measured on Nemotron 3.5 Super: 0.1808 vs
0.1018 in favour of the wrong imatrix; over 33 teacher-forced steps, 0.0569 vs 0.0935).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

V = int(os.environ.get("DUMP_VOCAB", "131072"))
D = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/drift")


def lsm(path: Path) -> np.ndarray:
    x = np.fromfile(path, dtype="<f4").reshape(-1, V).astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


P = lsm(D / "orig.f32")
print(f"reference: {P.shape[0]} teacher-forced steps")
print(f"{'model':14} {'steps':>5} {'KL p50':>9} {'p90':>8} {'flips>1nat':>11} {'top-1':>7}")
for f in sorted(D.glob("*.f32")):
    if f.name == "orig.f32":
        continue
    Q = lsm(f)
    n = min(len(P), len(Q))
    p, q = np.exp(P[:n]), np.exp(Q[:n])
    kl = np.sum(p * np.log(p / np.maximum(q, 1e-30)), axis=1)
    top1 = (P[:n].argmax(1) == Q[:n].argmax(1)).mean()
    print(f"{f.stem:14} {n:>5} {np.median(kl):>9.4f} {np.percentile(kl, 90):>8.4f} "
          f"{int((kl > 1.0).sum()):>6}/{n:<4} {top1 * 100:>6.1f}%")
print("Read the median and the flip count; the mean is made of the flips.")
