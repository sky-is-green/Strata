#!/usr/bin/env python3
"""Mean teacher-forced KL across all dumped steps (the trustworthy drift metric)."""
import numpy as np

V = 131072
D = "/tmp/opencode/drift"


def lsm(path):
    x = np.fromfile(path, dtype="<f4").reshape(-1, V).astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


P = lsm(f"{D}/orig.f32")
print(f"reference: {P.shape[0]} teacher-forced steps")
print(f"{'container':10} {'steps':>5} {'KL mean':>8} {'median':>7} {'max':>7} {'top-1':>6} {'top-5':>6}")
for tag in ("imx128", "imx1024"):
    try:
        Q = lsm(f"{D}/{tag}.f32")
    except FileNotFoundError:
        print(f"{tag:10} (no dump)")
        continue
    n = min(len(P), len(Q))
    p, q = np.exp(P[:n]), np.exp(Q[:n])
    kl = np.sum(p * np.log(p / np.maximum(q, 1e-30)), axis=1)
    o1 = (P[:n].argmax(1) == Q[:n].argmax(1)).mean()
    o5 = np.mean([len(set(np.argsort(-P[i])[:5]) & set(np.argsort(-Q[i])[:5])) for i in range(n)])
    print(f"{tag:10} {n:>5} {kl.mean():>8.4f} {np.median(kl):>7.4f} {kl.max():>7.3f} {o1 * 100:>5.1f}% {o5:>5.1f}")
