#!/usr/bin/env python3
"""Lyapunov spectrum of the noiseless run-88 motion in the offset form of the five-group reduced system
(paper123, Sec. VI C), 2026-12-15.

System and variables as in scripts/paper123_run88_po_offset.py. Start: the stored state at crossing --start of
analysis/paper123_run88_po/offset_sections.npz (after the first slow cycle). The state and the 10 x 10 tangent matrix are
integrated together (DOP853, rtol --rtol, atol 1e-300 for the state and 1e-14 for the tangent part, max step 0.05); the
Jacobian is computed by complex-step differentiation (exact for this polynomial vector field, also for offsets of
1e-14). Every 5 time units the tangent matrix is orthonormalized by QR and the logarithms of the diagonal of R are
accumulated; the running means are stored every 1000 time units. A periodic orbit has one zero exponent, quasiperiodic
motion on a 2-torus two, the others negative.

  python3 scripts/paper123_run88_po_lyap.py [--tmax 80000] -> analysis/paper123_run88_po/lyapunov.npz
"""
from pathlib import Path
import argparse
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper123_run88_po_offset as off  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
H = 1e-40


def jac(u):
    J = np.zeros((10, 10))
    for k in range(10):
        v = u.astype(complex)
        v[k] += 1j * H
        J[:, k] = np.imag(np.array(off.rhs(0, v))) / H
    return J


def flow(_t, w):
    u = w[:10]
    W = w[10:].reshape(10, 10)
    return np.r_[off.rhs(0, u), (jac(u) @ W).ravel()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=80000.)
    ap.add_argument("--rtol", type=float, default=1e-10)
    ap.add_argument("--start", type=int, default=1332)
    a = ap.parse_args()
    d = np.load(ROOT / "analysis/paper123_run88_po/offset_sections.npz")
    u = d["y"][a.start].astype(float)
    W = np.eye(10)
    atol = np.r_[np.full(10, 1e-300), np.full(100, 1e-14)]
    lsum = np.zeros(10)
    t, hist = 0., []
    while t < a.tmax - 1e-9:
        s = solve_ivp(flow, (t, t + 5.), np.r_[u, W.ravel()], method="DOP853", rtol=a.rtol, atol=atol, max_step=.05)
        u = s.y[:10, -1]
        q, r = np.linalg.qr(s.y[10:, -1].reshape(10, 10))
        sg = np.sign(np.diag(r))
        W = q * sg
        lsum += np.log(np.abs(np.diag(r)))
        t += 5.
        if round(t) % 1000 == 0:
            hist.append(np.r_[t, lsum / t])
            print(round(t), np.round(lsum / t, 7).tolist(), flush=True)
    out = ROOT / "analysis/paper123_run88_po"
    np.savez_compressed(out / "lyapunov.npz", hist=np.array(hist), final=u, rtol=a.rtol)


if __name__ == "__main__":
    main()
