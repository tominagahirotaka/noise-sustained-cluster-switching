#!/usr/bin/env python3
"""Noiseless run 88 in the reduced system of (125, 12, 127, 5, 131) with the two small groups written as offsets
(paper123, Sec. VI C), 2026-12-15.

In the plain reduced system (scripts/paper123_run88_po.py) the 12-element group approaches the 125-element group to below
the rounding level and merges exactly in double precision. Here the small groups are represented by their offsets from
the large groups they leave and rejoin, d12 = (x12 - x125, y12 - y125) and d5 = (x5 - x127, y5 - y127). With
f(x, y) = x - x^3/3 - y and the mean field xbar = sum_a p_a x_a,
    d(dx)/dt = [dx - (3 a^2 dx + 3 a dx^2 + dx^3)/3 - dy]/eps - K dx,     d(dy)/dt = eps (dx - gamma dy),
with a the x of the large group, so that the offsets keep full relative precision down to about 1e-308. Variables:
(x125, y125, dx12, dy12, x127, y127, dx5, dy5, x131, y131). Initial state: centroids of the five member sets in S8
(as paper123_run88_po.py). Integration DOP853, rtol --rtol, atol 1e-300 (relative control of the tiny offsets), for --tmax
time units. At every upward crossing of x125 = 0 the variables are stored.

  python3 scripts/paper123_run88_po_offset.py [--tmax 100000] -> analysis/paper123_run88_po/offset_sections.npz
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper123_run88_po as po  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E, K, B, G = .2, -4.5, .7, .5
SIZES = np.array([125, 12, 127, 5, 131])
P = SIZES / SIZES.sum()


def rhs(_t, u):
    x125, y125, dx12, dy12, x127, y127, dx5, dy5, x131, y131 = u
    xbar = P[0] * x125 + P[1] * (x125 + dx12) + P[2] * x127 + P[3] * (x127 + dx5) + P[4] * x131

    def big(x, y):
        return (x - x ** 3 / 3 - y) / E + K * (xbar - x), E * (x + B - G * y)

    def off(a, dx, dy):
        cub = a * a * dx + a * dx * dx + dx ** 3 / 3
        return (dx - cub - dy) / E - K * dx, E * (dx - G * dy)
    f125 = big(x125, y125)
    f127 = big(x127, y127)
    f131 = big(x131, y131)
    o12 = off(x125, dx12, dy12)
    o5 = off(x127, dx5, dy5)
    return [f125[0], f125[1], o12[0], o12[1], f127[0], f127[1], o5[0], o5[1], f131[0], f131[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=100000.)
    ap.add_argument("--rtol", type=float, default=1e-11)
    a = ap.parse_args()
    zf = ROOT / "analysis/switching_check/rn_0088_n1e-08_t80000_states_z.npy"
    if zf.exists():
        mem = po.members()
        z = np.load(zf, mmap_mode="r")[1600].astype(float)
        n = z.size // 2
        c = [(z[:n][m].mean(), z[n:][m].mean()) for m in mem]
    else:  # 2026-12-19: data release, from the stored member sets and centroids (scripts/paper123_run88_extras.py)
        ms = json.loads((ROOT / "analysis/paper123_run88_po/members_s8.json").read_text())
        c = list(zip(ms["centroids_x"], ms["centroids_y"]))
    u0 = [c[0][0], c[0][1], c[1][0] - c[0][0], c[1][1] - c[0][1], c[2][0], c[2][1], c[3][0] - c[2][0],
          c[3][1] - c[2][1], c[4][0], c[4][1]]

    def sec(_t, u):
        return u[0]
    sec.direction = 1
    s = solve_ivp(rhs, (0, a.tmax), u0, method="DOP853", rtol=a.rtol, atol=1e-300, max_step=.05, events=sec)
    te, ye = s.t_events[0], s.y_events[0]
    d12 = np.max(np.abs(ye[:, 2:4]), axis=1)
    d5 = np.max(np.abs(ye[:, 6:8]), axis=1)
    out = ROOT / "analysis/paper123_run88_po"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "offset_sections.npz", t=te, y=ye, d12=d12, d5=d5, u0=u0, rtol=a.rtol)
    print("crossings", len(te), "log10 d12 range", np.log10(d12).min(), np.log10(d12).max(),
          "log10 d5 range", np.log10(d5).min(), np.log10(d5).max(), flush=True)


if __name__ == "__main__":
    main()
