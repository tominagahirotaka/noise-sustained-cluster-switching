#!/usr/bin/env python3
"""The noiseless recurrence of run 88 in the reduced system of the partition (125, 12, 127, 5, 131) (paper123, Sec. VI C),
2026-12-15.

The noiseless tree run from S8 (analysis/noiseless_n50/nl_rn_0088_n1e-08_t80000_states_r1600.npz) returns every
~19 950 time units, and at the end of every residence the 137 cluster divides into 125 + 12 elements
(scripts/paper123_run88_noiseless_returns.py). The 132 cluster also divides into 127 + 5 during each cycle, so the five member sets are taken from the first record in
the search interval (3374 to 5365) at which the groups are exactly (131, 127, 125, 12, 5); their
centroids are computed in the S8 state (record 1600 of analysis/switching_check/rn_0088_n1e-08_t80000_states_z.npy),
and the reduced system (eps_three_cluster.Partition, eps = 0.2, eps K = -0.9) is integrated without noise
(DOP853, rtol --rtol, atol rtol/100, max step 0.05) for --tmax time units. At every upward crossing of x = 0 by the
125 cluster (once per fast oscillation) the 10 coordinates are stored, together with the distance (maximum norm) between
the 12 and the 125 clusters and between the 5 and the 127 clusters. Periodic motion with M fast turns per slow cycle gives section points that repeat after M
crossings; quasiperiodic motion gives points that fill a closed curve.

  python3 scripts/paper123_run88_po.py [--tmax 80000] -> analysis/paper123_run88_po/sections.npz
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition  # noqa: E402
import paper3_aggregates as p3a  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper123_run88_po"
E, K = .2, -4.5


def members():
    """Use the noiseless S8 labels if available, otherwise the archived sets at record 3561."""
    labels = ROOT / "analysis/noiseless_n50/nl_rn_0088_n1e-08_t80000_states_r1600.npz"
    if not labels.is_file():
        saved = json.loads((OUT / "members_s8.json").read_text())
        sets = [np.asarray(group, dtype=int) for group in saved["members"]]
        if list(map(len, sets)) != [125, 12, 127, 5, 131] or not np.array_equal(
                np.sort(np.concatenate(sets)), np.arange(400)):
            raise ValueError("Invalid member sets in members_s8.json")
        return sets
    with np.load(labels) as d:
        g = d["group"]
    for k in range(3374, 5366):
        row = g[k] - g[k].min()
        cnt = np.bincount(row)
        if sorted((int(c) for c in cnt if c >= 2), reverse=True) == [131, 127, 125, 12, 5]:
            return [np.flatnonzero(row == int(np.flatnonzero(cnt == n)[0])) for n in (125, 12, 127, 5, 131)]
    raise RuntimeError("no record with the five groups")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=80000.)
    ap.add_argument("--rtol", type=float, default=1e-11)
    a = ap.parse_args()
    mem = members()
    z = np.load(ROOT / "analysis/switching_check/rn_0088_n1e-08_t80000_states_z.npy", mmap_mode="r")[1600].astype(float)
    n = z.size // 2
    v = np.r_[[z[:n][m].mean() for m in mem], [z[n:][m].mean() for m in mem]]
    part = Partition([len(m) for m in mem])

    def sec(_t, u):
        return u[0]
    sec.direction = 1
    s = solve_ivp(lambda _t, u: part.rhs(u, K, E), (0, a.tmax), v, method="DOP853", rtol=a.rtol, atol=a.rtol / 100,
                  max_step=.05, events=sec)
    te, ye = s.t_events[0], s.y_events[0]
    m = len(mem)
    d12 = np.max(np.abs(np.c_[ye[:, 0] - ye[:, 1], ye[:, m] - ye[:, m + 1]]), axis=1)
    d5 = np.max(np.abs(np.c_[ye[:, 2] - ye[:, 3], ye[:, m + 2] - ye[:, m + 3]]), axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "sections.npz", t=te, y=ye, d12=d12, d5=d5, sizes=np.array([len(m) for m in mem]), v0=v,
                        rtol=a.rtol)
    print("sizes", [len(m) for m in mem], "crossings", len(te), "min d(12,125)", d12.min(), "min d(5,127)", d5.min(), flush=True)


if __name__ == "__main__":
    main()
