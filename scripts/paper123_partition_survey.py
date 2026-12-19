#!/usr/bin/env python3
"""Three-cluster partitions of N = 400 near the partition of run 88 (paper123, Sec. VI C), 2026-12-13.

Which partitions (a, b, c), a + b + c = 400, at eps = 0.2, eps K = -0.9, have a periodic orbit of the reduced system with
exactly one internally unstable cluster and stable collective directions (a saddle like the candidate orbit O of
run 88)? Starting from O (137, 132, 131; reconstructed as in scripts/paper123_run88_orbit_distance.py from row 300 of
the stored run), the orbit is continued by moving one element between clusters at a time (breadth-first), each
partition within |n_a - 133| <= --width, with eps_three_cluster.Partition.shoot (tolerance 1e-11) and .audit.

  python3 scripts/paper123_partition_survey.py [--width 14] -> analysis/paper123_escape/partition_survey.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper123_escape"
E, Q = .2, -.9
K = Q / E
TOL = 1e-11


def start_orbit():
    sc = ROOT / "analysis/switching_check"
    src = sc / "rn_0088_states_z.npy"
    if not src.exists():
        src = sc / "rn_0088_t80000_states_z.npy"
    z = np.load(src, mmap_mode="r")[300]
    xy = z.reshape(2, 400).T
    lab = connected_components(np.max(abs(xy[:, None] - xy), axis=2) < 1e-3, directed=False)[1]
    g = {int(np.sum(lab == k)): np.flatnonzero(lab == k) for k in np.unique(lab)}
    c = np.r_[[z[:400][g[n]].mean() for n in (137, 132, 131)], [z[400:][g[n]].mean() for n in (137, 132, 131)]]
    part = Partition([137, 132, 131])

    def sec(t, v):
        return v[0]
    sec.direction = 1
    s = solve_ivp(lambda t, v: part.rhs(v, K, E), (0, 300), c, method="DOP853", rtol=1e-12, atol=1e-14, events=sec)
    te, ye = s.t_events[0], s.y_events[0]
    return np.r_[ye[-2], te[-1] - te[-2]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=14)
    a = ap.parse_args()
    w0 = Partition([137, 132, 131]).shoot(start_orbit(), K, E, TOL)
    assert w0 is not None
    done, queue, rows = {(137, 132, 131): w0}, [(137, 132, 131)], []
    while queue:
        s = queue.pop(0)
        w = done[s]
        r = Partition(list(s)).audit(w, K, E, TOL)
        im = np.array(r["internal_max"])
        lam = np.log(im) / r["period"]
        unstable = [i for i in range(3) if im[i] > 1]
        r.update(lambda_internal=lam.tolist(), n_unstable=len(unstable), saddle=bool(r["valid"] and len(unstable) == 1
                                                                                     and r["collective_max"] < 1),
                 w=w.tolist())
        rows.append(r)
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                t = list(s)
                t[i] -= 1
                t[j] += 1
                t = tuple(t)
                if t in done or max(abs(v - 133) for v in t) > a.width:
                    continue
                wn = Partition(list(t)).shoot(w, K, E, TOL)
                if wn is not None:
                    done[t] = wn
                    queue.append(t)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "partition_survey.json").write_text(json.dumps(rows))
    sad = sorted((r for r in rows if r["saddle"]), key=lambda r: max(r["lambda_internal"]))
    print(len(rows), "partitions;", len(sad), "saddles with one internally unstable cluster")
    for r in sad[:: max(1, len(sad) // 25)]:
        print(r["sizes"], "lambda_u", round(max(r["lambda_internal"]), 6), "unstable size",
              r["sizes"][int(np.argmax(r["lambda_internal"]))], "coll", round(r["collective_max"], 4))


if __name__ == "__main__":
    main()
