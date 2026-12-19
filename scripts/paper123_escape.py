#!/usr/bin/env python3
"""Noise-driven escape from three-cluster saddles of other partitions (paper123, Sec. VI C), 2026-12-13.

Is the inverse slope of the logarithmic law (run 88: L = a + b ln(1/eta), 1/b close to the internal exponent lambda_u of
the 137-element cluster) specific to run 88? For a partition (n1, n2, n3) of N = 400 at eps = 0.2, eps K = -0.9 with
exactly one internally unstable cluster (analysis/paper123_escape/partition_survey.json, from
scripts/paper123_partition_survey.py), the elements are put exactly on the periodic orbit of the reduced system (all
members of a cluster identical) and the full system is integrated with the noise of scripts/switching_renoise.py (RK4,
h = 0.005, Gaussian noise of sd eta on all 2N coordinates every 10 time units). Every 10 time units the spread of each
cluster (largest range of x or y over its members) is recorded. The escape time is the first record at which the spread
of the unstable cluster exceeds 1e-3; the run continues 500 time units after that (or to --tmax). Expected:
T_esc = (1/lambda_u) ln(1/eta) + const.
2026-12-14: the spread oscillates by orders of magnitude within a period, and the records every 10 time units see the
same phase only every 41 records (period about 24.1), so t_escape from the records is quantized. The spread of the
unstable cluster is therefore also recorded at a fixed phase, at each upward crossing of zero by the mean x of the
unstable cluster ("section", log10 of the spread), and the first crossing times above 1e-4 and 1e-3 are "t_section".

  python3 scripts/paper123_escape.py --sizes 137 132 131 --eta 1e-10 --seed 1 [--tmax 60000]
      -> analysis/paper123_escape/esc_<n1>_<n2>_<n3>_e<eta>_s<seed>.json
"""
from pathlib import Path
import argparse
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper123_escape"
B, G = .7, .5
E, Q = .2, -.9
K = Q / E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs=3, required=True)
    ap.add_argument("--eta", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tmax", type=int, default=60000)
    a = ap.parse_args()
    sizes = list(a.sizes)
    rows = json.loads((OUT / "partition_survey.json").read_text())
    r = [x for x in rows if x["sizes"] == sizes][0]
    w = np.array(r["w"])
    lam = np.array(r["lambda_internal"])
    iu = int(np.argmax(lam))
    n = sum(sizes)
    lab = np.repeat(np.arange(3), sizes)
    z = np.r_[w[:3][lab], w[3:6][lab]]
    rng = np.random.default_rng(a.seed)

    def f(v):
        x, y = v[:n], v[n:]
        return np.r_[(x - x ** 3 / 3 - y) / E + K * (x.mean() - x), E * (x + B - G * y)]

    def rk(v, h):
        k1 = f(v)
        k2 = f(v + h / 2 * k1)
        k3 = f(v + h / 2 * k2)
        k4 = f(v + h * k3)
        return v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    h = .005
    spreads, t_esc, first = [], None, None
    members = lab == iu
    xm_prev, sec = float(z[:n][members].mean()), []  # (time, spread of the unstable cluster) at each upward crossing
    t_sec = {}
    for u in range(a.tmax):
        for k in range(200):
            z = rk(z, h)
            xm = float(z[:n][members].mean())
            if xm_prev < 0 <= xm:
                t = u + (k + 1) * h - h * xm / (xm - xm_prev)
                spu = float(max(np.ptp(z[:n][members]), np.ptp(z[n:][members])))
                sec.append((t, spu))
                for th in (1e-4, 1e-3):
                    if th not in t_sec and spu > th:
                        t_sec[th] = t
            xm_prev = xm
        if (u + 1) % 10 == 0:
            sp = [float(max(np.ptp(z[:n][lab == c]), np.ptp(z[n:][lab == c]))) for c in range(3)]
            spreads.append(sp)
            if first is None and max(sp) > 1e-3:
                first = int(np.argmax(sp))
            if t_esc is None and sp[iu] > 1e-3:
                t_esc = u + 1
            if t_esc is not None and 1e-3 in t_sec and u + 1 >= max(t_esc, t_sec[1e-3]) + 500:
                break
            z = z + rng.normal(0, a.eta, z.size)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"esc_{sizes[0]}_{sizes[1]}_{sizes[2]}_e{a.eta:.0e}_s{a.seed}"
    (OUT / f"{tag}.json").write_text(json.dumps(dict(
        sizes=sizes, eta=a.eta, seed=a.seed, tmax=a.tmax, lambda_internal=lam.tolist(), unstable=iu,
        period=r["period"], collective_max=r["collective_max"], t_escape=t_esc, first_cluster_over_threshold=first,
        t_section={f"{k:.0e}": v for k, v in t_sec.items()},
        section=[[round(t, 3), round(float(np.log10(max(v, 1e-300))), 4)] for t, v in sec],
        spreads_every10=np.log10(np.maximum(np.array(spreads), 1e-300)).round(3).tolist())))
    print(tag, "t_escape", t_esc, "first", first, "unstable", iu, flush=True)


if __name__ == "__main__":
    main()
