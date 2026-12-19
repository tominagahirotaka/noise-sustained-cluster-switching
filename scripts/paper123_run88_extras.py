#!/usr/bin/env python3
"""Small outputs of run 88 for the data release (paper123, 2026-12-19).

1. Per-seed slopes: for each of the four other seeds (20001-20004, each reused at eta = 1e-14 ... 1e-8), the slope of the
   mean completed residence time against ln(1/eta); their mean and standard error across the seeds
   (from analysis/paper123_figs/run88_seeds.json) -> analysis/paper123_figs/run88_seed_slopes.json.
2. The five member sets of the noiseless motion from S8 (scripts/paper123_run88_po.py, members(): record 3561 of the noiseless
   continuation, t = 35 620) and their centroids in S8, from which the five-group reduced system is started
   -> analysis/paper123_run88_po/members_s8.json.

  python3 scripts/paper123_run88_extras.py
"""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]


def slopes():
    d = json.loads((ROOT / "analysis/paper123_figs/run88_seeds.json").read_text())
    by = {}
    for r in d["runs"]:
        if r["seed"] is None or r["seed"] < 20001 or not 1e-14 <= r["eta"] <= 1e-8 or not r["completed"]:
            continue
        L = [c if isinstance(c, (int, float)) else c["L"] for c in r["completed"]]
        by.setdefault(r["seed"], []).append((float(np.log(1 / r["eta"])), float(np.mean(L))))
    out = {}
    for s, v in sorted(by.items()):
        x, y = np.array(v).T
        out[str(s)] = dict(points=v, slope=float(np.polyfit(x, y, 1)[0]))
    b = np.array([o["slope"] for o in out.values()])
    res = dict(seeds=out, mean_slope=float(b.mean()), se_across_seeds=float(b.std(ddof=1) / np.sqrt(len(b))),
               lambda_u=d["lambda_u"], inverse_mean_over_lambda_u=float(1 / b.mean() / d["lambda_u"]))
    (ROOT / "analysis/paper123_figs/run88_seed_slopes.json").write_text(json.dumps(res, indent=1))
    print({k: round(v["slope"], 2) for k, v in out.items()}, round(res["mean_slope"], 2), round(res["se_across_seeds"], 2))


def members():
    if not (ROOT / "analysis/switching_check/rn_0088_n1e-08_t80000_states_z.npy").exists():
        print("member sets: source records not present; analysis/paper123_run88_po/members_s8.json is used as stored")
        return
    import paper123_run88_po as po
    mem = po.members()
    z = np.load(ROOT / "analysis/switching_check/rn_0088_n1e-08_t80000_states_z.npy", mmap_mode="r")[1600].astype(float)
    n = z.size // 2
    out = dict(note="five member sets (element indices from 0) identified at record 3561 (t = 35 620) of the noiseless "
                    "continuation from S8; centroids of x and y in S8 (row 1600 of rn_0088_n1e-08_t80000_states_z.npy, "
                    "t = 16 010)",
               sizes=[len(m) for m in mem], members=[m.tolist() for m in mem],
               centroids_x=[float(z[:n][m].mean()) for m in mem], centroids_y=[float(z[n:][m].mean()) for m in mem])
    (ROOT / "analysis/paper123_run88_po/members_s8.json").write_text(json.dumps(out, indent=1))
    print(out["sizes"])


if __name__ == "__main__":
    slopes()
    members()
