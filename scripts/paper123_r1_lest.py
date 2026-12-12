#!/usr/bin/env python3
"""Consolidated Chaos manuscript (paper123), 2026-12-09: correction R1 of the Astra review (AstraComment 01).

Noiseless N = 50 residences in the tree representation (analysis/noiseless_n50/nl_<run>_t5000.npz), selected exactly as
claim1b of scripts/paper3_aggregates.py (configurations of clusters of >= 10 elements at every 10 time units, residences
of >= 200 time units; consecutive residences with exactly one departing element and L >= 1500; type A, B, C from the
sizes; lambda_u of the type from claim1a lambda_nodes in analysis/paper3_figs/aggregates.json).

The spread array of the tree runs holds, at index j, log10 distances at time 10 (j + 1). claim1b used index t0 // 10,
i.e. the record at t_m = t0 + 10 (its comment "first record at or after a0" is wrong), and compared the remaining time
from t_m with the full residence length L = t1 - t0. Here:
  L_est    = (t_m - t0) + [ln 1e-3 - ln d(t_m)] / lambda_u,  t_m = t0 + 10   (main result, author 2026-12-09)
  L_t0     = [ln 1e-3 - ln d(t0)] / lambda_u                                  (sensitivity: the record at t0)
  L_old    = [ln 1e-3 - ln d(t_m)] / lambda_u                                 (paper 3 as published; check only)
The departing element is identified from the next configuration, so this is a conditional estimate of the duration of
selected residences, not a prediction of which element leaves or when.

  python3 scripts/paper123_r1_lest.py -> analysis/paper123_figs/r1_lest.json
"""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LN10 = np.log(10)


def main():
    lam = json.loads((ROOT / "analysis/paper3_figs/aggregates.json").read_text())["claim1a_growth"]["lambda_nodes"]
    out, allrows = {}, []
    for idx in (379, 386, 393, 394, 397):
        d = np.load(ROOT / f"analysis/noiseless_n50/nl_{idx:04d}_t5000.npz")
        g, sp, eK = d["group"], d["spread"].astype(float), round(float(d["eps"] * d["K"]), 3)
        st = []
        for t in range(9, len(g), 10):
            L = g[t]
            st.append((t + 1, frozenset(frozenset(np.nonzero(L == x)[0].tolist()) for x in np.unique(L)
                                        if np.sum(L == x) >= 10)))
        res, k = [], 0
        while k < len(st):
            j = k
            while j + 1 < len(st) and st[j + 1][1] == st[k][1]:
                j += 1
            if st[j][0] - st[k][0] >= 200:
                res.append((st[k][0], st[j][0], st[k][1]))
            k = j + 1
        rows = []
        for (a0, a1, A), (_, _, B) in zip(res[:-1], res[1:]):
            ha = {i: c for c in A for i in c}
            out_ = sorted(set(ha) - {i for c in B for i in c})
            if len(out_) != 1 or a1 - a0 < 1500:
                continue
            e = out_[0]
            U = sorted(ha[e])
            jm, j0 = a0 // 10, a0 // 10 - 1          # records at t0 + 10 and at t0
            assert 10 * (jm + 1) == a0 + 10 and 10 * (j0 + 1) == a0
            sizes = tuple(sorted(map(len, A), reverse=True))
            typ = {(17, 17, 16): "A", (17, 16, 16): "B", (16, 16, 16): "C"}.get(sizes)
            lu = lam.get(f"{eK}_{typ}", {}).get("lambda_u") if typ else None
            row = dict(run=idx, eK=eK, start=int(a0), end=int(a1), L=int(a1 - a0), type=typ, leaver=int(e),
                       log10_d_tm=float(sp[jm, e]), log10_d_t0=float(sp[j0, e]),
                       leaver_max_tm=bool(sp[jm, e] >= np.nanmax(sp[jm, U])),
                       leaver_max_t0=bool(sp[j0, e] >= np.nanmax(sp[j0, U])), lambda_u=lu)
            if lu:
                row["L_old"] = float(LN10 * (-3 - sp[jm, e]) / lu)
                row["L_est"] = 10 + row["L_old"]
                row["L_t0"] = float(LN10 * (-3 - sp[j0, e]) / lu)
                for kname in ("L_old", "L_est", "L_t0"):
                    row["err_" + kname] = row[kname] / row["L"] - 1
            rows.append(row)
            allrows.append(row)
        out[str(idx)] = dict(eK=eK, residences=rows)
    typed = [r for r in allrows if r["lambda_u"]]
    long_ = [r for r in typed if r["L"] > 1e4]
    summ = dict(n_selected=len(allrows), n_typed=len(typed),
                n_leaver_max_tm=sum(r["leaver_max_tm"] for r in allrows),
                n_leaver_max_t0=sum(r["leaver_max_t0"] for r in allrows),
                n_typed_and_max_tm=sum(r["leaver_max_tm"] for r in typed))
    for kname in ("L_old", "L_est", "L_t0"):
        e = np.array([r["err_" + kname] for r in typed]) * 100
        el = np.array([r["err_" + kname] for r in long_]) * 100
        summ[kname] = dict(min_pct=float(e.min()), max_pct=float(e.max()), max_abs_pct_L_gt_1e4=float(abs(el).max()),
                           n_L_gt_1e4=len(long_))
    summ["longest"] = max(typed, key=lambda r: r["L"])["L"]
    summ["log10_d_tm_of_longest"] = max(typed, key=lambda r: r["L"])["log10_d_tm"]
    (ROOT / "analysis/paper123_figs").mkdir(parents=True, exist_ok=True)
    (ROOT / "analysis/paper123_figs/r1_lest.json").write_text(json.dumps(dict(summary=summ, runs=out), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
