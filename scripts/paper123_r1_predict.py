#!/usr/bin/env python3
"""Noiseless N = 50 residences (paper123, Sec. VI B), 2026-12-13: a prediction of the departing element and of the
residence length that uses only the records up to t_p = t0 + 210, without the next configuration.

The 42 selected residences and their types are those of scripts/paper123_r1_lest.py (analysis/paper123_figs/
r1_lest.json; selection by the departing element identified afterwards, as before). For each of them:
  candidates : the members of the clusters of >= 10 elements at t0 (group labels of the tree run);
  rule       : among the candidates whose log10 deviation (median distance to the other members of their group, along
               the tree) increased between t_m = t0 + 10 and t_p = t0 + 210, the one with the largest deviation at t_p;
               t0 + 210 lies within the minimum length (200) that defines a residence plus the first record;
  L_pred     : (t_p - t0) + [ln 1e-3 - ln d(t_p)] / lambda_u of the type, for the predicted element.
Reported: how often the predicted element is the one that leaves, and the relative errors L_pred / L - 1 for the
typed residences (with the predicted element, whether or not it is the one that leaves).

  python3 scripts/paper123_r1_predict.py -> analysis/paper123_figs/r1_predict.json
"""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LN10 = np.log(10)
TP = 210


def main():
    src = json.loads((ROOT / "analysis/paper123_figs/r1_lest.json").read_text())["runs"]
    rows = []
    for idx, v in src.items():
        d = np.load(ROOT / f"analysis/noiseless_n50/nl_{int(idx):04d}_t5000.npz")
        g, sp = d["group"], d["spread"].astype(float)
        for r in v["residences"]:
            a0 = r["start"]
            jm, jp = a0 // 10, a0 // 10 + TP // 10 - 1
            assert 10 * (jm + 1) == a0 + 10 and 10 * (jp + 1) == a0 + TP
            lab = g[a0 - 1]  # group labels every time unit; index t - 1
            cand = np.array([i for i in range(len(lab)) if np.sum(lab == lab[i]) >= 10])
            grow = cand[sp[jp, cand] > sp[jm, cand]]
            pred = int(grow[np.nanargmax(sp[jp, grow])])
            row = dict(run=int(idx), start=a0, L=r["L"], type=r["type"], leaver=r["leaver"], predicted=pred,
                       hit=pred == r["leaver"], log10_d_tp=float(sp[jp, pred]), lambda_u=r["lambda_u"])
            if r["lambda_u"]:
                row["L_pred"] = float(TP + LN10 * (-3 - sp[jp, pred]) / r["lambda_u"])
                row["err"] = row["L_pred"] / r["L"] - 1
            rows.append(row)
    typed = [r for r in rows if r["lambda_u"]]
    e = np.array([r["err"] for r in typed]) * 100
    eh = np.array([r["err"] for r in typed if r["hit"]]) * 100
    summ = dict(n=len(rows), hits=sum(r["hit"] for r in rows), n_typed=len(typed),
                hits_typed=sum(r["hit"] for r in typed), err_min_pct=float(e.min()), err_max_pct=float(e.max()),
                err_hits_min_pct=float(eh.min()), err_hits_max_pct=float(eh.max()),
                misses=[dict(run=r["run"], start=r["start"], type=r["type"], err_pct=round(100 * r.get("err", np.nan), 2))
                        for r in rows if not r["hit"]],
                max_abs_pct_L_gt_1e4=float(max(abs(r["err"]) for r in typed if r["L"] > 1e4) * 100))
    out = ROOT / "analysis/paper123_figs/r1_predict.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summ, residences=rows), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
