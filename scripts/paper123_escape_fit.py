#!/usr/bin/env python3
"""Fits of the escape times of scripts/paper123_escape.py (paper123, Sec. VI C), 2026-12-13.

For each partition, the fixed-phase escape time (t_section at thresholds 1e-4 and 1e-3; 2026-12-14, see
paper123_escape.py) T = a + b ln(1/eta) is fitted by ordinary least squares to all runs with
1e-14 <= eta <= 1e-8 (and, separately, including 1e-6), and 1/b is compared with the internal exponent lambda_u of the
unstable cluster from the reduced system. Runs without an escape within --tmax are listed.

  python3 scripts/paper123_escape_fit.py -> analysis/paper123_escape/escape_fits.json
"""
from pathlib import Path
import glob
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper3_aggregates as p3a  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper123_escape"


def main():
    runs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(OUT / "esc_*.json")))]
    parts = {}
    for r in runs:
        parts.setdefault(tuple(r["sizes"]), []).append(r)
    res = []
    for p, rs in parts.items():
        lam = max(rs[0]["lambda_internal"])
        row = dict(sizes=list(p), lambda_u=lam, n_runs=len(rs), period=rs[0]["period"],
                   no_escape=[(r["eta"], r["seed"]) for r in rs if r["t_escape"] is None],
                   other_cluster_first=[(r["eta"], r["seed"]) for r in rs
                                        if r["first_cluster_over_threshold"] not in (None, r["unstable"])],
                   t_escape={f"{e:.0e}": sorted(r["t_escape"] for r in rs if r["eta"] == e and r["t_escape"])
                             for e in sorted({r["eta"] for r in rs}, reverse=True)})
        for th in ("1e-04", "1e-03"):
            for lo, hi, key in ((1e-14, 1e-8, f"fit_1e-14_1e-8_th{th}"), (1e-14, 1e-6, f"fit_1e-14_1e-6_th{th}")):
                sel = [r for r in rs if lo * .99 <= r["eta"] <= hi * 1.01 and th in r.get("t_section", {})]
                if len({r["eta"] for r in sel}) < 3:
                    continue
                f = p3a.ols([np.log(1 / r["eta"]) for r in sel], [r["t_section"][th] for r in sel])
                f.pop("residuals", None)
                f["inverse_slope_over_lambda_u"] = 1 / f["slope"] / lam
                row[key] = f
        # growth rate of the fixed-phase spread, from section points between 1e3 eta and 1e-4 (runs eta <= 1e-8)
        g = []
        for r in rs:
            if r["eta"] > 1.01e-8:
                continue
            sec = np.array(r["section"])
            m = (sec[:, 1] > np.log10(r["eta"]) + 3) & (sec[:, 1] < -4)
            if m.sum() >= 4:
                g.append(np.polyfit(sec[m, 0], sec[m, 1] * np.log(10), 1)[0])
        if g:
            row["section_growth"] = dict(n=len(g), median=float(np.median(g)), min=float(min(g)), max=float(max(g)),
                                         median_over_lambda_u=float(np.median(g) / lam))
        row["t_section_1e-03"] = {f"{e:.0e}": sorted(round(r["t_section"]["1e-03"], 1) for r in rs
                                                     if r["eta"] == e and "1e-03" in r.get("t_section", {}))
                                  for e in sorted({r["eta"] for r in rs}, reverse=True)}
        res.append(row)
        f = row.get("fit_1e-14_1e-8_th1e-03", {})
        print(p, "lambda_u", round(lam, 5), "n", len(rs), "b", round(f.get("slope", np.nan), 1), "+-",
              round(f.get("slope_se", np.nan), 1), "1/b/lam", round(f.get("inverse_slope_over_lambda_u", np.nan), 4),
              "R2", round(f.get("r2", np.nan), 4), "growth/lam", round(row.get("section_growth", {}).get("median_over_lambda_u", np.nan), 4),
              "th1e-4 1/b/lam", round(row.get("fit_1e-14_1e-8_th1e-04", {}).get("inverse_slope_over_lambda_u", np.nan), 4), "noesc", len(row["no_escape"]), "other", len(row["other_cluster_first"]))
    res.sort(key=lambda r: r["lambda_u"])
    (OUT / "escape_fits.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
