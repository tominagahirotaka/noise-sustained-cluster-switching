#!/usr/bin/env python3
"""Consolidated Chaos manuscript (paper123), 2026-12-09: paper 3, Fig. 3 (time scale of departure) with correction R1.
scripts/plot_paper3_figs.py fig3() is used unchanged except that (i) the claim1b residences it reads from
analysis/paper3_figs/aggregates.json are replaced, in memory only, by those of analysis/paper123_figs/r1_lest.json
(scripts/paper123_r1_lest.py), with L_est = (t_m - t0) + [ln 1e-3 - ln d(t_m)]/lambda_u, t_m = t0 + 10, in place of the
published estimate; (ii) the symbol L_pred is written L_est, and the label 'slope lambda_u' of panel (a) 'growth rate lambda_u'
(the axis is log10; recheck 04); (iii) every Figure.savefig call is redirected to
analysis/paper123_figs/. Panel (a) is unchanged. Paper 3's files are not touched.

  python3 scripts/paper123_fig_departure.py -> analysis/paper123_figs/fig3_departure_time.{pdf,png}
"""
from pathlib import Path
import json
import sys
import types

import matplotlib
matplotlib.use("Agg")
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plot_paper3_figs as p3  # noqa: E402

OUT = ROOT / "analysis/paper123_figs"
R1 = json.loads((OUT / "r1_lest.json").read_text())


def loads(s, *a, **k):
    ag = json.loads(s, *a, **k)
    if "claim1b_noiseless" in ag:
        runs = {}
        for key, run in R1["runs"].items():
            rows = []
            for r in run["residences"]:
                q = dict(r)
                if "L_est" in r:
                    q["L_pred_node_to_1e-3"] = r["L_est"]
                    q["rel_err_node_to_1e-3"] = r["err_L_est"]
                rows.append(q)
            runs[key] = dict(eK=run["eK"], residences=rows)
        ag["claim1b_noiseless"] = dict(ag["claim1b_noiseless"], runs=runs)
    return ag


_save, _xl, _yl, _tx = Figure.savefig, Axes.set_xlabel, Axes.set_ylabel, Axes.text


def fix(s):
    return s.replace(r"L_{\mathrm{pred}}", r"L_{\mathrm{est}}").replace("predicted", "estimated")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p3.json = types.SimpleNamespace(loads=loads, dumps=json.dumps)
    Figure.savefig = lambda self, fname, *a, **k: _save(self, OUT / Path(str(fname)).name, *a, **k)
    Axes.set_xlabel = lambda self, s, *a, **k: _xl(self, fix(s), *a, **k)
    Axes.set_ylabel = lambda self, s, *a, **k: _yl(self, fix(s), *a, **k)
    Axes.text = lambda self, x, y, s, *a, **k: _tx(self, x, y, s.replace(r"slope $\lambda_u$", r"growth rate $\lambda_u$"), *a, **k)
    p3.fig3()


if __name__ == "__main__":
    main()
