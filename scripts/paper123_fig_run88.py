#!/usr/bin/env python3
"""Consolidated Chaos manuscript (paper123), 2026-12-09: paper 3, Fig. 5 (run 88) drawn by scripts/plot_paper3_figs.py
fig5() unchanged (it reads its aggregates from analysis/paper3_figs/), except that (i) every Figure.savefig call is
redirected to analysis/paper123_figs/, so paper 3's figures are not touched, and
(ii) the symbol of the internal exponent of the orbit O is written lambda_u instead of lambda_perp (and its label
'slope' is written 'growth rate', since the axis is log10; recheck 04); in panel (b) this label is moved above the dashed
line and the legend left of the vertical end line (recheck 05), because in the
consolidated text lambda_perp is the largest internal Lyapunov exponent along a chaotic trajectory and lambda_u the
positive internal exponent of the unstable cluster U of a saddle orbit (paper123/sec2_methods.tex).

  python3 scripts/paper123_fig_run88.py -> analysis/paper123_figs/fig5_run88.{pdf,png}
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plot_paper3_figs as p3  # noqa: E402

_text = Axes.text


def text(self, x, y, s, *a, **k):
    s = s.replace(r"\lambda_\perp", r"\lambda_u").replace(r"slope $\lambda_u$", r"growth rate $\lambda_u$")
    if s.startswith("growth rate") and abs(y + 7.2) < 1e-9:  # panel (b): move the label clear of the dashed line
        x, y = x - 700, -5.6
    return _text(self, x, y, s, *a, **k)


_legend = Axes.legend


def legend(self, *a, **k):
    if k.get("loc") == "center right" and k.get("fontsize") == 7:  # panel (b): keep the legend left of the end line
        k["loc"], k["bbox_to_anchor"] = "lower right", (0.86, 0.22)
    return _legend(self, *a, **k)


OUT = ROOT / "analysis/paper123_figs"
_save = Figure.savefig


def savefig(self, fname, *a, **k):
    return _save(self, OUT / Path(str(fname)).name, *a, **k)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Axes.text = text
    Axes.legend = legend
    Figure.savefig = savefig
    p3.fig5()


if __name__ == "__main__":
    main()
