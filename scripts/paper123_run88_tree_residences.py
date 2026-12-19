#!/usr/bin/env python3
"""Residences of run 88 in the weak-noise runs of the tree representation (paper123, Sec. VII C), 2026-12-13.

The double-precision runs of run 88 cannot resolve eta <= 1e-16 (the increments are at the rounding level of the
coordinates). The weak-noise runs of the tree representation (scripts/noiseless_n50.py, from S8: files
analysis/noiseless_n50/nl_rn_0088_n1e-08_t80000_states_r1600_e<eta>_s<seed>.npz, 300 000 time units, group labels at
1e-3 every 10 time units) resolve them. Here the residences in (137, 132, 131) are counted with the rule of the
manuscript (clusters of >= 20 elements, interruptions of < 50 records bridged, >= 200 records, residences containing the
first record or ending within 50 records of the end censored), using the stored group labels (paper3_aggregates.c3_res).
Only protocol B (h = 0.005, kicks every 10 time units) is used; the runs start from S8, so the first residence is the
transient and is censored.

Fits: all completed residences above several lower limits of eta, and the medians per eta for eta >= 1e-16.

Recount from the archived size records:
  python3 scripts/paper123_run88_tree_residences.py --from-sizes

With the complete group arrays, omit --from-sizes to rebuild the size records as well.
"""
from pathlib import Path
import glob
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper3_aggregates as p3a  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NL = ROOT / "analysis/noiseless_n50"


SIZES = ROOT / "analysis/paper123_figs/run88_tree_sizes.json"


def records():
    """Per run: the sizes of the clusters of at least p3a.BIG elements at every record (2026-12-19: written to
    run88_tree_sizes.json, from which the residences can be recounted without the group arrays; --from-sizes)."""
    if "--from-sizes" in sys.argv:
        for r in json.loads(SIZES.read_text())["runs"]:
            yield r["file"], r["eta"], r["seed"], [tuple(b) for b in r["sizes"]]
        return
    out = []
    for f in sorted(glob.glob(str(NL / "nl_rn_0088_n1e-08_t80000_states_r1600_e*_s*.npz"))):
        d = np.load(f)
        if int(d["kick_every"]) != 10 or abs(float(d["h"]) - .005) > 1e-12:
            continue
        big = []
        for row in d["group"]:
            cnt = np.bincount(row - row.min())
            big.append(tuple(sorted((int(c) for c in cnt if c >= p3a.BIG), reverse=True)))
        out.append(dict(file=Path(f).name, eta=float(d["eta"]), seed=int(d["seed"]), records=len(big),
                        record_interval=p3a.DT, sizes=big))
        yield Path(f).name, float(d["eta"]), int(d["seed"]), big
    if not out:
        sys.exit("No matching group arrays. Use --from-sizes with the archived size records.")
    if SIZES.exists():
        lengths = {r["file"]: len(r["sizes"]) for r in out}
        missing = [r["file"] for r in json.loads(SIZES.read_text())["runs"]
                   if lengths.get(r["file"], -1) < len(r["sizes"])]
        if missing:
            sys.exit(f"Refusing to replace {SIZES.name}: {len(missing)} missing or shorter runs. "
                     "Use --from-sizes to recount the archived records.")
    SIZES.parent.mkdir(parents=True, exist_ok=True)
    SIZES.write_text(json.dumps(dict(note="sizes of the clusters of at least %d elements at threshold 1e-3, every %g "
                                          "time units; record k is at time %g (k + 1)" % (p3a.BIG, p3a.DT, p3a.DT),
                                     runs=out)))


def main():
    runs = []
    for fname, eta, seed, big in records():
        res = p3a.c3_res(big, [None] * len(big), p3a.BRIDGE_C3, p3a.MIN_REC_C3)
        for r in res:
            if r["end"] > p3a.DT * (len(big) - p3a.BRIDGE_C3):
                r["right_censored"] = True
        done = [r["L"] for r in res if not (r["left_censored"] or r["right_censored"])]
        runs.append(dict(file=fname, eta=eta, seed=seed, comparison="_x" in fname, completed=done,
                         residences=[{k: v for k, v in r.items() if k != "spread137_start_log10"} for r in res]))
        print(f"{eta:.3g}", seed, done, flush=True)
    # 2026-12-19: the protocol-comparison runs of seed 1 (_xhost, _xlong, _xsame at eta = 1e-18 and 1e-20) are listed but
    # left out of the per-eta summaries and the fits
    main_runs = [r for r in runs if not r["comparison"]]
    per = {}
    for r in main_runs:
        per.setdefault(f"{r['eta']:.3g}", []).extend(r["completed"])
    summ = {k: dict(n=len(v), median=float(np.median(v)) if v else None, min=min(v) if v else None,
                    max=max(v) if v else None) for k, v in sorted(per.items(), key=lambda kv: -float(kv[0]))}
    x = [np.log(1 / r["eta"]) for r in main_runs for _ in r["completed"]]
    y = [L for r in main_runs for L in r["completed"]]
    fits = {}
    for lo in (1e-14, 1e-16, 1e-18, 1e-20):
        sel = [(a, b) for a, b, r in zip(x, y, [r for r in main_runs for _ in r["completed"]]) if r["eta"] >= lo]
        f = p3a.ols([s[0] for s in sel], [s[1] for s in sel])
        f.pop("residuals", None)
        fits[f"eta_ge_{lo:g}"] = f
    # the residences are bimodal at eta <= 1e-16 (noise-set ones and ones of the length of the noiseless segment, about
    # 6900); the medians per eta summarize the noise-set part
    me = [(np.log(1 / float(k)), v["median"]) for k, v in summ.items() if float(k) >= 1e-16 and v["n"]]
    fm = p3a.ols([m[0] for m in me], [m[1] for m in me])
    fm.pop("residuals", None)
    fits["medians_eta_ge_1e-16"] = fm
    out = dict(runs=runs, per_eta=summ, fits=fits, lambda_u=1.045e-3)
    (ROOT / "analysis/paper123_figs").mkdir(parents=True, exist_ok=True)
    (ROOT / "analysis/paper123_figs/run88_tree_residences.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))
    for k, f in fits.items():
        print(k, {q: (round(v, 5) if isinstance(v, float) else v) for q, v in f.items() if q in ("n", "slope", "slope_se", "r2")})


if __name__ == "__main__":
    main()
