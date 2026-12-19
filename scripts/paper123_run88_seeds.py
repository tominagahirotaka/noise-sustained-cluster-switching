#!/usr/bin/env python3
"""Run 88 with independent noise sequences (paper123, Sec. VI C), 2026-12-13.

The fit of Eq. (10) of the manuscript uses one trajectory per noise strength, all with the same noise sequence scaled by
eta (seed 10000 + 88). Here run 88 was repeated from the same starting state (the final state of the 50 000-time-unit
continuation, sw_0088.npz) with four other seeds (20001-20004; initial deviation and noise both from the seed) at
eta = 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 80 000 time units each (scripts/switching_renoise.py --seed, unchanged
otherwise). Residences in (137, 132, 131) are counted with exactly the rule of the manuscript (paper3_aggregates.c3_labels
and c3_res: clusters of >= 20 elements at 1e-3, interruptions of < 50 records bridged, >= 200 records, the first and the
last residence censored), and fitted with paper3_aggregates.ols.

Fits of L = a + b ln(1/eta):
  new_1e-14_1e-8  : completed residences of the 16 new runs, eta = 1e-14 ... 1e-8 (the range of the manuscript);
  new_1e-16_1e-8  : the same with eta = 1e-16;
  all_1e-14_1e-8  : new runs and the original runs (seed 10088);
  runmeans_*      : one point per run (mean of its completed residences), so that the standard error comes from
                    independent runs.

Per-record summaries (sorted sizes of the clusters of >= 20 elements and log10 spread of the 137 cluster) are written to
analysis/paper123_figs/run88_seeds_records.json; when a states file is absent, the residences are recounted from them.

A residence that ends within the bridging length (50 records) of the end of a record is censored as well (its end cannot
be confirmed); this affects four residences of the new runs and none of the original runs.

  python3 scripts/paper123_run88_seeds.py [--from-records] -> analysis/paper123_figs/run88_seeds.json, run88_seeds_records.json
"""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper3_aggregates as p3a  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "analysis/switching_check"
ETAS = [1e-16, 1e-14, 1e-12, 1e-10, 1e-8]
SEEDS = [20001, 20002, 20003, 20004]


def name(eta, seed):
    t = "" if eta == 1e-10 else f"_n{eta:.0e}"
    s = "" if seed is None else f"_s{seed}"
    return SC / f"rn_0088{t}_t80000{s}_states_z.npy"


FROM_RECORDS = "--from-records" in sys.argv


def main():
    rec_file = ROOT / "analysis/paper123_figs/run88_seeds_records.json"
    stored = json.loads(rec_file.read_text()) if rec_file.exists() else {}
    records = {}
    runs = []
    for eta in ETAS:
        for seed in SEEDS + [None]:
            p = name(eta, seed)
            if p.exists() and not FROM_RECORDS:
                big, sp = p3a.c3_labels(p)
            elif p.name in stored:  # recount from the stored per-record summary (sizes >= 20, log10 spread of 137)
                big, sp = [tuple(b) for b in stored[p.name]["big"]], stored[p.name]["spread137"]
            else:
                continue
            records[p.name] = dict(big=[list(b) for b in big], spread137=sp)
            res = p3a.c3_res(big, sp, p3a.BRIDGE_C3, p3a.MIN_REC_C3)
            for r in res:  # 2026-12-13: a residence that ends within the bridging length of the end of the record
                # cannot be confirmed as completed (a short interruption there is not followed by a record); censor it
                if r["end"] > p3a.DT * (len(big) - p3a.BRIDGE_C3):
                    r["right_censored"] = True
            done = [r for r in res if not (r["left_censored"] or r["right_censored"])]
            runs.append(dict(eta=eta, seed=seed if seed else 10088, file=p.name, residences=res,
                             completed=[r["L"] for r in done],
                             spread137_start=[r["spread137_start_log10"] for r in done]))
            print(f"{eta:.0e}", seed, [r["L"] for r in done], flush=True)

    def fit(sel, lo, hi, means=False):
        x, y = [], []
        for r in runs:
            if sel(r) and lo <= r["eta"] <= hi and r["completed"]:
                if means:
                    x.append(np.log(1 / r["eta"]))
                    y.append(float(np.mean(r["completed"])))
                else:
                    x += [np.log(1 / r["eta"])] * len(r["completed"])
                    y += r["completed"]
        f = p3a.ols(x, y)
        f.pop("residuals", None)
        f["eta_range"] = [lo, hi]
        return f

    new = lambda r: r["seed"] != 10088  # noqa: E731
    every = lambda r: True  # noqa: E731
    fits = {"new_1e-14_1e-8": fit(new, 1e-14, 1e-8), "new_1e-16_1e-8": fit(new, 1e-16, 1e-8),
            "all_1e-14_1e-8": fit(every, 1e-14, 1e-8), "all_1e-16_1e-8": fit(every, 1e-16, 1e-8),
            "runmeans_new_1e-14_1e-8": fit(new, 1e-14, 1e-8, True), "runmeans_new_1e-16_1e-8": fit(new, 1e-16, 1e-8, True)}
    per_eta = {}
    for eta in ETAS:
        L = [x for r in runs if r["eta"] == eta and new(r) for x in r["completed"]]
        per_eta[f"{eta:.0e}"] = dict(n=len(L), mean=float(np.mean(L)) if L else None,
                                     sd=float(np.std(L, ddof=1)) if len(L) > 1 else None,
                                     min=min(L) if L else None, max=max(L) if L else None)
    lam_u = 1.045e-3
    for f in fits.values():
        if f.get("slope"):
            f["inverse_slope_over_lambda_u"] = 1 / f["slope"] / lam_u
            f["inverse_slope_range_1se"] = [1 / (f["slope"] + f["slope_se"]), 1 / (f["slope"] - f["slope_se"])]
    out = dict(lambda_u=lam_u, runs=runs, fits=fits, per_eta_new=per_eta)
    (ROOT / "analysis/paper123_figs").mkdir(parents=True, exist_ok=True)
    (ROOT / "analysis/paper123_figs/run88_seeds.json").write_text(json.dumps(out, indent=1))
    rec_file.write_text(json.dumps(records))
    for k, f in fits.items():
        print(k, {q: (round(v, 6) if isinstance(v, float) else v) for q, v in f.items()
                  if q in ("n", "slope", "slope_se", "intercept", "r2", "inverse_slope_over_lambda_u")})
    print(json.dumps(per_eta, indent=1))


if __name__ == "__main__":
    main()
