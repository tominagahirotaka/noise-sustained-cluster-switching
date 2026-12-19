#!/usr/bin/env python3
"""Run 88 (paper123, Sec. VII C), 2026-12-13: distance of the cluster centroids from the candidate saddle orbit O over a
whole cycle -- residence, departure and return -- for each of the 11 fitted residences (eta = 1e-14 ... 1e-8).

O and the distance are as in scripts/paper123_run88_orbit_distance.py (code copied unchanged): centroids of the
137, 132 and 131 clusters with members fixed at the start of the residence, unweighted Euclidean distance of the
6-dimensional vector from O, minimized over the phase of O. Here every 5th record (50 time units) from the start of the
residence to the start of the next residence of the same run (or to the end of the record) is evaluated.
at_end and at_next_start evaluate the specified records separately from this coarse grid.
The last recorded state is not a new residence onset. A missing next residence has null fields.
Stored states only; no full-system integration.

  python3 scripts/paper123_run88_orbit_track.py -> analysis/paper123_figs/run88_orbit_track.json
"""
from pathlib import Path
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

data = Path("analysis")
states = data / "switching_check"
sizes = (137, 132, 131)
weights = np.array(sizes) / 400

def members(z):
    xy = z.reshape(2, 400).T
    distance = np.max(np.abs(xy[:, None] - xy), axis=2)
    _, label = connected_components(distance < 1e-3, directed=False)
    groups = [np.flatnonzero(label == k) for k in np.unique(label)]
    by_size = {len(g): g for g in groups if len(g) >= 20}
    return [by_size[n] for n in sizes]

def centroids(z, groups):
    return np.concatenate([z.reshape(2, 400)[:, g].mean(axis=1)[:, None]
                           for g in groups], axis=1).ravel()

def rhs(t, z):
    x, y = z[:3], z[3:]
    return np.r_[(x - x**3/3 - y)/0.2 - 4.5*(weights @ x - x),
                 0.2*(x + 0.7 - 0.5*y)]

def crossing(t, z):
    return z[0]

crossing.direction = 1
opts = dict(method="DOP853", rtol=5e-13, atol=1e-14)
# Row 300 of rn_0088_states_z.npy equals row 300 of rn_0088_t80000_states_z.npy (the name in the switching data archive
# v1.0.0; all 800 coordinates checked 2026-12-13); either file can be used.
src = states / "rn_0088_states_z.npy"
if not src.exists():
    src = states / "rn_0088_t80000_states_z.npy"
z0 = np.load(src, mmap_mode="r")[300]
run = solve_ivp(rhs, (0, 320), centroids(z0, members(z0)), events=crossing,
                max_step=0.09, **opts)
period = np.diff(run.t_events[0])[-1]
start = run.y_events[0][-2]
orbit = solve_ivp(rhs, (0, period), start, dense_output=True,
                  max_step=0.03, **opts).sol
grid = np.linspace(0, period, 32768, endpoint=False)
nearest = cKDTree(orbit(grid).T)
step = grid[1]

def distance_to_orbit(center):
    _, k = nearest.query(center)
    def squared(delta):
        return np.sum((orbit((grid[k] + delta) % period) - center)**2)
    fit = minimize_scalar(squared, method="bounded", bounds=(-3*step, 3*step),
                          options={"xatol": 1e-13})
    return np.sqrt(fit.fun)


with (data / "paper3_figs/aggregates.json").open() as stream:
    runs = json.load(stream)["claim3"]["per_eta"]
out = dict(period=float(period), step_records=5, residences=[])
for key, setting in sorted(runs.items()):
    if setting["eta"] > 1e-8:
        continue
    suffix = "" if setting["eta"] == 1e-10 else "_n" + key
    z = np.load(states / f"rn_0088{suffix}_t80000_states_z.npy", mmap_mode="r")
    allres = sorted(setting["primary"], key=lambda r: r["start"])
    for n, r in enumerate(allres):
        if r["left_censored"] or r["right_censored"]:
            continue
        i, j = r["start"] // 10 - 1, r["end"] // 10 - 1
        following = allres[n + 1] if n + 1 < len(allres) else None
        nxt = following["start"] // 10 - 1 if following is not None else len(z) - 1
        groups = members(z[i])
        at_end = float(distance_to_orbit(centroids(z[j], groups))) if j < len(z) else None
        at_next_start = same_members = None
        if following is not None:
            at_next_start = float(distance_to_orbit(centroids(z[nxt], groups)))
            same_members = all(np.array_equal(a, b) for a, b in zip(groups, members(z[nxt])))
        idx = list(range(i, nxt + 1, 5))
        t = [10 * (k + 1) for k in idx]
        ds = [float(distance_to_orbit(centroids(z[k], groups))) for k in idx]
        ds_arr, t_arr = np.array(ds), np.array(t)
        mid = (t_arr >= r["start"] + .25 * (r["end"] - r["start"])) & (t_arr <= r["start"] + .75 * (r["end"] - r["start"]))
        gap = t_arr > r["end"]
        rec = dict(eta=setting["eta"], start=r["start"], end=r["end"], next_start=following["start"] if following else None,
                   next_right_censored=following["right_censored"] if following else None,
                   same_members_at_next_start=same_members,
                   median_mid=float(np.median(ds_arr[mid])), min_residence=float(ds_arr[t_arr <= r["end"]].min()),
                   at_end=at_end,
                   max_after_end=float(ds_arr[gap].max()) if gap.any() else None,
                   t_first_above_1e_3=int(t_arr[np.argmax(ds_arr > 1e-3)]) if (ds_arr > 1e-3).any() else None,
                   at_next_start=at_next_start, t=t, d=ds)
        print(key, r["start"], r["end"], rec["next_start"], "mid", f"{rec['median_mid']:.2e}", "end", at_end,
              "max after", rec["max_after_end"], "first>1e-3", rec["t_first_above_1e_3"], "next", at_next_start)
        out["residences"].append(rec)
(data / "paper123_figs").mkdir(parents=True, exist_ok=True)
(data / "paper123_figs/run88_orbit_track.json").write_text(json.dumps(out))
