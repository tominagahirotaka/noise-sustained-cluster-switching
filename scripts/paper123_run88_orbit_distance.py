#!/usr/bin/env python3
"""Run 88: distance of the cluster centroids from the candidate saddle orbit O during the fitted residences
(paper123, Sec. VI C). 2026-12-13. Code from the Astra fresh review (paper123/AstraComment/2026-12-12_fresh_review_ja.md,
appendix), run unchanged except that the printed values are also written to analysis/paper123_figs/run88_orbit_distance.json.

O: periodic orbit of the reduced system (sizes 137, 132, 131; eps = 0.2, K = -4.5) reconstructed from the centroids of
row 300 of analysis/switching_check/rn_0088_states_z.npy. For each of the 11 completed residences with
1e-14 <= eta <= 1e-8 (aggregates.json claim3), members fixed at the start; 21 equally spaced times in the middle half;
Euclidean distance of the 6-dimensional centroid vector from O, minimized over the phase of O.
Stored data only, no full-system integration.

  python3 scripts/paper123_run88_orbit_distance.py  (run from ExcitableOscillation/)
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
out = dict(period=float(period), closure=float(np.max(np.abs(orbit(period) - orbit(0)))), residences=[])
print("period, closure", out["period"], out["closure"])
for key, setting in sorted(runs.items()):
    if setting["eta"] > 1e-8:
        continue
    suffix = "" if setting["eta"] == 1e-10 else "_n" + key
    z = np.load(states / f"rn_0088{suffix}_t80000_states_z.npy", mmap_mode="r")
    for r in setting["primary"]:
        if r["left_censored"] or r["right_censored"]:
            continue
        i, j = r["start"]//10 - 1, r["end"]//10 - 1
        groups = members(z[i])
        indices = np.rint(i + (j-i)*np.linspace(0.25, 0.75, 21)).astype(int)
        ds = [distance_to_orbit(centroids(z[k], groups)) for k in indices]
        print(key, r["start"], np.min(ds), np.median(ds), np.max(ds))
        out["residences"].append(dict(eta=setting["eta"], start=r["start"], end=r["end"], min=float(np.min(ds)),
                                      median=float(np.median(ds)), max=float(np.max(ds))))
(data / "paper123_figs").mkdir(parents=True, exist_ok=True)
(data / "paper123_figs/run88_orbit_distance.json").write_text(json.dumps(out, indent=1))
