#!/usr/bin/env python3
"""What do the N = 100 runs with changing cluster counts do? (paper123, Sec. VI), 2026-12-15.

In the noisy ensemble at N = 100 (analysis/eps_cluster_ensemble/runs_sw100.json: eta = 1e-10 from the start, 40 000
time units, cluster counts every 200 time units), 65 runs changed their count at least three times in the second half.

  rerun   : these runs are repeated with the same simulator and seeds, now saving the final state (the noise stream of
            fhn_replay_noise.c is seeded from the initial state, so the runs are reproduced); the checkpoint counts are
            compared with the original ones. -> analysis/paper123_n100_switch/rerun.json
  follow i: run i of rerun.json is continued from its final state as in scripts/switching_renoise.py (RK4, h = 0.005,
            Gaussian noise of sd 1e-10 on all coordinates every 10 time units, generator seed 20000 + i) for
            --tmax time units; every 10 time units the cluster labels at thresholds 1e-4 and 1e-3 and the largest
            within-cluster range are recorded. -> analysis/paper123_n100_switch/follow_<i>.npz

  python3 scripts/paper123_n100_switch.py rerun [--tag sw50]   (--tag sw50: the N = 50 ensemble, -> analysis/paper123_n50_switch/)
  python3 scripts/paper123_n100_switch.py follow 0 [--tmax 20000]
"""
from pathlib import Path
import argparse
import json
import queue
import sys
import threading

import numpy as np
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eps_cluster_ensemble as ens  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper123_paths import ensemble  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper123_n100_switch"
TAG = "sw100"  # 2026-12-15: --tag sw50 uses runs_sw50.json and analysis/paper123_n50_switch/
B, G = .7, .5


SAMPLE = 0  # 2026-12-15: --sample n keeps a random subset of n candidates (generator seed 0), for the N scan


def candidates():
    d = json.loads(ensemble(TAG).read_text())
    out = []
    for r in d:
        cp = r["checkpoints"][100:]
        if sum(1 for a, b in zip(cp[:-1], cp[1:]) if a != b) >= 3:
            out.append(r)
    if SAMPLE and len(out) > SAMPLE:
        keep = sorted(np.random.default_rng(0).choice(len(out), SAMPLE, replace=False))
        out = [out[k] for k in keep]
    return out


def rerun(slots, host="local"):
    cand = candidates()
    noisy = cand[0].get("model", "").startswith("cubic_noise")  # 2026-12-15: noiseless ensembles (model "cubic") too
    ens.N, ens.SRC, ens.NOISE_SD, ens.CHECKPOINT_EVERY, ens.VIA_SLOTRUN = (cand[0]["N"],
                                                                          "fhn_replay_noise.c" if noisy else "fhn_replay.c",
                                                                          1e-10, 40000, host != "local")
    tasks = [(r["family"], r["eps"], r["K"], r["seed"], r["h"], r["steps"]) for r in cand]
    ens.setup_host(host, sorted({t[1] for t in tasks}))
    todo, done = queue.Queue(), queue.Queue()
    for item in enumerate(tasks):
        todo.put(item)
    th = threading.Thread(target=ens.serve, args=(host, slots, todo, done, "4G", True), daemon=True)
    th.start()
    res = {}
    while len(res) < len(tasks):
        i, r = done.get()
        if isinstance(r, Exception):
            raise r
        res[i] = r
    rows = [res[i] for i in range(len(tasks))]
    same = [rows[i]["checkpoints"] == cand[i]["checkpoints"] for i in range(len(rows))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rerun.json").write_text(json.dumps(rows))
    print(len(rows), "runs; checkpoint counts reproduced:", sum(same))


def labels(z, n, th):
    d = np.maximum(abs(z[:n, None] - z[None, :n]), abs(z[n:, None] - z[None, n:]))
    return connected_components(d < th, directed=False)[1]


def follow(i, tmax, noise=1e-10):
    r = json.loads((OUT / "rerun.json").read_text())[i]
    e, K = r["eps"], r["K"]
    z = np.asarray(r["final_state"], float)
    n = z.size // 2
    rng = np.random.default_rng(20000 + i)

    def f(v):
        x, y = v[:n], v[n:]
        return np.r_[(x - x ** 3 / 3 - y) / e + K * (x.mean() - x), e * (x + B - G * y)]

    h = .005
    nrec = int(tmax) // 10
    l4 = np.zeros((nrec, n), np.int16)
    l3 = np.zeros((nrec, n), np.int16)
    spr = np.zeros(nrec)
    for k in range(nrec):
        for _ in range(2000):
            k1 = f(z)
            k2 = f(z + h / 2 * k1)
            k3 = f(z + h / 2 * k2)
            k4 = f(z + h * k3)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        l4[k], l3[k] = labels(z, n, 1e-4), labels(z, n, 1e-3)
        spr[k] = max(max(np.ptp(z[:n][l4[k] == c]), np.ptp(z[n:][l4[k] == c])) for c in np.unique(l4[k]))
        if noise > 0:
            z = z + rng.normal(0, noise, z.size)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = ("" if noise == 1e-10 else f"_n{noise:.0e}") + ("" if tmax == 20000 else f"_t{int(tmax)}")
    np.savez_compressed(OUT / f"follow_{i}{suffix}.npz", labels_1e4=l4, labels_1e3=l3, spread=spr, final=z, eps=e, K=K,
                        seed=r["seed"], sizes0=np.asarray(r["sizes"]))
    print(i, e, round(e * K, 3), r["seed"], "done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rerun", "follow"])
    ap.add_argument("index", nargs="?", type=int)
    ap.add_argument("--tmax", type=float, default=20000.)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--tag", default="sw100")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--host", default="local", help="host for rerun (2026-12-15)")
    ap.add_argument("--noise", type=float, default=1e-10, help="sd of the repeated noise (0: none); other values add _n<noise> to the name (2026-12-15)")
    a = ap.parse_args()
    global TAG, OUT, SAMPLE
    TAG = a.tag
    SAMPLE = a.sample
    if TAG.startswith("nz0_"):
        OUT = ROOT / f"analysis/paper123_{TAG}_switch"
    elif TAG != "sw100":
        OUT = ROOT / f"analysis/paper123_n{TAG[2:]}_switch"
    if a.mode == "rerun":
        rerun(a.slots, a.host)
    else:
        follow(a.index, a.tmax, a.noise)


if __name__ == "__main__":
    main()
