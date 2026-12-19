#!/usr/bin/env python3
"""Element moves between the large clusters in the follow runs of the N scan (paper123, Sec. VI), 2026-12-15.

For a follow run (labels every 10 time units at threshold 1e-3), "intact" records are those with exactly three clusters
of at least 0.2 N elements; the three clusters keep identities by the largest overlap with the previous intact record. Every element keeps the identity of the last
large cluster it was in, also while it is in a smaller cluster, and a move is counted when it is next found in another large cluster.
Between consecutive intact records, every element that changed from one of the three clusters to another is a move (as
scripts/paper123_n100_network.py with the size threshold scaled with N). A run counts as switching if it has at least
three moves within the first --tmax time units (default 10 000). For N = 50 and 100 the 20 000-time-unit follow runs
(follow_<i>.npz) are cut to the same length.

  python3 scripts/paper123_nscan_moves.py -> analysis/paper123_figs/nscan_moves.json
"""
from pathlib import Path
import sys
import glob
import json

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper123_paths import ensemble  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def moves(L, big):
    """Moves of elements between the three large clusters. The clusters of the intact records get persistent identities
    (largest overlap with the previous intact record); every element keeps the identity of the last large cluster it
    was in, and a move is counted when it next appears in a different one, also when it was outside the large clusters
    (for instance as a singleton) in between. 2026-12-15: the first version compared only consecutive intact records
    and missed every move that passes through a singleton."""
    prev, n, last = None, 0, {}
    for row in L:
        cnt = np.bincount(row)
        sets = [set(np.flatnonzero(row == c).tolist()) for c in np.flatnonzero(cnt >= big)]
        if len(sets) != 3:
            continue
        if prev is not None:
            order, used = [], set()
            for a in range(3):
                j = max((j for j in range(3) if j not in used), key=lambda j: len(prev[a] & sets[j]))
                order.append(sets[j])
                used.add(j)
            sets = order
        for a, s in enumerate(sets):
            for e in s:
                if e in last and last[e] != a:
                    n += 1
                last[e] = a
        prev = sets
    return n


def single_move_records(L, big):
    """Sensitivity check (2026-12-16, re-review): number of three-cluster records at which exactly one element is found in
    another large cluster than in its last three-cluster record (identities as in moves())."""
    prev, last, cnt = None, {}, 0
    for row in L:
        c = np.bincount(row)
        sets = [set(np.flatnonzero(row == k).tolist()) for k in np.flatnonzero(c >= big)]
        if len(sets) != 3:
            continue
        if prev is not None:
            order, used = [], set()
            for a in range(3):
                j = max((j for j in range(3) if j not in used), key=lambda j: len(prev[a] & sets[j]))
                order.append(sets[j])
                used.add(j)
            sets = order
        mv = 0
        for a, s in enumerate(sets):
            for e in s:
                if e in last and last[e] != a:
                    mv += 1
                last[e] = a
        cnt += mv == 1
        prev = sets
    return cnt


def main(tmax=10000):
    out = {}
    for N in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        d = ROOT / f"analysis/paper123_n{N}_switch"
        files = sorted(glob.glob(str(d / "follow_*_t10000.npz"))) or sorted(
            f for f in glob.glob(str(d / "follow_*.npz")) if Path(f).stem.split("_")[1].isdigit() and len(Path(f).stem.split("_")) == 2)
        big = max(2, int(round(0.2 * N)))
        res = []
        for f in files:
            z = np.load(f)
            m = moves(z["labels_1e3"][: tmax // 10], big)
            res.append(dict(file=Path(f).name, eps=float(z["eps"]), epsK=float(z["eps"] * z["K"]), moves=m,
                            single_move_records=single_move_records(z["labels_1e3"][: tmax // 10], big)))
        cands = json.loads(ensemble(f"sw{N}").read_text())
        ncand = sum(1 for r in cands if sum(1 for a, b in zip(r["checkpoints"][100:-1], r["checkpoints"][101:]) if a != b) >= 3)
        sw = [r for r in res if r["moves"] >= 3]
        frac = len(sw) / len(res) if res else None
        out[N] = dict(candidates=ncand, followed=len(res), switching=len(sw),
                      switching_single_moves=sum(1 for r in res if r["single_move_records"] >= 3), estimated_switching=round(frac * ncand) if res else None,
                      points=sorted({(r["eps"], round(r["epsK"], 3)) for r in sw}), median_moves=float(np.median([r["moves"] for r in sw])) if sw else None)
        print(N, out[N]["candidates"], out[N]["followed"], out[N]["switching"], out[N]["estimated_switching"], out[N]["median_moves"], out[N]["points"][:8], flush=True)
    (ROOT / "analysis/paper123_figs/nscan_moves.json").write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
