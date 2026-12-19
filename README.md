# Code for "Noise-Sustained Slow Switching between Clusters in Globally Coupled Excitable Elements with Repulsive Interactions"

**Version 1.2.0 (2026-12).** Adds, for the manuscript "Cluster states of globally coupled excitable elements with repulsive interactions: Multistability, chaotic and quasiperiodic cluster motion, and noise-sustained switching": switching against the number of elements (Sec. VI C, Table VI, Sec. S5 E), run 88 without noise as a five-group reduced system (Sec. VII B, Sec. S6 B) and further analyses of run 88 with noise (Sec. VII C, Secs. S5 F-H); see `CHANGES.md` and the section "Version 1.2.0" at the end of this file. Equation (9), Figs. 9-10 and Sec. VI C of the earlier versions are Eq. (10), Figs. 10 and 12 and Secs. VII B-C of the manuscript as submitted in 2026-12.

**Consolidated manuscript data (v1.1.0):** [Zenodo](https://doi.org/10.5281/zenodo.25138526).
The record includes the original `paper3-data-v1.0.0.zip` inputs and the additional results in
`noise-sustained-cluster-switching-data-v1.1.0-additions.zip`. Extract the original archive alongside the code, then
extract the additions into a separate directory to inspect its `reference_outputs/paper123/` files.

**Version 1.1.0 (2026-12, prepared for the consolidated manuscript "Cluster states of globally coupled excitable elements
with repulsive interactions: Multistability, chaotic cluster motion, and noise-sustained switching").** Adds the scripts
of its Sec. VI (`scripts/paper123_*.py`) and corrects the noiseless residence-time estimate of v1.0.0; see `CHANGES.md`
and the section "Version 1.1.0" at the end of this file. Version 1.0.0 (code and data, DOI 10.5281/zenodo.24297764)
remains available unchanged.

**Correction to v1.0.0 (noiseless residence times at N = 50, Fig. 3b,c of the earlier manuscript).** The deviation of the
departing element was measured 10 model time units after the start of each selected residence, but the estimated
remaining time was compared with the full observed residence time, omitting the 10 elapsed units. Including this elapsed
time changes the relative error range for the 40 classified residences from [-5.0%, +3.6%] to [-4.5%, +3.8%]
(`scripts/paper123_r1_lest.py`). The stored simulation trajectories and the independently computed Floquet exponents are
unchanged. `scripts/paper3_aggregates.py` is kept as in v1.0.0, so that the earlier figure can still be reproduced.

Author: Hirotaka Tominaga. The code is distributed under the MIT License.
The associated data archive is version 1.0.0, DOI: https://doi.org/10.5281/zenodo.24297764 (the DOI resolves after publication).

This repository contains the scripts from which the figures, tables and the numbers quoted in the paper and its
supplementary material can be regenerated from stored numerical outputs (Stage A), and the scripts that produced those
outputs (Stage B). The stored outputs are archived separately on Zenodo under the same version
number. Code: MIT License (`LICENSE`); data: CC BY 4.0.

## Getting the data

Download and extract the Zenodo archive `paper3-data-v1.0.0.zip` and copy its `analysis/` directory into the
root of this repository, so that the scripts find their inputs under `analysis/`. The archive also contains
`reference_outputs/`, the figure files and JSON outputs used in the paper, for comparison with the regenerated files.

```
pip install -r requirements.txt
cp -r <path to the Zenodo archive>/analysis .
```

Paths below are relative to the repository root.

## Two levels of reproduction

**Stage A: regeneration from stored outputs (no numerical integration).** The figures, Tables I-III and the numbers
quoted in the text are recomputed from the files under `analysis/`. This takes about five minutes. It was checked on
2026-10-31 by placing this code and the Zenodo data in a new empty directory: all figure PNGs were reproduced pixel for
pixel, and `aggregates.json` and `pathB_summary.json` were reproduced exactly apart from the time stamp, the command
line and the run time (compared with `reference_outputs/` of the data archive). Checked again on 2026-11-03, after the PDF versions of the
figures were set to 600 dpi, with the same result (also with Python 3.13.13 and NumPy 2.4.6).

A further check on 2026-11-17 reproduced the numerical aggregates (excluding run metadata) and five of seven PNGs pixel for pixel. Two PNGs (Figs. 1 and 3) differed in image dimensions and layout; the values in the regenerated aggregates agreed.

**Stage B: recomputation from starting states.** The scripts that produced the stored outputs are included, with the
starting states, random seeds, integration method and run lengths (Sec. II and Supplementary Material, Secs. S1 and
S6, and the docstrings of the scripts). Stage B has not been verified from this repository. Long runs of the noisy
full system and of the tree representation are sensitive to rounding: runs repeated on another computer gave the same
groups and classifications but different trailing digits of the stored deviations (Supplementary Material, Sec. S1).
Stage B reproductions are therefore expected to recover the classifications, counts and rates of the paper, rather
than bitwise identical records.

## Stage A: commands

```
python scripts/paper3_aggregates.py        # residences, growth rates, predictions, fits, D-cycle lengths
                                           #   -> analysis/paper3_figs/aggregates.json (about 5 min)
python scripts/paper3_pathB_summary.py     # Supplementary Sec. S3 -> analysis/switching_check/rerun_states/pathB_summary.json
python scripts/plot_paper3_figs.py         # Figs. 1-6 and S1 -> analysis/paper3_figs/fig*.{pdf,png}
```

`plot_paper3_figs.py` reads `aggregates.json`, so run `paper3_aggregates.py` first. The collective multipliers in Table I (`node_collective.json`) come from `python scripts/paper3_node_collective.py`,
which integrates one period of the variational equation from the stored node orbits (a few seconds). The figure files are named after
the working numbers of the figures: `fig1_switching_394` (Fig. 1), `fig2_network` (Fig. 2), `fig3_departure_time`
(Fig. 3), `fig4_partitions` (Fig. 4), `fig5_run88` (Fig. 5), `fig7_selection` (Fig. 6), `figS1_noiseless88` (Fig. S1).

| Item | Inputs (under `analysis/`) | Produced by (Stage B) |
|---|---|---|
| Fig. 1 | `itinerancy_n50/trace_0394.npz`, `heteroclinic_n50/ejections_0394.json` | `itinerancy_n50.py trace`, `ejections_n50.py` |
| Fig. 2 | none (schematic) | |
| Fig. 3, Sec. III C | `itinerancy_n50/trace_*.npz`, `noiseless_n50/nl_03*_t5000.npz`, `noiseless_n50/residences.json`, `heteroclinic_n50/node_*.json` | `itinerancy_n50.py`, `noiseless_n50.py`, `noiseless_switches.py`, `heteroclinic_n50.py` |
| Fig. 4, Sec. IV | `heteroclinic_n50/balanced_partitions.json`, `equal_partition.json`, `n50_grid.json`, `switching_check/renoise_summary.json` | `balanced_partitions_n.py`, `paper3_equal_partition.py`, `renoise_summary.py` |
| Table I, Sec. III B | `heteroclinic_n50/node_*.json`, `node_collective.json`, `n50_web_analysis.json`, `ejections_*.json` | `heteroclinic_n50.py`, `paper3_node_collective.py`, `n50_web_analysis.py`, `ejections_n50.py` |
| Fig. 5, Table II, Sec. V | `switching_check/rn_0088_*t80000_states_z.npy`, `return_rate_0088_O.json`, `switch_path_0088.json`, `noise_scaling_0088.json` | `switching_renoise.py --states`, `return_rate.py`, `switch_path_check.py`, `noise_scaling_check.py` |
| Sec. V D, Fig. S1 | `noiseless_n50/stageB_classify.json`, `cycles_rn_0088_*.json`, `longdouble_*.json`, `stageA.json` | `noiseless_n50.py`, `stageB_classify.py`, `noiseless_cycles.py`, `longdouble_check.py`, `stageA_compare.py` |
| Fig. 6, Table III, Sec. VI, Tables S7, S8 | `noiseless_n50/stageB_classify*.json`, `stageC_classify_*.json`, `stageB_cycle_detail_mid2.json`, `period_vs_eta.json`, `xhost_*.json` | `noiseless_n50.py --eta --seed`, `stageB_classify.py`, `stageB_cycle_detail.py`, `period_vs_eta.py`, `xhost_compare.py` |
| Sec. III D, S2, S3 | `switching_check/rerun_states/*`, `heteroclinic_n50/firstdep/*` | `rerun_periodmin.py`, `rerun_moves.py`, `pathB_firing_offsets.py`, `first_departure_n50.py`, `first_departure_analysis.py` |
| Sec. II C, S1 | `noiseless_n50/stageA.json`, `test_noise_kick.json`, `longdouble_*.json`, `xhost_*.json`, `paper3_figs/check394_double.json` | `stageA_compare.py`, `test_noise_kick.py`, `longdouble_check.py`, `xhost_compare.py`, `paper3_check394_double.py` |
| Table S9 (origin) | `switching_check/selected.json`, `sw_*.json` | `eps_cluster_ensemble.py`, `switching_check.py select`, `switching_check.py run` |

## Examples and their origin

| Run | Role | N | eps | eps K | Seed of the ensemble run |
|---|---|---|---|---|---|
| 379, 386 | Sec. III | 50 | 0.25 | -0.9 | 5025, 5040 |
| 393, 394 | Sec. III, Figs. 1, 3 | 50 | 0.25 | -1.0 | 5042, 5048 |
| 397 | Sec. III | 50 | 0.25 | -1.2 | 5025 |
| 358, 363, 364, 365, 367 | Sec. III D, S2 | 50 | 0.25 | -0.8 | 5001, 5016, 5020, 5022, 5025 |
| 396, 398 | Sec. III D, S3 | 50 | 0.25 | -1.2 | 5016, 5042 |
| 88 | Secs. V, VI | 400 | 0.2 | -0.9 | 5002 |

The run numbers are positions in the list of 418 runs selected from the ensemble (`analysis/switching_check/selected.json`,
largest N first), and the numbers in file names refer to them.

- Ensemble (the full records are not archived): N in {50, 100, 200, 400, 1000}, eps in {0.2, ..., 0.4}, eps K in
  {-0.4, ..., -1.0, -1.2}, seeds 5001-5050; initial state from NumPy `default_rng(seed)` (PCG64), x_i ~ U(-2.5, 2.5),
  then y_i ~ U(-2, 2); fourth-order Runge-Kutta, step 0.005, to t = 4e4, by `src/fhn_replay.c`. `selected.json` holds
  the seed, partition and final state of every selected run.
- Continuation (`switching_check.py run`): 5e4 time units from the final state after deviations of sd 1e-6 (PCG64 with
  seed equal to the run number), no repeated noise.
- Runs with noise (`switching_renoise.py`): from the final state of the continuation, deviations of sd 1e-6, then every
  10 time units Gaussian increments of sd eta, from `default_rng(10000 + run number)`. The noise sequences for different
  eta are the same up to the factor eta. `itinerancy_n50.py trace` repeats these runs and stores the full state every
  time unit.
- Tree runs (`noiseless_n50.py`): N = 50 from t = 5000 of the trace at eta = 1e-10; run 88 from S8 (record 1600 of
  `rn_0088_n1e-08_t80000_states_z.npy`) or S6 (record 1300 of `rn_0088_n1e-06_t80000_states_z.npy`); weak noise from
  `default_rng(seed)` with seeds 1-8.

## Software

- Regeneration (Stage A) on 2026-10-31: Python 3.12.15, NumPy 2.5.4, SciPy 1.17.1, matplotlib 3.11.2, Pillow 13.0.0,
  Numba 0.68.0 (`requirements.txt`).
- Original computations: Python 3.12.14 or 3.12.15, NumPy 2.5.4 and Numba 0.68.0 on all computers; SciPy 1.18.1 for the
  Stage B weak-noise runs on one computer and 1.17.1 otherwise (SciPy is used only to group elements into clusters).
- The Stage B weak-noise runs used an earlier version of `noiseless_n50.py` (SHA-256 beginning 487bd0af) that differed
  from the included version (ae6aceb7) in the format of the output file names; the earlier file is not kept.
- The original computations were distributed over several Linux machines; some file names carry the short name of the
  machine (`horse`, `boar`). `eps_cluster_ensemble.py` is the public version of the paper-2 repository: its default
  `--hosts` is `local:4` and its remote directory name is generic; with `--hosts local:N` it does not use ssh.
- Docstrings and comments refer to the author's working notes (for example `docs/RESULTS_NOTES.md`) and to file names
  of the original project; these notes are not part of this repository.

## Outputs that are not archived

The tree runs of run 88 without noise and with weak noise (`analysis/noiseless_n50/nl_rn_0088_*.npz`, about 43 MB
each, 2.7 GB in all) are not archived, except the 11 shorter ones used in the checks of Supplementary Sec. S1; their classifications and cycle data are (`stageB_classify*.json`, `stageC_classify_*.json`), and
the list of the omitted files is `left_out_stage_B.tsv` in the data archive. They can be recomputed in Stage B, or are
available from the author on request.

## Version 1.1.0: scripts of the consolidated manuscript

Run Stage A first (or copy `reference_outputs/aggregates.json` of the data archive to `analysis/paper3_figs/`), then

```
python scripts/paper123_r1_lest.py                # Eq. (9), Fig. 9(b,c) -> analysis/paper123_figs/r1_lest.json
python scripts/paper123_fig_departure.py          # Fig. 9 -> analysis/paper123_figs/fig3_departure_time.{pdf,png}
python scripts/paper123_fig_run88.py              # Fig. 10 -> analysis/paper123_figs/fig5_run88.{pdf,png}
python scripts/paper123_run88_orbit_distance.py   # Sec. VI C -> analysis/paper123_figs/run88_orbit_distance.json (minutes)
```

The inputs are those of v1.0.0: `analysis/noiseless_n50/nl_03*_t5000.npz` (the noiseless runs restart from row 5000 of
`itinerancy_n50/trace_*.npz`, the state at t = 5001), `analysis/switching_check/rn_0088_*t80000_states_z.npy` (row k is the
state at t = 10(k+1) before the kick; S8 is row 1600 of the run at eta = 1e-8, t = 16010, and S6 row 1300 of the run at
eta = 1e-6, t = 13010) and `analysis/paper3_figs/aggregates.json`. The orbit O is reconstructed from row 300 of
`rn_0088_t80000_states_z.npy`. The outputs of the consolidated manuscript are in `reference_outputs/paper123/` of the data
archive, version 1.1.0; `r1_lest.json` and `run88_orbit_distance.json` were regenerated byte for byte from the v1.0.0
inputs in an independent check.

## Version 1.2.0

```
python scripts/switching_renoise.py --index 88 --tmax 80000 --noise 1e-14 --states --seed 20001   # one of the 20 runs
python scripts/paper123_run88_seeds.py && python scripts/paper123_run88_extras.py
python scripts/paper123_run88_tree_residences.py --from-sizes
python scripts/paper123_nscan_moves.py   # Table VI from the follow runs in analysis/paper123_n<N>_switch/
python scripts/paper123_run88_po_offset.py && python scripts/paper123_run88_po_lyap.py
python scripts/paper123_run88_rotation_check.py   # long; 10^6 time units at two steps
python -B scripts/paper123_source_order.py   # Fig. 9: order of source clusters
```

The states files of the independent runs (about 1 GB) and the group arrays of the tree runs are not deposited; the per-record summaries are.
