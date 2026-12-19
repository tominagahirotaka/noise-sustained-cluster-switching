# Changes

## 1.2.0 (2026-12)

- `scripts/switching_renoise.py`: new option `--seed` (default 10000 + index as before; with `--seed s` the names get `_s<s>`). The four seeds 20001-20004 are reused at every eta, so runs are independent between seeds and paired across eta.
- Added `paper123_run88_seeds.py` (residences and fits of the runs with seeds 20001-20004), `paper123_run88_extras.py` (per-seed slopes -> `run88_seed_slopes.json`; the five member sets of S8 -> `paper123_run88_po/members_s8.json`), `paper123_r1_predict.py`, `paper123_run88_orbit_track.py` (distance of the centroids from O over whole cycles; the distance at the next onset is evaluated at the onset record, 2026-12-19), `paper123_run88_tree_residences.py` (residences of the weak-noise tree runs; `--from-sizes` recounts them from `run88_tree_sizes.json` without the group arrays), `paper123_partition_survey.py`, `paper123_escape.py`, `paper123_escape_fit.py`.
- Added the N scan: `paper123_n100_switch.py` (rerun and follow candidates, `--tag sw<N>`), `paper123_nscan_moves.py` (moves between the three large clusters and the stricter single-move count; Table VI), `paper123_n100_det.py` (noiseless continuations), `src/fhn_replay_noise.c` (noise every 2000 steps) and the version of `eps_cluster_ensemble.py` that wrote the ensembles (`--noise-sd 1e-10 --checkpoint-every 40000`; default host list `local:4`).
- Added the five-group system of run 88: `paper123_run88_po.py` (member sets), `paper123_run88_po_offset.py` (offset form), `paper123_run88_po_lyap.py` (QR spectrum), and the separate fixed-step checks `paper123_variational_check.py` and `paper123_run88_rotation_check.py` (10^6 time units; `paper123_variational_check.py --case s8`).
- Added `paper123_source_order.py` and `paper123_source_order_run379.py`: order of the source clusters of successive departures in runs 379, 386, 393 and 394 (Fig. 9), with firing times and labels both taken from `trace_*.npz` (66 of 66 pairs by firing times; 64 of 65 changes of source by instantaneous labels). They replace the count of `n50_web_analysis.json`, which combined labels of `rn_*.npz` with firing times of separately integrated traces.


## 1.1.0 (2026-12)

- Added `scripts/paper123_r1_lest.py`: estimate L_est = (t_m - t0) + [ln 1e-3 - ln d(t_m)] / lambda_u of the 40 selected
  noiseless residences, including the 10 time units elapsed before the first record t_m = t0 + 10, with the sensitivity
  case t_m = t0 -> `analysis/paper123_figs/r1_lest.json` (consolidated manuscript, Eq. (9) and Fig. 9(b,c)).
- Added `scripts/paper123_fig_departure.py` (Fig. 9: Fig. 3 of v1.0.0 with L_est and the label "growth rate") and
  `scripts/paper123_fig_run88.py` (Fig. 10: Fig. 5 of v1.0.0 with lambda_u and relocated labels). Both call
  `plot_paper3_figs.py` unchanged.
- Added `scripts/paper123_run88_orbit_distance.py`: distance of the cluster centroids of run 88 from the candidate saddle
  orbit O during the 11 fitted residences -> `analysis/paper123_figs/run88_orbit_distance.json` (Sec. VI C).
- Correction of the noiseless residence-time comparison of v1.0.0 (see README).
- Files of v1.0.0 are unchanged.
