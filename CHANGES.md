# Changes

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
