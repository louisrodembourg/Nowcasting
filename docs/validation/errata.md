# Errata: what the December 2026 audit changed

The first version of this repository, and Phase 4 of the June 2026 report
(`report/section_phase4_predictions.tex`, left as submitted), claimed that port congestion
forecasts the returns of shipping equities. The claim does not hold. This page lists every
error, its effect and the test that now prevents it.

## Errors in the market study

| Published claim | Problem | Now |
|---|---|---|
| "Strictly out-of-sample" | The last training labels reached up to 21 days into each test block | Purged walk-forward. Purging alone takes the 21-day IC of MATX from 0.111 to 0.041 ([table](original_vs_corrected.md)) |
| "All p < 0.05" (21-day ICs) | Spearman p-value for independent days, applied to returns that share 20 days out of 21 | Circular-shift p-value: 0.34 on the published MATX prediction (instead of 0.0001), 0.84 after the corrections |
| IC of 0.25 on "episode days" (MATX), −0.15 (SBLK) | The episode flag was read 252 trading days too early. The published table counts 185 episode days where the report itself counts 247 | Withdrawn. Regression test in `tests/test_two_regime_model.py` |
| "Physics helps": +37 % on the 10-day IC | Each PINN is fitted on its whole 90-day window, placed around a peak known afterwards. No interval on the difference | Withdrawn as a forecast. Four windows are too few to conclude |
| "Negative control behaves as expected" (SBLK) | Only the 10-day episode IC (−0.15) was quoted. The 21-day one was +0.23 in the same file, and both used the wrong days | Withdrawn |
| "The progression is monotone" (report, last section) | In-sample and out-of-sample ICs were mixed, and the published run gives 0.087, 0.054, 0.095, 0.108, 0.103 (MATX, 10 days) | `five_steps_explanation.py` labels each step |
| "The raw gravity score is never significant" (report) | The published file shows 18 of 24 lags and horizons below 0.05 with the same i.i.d. test | 0 of 24 with the circular-shift test |
| BDRY gains from "an improved regime 1" (report) | Regime 1 is the baseline, same model and same data. Any difference comes from the PINN windows | Tested in `tests/test_two_regime_model.py` |
| PINN ablation (`pinn_vs_baseline.py`) | Scored on 187 days against 937 to 1,231 for the baseline, because an empty column removed the others | Same days, paired interval |

Also changed: features are lagged one day (an AIS day closes after the New York market), the
Sharpe ratio no longer annualises overlapping returns or uses the median of future
predictions, and the event-level pipeline no longer uses the maximum score of an episode on
its first day.

## Errors in the congestion measure

- **"171 waiting vessels on 2 October 2021" was not the backlog.** The clustering keeps every
  AIS transponder, and a whole cluster is labelled *waiting* as soon as one vessel touches the
  anchorage polygon. That Saturday, one such cluster was a crowd of small craft off Huntington
  Beach (dense group at the right of [the old figure](../img/la_port_clusters.png)), most likely
  the spectators of the [Pacific Airshow](https://avweb.com/aviation-news/california-airshow-cancels-sunday-performances-due-to-oil-slick/):
  33 vessels other than cargo ships and tankers were last seen there, against a median of 1 on
  the 91 snapshots of 2021. The daily table shows the same jump: 26 waiting vessels on
  1 October, 119 on the 2nd, 32 on the 3rd.
- **`waiting_vessels` is not comparable after 2022.** The zones it counts hold 24 % of the
  vessels on 31 December 2022 and 95 % the next day: the yearly scores of 2023 and 2024 were
  computed with another selection of zones.
- **The gravity score does not single out 2021.** Its 30-day mean peaks at 175k in October 2021
  and 168k in May 2020. Divided by the number of vessels, May 2020 is higher.
- **Vessel types** follow another coding in the 2017 NOAA files.

The replacement counts cargo ships and tankers stopped inside the anchorage
([`anchorage_count.py`](../../src/clustering/anchorage_count.py)): 4 on 2 October 2019,
41 on 2 October 2021, and between 39 and 41 on the five previous snapshots.

## Not reproducible from this repository

- `outputs/pinn_yearly/la_<year>_time_to_clear.parquet` (the daily PINN density used by the
  two-regime model): the script that wrote these files was not committed.
- `la_gravity_2017_2022.parquet` was assembled from yearly files. Whether the zones of 2017–2022
  come from the calm baseline of 2017, as described, cannot be checked from the outputs.
- SBLK prices came from a live Yahoo Finance download and are not in the cached price file.
