# Maritime Nowcasting: from ship tracking data to freight markets

[![tests](https://github.com/louisrodembourg/Nowcasting/actions/workflows/tests.yml/badge.svg)](https://github.com/louisrodembourg/Nowcasting/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11+-blue)

**Can raw vessel positions tell us how congested a port is, and does that say anything about shipping stocks?**

Short answer: yes for the port, no for the stocks. This academic project (March–June 2026)
builds the full pipeline, from **AIS data** (the transponder signal every large ship
broadcasts) to walk-forward market models. A later audit of its own market results overturned
them, and the code that did it is part of the repository.

<img src="docs/img/presentation.webp" alt="30-second presentation: the 2021 queue of cargo ships off Los Angeles, the first market result, the test on pure noise and the corrected answer" width="960">

<sub>The project in 30 seconds. Ship positions are real AIS data; every figure is in [docs/validation](docs/validation/results.md) or in the figure below.</sub>

![Cargo ships and tankers in the port of Los Angeles / Long Beach on 2 October 2019 and 2 October 2021, and the count at anchor in 2021](docs/img/la_anchorage.png)

## Key results

- **The 2021 backlog is measured from raw positions.** Cargo ships and tankers stopped at the
  Los Angeles / Long Beach anchorage: 4 on 2 October 2019, **41 on 2 October 2021**, up from 17
  in early January 2021.
- **Congestion does not forecast shipping equities here.** The published 21-day IC of 0.111 on
  Matson (p = 0.0001) becomes **0.039 (p = 0.84)** once features are lagged a day, training labels no longer overlap the
  test period and the p-value accounts for overlapping returns. Of 72 pre-declared tests on five
  stocks, none survives a multiple-testing correction.
- **Why the first answer was wrong, quantified.** On simulated noise with the same length and
  21-day horizon, the textbook p-value finds a "significant" signal **62 % of the time**. The
  replacement used here: 6 %.

## The market question, answered twice

![Information coefficients under the original and the corrected protocol](docs/img/results_ic.png)

The first version used a chronological walk-forward and looked clean. Three things were wrong:

1. **Label leakage.** A 21-day return starting on the last training day ends 21 days into the
   test block. Dropping those labels (*purging*) alone takes the Matson IC from 0.111 to 0.041.
2. **Overlapping returns.** Two consecutive 21-day returns share 20 days. 1,231 test days hold
   about 58 independent observations, not 1,231.
3. **An index bug.** The IC of 0.25 reported on "congestion episodes" was computed on days one
   trading year away from the episodes.

![Share of pure noise declared significant, by p-value and horizon](docs/img/inference_false_positives.png)

The corrected analysis was [written down before it was run](docs/validation/protocol.md). It
also tests simpler and different uses of the signal, and reports all of them:

| Question | Result ([full tables](docs/validation/results.md)) |
|---|---|
| Returns, 5 stocks × 3 horizons, 5 models | 40 of 72 tests below 5 % with the textbook p-value, 5 with the corrected one, 0 after Holm |
| Do AIS features improve on momentum and seasonality? | In 0 of 15 cases |
| Do they improve a volatility forecast? | In 0 of 15 cases (worse in 8) |
| Can congestion itself be forecast 7 to 28 days ahead? | 9 to 10 % lower error than persistence with a mean-reversion model, but the intervals include 0 |

**What this does not say.** The test has little power: with 58 independent observations, a true
correlation of 0.2 would be [detected 39 % of the time](docs/validation/inference.md). A small
effect may exist; these data cannot show it.

Every error found, in the market study and in the congestion measure itself, is listed in the
[errata](docs/validation/errata.md). One example: the most congested day of the first version,
171 "waiting" vessels, was inflated by small craft gathered off Huntington Beach on an air show
weekend.

## Pipeline

| Phase | Method | Why this choice |
|---|---|---|
| **1. Ingestion** | DuckDB/Polars cleaning, kinematic filtering, daily **HDBSCAN** on stationary ships (~2,800 days, 2017–2024) | Separates berthed ships from ships waiting at anchor. Copes with very uneven densities. |
| **2. Disruption score** | KNN graph + **Laplace–Beltrami spectrum** over port zones → daily *gravity score* | Unsupervised summary of where and how long ships wait. |
| **3. Physics** | **Physics-informed neural network** constrained by the LWR traffic-flow law ∂ρ/∂t + ∂(ρv)/∂x = 0 | Fills sparse, noisy AIS coverage consistently with mass conservation. Reconstructs finished episodes: it is fitted on whole windows, so it does not forecast. |
| **4. Markets** | Purged walk-forward Ridge / XGBoost, circular-shift p-values, block-bootstrap intervals, Holm, **SHAP** | Inference that holds for overlapping returns, checked on simulated noise. |

![LA congestion seen from AIS](docs/img/la_congestion_overview.png)

The two pipeline outputs, 2017–2022. The top panel counts every vessel type in the selected zones, so its level is not
the number of cargo ships waiting. 2023 and 2024 were scored with another selection of zones and are not comparable.

![PINN-reconstructed traffic fields](docs/img/la_pinn_fields.png)

The PINN uses a Courant-number rescaling of the PDE residual, optional Fourier features and a
curriculum warm-up of the physics loss.

## Quickstart

```bash
pip install -r requirements.txt     # Python 3.11+; PyTorch uses MPS on Apple Silicon, CUDA or CPU otherwise
pytest                              # leakage, alignment and p-value tests, LWR physics, AIS filtering

# Without any data: false positives of the statistics on simulated noise (about 10 minutes)
python scripts/validate_inference.py
```

Full pipeline (run from the repository root; AIS data is downloaded from public NOAA archives):

```bash
python scripts/run_phase1.py --location la --start 2019-01-01 --end 2019-12-31        # ① AIS + HDBSCAN + features
python src/clustering/anchorage_count.py --location la --start 2018-01-01 --end 2024-10-31   # ① ships at anchor
python src/manifold/manifold_pipeline.py --both --location la \
    --baseline-start 2017-01-01 --baseline-end 2017-12-31 --start 2017-01-01 --end 2022-12-31   # ② gravity score
cp data/features/la_gravity_daily.parquet data/features/la_gravity_2017_2022.parquet
python src/pinns/pinn_pipeline.py --both --location la --warmup-epochs 500           # ③ PINN + time-to-clear
python src/correlation/two_regime_model.py                                           # ④ original vs corrected protocol
python scripts/run_phase4_results.py                                                 # ④ pre-declared analysis
python scripts/make_readme_figures.py                                                # figures above
```

## Repository

```
src/
  ingestion/     NOAA AIS download, kinematic filter, trajectory interpolation
  clustering/    daily HDBSCAN, 13 daily features, ships at anchor, cluster maps
  manifold/      gravity score (spectral manifold) + PCA/NMF baselines
  pinns/         LWR physics-informed network, episodic training and inference
  correlation/   validation.py (purged walk-forward, inference), market models, SHAP
  index/         freight / equity index download and plots
scripts/         end-to-end runners, simulation study, README figures
tests/           pytest suite (runs in CI)
docs/validation/ analysis plan, results, simulation study, errata
report/          LaTeX report section (French), as submitted in June 2026
suez_version/    exploratory Suez Canal variant
```

Module-level details are in [ARCHITECTURE.md](ARCHITECTURE.md).

**Stack:** Python · DuckDB · Polars · PyTorch · HDBSCAN · scikit-learn · XGBoost · SHAP · Plotly · Folium

## Authors

[Hadrien Gleyze](https://github.com/hadrienglz) & [Louis Rodembourg](https://github.com/louisrodembourg)
