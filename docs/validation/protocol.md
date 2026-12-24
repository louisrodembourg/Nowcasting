# Analysis plan, written before running it on the real data

Date: 23 December 2026. At this point only the six published baselines (MATX and BDRY, three
horizons, original protocol) had been re-run. Every line below is reported in
[results.md](results.md) whatever it shows; no variant is added or dropped afterwards.

## Common rules

- Data: AIS signal 2017–2022 (the yearly scores of 2023–2024 use another calibration of the
  constituent zones and are not comparable). Expanding walk-forward, 252 trading days to
  start, 63-day blocks, purge = horizon, features lagged one day.
- Horizons: 5, 10 and 21 trading days. Tickers: those in the cached price file (MATX, BDRY,
  DAC, CMRE, GSL).
- Test: circular-shift p-value, 5 % level, Holm adjustment within each question.
- "Adds something" means the 95 % paired block-bootstrap interval of the difference excludes 0.

## Question 1. Does congestion forecast returns?

| Id | Model | Inputs |
|---|---|---|
| R0 | Ridge | no AIS: own past returns (5, 21, 63 days) and month of the year (sine, cosine) |
| R1 | Ridge | the eight AIS features (the published baseline) |
| R2 | Ridge | R0 + R1 inputs, compared with R0 |
| R3 | no fit | 21-day mean of log waiting vessels, used as is (expected sign: positive) |
| R4 | Ridge | R1 inputs, target = return minus the mean return of the other container stocks (MATX, DAC, CMRE, GSL only) |

## Question 2. Does congestion forecast volatility?

Target: log realised volatility of daily returns over the next h days.

| Id | Model | Inputs |
|---|---|---|
| V0 | Ridge | past log volatility over 5, 21 and 63 days |
| V1 | Ridge | V0 + the eight AIS features, compared with V0 on mean squared error |

## Question 3. Can the congestion itself be forecast?

Target: mean number of waiting vessels over the 7 days that end h calendar days ahead
(h = 7, 14, 28), on a log scale, 2017–2022.

| Id | Model | Inputs |
|---|---|---|
| C0 | persistence | mean of the last 7 days |
| C1 | Ridge | 7-, 21- and 60-day means of log waiting vessels (mean reversion) |
| C2 | Ridge | C1 + the eight AIS features + month of the year |

Score: mean absolute error on the vessel count, as a skill against C0 (1 - MAE / MAE of C0),
with a block-bootstrap interval. 365 days to start, 91-day blocks, purge = h.
