"""
Naive baseline test:
  Spearman ( gravity_score[t - lag] , fwd_return[t + horizon] )
  lags    : 1, 3, 5, 7, 14, 21 days
  horizons: 5, 10, 15, 30 days

Two ports:
  - LA      (2017–2022) → target MATX
  - Houston (2017–2022) → target XOM (oil-port proxy)
"""

import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.validation import circular_shift_pvalue, forward_return, holm  # noqa: E402

FEAT_DIR = md.ROOT / "data/features"
OUT_DIR  = md.OUT_DIR

LAGS     = [1, 3, 5, 7, 14, 21]
HORIZONS = [5, 10, 15, 30]


# ── Loading ───────────────────────────────────────────────────────────────────

def load_houston_gravity() -> pd.DataFrame:
    """Empty when the Houston scores are not on disk."""
    paths = [p for p in sorted(FEAT_DIR.glob("houston_20*_gravity_daily.parquet")) if "2017" <= p.name[8:12] <= "2022"]
    frames = [md.load_gravity(p) for p in paths]
    return pd.concat(frames).sort_index() if frames else pd.DataFrame(columns=["gravity_score"], dtype=float)


# ── Naive test ────────────────────────────────────────────────────────────────

def naive_lag_test(gravity: pd.DataFrame, prices: pd.Series, port: str, ticker: str) -> pd.DataFrame:
    rows = []
    for lag in LAGS:
        lagged = gravity[["gravity_score"]].shift(lag)
        for h in HORIZONS:
            pair = lagged.join(forward_return(prices, h).rename("r"), how="inner").dropna()
            if len(pair) < 4 * h:
                continue
            r, p_iid = stats.spearmanr(pair["gravity_score"], pair["r"])
            rows.append({"port": port, "ticker": ticker, "lag": lag, "horizon": h, "n_obs": len(pair),
                         "spearman_r": round(float(r), 4), "p_iid": round(float(p_iid), 4),
                         "p_shift": round(circular_shift_pvalue(pair["gravity_score"], pair["r"], 2 * h), 4)})
    return pd.DataFrame(rows)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    results = pd.concat([
        naive_lag_test(gravity, md.load_prices(ticker), port, ticker)
        for port, ticker, gravity in (("LA", "MATX", md.load_gravity()), ("Houston", "XOM", load_houston_gravity()))
        if not gravity.empty
    ], ignore_index=True)
    results["p_holm"] = holm(results["p_shift"]).round(4)
    print(results.to_string(index=False))
    for column in ("p_iid", "p_shift", "p_holm"):
        print(f"{column}: {(results[column] < 0.05).sum()} of {len(results)} below 0.05")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_DIR / "naive_gravity_test.csv", index=False)


if __name__ == "__main__":
    main()
