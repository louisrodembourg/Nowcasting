"""
Inputs shared by the Phase 4 market models: AIS signal, PINN density, prices, features.

Files expected under data/ (git-ignored; set NOWCASTING_ROOT to read them elsewhere):
    data/features/la_gravity_2017_2022.parquet      daily gravity score (Phase 2)
    data/financial/equity_proxies_wide.parquet      daily closes, one column per ticker
    outputs/pinn_yearly/la_<year>_time_to_clear.parquet   daily PINN density (Phase 3)
"""
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

log = logging.getLogger(__name__)

ROOT         = Path(os.environ.get("NOWCASTING_ROOT", Path(__file__).resolve().parents[2]))
GRAVITY_PATH = ROOT / "data/features/la_gravity_2017_2022.parquet"
EQUITY_PATH  = ROOT / "data/financial/equity_proxies_wide.parquet"
TTC_DIR      = ROOT / "outputs/pinn_yearly"
OUT_DIR      = ROOT / "outputs/financial"

AIS_COLS = [
    "log_gravity",
    "gravity_ma7",
    "gravity_ma21",
    "gravity_zscore60",
    "gravity_delta5",
    "log_waiting",
    "log_capacity",
    "congestion_flag",
]

# An AIS day closes at 24:00 UTC, three to four hours after the New York close. The
# features of day t can therefore be traded at the close of day t + 1 at the earliest.
AIS_LAG_DAYS = 1

CONGESTION_ZSCORE = 1.5


def _read_daily(path: Path) -> pd.DataFrame:
    df = pl.read_parquet(path).to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").set_index("date")


def load_gravity(path: Path | None = None) -> pd.DataFrame:
    return _read_daily(path or GRAVITY_PATH)


def load_pinn(years=(2019, 2020, 2021, 2022)) -> pd.DataFrame:
    """
    Daily PINN outputs (rho_pred, v_pred, time_to_clear_days) on the episode windows.

    Look-ahead: each PINN is fitted offline on a whole 90-day window placed around the
    yearly congestion peak. Both the window and the density inside it use later data.
    """
    frames = [_read_daily(path) for path in
              (TTC_DIR / f"la_{year}_time_to_clear.parquet" for year in years) if path.exists()]
    if not frames:
        return pd.DataFrame(columns=["rho_pred", "v_pred", "time_to_clear_days"], dtype=float)
    pinn = pd.concat(frames).sort_index()
    return pinn[~pinn.index.duplicated()]


def load_prices(ticker: str) -> pd.Series:
    """Daily closes from the cached parquet, otherwise from Yahoo Finance."""
    if EQUITY_PATH.exists():
        cached = _read_daily(EQUITY_PATH)
        if ticker in cached.columns:
            return cached[ticker].dropna()
    import yfinance as yf

    log.info("%s is not in %s, downloading it from Yahoo Finance", ticker, EQUITY_PATH.name)
    raw = yf.download(ticker, start="2017-01-01", end="2023-01-01",
                      progress=False, auto_adjust=True)["Close"].squeeze()
    raw.index = pd.to_datetime(raw.index)
    return raw.dropna().rename(ticker)


def build_ais_features(gravity: pd.DataFrame) -> pd.DataFrame:
    """The eight AIS features. Every rolling window looks backwards only."""
    f = pd.DataFrame(index=gravity.index)
    g = np.log1p(gravity["gravity_score"])
    f["log_gravity"]  = g
    f["gravity_ma7"]  = g.rolling(7,  min_periods=3).mean()
    f["gravity_ma21"] = g.rolling(21, min_periods=7).mean()

    trailing = g.rolling(60, min_periods=20)
    f["gravity_zscore60"] = (g - trailing.mean()) / trailing.std().replace(0, np.nan)

    f["gravity_delta5"]  = g.diff(5)
    f["log_waiting"]     = np.log1p(gravity["waiting_vessels"])
    f["log_capacity"]    = np.log1p(gravity["total_capacity"])
    f["congestion_flag"] = (f["gravity_zscore60"] > CONGESTION_ZSCORE).astype(float)
    return f.dropna(subset=["gravity_zscore60"])


def causal_episodes(zscore: pd.Series, threshold: float = CONGESTION_ZSCORE, min_days: int = 3) -> pd.Series:
    """
    1.0 from the `min_days`-th consecutive day above the threshold until the first day below.

    Day t only depends on days up to t, unlike the PINN windows, which are centred on
    a peak that is known afterwards.
    """
    above = (zscore > threshold).astype(float)
    return (above.rolling(min_days, min_periods=min_days).sum() == min_days).astype(float)


def align_with_returns(features: pd.DataFrame, forward_returns: pd.Series, lag_days: int) -> pd.DataFrame:
    """Join on trading days, with the features published `lag_days` calendar days later."""
    published = features.copy()
    published.index = published.index + pd.Timedelta(days=lag_days)
    return published.join(forward_returns.rename("fwd_ret"), how="inner").dropna(subset=["fwd_ret"])
