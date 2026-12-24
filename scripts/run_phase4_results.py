"""
Corrected Phase 4 results: the three questions of docs/validation/protocol.md.

  1. Does port congestion forecast the returns of shipping equities?
  2. Does it forecast their volatility?
  3. Can the congestion itself be forecast one to four weeks ahead?

Inputs (not versioned; set NOWCASTING_ROOT to read them outside the repository):
    data/features/la_gravity_2017_2022.parquet, data/financial/equity_proxies_wide.parquet

Usage (from the repository root, about 2 minutes, no network):
    python scripts/run_phase4_results.py
Writes docs/validation/results.{json,md}.
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.validation import (  # noqa: E402
    block_bootstrap_mean_ci, delta_ic_ci, forward_return, holm, ic_inference, walk_forward_predict,
)

TICKERS = ["MATX", "BDRY", "DAC", "CMRE", "GSL"]
CONTAINER = ["MATX", "DAC", "CMRE", "GSL"]
HORIZONS = [5, 10, 21]
CONGESTION_HORIZONS = [7, 14, 28]      # calendar days
CONGESTION_BLOCK = 90                  # bootstrap block, days: queue errors persist for weeks


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def month_of_year(index: pd.DatetimeIndex) -> pd.DataFrame:
    angle = 2 * np.pi * index.month / 12
    return pd.DataFrame({"month_sin": np.sin(angle), "month_cos": np.cos(angle)}, index=index)


def predict(table: pd.DataFrame, columns: list[str], target: str, embargo: int, **kwargs) -> np.ndarray:
    return walk_forward_predict(table[columns].to_numpy(), table[target].to_numpy(), ridge, embargo, **kwargs)


# ── Question 1: returns ───────────────────────────────────────────────────────

def returns_question(ais: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    log_prices = np.log(prices)
    rows = []
    for ticker in TICKERS:
        own = log_prices[ticker].dropna()
        momentum = pd.DataFrame({f"momentum_{k}": own.diff(k) for k in (5, 21, 63)}).join(month_of_year(own.index))
        for h in HORIZONS:
            table = md.align_with_returns(ais, forward_return(prices[ticker].dropna(), h), md.AIS_LAG_DAYS)
            table = table.join(momentum).dropna()
            y = table["fwd_ret"].to_numpy()
            pred = {
                "R0": predict(table, list(momentum), "fwd_ret", h),
                "R1": predict(table, md.AIS_COLS, "fwd_ret", h),
                "R2": predict(table, [*momentum, *md.AIS_COLS], "fwd_ret", h),
            }
            pred["R3"] = np.where(np.isnan(pred["R1"]), np.nan, table["log_waiting_ma21"])
            targets = dict.fromkeys(pred, y)
            if ticker in CONTAINER:
                peers = pd.concat([forward_return(prices[p], h) for p in CONTAINER if p != ticker], axis=1).mean(axis=1)
                table["relative"] = table["fwd_ret"] - peers.reindex(table.index)
                pred["R4"] = predict(table, md.AIS_COLS, "relative", h)
                targets["R4"] = table["relative"].to_numpy()
            for model, p in pred.items():
                row = {"ticker": ticker, "horizon": h, "model": model, **ic_inference(p, targets[model], h)}
                if model == "R2":
                    delta, low, high = delta_ic_ci(p, pred["R0"], y, h)
                    row |= {"delta_IC": delta, "delta_low": low, "delta_high": high}
                rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_shift"].to_numpy())
    return out


# ── Question 2: volatility ────────────────────────────────────────────────────

def volatility_question(ais: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker in TICKERS:
        own = prices[ticker].dropna()
        squared = np.log(own).diff() ** 2
        past = pd.DataFrame({f"vol_{k}": 0.5 * np.log(squared.rolling(k).mean().replace(0, np.nan)) for k in (5, 21, 63)})
        for h in HORIZONS:
            future = 0.5 * np.log(squared.rolling(h).mean().shift(-h).replace(0, np.nan))
            table = md.align_with_returns(ais, future, md.AIS_LAG_DAYS).join(past)
            table = table.replace([np.inf, -np.inf], np.nan).dropna()
            y = table["fwd_ret"].to_numpy()          # here: log realised volatility over the next h days
            v0 = predict(table, list(past), "fwd_ret", h)
            v1 = predict(table, [*past, *md.AIS_COLS], "fwd_ret", h)
            ok = ~np.isnan(v0) & ~np.isnan(v1)
            e0, e1 = (v0 - y)[ok] ** 2, (v1 - y)[ok] ** 2
            low, high = block_bootstrap_mean_ci(e0 - e1, block=2 * h)
            rows.append({"ticker": ticker, "horizon": h, "n_oos": int(ok.sum()),
                         "mse_V0": e0.mean(), "mse_V1": e1.mean(),
                         "improvement": (e0 - e1).mean(), "low": low, "high": high})
    return pd.DataFrame(rows)


# ── Question 3: the congestion itself ─────────────────────────────────────────

def congestion_table(gravity: pd.DataFrame, ais: pd.DataFrame, h: int) -> pd.DataFrame:
    """One row per day t: inputs known at the end of t, target = queue over t+h-6 … t+h."""
    waiting = gravity["waiting_vessels"].asfreq("D").astype(float)
    week = waiting.rolling(7, min_periods=5).mean()
    log_waiting = np.log1p(waiting)
    table = pd.DataFrame({f"waiting_ma{k}": log_waiting.rolling(k, min_periods=k // 2).mean() for k in (7, 21, 60)})
    table["last_week"], table["actual"] = week, week.shift(-h)
    table["target"] = np.log1p(table["actual"])
    return table.join(ais[md.AIS_COLS]).join(month_of_year(table.index)).dropna()


def congestion_question(gravity: pd.DataFrame, ais: pd.DataFrame) -> pd.DataFrame:
    rows = []
    window = {"init_train": 365, "test_block": 91}
    for h in CONGESTION_HORIZONS:
        table = congestion_table(gravity, ais, h)
        reversion = ["waiting_ma7", "waiting_ma21", "waiting_ma60"]
        forecasts = {
            "C0": table["last_week"].to_numpy(),
            "C1": np.expm1(predict(table, reversion, "target", h, **window)),
            "C2": np.expm1(predict(table, [*reversion, *md.AIS_COLS, "month_sin", "month_cos"], "target", h, **window)),
        }
        ok = ~np.isnan(forecasts["C1"]) & ~np.isnan(forecasts["C2"])
        actual = table["actual"].to_numpy()[ok]
        errors = {name: np.abs(f[ok] - actual) for name, f in forecasts.items()}
        for name, error in errors.items():
            row = {"horizon": h, "model": name, "n_oos": int(ok.sum()), "mae": error.mean()}
            if name != "C0":
                low, high = block_bootstrap_mean_ci(errors["C0"] - error, block=CONGESTION_BLOCK)
                scale = errors["C0"].mean()
                row |= {"skill": 1 - error.mean() / scale, "low": low / scale, "high": high / scale}
            rows.append(row)
    return pd.DataFrame(rows)


# ── Output ────────────────────────────────────────────────────────────────────

def markdown_table(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)
    rows = [[cell(v) for v in row] for row in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in [list(df.columns), ["---"] * df.shape[1], *rows])


def summary(returns: pd.DataFrame, volatility: pd.DataFrame, congestion: pd.DataFrame) -> dict:
    r2, best = returns[returns["model"] == "R2"], returns.loc[returns["p_shift"].idxmin()]
    return {
        "returns_tests": len(returns),
        "returns_iid_below_5pct": int((returns["p_iid"] < 0.05).sum()),
        "returns_shift_below_5pct": int((returns["p_shift"] < 0.05).sum()),
        "returns_holm_below_5pct": int((returns["p_holm"] < 0.05).sum()),
        "returns_best": f"{best['model']} {best['ticker']} {best['horizon']}d: IC {best['IC_spearman']:.3f}, "
                        f"p_shift {best['p_shift']:.3f}, p_holm {best['p_holm']:.3f}",
        "ais_improves_momentum": f"{int((r2['delta_low'] > 0).sum())} of {len(r2)}",
        "ais_improves_volatility": f"{int((volatility['low'] > 0).sum())} of {len(volatility)}",
        "ais_worsens_volatility": f"{int((volatility['high'] < 0).sum())} of {len(volatility)}",
        "congestion_beats_persistence": congestion.loc[congestion["low"] > 0, ["horizon", "model", "skill"]]
                                                  .round(3).to_dict("records"),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    gravity = md.load_gravity()
    ais = md.build_ais_features(gravity)
    ais["log_waiting_ma21"] = ais["log_waiting"].rolling(21, min_periods=7).mean()
    prices = pd.concat([md.load_prices(t) for t in TICKERS], axis=1)

    returns = returns_question(ais, prices)
    volatility = volatility_question(ais, prices)
    congestion = congestion_question(gravity, ais)
    totals = summary(returns, volatility, congestion)

    out = Path("docs/validation")
    out.mkdir(parents=True, exist_ok=True)
    payload = {"command": "python scripts/run_phase4_results.py", "summary": totals,
               "returns": returns.to_dict("records"), "volatility": volatility.to_dict("records"),
               "congestion": congestion.to_dict("records")}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=float).replace("NaN", "null") + "\n")
    columns = ["ticker", "horizon", "model", "n_oos", "n_independent", "IC_spearman", "ci_low", "ci_high",
               "p_iid", "p_shift", "p_holm", "delta_IC", "delta_low", "delta_high"]
    report = "\n\n".join([
        "# Corrected Phase 4 results",
        "Generated by `python scripts/run_phase4_results.py`. Models and tests are defined in "
        "[protocol.md](protocol.md), written before the run. `p_iid` is the textbook p-value, invalid here and "
        "shown for comparison.",
        "## Summary", "\n".join(f"- `{k}`: {v}" for k, v in totals.items()),
        "## 1. Returns", markdown_table(returns[columns]),
        "## 2. Volatility (squared error on log volatility; positive improvement = AIS helps)", markdown_table(volatility, 4),
        "## 3. Congestion (error in waiting vessels; skill against persistence)", markdown_table(congestion),
    ]) + "\n"
    (out / "results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
