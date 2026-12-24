"""
Phase 4 — Do congestion signals forecast shipping equities, and does the PINN help?

Models (Ridge, expanding-window walk-forward: 252 days to start, 63-day test blocks)
====================================================================================
Baseline     : the eight AIS features, one model for every day.
2Regime-PINN : the baseline, replaced on the PINN windows by a Ridge fitted on past window
               days, with the PINN density as a feature. NOT out-of-sample: each PINN is
               fitted offline on its whole 90-day window, and the window is placed around
               a peak known afterwards. Upper bound only.

Protocols
=========
corrected : features lagged one day, training purged of the labels that overlap the test
            block, p-values that hold for overlapping returns, Holm adjustment.
original  : the protocol of the June 2026 report (no lag, no purge, i.i.d. p-values), kept
            so that the published figures can be reproduced and compared.
lag-only, purge-only : one correction at a time, to see what each one changes.

Usage
=====
    python src/correlation/two_regime_model.py                      # all protocols, side by side
    python src/correlation/two_regime_model.py --protocol corrected --target MATX --horizon 21
"""

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.validation import (  # noqa: E402
    delta_ic_ci, forward_return, holm, ic_inference, walk_forward_predict,
)

log = logging.getLogger(__name__)

PINN_COLS = ["pinn_rho", "gravity_zscore60", "gravity_delta5", "log_waiting", "log_gravity"]

TARGETS  = ["MATX", "BDRY", "SBLK"]
HORIZONS = [5, 10, 21]


@dataclass(frozen=True)
class Protocol:
    name: str
    lag_days: int   # calendar days between an AIS day and its first use
    purge: bool     # drop the training labels that overlap the test block


PROTOCOLS = {
    "original":   Protocol("original",   lag_days=0, purge=False),
    "lag-only":   Protocol("lag-only",   lag_days=md.AIS_LAG_DAYS, purge=False),
    "purge-only": Protocol("purge-only", lag_days=0, purge=True),
    "corrected":  Protocol("corrected",  lag_days=md.AIS_LAG_DAYS, purge=True),
}


def build_feature_matrix(gravity: pd.DataFrame, pinn_rho: pd.Series) -> pd.DataFrame:
    """AIS features, PINN density and the flag of the PINN windows."""
    f = md.build_ais_features(gravity)
    f["pinn_rho"]    = pinn_rho.reindex(f.index)
    f["pinn_window"] = f["pinn_rho"].notna()
    return f


def _ridge(alpha: float):
    return lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def predict_models(data: pd.DataFrame, embargo: int) -> pd.DataFrame:
    """
    Out-of-sample predictions, on the index of `data`.

    Outside the PINN windows the two-regime model IS the baseline: any difference between
    them comes from the days inside a window.
    """
    y = data["fwd_ret"].to_numpy()
    baseline = walk_forward_predict(data[md.AIS_COLS].to_numpy(), y, _ridge(1.0), embargo)
    pred = pd.DataFrame({"Baseline": baseline}, index=data.index)
    if data["pinn_window"].any():
        # pinn_rho is NaN outside the windows, so this Ridge is fitted and applied inside them only
        inside = walk_forward_predict(data[PINN_COLS].to_numpy(), y, _ridge(0.5), embargo, min_train=15)
        pred["2Regime-PINN"] = np.where(np.isnan(inside), baseline, inside)
    return pred


def evaluate(data: pd.DataFrame, pred: pd.DataFrame, horizon: int) -> tuple[list[dict], list[dict]]:
    """Metrics on all days, then separately inside (episode) and outside (normal) the PINN windows."""
    y = data["fwd_ret"].to_numpy()
    overall, by_regime = [], []
    for model in pred.columns:
        p = pred[model].to_numpy()
        row = {"model": model, **ic_inference(p, y, horizon)}
        if model != "Baseline":
            delta, low, high = delta_ic_ci(p, pred["Baseline"].to_numpy(), y, horizon)
            row |= {"delta_IC": round(delta, 4), "delta_low": round(low, 4), "delta_high": round(high, 4)}
            in_episode = data["pinn_window"].to_numpy()
            for regime, mask in (("normal", ~in_episode), ("episode", in_episode)):
                metrics = ic_inference(np.where(mask, p, np.nan), y, horizon)
                by_regime.append({"model": model, "regime": regime, **metrics})
        overall.append(row)
    return overall, by_regime


def run(protocol: Protocol, targets=None, horizons=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = build_feature_matrix(md.load_gravity(), md.load_pinn()["rho_pred"])
    log.info("%s protocol | %d days | PINN windows: %d days",
             protocol.name, len(features), features["pinn_window"].sum())

    overall, by_regime = [], []
    for ticker in targets or TARGETS:
        prices = md.load_prices(ticker)
        if prices.empty:
            log.warning("No prices for %s: skipped", ticker)
            continue
        for h in horizons or HORIZONS:
            data = md.align_with_returns(features, forward_return(prices, h), protocol.lag_days)
            if len(data) < 300:
                log.warning("Not enough observations for %s h=%d", ticker, h)
                continue
            pred = predict_models(data, embargo=h if protocol.purge else 0)
            for rows, target_rows in zip((overall, by_regime), evaluate(data, pred, h)):
                rows += [{"protocol": protocol.name, "target": ticker, "horizon": h, **r} for r in target_rows]

    results, regimes = pd.DataFrame(overall), pd.DataFrame(by_regime)
    for table in (results, regimes):
        if "p_shift" in table:
            table["p_holm"] = holm(table["p_shift"]).round(4)
            table["n_independent"] = table["n_independent"].astype("Int64")
    return results, regimes


def to_markdown(results: pd.DataFrame, regimes: pd.DataFrame) -> str:
    def table(df: pd.DataFrame, columns: list[str]) -> str:
        columns = [c for c in columns if c in df.columns]
        rows = [["" if pd.isna(v) else str(v) for v in row] for row in df[columns].itertuples(index=False)]
        return "\n".join("| " + " | ".join(r) + " |" for r in [columns, ["---"] * len(columns), *rows])

    keys = ["protocol", "target", "horizon", "model"]
    stats_cols = ["n_oos", "n_independent", "IC_spearman", "ci_low", "ci_high", "p_iid", "p_shift", "p_holm"]
    parts = [
        "# Port congestion and shipping equities: original vs corrected protocol",
        "Generated by `python src/correlation/two_regime_model.py`. `p_iid` assumes independent days and is "
        "wrong here (overlapping returns); read `p_shift` and `p_holm`. `2Regime-PINN` contains look-ahead.",
        "## All out-of-sample days",
        table(results.sort_values(["target", "horizon", "model", "protocol"]),
              keys + stats_cols + ["delta_IC", "delta_low", "delta_high", "dir_acc", "ls_sharpe"]),
    ]
    if not regimes.empty:
        parts += [
            "## Episode and normal days",
            table(regimes.sort_values(["target", "horizon", "model", "regime", "protocol"]),
                  keys + ["regime", "n_oos", "n_independent", "IC_spearman", "ci_low", "ci_high", "p_shift", "p_holm"]),
        ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description="AIS baseline vs two-regime models, original vs corrected protocol")
    parser.add_argument("--target",   nargs="+", default=TARGETS)
    parser.add_argument("--horizon",  type=int, nargs="+", default=HORIZONS, help="Trading days")
    parser.add_argument("--protocol", choices=[*PROTOCOLS, "all"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    names = list(PROTOCOLS) if args.protocol == "all" else [args.protocol]
    tables = [run(PROTOCOLS[name], args.target, args.horizon) for name in names]
    results = pd.concat([t[0] for t in tables], ignore_index=True)
    regimes = pd.concat([t[1] for t in tables], ignore_index=True)
    for table in (results, regimes):
        if not table.empty:
            table["protocol"] = pd.Categorical(table["protocol"], categories=list(PROTOCOLS))

    md.OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(md.OUT_DIR / "two_regime_results.csv", index=False)
    regimes.to_csv(md.OUT_DIR / "two_regime_by_regime.csv", index=False)
    report = to_markdown(results, regimes)
    (md.OUT_DIR / "two_regime_results.md").write_text(report)
    print(report)
    log.info("Saved in %s", md.OUT_DIR)


if __name__ == "__main__":
    main()
