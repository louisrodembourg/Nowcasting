"""
Phase 4 — First-Pass Prediction: LA port congestion → shipping equity returns.

Target hierarchy (smallest/most tradable first, then general):
  Tier 1 — Pure freight rate proxies:
    BDRY  : Breakwave Dry Bulk Shipping ETF (direct BDI proxy)
    SBLK  : Star Bulk Carriers (dry bulk, high BDI beta)
  Tier 2 — Container shippers (LA is a container port):
    MATX  : Matson Inc (US container shipping)
    DAC   : Danaos Corp (container ship owner)
    CMRE  : Costamare (container charter)
    GSL   : Global Ship Lease
    COMBO : Equal-weight basket {MATX, DAC, CMRE, GSL}

AIS features (from LA gravity score 2017–2022):
  - log1p(gravity_score)
  - rolling 7d / 21d mean of log gravity
  - z-score of log gravity vs. trailing 60-day baseline
  - 5-day delta of log gravity (momentum)
  - log1p(waiting_vessels)
  - log1p(total_capacity)
  - congestion flag: zscore > 1.5

Models:
  - Ridge regression (baseline, interpretable)
  - XGBoost (non-linear)

Walk-forward validation (src/correlation/validation.py):
  - Initial train: 252 trading days (~1 year), test blocks: 63 days, purge = horizon
  - Features lagged one day
  - Metrics: IC with overlap-aware p-values, directional accuracy, Sharpe of long-short

Horizons: 5, 10, 21 trading days

Usage:
    python src/correlation/predict_returns.py
    python src/correlation/predict_returns.py --horizon 10 --target BDRY
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.validation import forward_return, holm, ic_inference, walk_forward_predict  # noqa: E402

log = logging.getLogger(__name__)

HORIZONS     = [5, 10, 21]
FEATURE_COLS = md.AIS_COLS
OUT_DIR      = md.OUT_DIR

TARGETS = {
    "BDRY":  "Breakwave Dry Bulk ETF",
    "SBLK":  "Star Bulk Carriers",
    "MATX":  "Matson Inc",
    "DAC":   "Danaos Corp",
    "CMRE":  "Costamare",
    "GSL":   "Global Ship Lease",
    "COMBO": "Equal-weight basket MATX+DAC+CMRE+GSL",
}

XGB_PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, random_state=42, verbosity=0)

MODELS = {
    "Ridge":   lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "XGBoost": lambda: XGBRegressor(**XGB_PARAMS),
}


def build_combo(equity: pd.DataFrame) -> pd.Series:
    """Equal-weight daily return basket of MATX, DAC, CMRE, GSL."""
    basket_cols = [c for c in ["MATX", "DAC", "CMRE", "GSL"] if c in equity.columns]
    # Build from log returns then average → reconstruct price-like series
    log_rets = np.log(equity[basket_cols] / equity[basket_cols].shift(1))
    avg_ret  = log_rets.mean(axis=1)
    # Reconstruct a synthetic price starting at 100
    combo = np.exp(avg_ret.cumsum()) * 100
    combo.name = "COMBO"
    return combo


def load_target(name: str) -> pd.Series:
    if name != "COMBO":
        return md.load_prices(name)
    return build_combo(pd.concat([md.load_prices(t) for t in ("MATX", "DAC", "CMRE", "GSL")], axis=1))


def run(target_key: str = "ALL", horizons: list[int] | None = None) -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    features = md.build_ais_features(md.load_gravity())
    rows = []
    for name in TARGETS if target_key == "ALL" else [target_key]:
        prices = load_target(name)
        if prices.empty:
            log.warning("No prices for %s: skipped", name)
            continue
        for h in horizons or HORIZONS:
            table = md.align_with_returns(features, forward_return(prices, h), md.AIS_LAG_DAYS)
            if len(table) < 300:
                log.warning("Not enough observations for %s h=%d", name, h)
                continue
            X, y = table[FEATURE_COLS].to_numpy(), table["fwd_ret"].to_numpy()
            for model, make_model in MODELS.items():
                pred = walk_forward_predict(X, y, make_model, embargo=h)
                rows.append({"target": name, "horizon": h, "model": model, **ic_inference(pred, y, h)})
            if h == 10:
                compute_shap_analysis(X, y, table.index, FEATURE_COLS, name, h)

    results = pd.DataFrame(rows)
    if results.empty:
        log.warning("No results computed.")
        return results
    results["p_holm"] = holm(results["p_shift"].to_numpy())
    print(results.sort_values(["target", "horizon", "model"]).to_string(index=False))
    results.to_csv(OUT_DIR / "firstpass_results.csv", index=False)
    log.info("Results saved to %s", OUT_DIR / "firstpass_results.csv")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# SHAP ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def compute_shap_analysis(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    feature_names: list[str],
    target_label: str,
    horizon: int,
) -> None:
    """
    Train a final XGBoost on all available data and compute global SHAP
    values (summary bar) and local ones (waterfall on the day of maximum
    congestion, identified by log_gravity).

    Outputs:
        outputs/financial/shap_{target}_{horizon}d_summary.png   — global importance
        outputs/financial/shap_{target}_{horizon}d_waterfall.png — local explanation
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
    except ImportError as e:
        log.warning("SHAP unavailable (%s) — pip install shap", e)
        return

    valid = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X_clean, y_clean, dates_clean = X[valid], y[valid], dates[valid]

    if len(X_clean) < 50:
        log.warning("SHAP: not enough data for %s h=%dd", target_label, horizon)
        return

    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_clean, y_clean)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_clean)  # (n_obs, n_features)

    slug = f"{target_label}_{horizon}d"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Summary bar (global importance = mean |SHAP| per feature) ─────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)
    ax.barh(
        [feature_names[i] for i in order],
        mean_abs[order],
        color="#1565C0",
    )
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"SHAP — Importance globale\n{target_label} | horizon {horizon}j")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    summary_path = OUT_DIR / f"shap_{slug}_summary.png"
    fig.savefig(summary_path, dpi=150)
    plt.close(fig)
    log.info("SHAP summary -> %s", summary_path)

    # ── Local waterfall: day of maximum congestion (max log_gravity) ──────────
    log_gravity_idx = feature_names.index("log_gravity") if "log_gravity" in feature_names else 0
    peak_idx = int(np.argmax(X_clean[:, log_gravity_idx]))
    peak_date = dates_clean[peak_idx]

    base_value = float(explainer.expected_value)
    sv = shap_values[peak_idx]           # (n_features,)
    fv = X_clean[peak_idx]               # feature values on that day
    pred = base_value + sv.sum()

    # Sort by decreasing absolute contribution
    order_wf = np.argsort(np.abs(sv))[::-1]

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#D32F2F" if v > 0 else "#1565C0" for v in sv[order_wf]]
    labels = [f"{feature_names[i]}\n= {fv[i]:.3f}" for i in order_wf]
    ax.barh(labels, sv[order_wf], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution to the predicted return")
    ax.set_title(
        f"SHAP — Explication locale\n{target_label} | h={horizon}j | "
        f"{peak_date.strftime('%Y-%m-%d')} (congestion peak)\n"
        f"Base={base_value:.4f}  Predicted={pred:.4f}"
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    waterfall_path = OUT_DIR / f"shap_{slug}_waterfall.png"
    fig.savefig(waterfall_path, dpi=150)
    plt.close(fig)
    log.info("SHAP waterfall -> %s", waterfall_path)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"SHAP | {target_label} | h={horizon}d | congestion peak {peak_date.strftime('%Y-%m-%d')}")
    print(f"{'Feature':<22} {'SHAP':>10}  {'Valeur feature':>16}")
    print(f"{'─'*22} {'─'*10}  {'─'*16}")
    for i in order_wf:
        print(f"  {feature_names[i]:<20} {sv[i]:>+10.4f}  {fv[i]:>16.4f}")
    print(f"  {'Base value':<20} {base_value:>+10.4f}")
    print(f"  {'Prediction':<20} {pred:>+10.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 — First-pass shipping index prediction")
    parser.add_argument("--target",   default="ALL",
                        choices=list(TARGETS.keys()) + ["ALL"],
                        help="Target equity (default: ALL)")
    parser.add_argument("--horizon",  type=int, nargs="+", default=HORIZONS,
                        help="Forward return horizon(s) in trading days (default: 5 10 21)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    run(target_key=args.target, horizons=args.horizon)


if __name__ == "__main__":
    main()
