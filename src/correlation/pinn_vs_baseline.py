"""
Phase 4 — Ablation: do the PINN outputs improve a single model fitted on every day?

  AIS      : the eight AIS features
  AIS+PINN : the same, plus rho_pred, v_pred, time-to-clear and a flag for the PINN windows

Both are scored on the same days, with a paired interval on the IC difference. The PINN
columns contain look-ahead (see market_data.load_pinn): the comparison is an upper bound.

Correction (December 2026): the published version left `pinn_v` empty outside the windows,
so the AIS+PINN model was fitted and scored on 187 days against 937 to 1,231 for the
baseline, and it filled missing densities with the mean of the whole sample.

Usage:
    python src/correlation/pinn_vs_baseline.py
"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.predict_returns import MODELS  # noqa: E402
from src.correlation.validation import delta_ic_ci, forward_return, ic_inference, walk_forward_predict  # noqa: E402

log = logging.getLogger(__name__)

PINN_COLS = ["pinn_rho", "pinn_v", "pinn_ttc", "in_window"]


def add_pinn(features: pd.DataFrame, pinn: pd.DataFrame) -> pd.DataFrame:
    """Add the PINN columns, 0 outside the windows; `in_window` absorbs the difference in level."""
    aligned = pinn.reindex(features.index)
    out = features.copy()
    out["pinn_rho"], out["pinn_v"] = aligned["rho_pred"], aligned["v_pred"]
    out["pinn_ttc"] = aligned["time_to_clear_days"].astype(float)
    out["in_window"] = aligned["rho_pred"].notna().astype(float)
    return out.fillna({c: 0.0 for c in PINN_COLS})


def run(targets=("MATX", "BDRY", "SBLK"), horizons=(5, 10, 21)) -> pd.DataFrame:
    pinn = md.load_pinn()
    if pinn.empty:
        raise FileNotFoundError(f"No la_<year>_time_to_clear.parquet in {md.TTC_DIR}")
    features = add_pinn(md.build_ais_features(md.load_gravity()), pinn)
    rows = []
    for ticker in targets:
        prices = md.load_prices(ticker)
        for h in horizons if not prices.empty else ():
            table = md.align_with_returns(features, forward_return(prices, h), md.AIS_LAG_DAYS)
            y = table["fwd_ret"].to_numpy()
            for name, make_model in MODELS.items():
                ais = walk_forward_predict(table[md.AIS_COLS].to_numpy(), y, make_model, embargo=h)
                both = walk_forward_predict(table[md.AIS_COLS + PINN_COLS].to_numpy(), y, make_model, embargo=h)
                delta, low, high = delta_ic_ci(both, ais, y, h)
                a, b = ic_inference(ais, y, h), ic_inference(both, y, h)
                rows.append({"target": ticker, "horizon": h, "model": name, "n_oos": a["n_oos"],
                             "IC_AIS": a["IC_spearman"], "p_AIS": a["p_shift"],
                             "IC_AIS_PINN": b["IC_spearman"], "p_AIS_PINN": b["p_shift"],
                             "delta_IC": round(delta, 4), "delta_low": round(low, 4), "delta_high": round(high, 4)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    results = run()
    print(results.to_string(index=False))
    md.OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(md.OUT_DIR / "pinn_vs_baseline.csv", index=False)
