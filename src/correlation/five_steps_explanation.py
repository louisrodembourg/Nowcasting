"""
Phase 4 — The five transformations of the AIS signal, side by side.

  1. raw gravity score, 7 days earlier      4. log waiting vessels, 4 days earlier
  2. log(1 + gravity score)                 5. walk-forward Ridge on the eight AIS features
  3. 21-day mean of step 2

Steps 1 to 4 are in-sample correlations; the lag of step 4 was chosen on the same data. Only
step 5 is out-of-sample, so the ICs are not a "progression" and are not compared with one
another. In the published run they were not monotone either (MATX, 10 days: 0.087, 0.054,
0.095, 0.108, 0.103).

Usage:
    python src/correlation/five_steps_explanation.py --target MATX --horizon 10
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.predict_returns import MODELS  # noqa: E402
from src.correlation.validation import forward_return, ic_inference, walk_forward_predict  # noqa: E402


def run(ticker: str = "MATX", horizon: int = 10) -> pd.DataFrame:
    gravity = md.load_gravity()
    returns = forward_return(md.load_prices(ticker), horizon)
    log_gravity = np.log1p(gravity["gravity_score"])
    signals = {
        "1. raw gravity score, lag 7":      gravity["gravity_score"].shift(7),
        "2. log gravity score":             log_gravity,
        "3. log gravity score, 21-day mean": log_gravity.rolling(21, min_periods=7).mean(),
        "4. log waiting vessels, lag 4":    np.log1p(gravity["waiting_vessels"]).shift(4),
    }
    rows = []
    for step, signal in signals.items():
        pair = md.align_with_returns(signal.to_frame("signal"), returns, md.AIS_LAG_DAYS)
        rows.append({"step": step, "sample": "in-sample",
                     **ic_inference(pair["signal"].to_numpy(), pair["fwd_ret"].to_numpy(), horizon)})
    table = md.align_with_returns(md.build_ais_features(gravity), returns, md.AIS_LAG_DAYS)
    y = table["fwd_ret"].to_numpy()
    pred = walk_forward_predict(table[md.AIS_COLS].to_numpy(), y, MODELS["Ridge"], embargo=horizon)
    rows.append({"step": "5. walk-forward Ridge", "sample": "out-of-sample", **ic_inference(pred, y, horizon)})
    return pd.DataFrame(rows).drop(columns=["dir_acc", "ls_sharpe"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--target", default="MATX")
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()
    results = run(args.target, args.horizon)
    print(results.to_string(index=False))
    md.OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(md.OUT_DIR / f"five_steps_{args.target}_{args.horizon}d.csv", index=False)
