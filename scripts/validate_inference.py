"""
How often do the Phase 4 statistics find a signal where there is none?

Every series here is simulated with a true IC of zero, so any "significant" result is a
false positive. A correct 5 % test rejects about 5 % of the time.

  A. p-values: an AR(1) signal against overlapping h-day returns.
  B. full pipeline: simulated gravity score -> the eight AIS features -> walk-forward Ridge,
     with the original protocol (no lag, no purge) and the corrected one.
  C. power: how large a true IC has to be before the corrected test detects it.

The persistence of the simulated signal (phi, day-to-day autocorrelation) is an assumption;
A covers several values, B and C use 0.97.

Usage (from the repository root, no data needed, about 10 minutes):
    python scripts/validate_inference.py
Writes docs/validation/inference.{json,md} and docs/img/inference_false_positives.png.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.two_regime_model import PROTOCOLS, predict_models  # noqa: E402
from src.correlation.validation import circular_shift_pvalue, forward_return, hac_pvalue  # noqa: E402

HORIZONS = (5, 10, 21)
N_OOS = 1231         # out-of-sample days in the published MATX results
PUBLISHED_IC = 0.111  # published baseline IC, MATX, 21 days (report, table "baseline")


def ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    burn_in = 1000
    return lfilter([1], [1, -phi], rng.standard_normal(n + burn_in))[burn_in:] * np.sqrt(1 - phi**2)


def daily_returns(rng: np.random.Generator, n: int) -> np.ndarray:
    return 0.022 * rng.standard_t(5, n) / np.sqrt(5 / 3)    # fat tails, 2.2 % daily volatility


def overlapping(daily: np.ndarray, h: int) -> np.ndarray:
    return np.convolve(daily, np.ones(h), "valid")


def false_positives_of_pvalues(rng, n_sim: int) -> list[dict]:
    rows = []
    for phi in (0.90, 0.97, 0.99):
        for h in HORIZONS:
            reject, ics = [], []
            for _ in range(n_sim):
                signal, returns = ar1(rng, N_OOS, phi), overlapping(daily_returns(rng, N_OOS + h - 1), h)
                ic, p_iid = stats.spearmanr(signal, returns)
                ics.append(abs(ic))
                reject.append((p_iid < 0.05, hac_pvalue(signal, returns, 2 * h) < 0.05,
                               circular_shift_pvalue(signal, returns, 2 * h) < 0.05))
            iid, hac, shift = np.mean(reject, axis=0)
            rows.append({"phi": phi, "horizon": h, "fpr_iid": iid, "fpr_hac": hac, "fpr_shift": shift,
                         "share_abs_ic_above_published": float(np.mean(np.array(ics) >= PUBLISHED_IC))})
    return rows


def false_positives_of_pipeline(rng, n_sim: int) -> list[dict]:
    days = pd.date_range("2017-01-01", "2022-12-31")
    trading_days = pd.bdate_range("2017-01-01", "2022-12-31")
    records = []
    for sim in range(n_sim):
        s = ar1(rng, len(days), 0.97)
        gravity = pd.DataFrame({
            "gravity_score":   np.exp(8 + 1.5 * s + 0.3 * rng.standard_normal(len(days))),
            "waiting_vessels": np.maximum(0, 15 + 8 * s + 3 * rng.standard_normal(len(days))).round(),
            "total_capacity":  1e5 * np.exp(0.3 * s + 0.2 * rng.standard_normal(len(days))),
        }, index=days)
        features = md.build_ais_features(gravity)
        features["pinn_window"] = False
        prices = pd.Series(np.exp(np.cumsum(daily_returns(rng, len(trading_days)))), index=trading_days)
        for h in HORIZONS:
            for protocol in (PROTOCOLS["original"], PROTOCOLS["corrected"]):
                data = md.align_with_returns(features, forward_return(prices, h), protocol.lag_days)
                pred = predict_models(data, embargo=h if protocol.purge else 0)["Baseline"].to_numpy()
                ok = ~np.isnan(pred)
                p, y = pred[ok], data["fwd_ret"].to_numpy()[ok]
                ic, p_iid = stats.spearmanr(p, y)
                records.append({"horizon": h, "protocol": protocol.name, "ic": ic, "iid": p_iid < 0.05,
                                "shift": circular_shift_pvalue(p, y, 2 * h) < 0.05})
    grouped = pd.DataFrame(records).groupby(["horizon", "protocol"])
    table = grouped.agg(mean_ic=("ic", "mean"), se=("ic", "sem"), fpr_iid=("iid", "mean"), fpr_shift=("shift", "mean"))
    return table.reset_index().to_dict("records")


def power(rng, n_sim: int) -> list[dict]:
    """Rejection rate of the corrected test when the h-day return truly loads on the signal."""
    rows = []
    for h in HORIZONS:
        for true_ic in (0.10, 0.20, 0.30, 0.40):
            reject = 0
            for _ in range(n_sim):
                signal = ar1(rng, N_OOS, 0.97)
                noise = overlapping(rng.standard_normal(N_OOS + h - 1), h) / np.sqrt(h)
                returns = true_ic * signal + np.sqrt(1 - true_ic**2) * noise
                reject += circular_shift_pvalue(signal, returns, 2 * h) < 0.05
            rows.append({"horizon": h, "true_correlation": true_ic, "power": reject / n_sim})
    return rows


def plot(rows: list[dict], path: Path) -> None:
    grey, blue, ink, muted, grid = "#b5b3ad", "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e1"
    rows = [r for r in rows if r["phi"] == 0.97]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for offset, key, color, label in ((-0.19, "fpr_iid", grey, "Textbook Spearman p-value (assumes independent days)"),
                                      (0.19, "fpr_shift", blue, "Circular-shift p-value (used here)")):
        values = [100 * r[key] for r in rows]
        ax.bar(x + offset, values, 0.36, color=color, label=label)
        for xi, value in zip(x, values):
            ax.text(xi + offset, value + 1, f"{value:.0f} %", ha="center", fontsize=9, color=muted)
    ax.axhline(5, color=ink, lw=1, ls="--")
    ax.text(-0.42, 6, "5 % target", fontsize=9, color=ink)
    ax.set_xlim(-0.45, len(rows) - 0.55)
    ax.set_xticks(x, [f"{r['horizon']}-day returns" for r in rows])
    ax.set_ylabel("False positives (%)", color=muted)
    ax.set_ylim(0, 1.3 * max(100 * r["fpr_iid"] for r in rows))
    ax.set_title("Pure noise declared significant at the 5 % level", loc="left", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(grid)
    ax.tick_params(colors=muted)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def to_markdown(r: dict) -> str:
    pct = lambda v: f"{100 * v:.1f} %"  # noqa: E731
    lines = [
        "# False positives of the Phase 4 statistics on simulated noise", "",
        f"Generated by `{r['command']}` (seed {r['seed']}). The true IC is zero in A and B; "
        "a correct 5 % test rejects about 5 % of the time.", "",
        f"## A. p-values ({r['n_sim']} simulations per row, {N_OOS} days)", "",
        f"| phi | horizon | i.i.d. Spearman | Newey-West | circular shift | share of noise with IC ≥ {PUBLISHED_IC} in absolute value |",
        "|---|---|---|---|---|---|",
        *(f"| {a['phi']} | {a['horizon']} | {pct(a['fpr_iid'])} | {pct(a['fpr_hac'])} | {pct(a['fpr_shift'])} | "
          f"{pct(a['share_abs_ic_above_published'])} |" for a in r["pvalues"]),
        "", f"## B. Full pipeline ({r['n_sim_pipeline']} simulations, phi = 0.97)", "",
        "| horizon | protocol | mean IC (true: 0) | standard error | i.i.d. rejects | circular shift rejects |",
        "|---|---|---|---|---|---|",
        *(f"| {b['horizon']} | {b['protocol']} | {b['mean_ic']:+.4f} | {b['se']:.4f} | {pct(b['fpr_iid'])} | "
          f"{pct(b['fpr_shift'])} |" for b in r["pipeline"]),
        "", f"## C. Power of the circular-shift test ({r['n_sim']} simulations per row, phi = 0.97)", "",
        "| horizon | true correlation | detected |", "|---|---|---|",
        *(f"| {c['horizon']} | {c['true_correlation']:.2f} | {pct(c['power'])} |" for c in r["power"]), "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--n-sim", type=int, default=1000)
    parser.add_argument("--n-sim-pipeline", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    results = {
        "command": f"python scripts/validate_inference.py --n-sim {args.n_sim} "
                   f"--n-sim-pipeline {args.n_sim_pipeline} --seed {args.seed}",
        "seed": args.seed, "n_sim": args.n_sim, "n_sim_pipeline": args.n_sim_pipeline,
        "pvalues":  false_positives_of_pvalues(rng, args.n_sim),
        "pipeline": false_positives_of_pipeline(rng, args.n_sim_pipeline),
        "power":    power(rng, args.n_sim),
    }
    out = Path("docs/validation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "inference.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    (out / "inference.md").write_text(to_markdown(results))
    plot(results["pvalues"], Path("docs/img/inference_false_positives.png"))
    print(to_markdown(results))


if __name__ == "__main__":
    main()
