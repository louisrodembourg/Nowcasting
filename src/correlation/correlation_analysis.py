"""
Correlation analysis: AIS features + PINN rho_pred → MATX / BDRY / SBLK returns.

For each (feature, target, horizon H, lag k):
    Spearman( feature[t-k] , fwd_return[t+H] )

Outputs:
  - outputs/financial/corr_lagscan.csv   : full table
  - outputs/financial/corr_heatmap.png   : features × lags heatmap per target/horizon
  - outputs/financial/corr_summary.csv   : top features per target × horizon

In-sample and exploratory. The best of several hundred (feature, lag) pairs is not evidence:
p_value is the circular-shift p-value (valid for overlapping returns) and p_holm accounts for
the number of pairs tried on a target and horizon.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.correlation import market_data as md  # noqa: E402
from src.correlation.validation import circular_shift_pvalue, forward_return, holm  # noqa: E402

OUT_DIR   = md.OUT_DIR
TARGETS   = ["MATX", "BDRY", "SBLK"]
HORIZONS  = [5, 10, 21]
MAX_LAG   = 60
LAG_STEP  = 1          # fine granularity for the analysis


# ── Feature engineering ───────────────────────────────────────────────────────

def build_features(gravity: pd.DataFrame, pinn_rho: pd.Series) -> pd.DataFrame:
    f = md.build_ais_features(gravity)
    f["gravity_raw"]     = gravity["gravity_score"]
    f["gravity_delta21"] = f["log_gravity"].diff(21)
    f["pinn_rho"]        = pinn_rho.reindex(f.index)
    return f


# ── Lag scan ─────────────────────────────────────────────────────────────────

def lag_scan(features: pd.DataFrame, prices: pd.Series,
             feat_cols: list, horizon: int, max_lag: int) -> pd.DataFrame:
    fwd = forward_return(prices, horizon).rename("fwd")
    rows = []
    for feat in feat_cols:
        series = features[feat]
        for lag in range(0, max_lag + 1, LAG_STEP):
            merged = series.shift(lag).to_frame().join(fwd, how="inner").dropna()
            if len(merged) < 30:
                continue
            r = merged.corr("spearman").iloc[0, 1]
            p = circular_shift_pvalue(merged.iloc[:, 0], merged.iloc[:, 1], 2 * horizon)
            rows.append({
                "feature": feat, "lag": lag,
                "spearman_r": round(float(r), 4),
                "p_value":    round(float(p), 4),
                "n":          len(merged),
            })
    scan = pd.DataFrame(rows)
    scan["p_holm"] = holm(scan["p_value"]).round(4)
    return scan


# ── Heatmap ──────────────────────────────────────────────────────────────────

def plot_heatmap(scan: pd.DataFrame, ticker: str, horizon: int, out_path: Path):
    pivot = scan.pivot(index="feature", columns="lag", values="spearman_r")
    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r",
                   vmin=-0.25, vmax=0.25)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=7, rotation=90)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    plt.colorbar(im, ax=ax, label="Spearman ρ")
    ax.set_title(f"Lag-scan correlation — {ticker} fwd_return(H={horizon}d)\n"
                 f"Spearman(feature[t−lag], return[t+{horizon}])",
                 fontsize=11)
    ax.set_xlabel("Lag (days)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Heatmap → {out_path.name}")


# ── PINN episode analysis ────────────────────────────────────────────────────

def pinn_episode_corr(features: pd.DataFrame, prices: pd.Series,
                      ticker: str, horizons: list) -> pd.DataFrame:
    """rho_pred vs forward-return correlation on episode days only."""
    ep_mask = features["pinn_rho"].notna()
    rows = []
    for h in horizons:
        fwd = forward_return(prices, h)
        merged = features.loc[ep_mask, ["pinn_rho"]].join(fwd.rename("fwd"), how="inner").dropna()
        if len(merged) < 10:
            continue
        r = merged.corr("spearman").iloc[0, 1]
        p = circular_shift_pvalue(merged["pinn_rho"], merged["fwd"], 2 * h)
        rows.append({
            "ticker": ticker, "horizon": h,
            "n_episode": len(merged),
            "spearman_r": round(float(r), 4),
            "p_value":    round(float(p), 4),
            "significant": p < 0.05,
        })
    return pd.DataFrame(rows)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gravity  = md.load_gravity()
    pinn_rho = md.load_pinn()["rho_pred"]
    features = build_features(gravity, pinn_rho)

    base_feats = [
        "log_gravity", "gravity_raw", "gravity_ma7", "gravity_ma21",
        "gravity_zscore60", "gravity_delta5", "gravity_delta21",
        "log_waiting", "log_capacity", "congestion_flag",
    ]
    pinn_feats = ["pinn_rho"]

    all_scans  = []
    pinn_corrs = []
    summaries  = []

    for ticker in TARGETS:
        print(f"\n{'═'*60} {ticker}")
        prices = md.load_prices(ticker)
        if prices.empty:
            print(f"  [!] No data for {ticker}"); continue

        for h in HORIZONS:
            print(f"  H={h}j — lag scan 0..{MAX_LAG}d...")

            # ── Scan features AIS ─────────────────────────────────────────
            scan = lag_scan(features, prices, base_feats, h, MAX_LAG)
            scan["ticker"]  = ticker
            scan["horizon"] = h
            all_scans.append(scan)

            # Heatmap
            plot_heatmap(scan, ticker, h,
                         OUT_DIR / f"corr_heatmap_{ticker}_h{h}.png")

            # Top 3 features at the optimal lag
            top = (scan.assign(abs_r=scan["spearman_r"].abs())
                       .sort_values("abs_r", ascending=False)
                       .head(5))
            for _, row in top.iterrows():
                summaries.append({
                    "ticker": ticker, "horizon": h,
                    "feature": row["feature"], "lag": row["lag"],
                    "spearman_r": row["spearman_r"],
                    "p_value": row["p_value"], "p_holm": row["p_holm"],
                })

            # Top at lag 0 (instantaneous signal / nowcast)
            at0 = scan[scan["lag"] == 0].sort_values("spearman_r", key=abs, ascending=False)
            print(f"  Top features (lag=0) :")
            for _, r in at0.head(5).iterrows():
                sig = "***" if r["p_value"]<0.001 else ("**" if r["p_value"]<0.01
                      else ("*" if r["p_value"]<0.05 else ""))
                print(f"    {r['feature']:<22} ρ={r['spearman_r']:+.3f} p={r['p_value']:.3f}{sig}")

            # Lag optimal global
            best = scan.loc[scan["spearman_r"].abs().idxmax()]
            print(f"  Best lag over all features: {best['feature']} lag={best['lag']}d "
                  f"ρ={best['spearman_r']:+.3f} (p={best['p_value']:.3f})")

        # ── PINN rho_pred correlation during episodes ────────────────────
        pinn_df = pinn_episode_corr(features, prices, ticker, HORIZONS)
        if not pinn_df.empty:
            pinn_corrs.append(pinn_df)
            print(f"\n  PINN rho_pred correlation (episode days only):")
            print(pinn_df[["horizon","n_episode","spearman_r","p_value","significant"]].to_string(index=False))

    # ── Save ──────────────────────────────────────────────────────────────────
    df_scan    = pd.concat(all_scans, ignore_index=True)
    df_summary = pd.DataFrame(summaries)
    df_scan.to_csv(OUT_DIR / "corr_lagscan.csv", index=False)
    df_summary.to_csv(OUT_DIR / "corr_summary.csv", index=False)
    if pinn_corrs:
        pd.concat(pinn_corrs).to_csv(OUT_DIR / "corr_pinn_episode.csv", index=False)

    # ── Final summary table ───────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("SUMMARY — best feature per (target × horizon)")
    print(f"{'='*80}")
    print(f"{'Target':<6} {'H':>4}  {'Feature':<22} {'Lag':>5} {'ρ':>8} {'p':>7}")
    print("─" * 60)
    for _, r in df_summary.drop_duplicates(["ticker","horizon"]).sort_values(
            ["ticker","horizon"]).iterrows():
        sig = "***" if r["p_value"]<0.001 else ("**" if r["p_value"]<0.01
              else ("*" if r["p_value"]<0.05 else "ns"))
        print(f"{r['ticker']:<6} {int(r['horizon']):>4}  {r['feature']:<22} "
              f"{int(r['lag']):>5} {r['spearman_r']:>+8.4f} {sig:>7}")
    print(f"{'='*80}")
    print(f"\nFiles saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
