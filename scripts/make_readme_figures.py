"""
Regenerate the figures shown in the README (docs/img/) from pipeline outputs.

Inputs (produced by the pipeline, not versioned):
    data/parquet/la/la_YYYY_MM_DD.parquet             Phase 1 — daily AIS (HDBSCAN re-run on two days)
    data/zones/la_docked.geojson, data/features/la_waiting_zones.geojson   port zones
    data/external/ne_10m_land_v5.1.2.geojson          coastline (Natural Earth, public domain;
                                                      downloaded on first use)
    data/features/la_anchorage_count.parquet          cargo ships and tankers at anchor
                                                      (src/clustering/anchorage_count.py)
    data/features/la_gravity_2017_2022.parquet        Phase 2 — daily gravity score
    data/features/pinn_la_episodes_profiles.parquet   Phase 3 — PINN fields ρ, v, q
    outputs/financial/two_regime_results.csv          Phase 4 — original and corrected ICs

Usage (from the repository root):
    python scripts/make_readme_figures.py
"""
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.patches import Polygon as PolygonPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.clustering.anchorage_count import classify_vessels  # noqa: E402
from src.clustering.hdbscan_daily import (  # noqa: E402
    ClusteringConfig, _load_geojson_polygons, cluster_day, load_waiting_zones,
)
from src.correlation import market_data as md  # noqa: E402

OUT_DIR = Path("docs/img")

# Validated categorical pair (blue / orange) + recessive ink for text and grid
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})


LAND_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
            "v5.1.2/geojson/ne_10m_land.geojson")
LAND_FILE = Path("data/external/ne_10m_land_v5.1.2.geojson")
PORT_EXTENT = (-118.46, -117.97, 33.49, 33.80)  # lon min, lon max, lat min, lat max


def _ring(path: str) -> np.ndarray:
    return np.array(json.loads(Path(path).read_text())["features"][0]["geometry"]["coordinates"][0])


def _land(ax) -> None:
    """Natural Earth land polygons around the port, drawn below everything else."""
    if not LAND_FILE.exists():
        LAND_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LAND_URL, LAND_FILE)
    lon_min, lon_max, lat_min, lat_max = PORT_EXTENT
    for feature in json.loads(LAND_FILE.read_text())["features"]:
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for polygon in polygons:
            ring = np.array(polygon[0])
            if (ring[:, 0].max() < lon_min - 1 or ring[:, 0].min() > lon_max + 1
                    or ring[:, 1].max() < lat_min - 1 or ring[:, 1].min() > lat_max + 1):
                continue
            ax.add_patch(PolygonPatch(ring, closed=True, facecolor="#efeee9", edgecolor="#c9c7c0",
                                      linewidth=0.8, zorder=0))


def port_clusters() -> Path:
    """The port as Phase 1 sees it: daily HDBSCAN clusters of stationary vessels, docked vs
    waiting, on the same calendar day in a calm year and at the peak of the 2021 backlog."""
    config = ClusteringConfig(waiting_allowed_polygons=load_waiting_zones("la"))
    zones = [
        (_ring("data/features/la_waiting_zones.geojson"), "Anchorage (waiting zone)", ORANGE, "--"),
        (_ring("data/zones/la_docked.geojson"), "Terminals", BLUE, "-"),
    ]
    days = ["2019-10-02", "2021-10-02"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, day in zip(axes, days):
        path = Path(f"data/parquet/la/la_{day.replace('-', '_')}.parquet")
        clusters, _ = cluster_day(path, config)
        fixes = pl.read_parquet(path, columns=["MMSI", "BaseDateTime", "LAT", "LON"]) \
            .sort("BaseDateTime").group_by("MMSI").last()

        _land(ax)
        for ring, name, color, style in zones:
            ax.add_patch(PolygonPatch(ring, closed=True, facecolor=color, alpha=0.06, zorder=1))
            ax.add_patch(PolygonPatch(ring, closed=True, fill=False, edgecolor=color, linestyle=style,
                                      linewidth=1.3, zorder=2, label=name))
        ax.scatter(fixes["LON"], fixes["LAT"], s=4, color="#b5b3ad", lw=0, zorder=3, label="Other AIS fixes")
        noise = clusters.filter(pl.col("cluster_label") < 0)
        ax.scatter(noise["LON"], noise["LAT"], s=10, marker="x", color=INK_MUTED, lw=0.8, zorder=4,
                   label="Stationary, unclustered")
        # The pipeline's rule: a cluster touching the waiting zone is "waiting", any other "docked"
        for kind, color, name in (("docked", BLUE, "Cluster outside the waiting zone (docked)"),
                                  ("waiting", ORANGE, "Cluster in the waiting zone (waiting)")):
            sub = clusters.filter(pl.col("cluster_type") == kind)
            ax.scatter(sub["LON"], sub["LAT"], s=10 + 30 * sub["membership_score"].to_numpy(), color=color,
                       edgecolor=SURFACE, lw=0.4, zorder=5, label=name)
        waiting = clusters.filter(pl.col("cluster_type") == "waiting")
        n_clusters = waiting["cluster_label"].n_unique()
        ax.set_title(f"{pd.Timestamp(day):%-d %B %Y} — {waiting['MMSI'].n_unique()} vessels in "
                     f"{n_clusters} waiting cluster{'s' * (n_clusters != 1)}", loc="left")
        lon_min, lon_max, lat_min, lat_max = PORT_EXTENT
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_aspect(1 / np.cos(np.radians((lat_min + lat_max) / 2)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(GRID)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.06), markerscale=1.6)
    fig.suptitle("Port of Los Angeles / Long Beach — daily HDBSCAN on stationary vessels (SOG < 1 kn), "
                 "same day two years apart", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    path = OUT_DIR / "la_port_clusters.png"
    fig.savefig(path)
    plt.close(fig)
    return path


ANCHORAGE_DAYS = ("2019-10-02", "2021-10-02")


def anchorage() -> Path:
    """Cargo ships and tankers in the port on two days, and the daily count at anchor."""
    zones = [Path("data/features/la_waiting_zones.geojson"), Path("data/zones/la_docked.geojson")]
    vessels = {
        day: classify_vessels(
            pl.read_parquet(f"data/parquet/la/la_{day.replace('-', '_')}.parquet",
                            columns=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "VesselType"]),
            *map(_load_geojson_polygons, zones)).to_pandas()
        for day in ANCHORAGE_DAYS
    }
    count = pd.read_parquet("data/features/la_anchorage_count.parquet").set_index("date")["at_anchor"]
    return plot_anchorage(vessels, count.loc["2021-01-01":"2021-10-02"], *map(_ring, zones))


def plot_anchorage(vessels: dict[str, pd.DataFrame], count: pd.Series, anchorage_ring: np.ndarray,
                   terminal_ring: np.ndarray) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), gridspec_kw={"wspace": 0.12})
    styles = [("under_way", "#8c8a84", 12, "Under way or stopped elsewhere"), ("stopped_elsewhere", "#8c8a84", 12, None),
              ("at_berth", BLUE, 16, "At a terminal"), ("at_anchor", ORANGE, 26, "Stopped at the anchorage")]
    for ax, (day, df) in zip(axes, vessels.items()):
        _land(ax)
        ax.add_patch(PolygonPatch(anchorage_ring, closed=True, facecolor=ORANGE, alpha=0.07, zorder=1))
        ax.add_patch(PolygonPatch(anchorage_ring, closed=True, fill=False, edgecolor=ORANGE, linestyle="--", lw=1.1, zorder=2))
        ax.add_patch(PolygonPatch(terminal_ring, closed=True, fill=False, edgecolor=BLUE, lw=1.1, zorder=2))
        for status, color, size, label in styles:
            sub = df[df["status"] == status]
            ax.scatter(sub["LON"], sub["LAT"], s=size, color=color, edgecolor=SURFACE, lw=0.4, zorder=4, label=label)
        ax.set_title(f"{pd.Timestamp(day):%-d %B %Y}: {(df['status'] == 'at_anchor').sum()} at anchor", loc="left")
        ax.set_xlim(*PORT_EXTENT[:2])
        ax.set_ylim(*PORT_EXTENT[2:])
        ax.set_aspect(1 / np.cos(np.radians(np.mean(PORT_EXTENT[2:]))))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.12, -0.06), ncol=3,
               frameon=False, fontsize=9)
    count.index = pd.to_datetime(count.index)
    axes[2].plot(count.index, count, color=ORANGE, lw=2)
    axes[2].set_title("At anchor, Jan. to Oct. 2021", loc="left")
    axes[2].set_ylim(0)
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.suptitle("Los Angeles / Long Beach: cargo ships and tankers seen from AIS",
                 x=0.125, y=1.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    path = OUT_DIR / "la_anchorage.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def congestion_overview() -> Path:
    """Waiting vessels and gravity score, 2017–2022 (two panels, shared x).

    2023 and 2024 are left out: their scores use another selection of zones, which holds 95 %
    of the traffic instead of about 28 %, so both series jump on 1 January 2023.
    """
    df = md.load_gravity()
    waiting_ma = df["waiting_vessels"].rolling(30, min_periods=10).mean()
    gravity_ma = df["gravity_score"].rolling(30, min_periods=10).mean()

    fig, (ax_wait, ax_grav) = plt.subplots(
        2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}
    )
    for ax in (ax_wait, ax_grav):
        ax.axvspan(pd.Timestamp("2021-06-01"), pd.Timestamp("2022-07-31"), color=ORANGE, alpha=0.08, lw=0)

    ax_wait.plot(waiting_ma.index, waiting_ma, color=BLUE, lw=2)
    ax_wait.set_ylim(0)
    ax_wait.set_title("Vessels in waiting clusters, all vessel types (30-day mean)", loc="left")
    ax_wait.text(pd.Timestamp("2021-05-15"), ax_wait.get_ylim()[1] * 0.96,
                 "2021–22 West Coast backlog", color=INK_MUTED, fontsize=9, va="top", ha="right")

    ax_grav.plot(gravity_ma.index, gravity_ma, color=ORANGE, lw=2)
    ax_grav.set_ylim(0)
    ax_grav.set_title("Gravity score (30-day mean)", loc="left")
    ax_grav.xaxis.set_major_locator(mdates.YearLocator())
    ax_grav.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_grav.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e3:.0f}k"))

    fig.suptitle("Port of Los Angeles / Long Beach: pipeline outputs, 2017–2022",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    path = OUT_DIR / "la_congestion_overview.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def pinn_fields() -> Path:
    """PINN-reconstructed density, speed and flow fields for one LA congestion episode."""
    df = pd.read_parquet("data/features/pinn_la_episodes_profiles.parquet")
    panels = [
        ("rho_hat", "Density ρ(x, t)  [vessels/km]", "Blues"),
        ("v_hat", "Speed v(x, t)  [knots]", "Greens"),
        ("flux_hat", "Flow q = ρ·v  [vessels·kn/km]", "Oranges"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (col, title, cmap) in zip(axes, panels):
        grid = df.pivot_table(index="x_km", columns="t_days", values=col)
        mesh = ax.pcolormesh(grid.columns, grid.index, grid.values, cmap=cmap, shading="auto")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Days since episode onset")
        ax.grid(False)
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(colors=INK_MUTED, labelsize=8)
    axes[0].set_ylabel("Distance along the channel [km]")
    fig.suptitle("Physics-informed neural network (LWR) — reconstructed traffic fields",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    path = OUT_DIR / "la_pinn_fields.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def results_ic() -> Path:
    """Baseline IC under the original and the corrected protocol, with the corrected interval."""
    res = pd.read_csv(md.OUT_DIR / "two_regime_results.csv")
    res = res[res["model"] == "Baseline"].set_index(["protocol", "target", "horizon"])
    cases = [(t, h) for t in ("MATX", "BDRY") for h in (5, 10, 21)]
    x, width = np.arange(len(cases)), 0.36
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for offset, protocol, color, label in ((-0.2, "original", "#b5b3ad", "Original protocol"),
                                           (0.2, "corrected", BLUE, "Corrected protocol, 95 % interval")):
        rows = [res.loc[(protocol, *case)] for case in cases]
        ic = np.array([r["IC_spearman"] for r in rows])
        ax.bar(x + offset, ic, width, color=color, label=label)
        if protocol == "corrected":
            low, high = (np.array([r[c] for r in rows]) for c in ("ci_low", "ci_high"))
            ax.errorbar(x + offset, ic, yerr=[ic - low, high - ic], fmt="none", ecolor=INK_MUTED, lw=1.2, capsize=3)
        else:
            for xi, value in zip(x + offset, ic):
                ax.text(xi, value + 0.006, f"{value:.2f}", ha="center", fontsize=8.5, color=INK_MUTED)
    ax.axhline(0, color=INK_MUTED, lw=0.8)
    ax.set_xticks(x, [f"{t}\n{h}-day" for t, h in cases])
    ax.set_ylabel("Spearman IC (walk-forward)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Forward returns of shipping equities from port congestion: no detectable signal", loc="left")
    fig.tight_layout()
    path = OUT_DIR / "results_ic.png"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for make in (anchorage, port_clusters, congestion_overview, pinn_fields, results_ic):
        print("saved", make())
