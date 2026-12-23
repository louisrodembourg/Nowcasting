"""
Daily count of cargo ships and tankers stopped at the anchorage.

Why a second congestion measure. `waiting_vessels` (manifold pipeline) counts every AIS
transponder, tugs and pleasure craft included, and a cluster is "waiting" as a whole as soon
as one of its vessels touches the anchorage polygon. On 2 October 2021 it gives 119 vessels,
between 26 the day before and 32 the day after. It also depends on the zones selected each
year: their share of the traffic jumps from 24 % to 95 % on 1 January 2023.

This count has one fixed definition: vessels of AIS type 70-89 whose last position of the day
is inside the anchorage, outside the terminals, at less than 1 knot.

The VesselType field follows another coding before 2018 in the NOAA files (the share of types
80-89 is close to zero in 2017), so earlier days are skipped.

Usage (from the repository root):
    python src/clustering/anchorage_count.py --location la --start 2018-01-01 --end 2024-10-31
Writes data/features/<location>_anchorage_count.parquet.
"""
import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.path import Path as Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.clustering.hdbscan_daily import _load_geojson_polygons  # noqa: E402
from src.ingestion.download import LOCATIONS  # noqa: E402

log = logging.getLogger(__name__)

CARGO_TANKER = (70, 89)
STATIONARY_KNOTS = 1.0
FIRST_DAY = date(2018, 1, 1)


def _inside(points: np.ndarray, polygons: list) -> np.ndarray:
    """True for each (lat, lon) inside at least one polygon."""
    return np.any([Polygon(polygon).contains_points(points) for polygon in polygons], axis=0)


def classify_vessels(fixes: pl.DataFrame, anchorage: list, terminals: list) -> pl.DataFrame:
    """
    Last position of each vessel and its status: other, under_way, at_berth, at_anchor,
    stopped_elsewhere. Only cargo ships and tankers get a status other than "other".
    """
    last = fixes.sort("BaseDateTime").group_by("MMSI", maintain_order=True).last()
    points = last.select("LAT", "LON").to_numpy()
    large = last["VesselType"].fill_null(0).is_between(*CARGO_TANKER).to_numpy()
    stopped = (last["SOG"].fill_null(0) < STATIONARY_KNOTS).to_numpy()
    berthed = _inside(points, terminals)
    status = np.select(
        [~large, ~stopped, berthed, _inside(points, anchorage)],
        ["other", "under_way", "at_berth", "at_anchor"], default="stopped_elsewhere",
    )
    return last.select("MMSI", "LAT", "LON").with_columns(pl.Series("status", status))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--location", default="la", choices=list(LOCATIONS))
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    anchorage = _load_geojson_polygons(Path(f"data/features/{args.location}_waiting_zones.geojson"))
    terminals = _load_geojson_polygons(Path(f"data/zones/{args.location}_docked.geojson"))
    folder, prefix = LOCATIONS[args.location]["out_dir"], LOCATIONS[args.location]["prefix"]
    if args.start < FIRST_DAY:
        log.warning("Days before %s are skipped: other VesselType coding", FIRST_DAY)

    rows, day = [], max(args.start, FIRST_DAY)
    while day <= args.end:
        path = folder / f"{prefix}_{day:%Y_%m_%d}.parquet"
        if path.exists():
            fixes = pl.read_parquet(path, columns=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "VesselType"])
            status = classify_vessels(fixes, anchorage, terminals)["status"]
            rows.append({"date": day, "at_anchor": int((status == "at_anchor").sum()),
                         "cargo_tankers": int((status != "other").sum()), "all_vessels": len(status)})
        day += timedelta(days=1)

    out = Path(f"data/features/{args.location}_anchorage_count.parquet")
    pl.DataFrame(rows).write_parquet(out)
    log.info("%d days saved to %s", len(rows), out)


if __name__ == "__main__":
    main()
