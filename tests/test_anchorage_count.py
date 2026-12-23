from datetime import datetime

import polars as pl

from src.clustering.anchorage_count import classify_vessels

ANCHORAGE = [[(33.0, -118.0), (33.0, -117.0), (34.0, -117.0), (34.0, -118.0)]]
TERMINALS = [[(33.8, -118.0), (33.8, -117.0), (34.0, -117.0), (34.0, -118.0)]]     # inside the anchorage box


def _fix(mmsi, hour, lat, sog, vessel_type):
    return {"MMSI": mmsi, "BaseDateTime": datetime(2021, 10, 2, hour), "LAT": lat, "LON": -117.5,
            "SOG": sog, "VesselType": vessel_type}


def test_only_stopped_cargo_and_tankers_in_the_anchorage_are_counted():
    fixes = pl.DataFrame([
        _fix(1, 1, 33.5, 12.0, 70), _fix(1, 9, 33.5, 0.1, 70),   # arrived, then stopped: counts
        _fix(2, 9, 33.5, 0.0, 89),                               # tanker: counts
        _fix(3, 9, 33.5, 0.0, 52),                               # tug
        _fix(4, 9, 33.5, 0.0, None),                             # unknown type
        _fix(5, 9, 33.5, 8.0, 75),                               # under way
        _fix(6, 9, 33.9, 0.0, 75),                               # at the terminal
        _fix(7, 9, 32.5, 0.0, 75),                               # stopped offshore, outside the polygon
    ])
    status = dict(classify_vessels(fixes, ANCHORAGE, TERMINALS).select("MMSI", "status").iter_rows())
    assert status == {1: "at_anchor", 2: "at_anchor", 3: "other", 4: "other", 5: "under_way",
                      6: "at_berth", 7: "stopped_elsewhere"}
