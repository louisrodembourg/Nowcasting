"""Merge the monthly Global Fishing Watch exports (suez_version/data/suez_*.csv) into fusion.csv."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

if __name__ == "__main__":
    paths = sorted(DATA_DIR.glob("suez_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No suez_*.csv in {DATA_DIR}")
    pd.concat([pd.read_csv(path) for path in paths], ignore_index=True).to_csv(DATA_DIR / "fusion.csv", index=False)
