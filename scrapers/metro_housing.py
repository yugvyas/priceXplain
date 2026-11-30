"""
Loader for the real listings dataset.

Source: "Housing Prices in Metropolitan Areas of India" (Kaggle, ruchi798),
licence CC0 (public domain). About 33k listings scraped around 2020, one CSV
per city. Download the zip from
https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india
and unzip it into data/raw/metro_housing/.

Columns: Price, Area, Location, No. of Bedrooms, Resale, then 35 amenity
flags coded 1 = yes, 0 = no, 9 = not recorded.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "metro_housing"

# File name → city name used across the project
CITY_FILES = {
    "Bangalore": "Bangalore",
    "Chennai": "Chennai",
    "Delhi": "Delhi NCR",   # includes Noida / Gurgaon-road listings
    "Hyderabad": "Hyderabad",
    "Kolkata": "Kolkata",
    "Mumbai": "Mumbai",
}

UNKNOWN_CODE = 9


def _snake(name: str) -> str:
    """'24X7Security' → 'security_24x7', "Children'splayarea" → 'childrens_play_area'."""
    special = {
        "24X7Security": "security_24x7",
        "Children'splayarea": "childrens_play_area",
        "Gasconnection": "gas_connection",
        "BED": "bed",
        "AC": "ac",
        "TV": "tv",
        "ATM": "atm",
    }
    if name in special:
        return special[name]
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


_LABELS = {
    "security_24x7": "24x7 Security", "childrens_play_area": "Children's Play Area",
    "ac": "AC", "tv": "TV", "atm": "ATM", "lift_available": "Lift",
    "gas_connection": "Piped Gas", "bed": "Bed (furnished)",
}


def amenity_label(col: str) -> str:
    """'amen_swimming_pool' → 'Swimming Pool'."""
    key = col.removeprefix("amen_")
    return _LABELS.get(key, key.replace("_", " ").title())


def amenity_columns(raw_columns) -> list[str]:
    """Raw amenity column names: everything after the five core columns."""
    core = {"Price", "Area", "Location", "No. of Bedrooms", "Resale"}
    return [c for c in raw_columns if c not in core]


def load_metro_housing(raw_dir: str | Path = RAW_DIR) -> pd.DataFrame:
    """
    Load all city CSVs into one standardised DataFrame.

    Output columns: price, area_sqft, locality, city, bedrooms, resale,
    amen_<name> (1/0, NaN when not recorded). Exact duplicate rows are dropped.
    """
    raw_dir = Path(raw_dir)
    frames = []
    for stem, city in CITY_FILES.items():
        path = raw_dir / f"{stem}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — download the Kaggle dataset and unzip it into {raw_dir}"
            )
        frames.append(pd.read_csv(path).assign(city=city))
    raw = pd.concat(frames, ignore_index=True)

    amen_raw = amenity_columns(raw.columns.drop("city"))
    out = pd.DataFrame({
        "price": raw["Price"].astype(float),
        "area_sqft": raw["Area"].astype(float),
        "locality": raw["Location"].astype(str).str.strip(),
        "city": raw["city"],
        "bedrooms": raw["No. of Bedrooms"].astype(int),
        "resale": raw["Resale"].astype(int),
    })
    for col in amen_raw:
        out[f"amen_{_snake(col)}"] = raw[col].replace(UNKNOWN_CODE, np.nan).astype(float)

    return out.drop_duplicates().reset_index(drop=True)
