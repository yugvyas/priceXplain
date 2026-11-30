"""
Feature engineering for the processed listings DataFrame.
"""

import json
import logging
from datetime import datetime
from math import radians, cos, sin, asin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Geocoding cache (static lookup for known localities)
# --------------------------------------------------------------------------- #

_LOCALITY_COORDS: dict[str, tuple[float, float]] = {
    # Bangalore
    "Whitefield": (12.9698, 77.7500),
    "Koramangala": (12.9352, 77.6245),
    "Indiranagar": (12.9784, 77.6408),
    "HSR Layout": (12.9116, 77.6474),
    "Electronic City": (12.8399, 77.6770),
    "Marathahalli": (12.9591, 77.6974),
    "Sarjapur Road": (12.9070, 77.6840),
    "Jayanagar": (12.9308, 77.5838),
    "Hebbal": (13.0358, 77.5970),
    "Yelahanka": (13.1007, 77.5963),
    "Banashankari": (12.9255, 77.5468),
    "JP Nagar": (12.9063, 77.5857),
    "Bellandur": (12.9256, 77.6760),
    "Rajajinagar": (12.9887, 77.5536),
    # Mumbai
    "Bandra West": (19.0596, 72.8295),
    "Andheri West": (19.1364, 72.8296),
    "Andheri East": (19.1197, 72.8464),
    "Powai": (19.1176, 72.9060),
    "Worli": (19.0176, 72.8152),
    "Goregaon East": (19.1663, 72.8526),
    "Thane West": (19.2183, 72.9781),
    "Navi Mumbai": (19.0330, 73.0297),
    "Malad West": (19.1864, 72.8484),
    "Borivali West": (19.2307, 72.8567),
    "Kandivali East": (19.2070, 72.8710),
    "Chembur": (19.0522, 72.9005),
    "Mulund West": (19.1726, 72.9429),
    # Pune
    "Kothrud": (18.5074, 73.8077),
    "Hinjewadi": (18.5912, 73.7390),
    "Baner": (18.5590, 73.7868),
    "Wakad": (18.5996, 73.7627),
    "Viman Nagar": (18.5679, 73.9143),
    "Hadapsar": (18.5089, 73.9260),
    "Kharadi": (18.5511, 73.9407),
    "Aundh": (18.5582, 73.8083),
    "Kondhwa": (18.4677, 73.8955),
    "Pimpri-Chinchwad": (18.6279, 73.8009),
    "Magarpatta": (18.5141, 73.9280),
    "Koregaon Park": (18.5362, 73.8930),
    # Hyderabad
    "Gachibowli": (17.4401, 78.3489),
    "HITEC City": (17.4435, 78.3772),
    "Madhapur": (17.4486, 78.3908),
    "Kondapur": (17.4700, 78.3522),
    "Kukatpally": (17.4849, 78.3942),
    "Banjara Hills": (17.4119, 78.4350),
    "Jubilee Hills": (17.4318, 78.4072),
    "Manikonda": (17.4005, 78.3827),
    "Uppal": (17.3984, 78.5586),
    "Miyapur": (17.4969, 78.3534),
    "Begumpet": (17.4441, 78.4679),
    "Secunderabad": (17.4399, 78.4983),
    # Delhi NCR
    "Dwarka": (28.5921, 77.0460),
    "Noida Sector 150": (28.4600, 77.3600),
    "Gurgaon Sector 56": (28.4232, 77.0703),
    "Greater Noida": (28.4744, 77.5040),
    "Gurgaon Golf Course Road": (28.4411, 77.1025),
    "Vasant Kunj": (28.5207, 77.1532),
    "Saket": (28.5244, 77.2066),
    "Rohini": (28.7495, 77.0565),
    "Ghaziabad": (28.6692, 77.4538),
    "Faridabad": (28.4089, 77.3178),
    "Indirapuram": (28.6421, 77.3579),
    "Noida Sector 62": (28.6276, 77.3651),
    "Greater Kailash": (28.5485, 77.2340),
    # Chennai
    "Adyar": (13.0067, 80.2566),
    "Anna Nagar": (13.0860, 80.2101),
    "T Nagar": (13.0418, 80.2341),
    "Velachery": (12.9815, 80.2180),
    "OMR": (12.9165, 80.2274),
    "Porur": (13.0382, 80.1565),
    "Tambaram": (12.9249, 80.1000),
    "Sholinganallur": (12.9010, 80.2279),
    "Perambur": (13.1130, 80.2340),
    "Guindy": (13.0067, 80.2206),
    "Thiruvanmiyur": (12.9830, 80.2594),
    "Chromepet": (12.9516, 80.1399),
}


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return distance in kilometres between two (lat, lon) points."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * 6371 * asin(sqrt(a))


def _geocode_locality(locality: str) -> tuple[float | None, float | None]:
    """Return (lat, lng) for a locality from the static cache."""
    coords = _LOCALITY_COORDS.get(locality)
    if coords:
        return coords
    return (None, None)


# --------------------------------------------------------------------------- #
# Main feature engineering function
# --------------------------------------------------------------------------- #

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features to the cleaned+imputed DataFrame.

    New columns
    -----------
    price_per_sqft, amenity_score, floor_ratio, is_top_floor, is_ground_floor,
    age_bucket, listing_age_days, lat, lng, dist_to_cbd,
    locality_encoded, builder_encoded,
    city_<X> (one-hot), property_type_<X> (one-hot),
    furnishing_encoded (ordinal).
    """
    from config.settings import CITIES

    out = df.copy()
    n_before_cols = len(out.columns)
    logger.info("Engineering features on %d rows, %d cols …", len(out), n_before_cols)

    # ---- price_per_sqft -------------------------------------------------- #
    out["price_per_sqft"] = np.where(
        out["area_sqft"] > 0,
        out["price"] / out["area_sqft"],
        np.nan,
    )

    # ---- amenity_score --------------------------------------------------- #
    if "amenities" in out.columns:
        out["amenity_score"] = out["amenities"].apply(
            lambda x: len(str(x).split(",")) if pd.notna(x) and str(x).strip() else 0
        )
    else:
        out["amenity_score"] = 0

    # ---- floor_ratio, is_top_floor, is_ground_floor ---------------------- #
    out["floor_ratio"] = np.where(
        out["total_floors"].notna() & (out["total_floors"] > 0),
        out["floor_num"] / out["total_floors"],
        np.nan,
    )
    out["is_top_floor"] = (
        (out["floor_num"] == out["total_floors"]) & out["floor_num"].notna()
    ).astype(int)
    out["is_ground_floor"] = ((out["floor_num"] == 0) & out["floor_num"].notna()).astype(int)

    # ---- age_bucket ------------------------------------------------------ #
    bins = [-0.1, 0, 1, 5, 10, 100]
    labels = ["Under Construction", "0-1y", "1-5y", "5-10y", "10y+"]
    out["age_bucket"] = pd.cut(out["age_years"], bins=bins, labels=labels, right=True)

    # ---- listing_age_days ------------------------------------------------ #
    if "posted_date" in out.columns:
        ref_date = datetime.now()
        out["listing_age_days"] = out["posted_date"].apply(
            lambda x: _parse_listing_age(x, ref_date)
        )
    else:
        out["listing_age_days"] = 0

    # ---- Geocode → lat, lng, dist_to_cbd -------------------------------- #
    if "locality" in out.columns:
        coords = out["locality"].apply(_geocode_locality)
        out["lat"] = coords.apply(lambda c: c[0])
        out["lng"] = coords.apply(lambda c: c[1])
    else:
        out["lat"] = np.nan
        out["lng"] = np.nan

    if "city" in out.columns:
        out["dist_to_cbd"] = out.apply(
            lambda row: _compute_dist_to_cbd(row, CITIES), axis=1
        )
    else:
        out["dist_to_cbd"] = np.nan

    # ---- Target encoding: locality and builder --------------------------- #
    if "price_per_sqft" in out.columns and "locality" in out.columns:
        locality_means = out.groupby("locality")["price_per_sqft"].transform("mean")
        out["locality_encoded"] = locality_means

    if "price_per_sqft" in out.columns and "builder" in out.columns:
        builder_means = out.groupby("builder")["price_per_sqft"].transform("mean")
        out["builder_encoded"] = builder_means

    # ---- One-hot encode city --------------------------------------------- #
    if "city" in out.columns:
        city_dummies = pd.get_dummies(out["city"], prefix="city", dtype=int)
        out = pd.concat([out, city_dummies], axis=1)

    # ---- One-hot encode property_type ------------------------------------ #
    if "property_type" in out.columns:
        pt_dummies = pd.get_dummies(out["property_type"], prefix="property_type", dtype=int)
        out = pd.concat([out, pt_dummies], axis=1)

    # ---- Ordinal encode furnishing --------------------------------------- #
    furnishing_map = {
        "Unfurnished": 0,
        "Semi-Furnished": 1,
        "Fully Furnished": 2,
        "Unknown": -1,
    }
    if "furnishing" in out.columns:
        out["furnishing_encoded"] = out["furnishing"].map(furnishing_map).fillna(-1).astype(int)

    logger.info(
        "Feature engineering done: %d → %d columns.",
        n_before_cols,
        len(out.columns),
    )
    return out


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _parse_listing_age(date_str, ref_date: datetime) -> int:
    """Parse a date string and return days since that date."""
    if not isinstance(date_str, str) or not date_str.strip():
        return 0
    for fmt in ("%b %d, %Y", "%d %b %Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            dt = datetime.strptime(date_str.strip(), fmt)
            return max(0, (ref_date - dt).days)
        except ValueError:
            continue
    return 0


def _compute_dist_to_cbd(row, cities: dict) -> float | None:
    """Compute haversine distance from listing to city CBD."""
    lat, lng = row.get("lat"), row.get("lng")
    city = row.get("city")
    if pd.isna(lat) or pd.isna(lng) or city not in cities:
        return None
    cbd = cities[city]
    return round(_haversine(lat, lng, cbd["lat"], cbd["lng"]), 2)
