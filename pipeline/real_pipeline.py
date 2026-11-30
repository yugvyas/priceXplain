"""
Pipeline for the real listings dataset (scrapers/metro_housing.py).

load → clean (dedupe, sanity bounds, per-city price/sqft outliers)
     → features (amenities, coordinates, distance to centre, one-hot city)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config.settings import CITIES
from pipeline.feature_engineer import _haversine

logger = logging.getLogger(__name__)

MAX_BEDROOMS = 6            # 7–9 BHK: 16 listings, too few to learn from
AREA_BOUNDS = (250, 10_000)  # sq.ft
OUTLIER_MAD_Z = 3.0          # robust z-score cut on log(price per sqft)
MIN_LOCALITY_ROWS = 10       # localities smaller than this are judged against their city
MIN_MAD = 0.05               # floor so near-identical localities don't reject everything
MIN_PRICE_PER_SQFT = 1_500   # ₹; below any real 2020 price in these cities (their 1st
                             # percentiles are ₹1.4–2.3k). Catches errors in localities
                             # whose own data is half wrong (e.g. Greater Kailash).

# Cities whose source data is unusable. In these two, price barely relates to
# flat size (log price ~ log area correlation ≈ 0.17 Kolkata, ≈ 0.38 Mumbai,
# vs 0.6–0.9 elsewhere), consistent with prices attached to the wrong listings
# in the original scrape. A model trained on Kolkata alone does worse than
# predicting the average (log R² −0.08); Mumbai's typical error is 37%.
EXCLUDED_CITIES = {"Mumbai", "Kolkata"}


def clean_real(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop implausible listings: mostly mistyped areas or prices, which show up
    as absurd price-per-sqft values (e.g. ₹657/sqft or ₹1 lakh/sqft in Kharghar,
    where flats trade around ₹10k).

    Each listing's log(price/sqft) is compared with its *locality* (or its
    city, if the locality has < 10 listings) using a robust z-score,
    |x − median| / (1.4826 × MAD), and dropped above 3. City-level alone is
    too loose: Mumbai's genuine range (Kharghar to Worli) hides local errors.
    """
    out = df.copy()
    n0 = len(out)

    out = out[out["bedrooms"] <= MAX_BEDROOMS]
    out = out[out["area_sqft"].between(*AREA_BOUNDS)]
    out = out[out["price"] / out["area_sqft"] >= MIN_PRICE_PER_SQFT]
    n1 = len(out)

    log_ppsf = np.log(out["price"] / out["area_sqft"])
    key = out["city"] + "|" + out["locality"]

    def _center_spread(groups):
        med = log_ppsf.groupby(groups).transform("median")
        mad = (log_ppsf - med).abs().groupby(groups).transform("median")
        return med, mad

    loc_med, loc_mad = _center_spread(key)
    city_med, city_mad = _center_spread(out["city"])
    use_loc = key.map(key.value_counts()) >= MIN_LOCALITY_ROWS
    med = loc_med.where(use_loc, city_med)
    mad = loc_mad.where(use_loc, city_mad).clip(lower=MIN_MAD)
    z = (log_ppsf - med).abs() / (1.4826 * mad)
    out = out[z <= OUTLIER_MAD_Z]

    logger.info("Cleaning: %d → %d rows (%d bedroom/area/price-floor bounds, %d price/sqft outliers)",
                n0, len(out), n0 - n1, n1 - len(out))
    return out.reset_index(drop=True)


def add_features(df: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    """Engineer model and display columns. ``coords`` is the geocode cache."""
    out = df.copy()

    # Display only — never a model input (derived from price).
    out["price_per_sqft"] = out["price"] / out["area_sqft"]

    # Amenities: 72% of listings record none at all. Keep that as a flag and
    # treat unrecorded flags as 0, so "unknown" and "absent" stay separable.
    amen = [c for c in out.columns if c.startswith("amen_")]
    out["amenities_known"] = out[amen].notna().any(axis=1).astype(int)
    out[amen] = out[amen].fillna(0).astype(int)
    out["amenity_score"] = out[amen].sum(axis=1)

    # Coordinates from the geocode cache; unknown → city median, flagged.
    ok = coords[coords["status"] == "ok"][["city", "locality", "lat", "lng"]]
    out = out.merge(ok, on=["city", "locality"], how="left")
    out["geo_known"] = out["lat"].notna().astype(int)
    for col in ("lat", "lng"):
        city_median = out.groupby("city")[col].transform("median")
        fallback = out["city"].map({c: v[col] for c, v in CITIES.items()})
        out[col] = out[col].fillna(city_median).fillna(fallback)
    out["dist_to_cbd"] = [
        round(_haversine(lat, lng, CITIES[c]["lat"], CITIES[c]["lng"]), 2)
        for lat, lng, c in zip(out["lat"], out["lng"], out["city"])
    ]

    out = pd.concat([out, pd.get_dummies(out["city"], prefix="city", dtype=int)], axis=1)

    # Locality names repeat across cities ("Sector 6"), so encode city|locality.
    out["locality_key"] = out["city"] + "|" + out["locality"]
    out["title"] = out["bedrooms"].astype(str) + " BHK in " + out["locality"] + ", " + out["city"]
    out.insert(0, "listing_id", range(len(out)))
    return out
