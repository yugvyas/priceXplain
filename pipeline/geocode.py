"""
Geocode (city, locality) pairs with OpenStreetMap Nominatim, cached to CSV.

Run once (about 35 minutes for ~1,800 localities, at Nominatim's limit of one
request per second); results are committed so it never needs repeating:

    python -m pipeline.geocode

Only locality and city names are sent. Each lookup is restricted to a box
around the city centre; results outside it are rejected, so a same-named
place in another state can't slip in. Failed lookups are recorded and left
blank (the pipeline fills them with the city's median coordinates).
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

import pandas as pd

from config.settings import CITIES
from pipeline.feature_engineer import _haversine

logger = logging.getLogger(__name__)

CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "reference" / "locality_coords.csv"
FIELDS = ["city", "locality", "lat", "lng", "status", "matched"]

# Max distance (km) from the city centre a locality may be. Mumbai's listings
# reach Karjat / Palghar, so it gets a wider radius.
RADIUS_KM = {"Mumbai": 110}
DEFAULT_RADIUS_KM = 60
USER_AGENT = "real-estate-locality-geocoder/1.0"


def load_cache(path: Path = CACHE_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(path)


def _viewbox(city: str):
    c = CITIES[city]
    r_deg = RADIUS_KM.get(city, DEFAULT_RADIUS_KM) / 111.0
    return [(c["lat"] - r_deg, c["lng"] - r_deg), (c["lat"] + r_deg, c["lng"] + r_deg)]


def _within_city(city: str, lat: float, lng: float) -> bool:
    c = CITIES[city]
    return _haversine(lat, lng, c["lat"], c["lng"]) <= RADIUS_KM.get(city, DEFAULT_RADIUS_KM)


def _city_hint(city: str) -> str:
    return "Delhi" if city == "Delhi NCR" else city


def geocode_one(geocode, city: str, locality: str) -> dict:
    """Try 'locality, city' then bare 'locality', both bounded to the city box."""
    for query in (f"{locality}, {_city_hint(city)}", locality):
        try:
            loc = geocode(query, country_codes="in", viewbox=_viewbox(city), bounded=True)
        except Exception as e:  # network errors, timeouts
            logger.warning("lookup failed for %r: %s", query, e)
            continue
        if loc and _within_city(city, loc.latitude, loc.longitude):
            return {"city": city, "locality": locality, "lat": loc.latitude,
                    "lng": loc.longitude, "status": "ok", "matched": query}
    return {"city": city, "locality": locality, "lat": None, "lng": None,
            "status": "not_found", "matched": ""}


def geocode_all(pairs: pd.DataFrame, path: Path = CACHE_PATH) -> pd.DataFrame:
    """Geocode (city, locality) pairs not already in the cache; append as we go."""
    from geopy.extra.rate_limiter import RateLimiter
    from geopy.geocoders import Nominatim

    cache = load_cache(path)
    done = set(zip(cache["city"], cache["locality"]))
    todo = [(c, l) for c, l in pairs[["city", "locality"]].itertuples(index=False) if (c, l) not in done]
    logger.info("%d cached, %d to geocode", len(done), len(todo))
    if not todo:
        return cache

    geocode = RateLimiter(
        Nominatim(user_agent=USER_AGENT, timeout=15).geocode,
        min_delay_seconds=1.1, max_retries=2, error_wait_seconds=5,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, (city, locality) in enumerate(todo, 1):
            writer.writerow(geocode_one(geocode, city, locality))
            f.flush()
            if i % 50 == 0:
                logger.info("  %d / %d", i, len(todo))
    return load_cache(path)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    from scrapers.metro_housing import load_metro_housing

    from pipeline.real_pipeline import EXCLUDED_CITIES

    df = load_metro_housing()
    pairs = df[~df["city"].isin(EXCLUDED_CITIES)][["city", "locality"]].drop_duplicates()
    result = geocode_all(pairs)
    ok = (result["status"] == "ok").sum()
    logger.info("Done: %d / %d localities geocoded (%.0f%%)", ok, len(result), 100 * ok / max(len(result), 1))


if __name__ == "__main__":
    main()
