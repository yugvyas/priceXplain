"""Tests for the real-listings loader, cleaning, features and encoder priors."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.real_pipeline import clean_real, add_features
from pipeline.target_encoder import TargetEncoder
from scrapers.metro_housing import _snake, amenity_label, load_metro_housing

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "metro_housing"


def test_snake_case_names():
    assert _snake("SwimmingPool") == "swimming_pool"
    assert _snake("24X7Security") == "security_24x7"
    assert _snake("Children'splayarea") == "childrens_play_area"
    assert amenity_label("amen_lift_available") == "Lift"
    assert amenity_label("amen_jogging_track") == "Jogging Track"


def _write_city_csvs(tmp_path):
    cols = ["Price", "Area", "Location", "No. of Bedrooms", "Resale", "Gymnasium", "SwimmingPool"]
    rows = [[5_000_000, 1000, "A", 2, 0, 1, 9],
            [5_000_000, 1000, "A", 2, 0, 1, 9],   # exact duplicate
            [6_000_000, 1200, "B", 3, 1, 9, 9]]
    for stem in ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]:
        pd.DataFrame(rows, columns=cols).to_csv(tmp_path / f"{stem}.csv", index=False)


def test_loader_maps_unknown_code_and_dedupes(tmp_path):
    _write_city_csvs(tmp_path)
    df = load_metro_housing(tmp_path)
    assert len(df) == 12                        # 2 unique rows × 6 cities
    assert set(df["city"]) >= {"Delhi NCR", "Kolkata"}
    a = df[(df.city == "Mumbai") & (df.locality == "A")].iloc[0]
    assert a["amen_gymnasium"] == 1 and np.isnan(a["amen_swimming_pool"])


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    area = rng.uniform(500, 2000, n)
    return pd.DataFrame({
        "price": area * rng.normal(8000, 800, n),
        "area_sqft": area,
        "locality": rng.choice(["A", "B"], n),
        "city": "Mumbai",
        "bedrooms": rng.integers(1, 4, n),
        "resale": rng.integers(0, 2, n),
        "amen_gymnasium": rng.choice([0.0, 1.0, np.nan], n),
    })


def test_clean_removes_price_per_sqft_outliers_and_bounds():
    df = _frame()
    bad = pd.DataFrame([
        {**df.iloc[0].to_dict(), "price": 1e9, "area_sqft": 600},   # ₹16 lakh/sqft
        {**df.iloc[0].to_dict(), "bedrooms": 9},
        {**df.iloc[0].to_dict(), "area_sqft": 100},
        {**df.iloc[0].to_dict(), "price": 2_000_000, "area_sqft": 7_000},  # ₹286/sqft
    ])
    out = clean_real(pd.concat([df, bad], ignore_index=True))
    assert len(out) <= len(df)
    assert out["price"].max() < 1e9 and out["bedrooms"].max() <= 6 and out["area_sqft"].min() >= 250
    assert (out["price"] / out["area_sqft"]).min() >= 1_500


def test_add_features_amenities_and_coords():
    df = _frame(20)
    coords = pd.DataFrame([{"city": "Mumbai", "locality": "A", "lat": 19.1, "lng": 72.9,
                            "status": "ok", "matched": "A, Mumbai"}])
    out = add_features(df, coords)
    assert out["amen_gymnasium"].isin([0, 1]).all()
    unknown = df["amen_gymnasium"].isna().values
    assert (out.loc[unknown, "amenities_known"] == 0).all()
    assert (out.loc[out.locality == "A", "geo_known"] == 1).all()
    assert (out.loc[out.locality == "B", "geo_known"] == 0).all()
    assert out[["lat", "lng", "dist_to_cbd"]].notna().all().all()
    assert (out["locality_key"] == "Mumbai|" + out["locality"]).all()


def test_encoder_city_prior():
    df = pd.DataFrame({
        "locality_key": ["M|a"] * 50 + ["M|rare"] + ["K|b"] * 50,
        "city": ["M"] * 51 + ["K"] * 50,
        "price_per_sqft": [20000.0] * 50 + [30000.0] + [5000.0] * 50,
    })
    enc = TargetEncoder({"locality_key": "locality_encoded"}, smoothing=10, prior_col="city").fit(df)
    # A one-listing Mumbai locality shrinks toward Mumbai (~20k), not all-India (~12.6k)
    assert enc.maps_["locality_key"]["M|rare"] > 19_000
    unseen = enc.transform(pd.DataFrame({"locality_key": ["K|new"], "city": ["K"]}))
    assert unseen.iloc[0, 0] == pytest.approx(5000.0)


@pytest.mark.skipif(not RAW.exists(), reason="real dataset not downloaded")
def test_real_dataset_loads():
    df = load_metro_housing()
    assert len(df) > 25_000
    assert df["city"].nunique() == 6
    assert not df.duplicated().any()
