"""Tests for the Streamlit app: page logic and a headless smoke run."""

import importlib
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "models" / "artifacts"
DATA = ROOT / "data" / "processed" / "listings_processed.csv"

valuation = importlib.import_module("app.pages.02_valuation")
yield_page = importlib.import_module("app.pages.03_yield")

needs_artifacts = pytest.mark.skipif(
    not (ARTIFACTS / "best_model.pkl").exists() or not DATA.exists(),
    reason="model artifacts / processed data not generated",
)


# ── Yield ────────────────────────────────────────────────────────────────

def test_yield_metrics_spec_defaults():
    m = yield_page.compute_yield_metrics(10_000_000, 30_000, 5_000, 15_000, 10_000)
    assert m["gross_yield"] == pytest.approx(3.6)
    # 360k rent - 60k maint - 15k tax - 10k insurance = 275k
    assert m["net_yield"] == pytest.approx(2.75)
    assert m["price_to_rent"] == pytest.approx(10_000_000 / 360_000)
    assert m["payback_years"] == pytest.approx(10_000_000 / 275_000)


def test_yield_metrics_unprofitable_and_zero_rent():
    m = yield_page.compute_yield_metrics(10_000_000, 0, 5_000, 15_000, 10_000)
    assert m["gross_yield"] == 0
    assert m["net_yield"] < 0
    assert math.isinf(m["price_to_rent"])
    assert math.isinf(m["payback_years"])


@pytest.mark.parametrize("net,css", [(4.0, "verdict-good"), (3.5, "verdict-avg"),
                                     (2.0, "verdict-avg"), (1.99, "verdict-bad")])
def test_yield_verdict_thresholds(net, css):
    assert yield_page.yield_verdict(net)[0] == css


# ── Valuation feature vector ─────────────────────────────────────────────

@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def feature_names():
    return json.loads((ARTIFACTS / "feature_names.json").read_text())


def _build(df, feature_names, **overrides):
    kwargs = dict(city="Bangalore", locality="Whitefield", bedrooms=3, area_sqft=1500,
                  furnishing="Semi-Furnished", age_years=5, floor_num=5, total_floors=15,
                  amenities=["Gym", "Lift"], property_type="Apartment")
    kwargs.update(overrides)
    return valuation.build_feature_vector(df, feature_names, **kwargs)


@needs_artifacts
def test_feature_vector_shape_and_order(df, feature_names):
    X = _build(df, feature_names)
    assert list(X.columns) == feature_names
    assert X.shape == (1, len(feature_names))
    assert not X.isna().any().any()


@needs_artifacts
def test_feature_vector_values(df, feature_names):
    row = _build(df, feature_names).iloc[0]
    assert row["city_Bangalore"] == 1 and row["city_Mumbai"] == 0
    assert row["property_type_Apartment"] == 1 and row["property_type_Villa"] == 0
    assert row["amenity_score"] == 2
    assert row["furnishing_encoded"] == 1
    assert row["floor_ratio"] == pytest.approx(5 / 15)
    assert row["is_top_floor"] == 0 and row["is_ground_floor"] == 0
    wf = df[df["locality"] == "Whitefield"]
    assert row["price_per_sqft"] == pytest.approx(wf["price_per_sqft"].mean())
    assert 0 < row["dist_to_cbd"] < 30


@needs_artifacts
def test_feature_vector_floor_above_total_is_clamped(df, feature_names):
    row = _build(df, feature_names, floor_num=20, total_floors=10).iloc[0]
    assert row["floor_num"] == 10 and row["is_top_floor"] == 1


@needs_artifacts
def test_valuation_prediction_is_plausible(df, feature_names):
    model = joblib.load(ARTIFACTS / "best_model.pkl")
    small = float(model.predict(_build(df, feature_names, area_sqft=800))[0])
    big = float(model.predict(_build(df, feature_names, area_sqft=2500))[0])
    assert 1e6 < small < big < 1e9  # ₹10L … ₹100Cr, larger area costs more


# ── Headless app run ─────────────────────────────────────────────────────

@needs_artifacts
def test_app_runs_without_exceptions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 3

    # Submit the valuation form with defaults.
    for b in at.button:
        if b.label == "Estimate Fair Price":
            b.click()
    at.run()
    assert not at.exception, at.exception
    assert any("price-big" in m.value for m in at.markdown)

    # Map view on the Deal Finder.
    at.radio(key="deal_view").set_value("Both").run()
    assert not at.exception, at.exception
