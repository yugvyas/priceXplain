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
    not (ARTIFACTS / "crossfit.pkl").exists() or not DATA.exists(),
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


@pytest.fixture(scope="module")
def encoder():
    from pipeline.target_encoder import TargetEncoder
    return TargetEncoder.from_dict(json.loads((ARTIFACTS / "target_encoder.json").read_text()))


def _build(df, feature_names, encoder, **overrides):
    kwargs = dict(city="Hyderabad", locality="Gachibowli", bedrooms=2, area_sqft=1000,
                  resale=False, amenities=["amen_gymnasium", "amen_lift_available"])
    kwargs.update(overrides)
    return valuation.build_feature_vector(df, feature_names, encoder, **kwargs)


@needs_artifacts
def test_feature_vector_shape_and_order(df, feature_names, encoder):
    X = _build(df, feature_names, encoder)
    assert list(X.columns) == feature_names
    assert X.shape == (1, len(feature_names))
    assert not X.isna().any().any()


@needs_artifacts
def test_feature_vector_values(df, feature_names, encoder):
    row = _build(df, feature_names, encoder).iloc[0]
    assert row["city_Hyderabad"] == 1 and row["city_Chennai"] == 0
    assert row["amenity_score"] == 2 and row["amenities_known"] == 1
    assert row["amen_gymnasium"] == 1 and row["amen_swimming_pool"] == 0
    assert row["resale"] == 0
    assert "price_per_sqft" not in row.index
    assert row["locality_encoded"] == pytest.approx(encoder.maps_["locality_key"]["Hyderabad|Gachibowli"])
    assert 0 < row["dist_to_cbd"] < 60


@needs_artifacts
def test_feature_vector_no_amenities_means_unknown(df, feature_names, encoder):
    row = _build(df, feature_names, encoder, amenities=[]).iloc[0]
    assert row["amenities_known"] == 0 and row["amenity_score"] == 0


@needs_artifacts
def test_excluded_cities_are_absent(df):
    from pipeline.real_pipeline import EXCLUDED_CITIES
    assert not set(df["city"]) & EXCLUDED_CITIES


@needs_artifacts
def test_unseen_locality_falls_back_to_city_mean(df, feature_names, encoder):
    row = _build(df, feature_names, encoder, locality="Nowhere Nagar").iloc[0]
    assert row["locality_encoded"] == pytest.approx(encoder.prior_means_["Hyderabad"])
    assert row["geo_known"] == 0


@needs_artifacts
def test_valuation_prediction_is_plausible(df, feature_names, encoder):
    model = joblib.load(ARTIFACTS / "best_model.pkl")
    from models.features import predict_price
    small = float(predict_price(model, _build(df, feature_names, encoder, area_sqft=800))[0])
    big = float(predict_price(model, _build(df, feature_names, encoder, area_sqft=2500))[0])
    assert 1e6 < small < big < 1e9  # ₹10L … ₹100Cr, larger area costs more
    assert small > 0


@needs_artifacts
def test_crossfit_covers_every_listing(df, feature_names):
    from models.features import crossfit_predict
    bundle = joblib.load(ARTIFACTS / "crossfit.pkl")
    assert set(bundle["fold"]) == set(df["listing_id"])
    X, preds, folds = crossfit_predict(df, bundle, feature_names)
    assert preds.notna().all() and list(X.columns) == feature_names
    # Out-of-fold error can't be near zero on noisy data — if it is, a model
    # is scoring rows it was trained on.
    ape = (preds - df["price"]).abs() / df["price"]
    assert ape.mean() > 0.05
    # Log-price target: no negative prices, and cheap homes aren't neglected.
    # Median, not mean: real asking prices have a long tail of odd listings.
    assert (preds > 0).all()
    assert ape[df["price"] < 30e5].median() < 0.30


# ── Headless app run ─────────────────────────────────────────────────────

@needs_artifacts
def test_app_runs_without_exceptions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 3
    html = " ".join(m.value for m in at.markdown)
    assert "PriceXplain" in html and "Area statement" in html
    assert "Fair value" in html and "dim-row" in html          # deal explanation drawn
    assert "Fair asking price" in html                         # valuation updates live

    # Narrow the Deal Finder to one city and a higher threshold.
    at.segmented_control(key="df_city").set_value("Hyderabad").run()
    at.slider(key="df_threshold").set_value(40).run()
    assert not at.exception, at.exception
    assert "Site plan — Hyderabad" in " ".join(m.value for m in at.markdown)

    # Change the valuation; the stamp and explanation follow.
    at.selectbox(key="val_city").set_value("Chennai").run()
    at.number_input(key="val_area").set_value(1500).run()
    assert not at.exception, at.exception

    # Valuation → Yield hand-off sets the purchase price.
    at.button(key="val_to_yield").click().run()
    assert not at.exception, at.exception
    assert at.number_input(key="yield_price").value > 1_000_000
