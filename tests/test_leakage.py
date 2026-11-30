"""Guards against target leakage in features, encodings and imputation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.imputer import impute_missing
from pipeline.target_encoder import TargetEncoder
from models.features import LEAKY_OR_ID_COLUMNS, base_feature_names

ROOT = Path(__file__).resolve().parent.parent
FEATURES_JSON = ROOT / "models" / "artifacts" / "feature_names.json"
COLS = {"locality": "locality_encoded", "builder": "builder_encoded"}


def _frame():
    return pd.DataFrame({
        "locality": ["A", "A", "A", "B", "C"],
        "builder": ["X", "X", "Y", "Y", "Y"],
        "price_per_sqft": [100.0, 200.0, 300.0, 1000.0, 5000.0],
    })


# ── Target encoder ───────────────────────────────────────────────────────

def test_encoder_smooths_toward_global_mean():
    df = _frame()
    enc = TargetEncoder(COLS, smoothing=2).fit(df)
    g = df["price_per_sqft"].mean()
    assert enc.global_mean_ == pytest.approx(g)
    # A: 3 rows summing 600 → (600 + 2g) / 5
    assert enc.maps_["locality"]["A"] == pytest.approx((600 + 2 * g) / 5)


def test_encoder_unseen_category_gets_global_mean():
    enc = TargetEncoder(COLS).fit(_frame())
    out = enc.transform(pd.DataFrame({"locality": ["Nowhere"], "builder": ["Nobody"]}))
    assert out.iloc[0].tolist() == pytest.approx([enc.global_mean_] * 2)


def test_oof_encoding_never_uses_own_row():
    # Every locality is unique, so an encoding that saw its own row would
    # pull toward that row's price; out-of-fold it can only be a prior.
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "locality": [f"L{i}" for i in range(50)],
        "builder": ["Same"] * 50,
        "price_per_sqft": rng.uniform(1_000, 50_000, 50),
    })
    oof = TargetEncoder(COLS, smoothing=1).fit_transform_oof(df, n_splits=5)
    in_sample = TargetEncoder(COLS, smoothing=1).fit(df).transform(df)
    own = df["price_per_sqft"]
    assert abs(np.corrcoef(in_sample["locality_encoded"], own)[0, 1]) > 0.99
    assert abs(np.corrcoef(oof["locality_encoded"], own)[0, 1]) < 0.5


def test_encoder_roundtrips_through_dict():
    enc = TargetEncoder(COLS).fit(_frame())
    clone = TargetEncoder.from_dict(json.loads(json.dumps(enc.to_dict())))
    pd.testing.assert_frame_equal(enc.transform(_frame()), clone.transform(_frame()))


# ── Feature selection ────────────────────────────────────────────────────

def test_base_features_exclude_target_and_derivatives():
    df = pd.DataFrame({c: [1.0] for c in ["price", "price_per_sqft", "locality_encoded",
                                          "builder_encoded", "listing_id", "area_sqft", "bedrooms"]})
    assert base_feature_names(df) == ["area_sqft", "bedrooms"]


@pytest.mark.skipif(not FEATURES_JSON.exists(), reason="model not trained")
def test_trained_model_features_have_no_leaky_columns():
    names = json.loads(FEATURES_JSON.read_text())
    assert not (set(names) & {"price", "price_per_sqft", "listing_id"})
    # The encodings are present, but come from the train-only encoder.
    assert "locality_encoded" in names


# ── Imputation ───────────────────────────────────────────────────────────

def test_imputation_does_not_depend_on_price():
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({
        "price": rng.uniform(1e6, 1e8, n),
        "bedrooms": rng.integers(1, 5, n).astype(float),
        "bathrooms": rng.integers(1, 4, n).astype(float),
        "area_sqft": rng.uniform(500, 3000, n),
        "age_years": rng.uniform(0, 15, n),
        "furnishing": ["Unfurnished"] * n,
        "builder": ["X"] * n,
    })
    df.loc[:9, "age_years"] = np.nan
    shuffled_price = df.assign(price=rng.permutation(df["price"].values))
    a = impute_missing(df)["age_years"]
    b = impute_missing(shuffled_price)["age_years"]
    pd.testing.assert_series_equal(a, b)
