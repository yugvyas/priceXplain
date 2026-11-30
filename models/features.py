"""
Model feature selection and cross-fitted predictions.

Shared by training (models/train.py) and the app, so both build the model's
input matrix the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.target_encoder import TargetEncoder

TARGET = "price"

# Columns that must never be model inputs: the target, anything computed from
# it, and identifiers.
LEAKY_OR_ID_COLUMNS = {
    TARGET,
    "price_per_sqft",      # = price / area_sqft
    "locality_encoded",    # target encodings are added per-fold by TargetEncoder
    "builder_encoded",
    "listing_id",
}


def to_model_target(price) -> np.ndarray:
    """Models are trained on log(price): prices are multiplicative (area × rate
    × premiums) and span ~250×, so raw-₹ squared error ignores cheap homes and
    can predict negative prices."""
    return np.log(np.asarray(price, dtype=float))


def predict_price(model, X) -> np.ndarray:
    """Predicted price in ₹ from a model trained on ``to_model_target``."""
    return np.exp(model.predict(X))


def base_feature_names(df: pd.DataFrame) -> list[str]:
    """Numeric, non-leaky columns from the processed dataset."""
    numeric = df.select_dtypes(include=[np.number]).columns
    return [c for c in numeric if c not in LEAKY_OR_ID_COLUMNS]


def make_encoder(df: pd.DataFrame) -> TargetEncoder:
    """Encoder for whichever categorical columns this dataset has."""
    candidates = {"locality_key": "locality_encoded", "builder": "builder_encoded"}
    columns = {c: name for c, name in candidates.items() if c in df.columns}
    return TargetEncoder(columns, prior_col="city" if "city" in df.columns else None)


def build_features(df: pd.DataFrame, encoder: TargetEncoder, feature_names: list[str]) -> pd.DataFrame:
    """Model input matrix for ``df`` using a fitted encoder, in ``feature_names`` order."""
    X = pd.concat([df, encoder.transform(df)], axis=1)
    for name in feature_names:
        if name not in X.columns:
            X[name] = 0  # e.g. a one-hot column with no rows in this slice
    return X[feature_names].fillna(0)


def crossfit_predict(df: pd.DataFrame, bundle: dict, feature_names: list[str]):
    """
    Price each listing with the fold model that never saw it during training.

    Returns (X, predictions, folds) aligned to ``df.index``. Listings not in
    the training data (fold -1) are priced by the fold-0 model.
    """
    fold_of = bundle["fold"]
    folds = df["listing_id"].map(fold_of).fillna(-1).astype(int)
    X = pd.DataFrame(index=df.index, columns=feature_names, dtype=float)
    preds = pd.Series(np.nan, index=df.index, dtype=float)
    for k, (model, enc_dict) in enumerate(zip(bundle["models"], bundle["encoders"])):
        mask = (folds == k) | ((folds == -1) & (k == 0))
        if not mask.any():
            continue
        Xk = build_features(df[mask], TargetEncoder.from_dict(enc_dict), feature_names)
        X.loc[mask] = Xk.values
        preds.loc[mask] = predict_price(model, Xk)
    return X, preds, folds.clip(lower=0)
