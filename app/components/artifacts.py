"""
Cached loaders for model artifacts and data, shared by app.py and the tabs.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from pipeline.target_encoder import TargetEncoder

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "models" / "artifacts"
DATA_PATH = ROOT / "data" / "processed" / "listings_processed.csv"

REQUIRED = [
    ARTIFACTS / "best_model.pkl",
    ARTIFACTS / "feature_names.json",
    ARTIFACTS / "target_encoder.json",
    ARTIFACTS / "crossfit.pkl",
    DATA_PATH,
]


def missing_files() -> list[Path]:
    return [p for p in REQUIRED if not p.exists()]


@st.cache_resource
def load_model():
    return joblib.load(ARTIFACTS / "best_model.pkl")


@st.cache_resource
def load_explainer():
    # Rebuilt from the model (about a second) rather than unpickled: one less
    # version-fragile artifact, and identical to what training creates.
    # None if the best model isn't tree-based; the tabs then skip SHAP.
    try:
        return shap.TreeExplainer(load_model())
    except Exception:
        return None


@st.cache_resource
def load_encoder() -> TargetEncoder:
    with open(ARTIFACTS / "target_encoder.json") as f:
        return TargetEncoder.from_dict(json.load(f))


@st.cache_resource
def load_crossfit() -> dict:
    return joblib.load(ARTIFACTS / "crossfit.pkl")


@st.cache_resource
def load_fold_explainers() -> list:
    return [shap.TreeExplainer(m) for m in load_crossfit()["models"]]


@st.cache_data
def load_feature_names() -> list[str]:
    with open(ARTIFACTS / "feature_names.json") as f:
        return json.load(f)


@st.cache_data
def load_model_metrics() -> dict:
    path = ARTIFACTS / "model_comparison.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner="Pricing every listing…")
def scored_listings() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Every listing priced by the fold model that never saw it (cross-fitted),
    plus the feature matrix each was priced from. Computed once per session.
    """
    from models.features import crossfit_predict

    df = load_data()
    X, preds, folds = crossfit_predict(df, load_crossfit(), load_feature_names())
    df = df.assign(predicted_price=preds.values, fold=folds.values)
    df["gap_pct"] = (df["predicted_price"] - df["price"]) / df["predicted_price"] * 100
    return df, X.astype(float)


@st.cache_data(show_spinner=False, max_entries=64)
def fold_shap(listing_ids: tuple[int, ...]) -> dict[int, tuple[list[float], float]]:
    """SHAP values (log-price units) and base value per listing, from its own
    fold model, so explanations always match the price shown."""
    df, X = scored_listings()
    explainers = load_fold_explainers()
    rows = df[df["listing_id"].isin(listing_ids)]
    out: dict[int, tuple[list[float], float]] = {}
    for fold, part in rows.groupby("fold"):
        exp = explainers[int(fold)]
        sv = exp.shap_values(X.loc[part.index].values)
        base = float(np.ravel(exp.expected_value)[0])
        for lid, row_sv in zip(part["listing_id"], np.atleast_2d(sv)):
            out[int(lid)] = (row_sv.tolist(), base)
    return out
