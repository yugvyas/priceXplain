"""
Cached loaders for model artifacts and data, shared by app.py and the tabs.
"""

import json
from pathlib import Path

import joblib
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
