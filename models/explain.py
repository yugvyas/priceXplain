"""
SHAP explainability — global plots, local explanations, natural-language summaries.
"""

import numpy as np
import pandas as pd
import shap
import joblib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Create explainer ─────────────────────────────────────────────────────────

def create_explainer(model, X_train):
    """Return a shap.TreeExplainer for *model*."""
    return shap.TreeExplainer(model)


# ── Global explanations ─────────────────────────────────────────────────────

def global_explanations(explainer, X_test, save_dir):
    """Generate global SHAP plots and save to *save_dir*."""
    os.makedirs(save_dir, exist_ok=True)
    # Dependence plots are per top feature, so clear the previous model's set.
    for old in os.listdir(save_dir):
        if old.startswith("shap_dep_") and old.endswith(".png"):
            os.remove(os.path.join(save_dir, old))
    print("Computing SHAP values (this may take a minute)…")
    shap_values = explainer.shap_values(X_test)

    # 1. Beeswarm summary plot
    fig = plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test, show=False, max_display=20)
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_summary_beeswarm.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  → {path}")

    # 2. Feature importance bar chart
    fig = plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  → {path}")

    # 3. Dependence plots for top 5 features
    mean_abs = np.abs(shap_values).mean(axis=0)
    top5_idx = np.argsort(mean_abs)[::-1][:5]
    feature_names = X_test.columns.tolist() if hasattr(X_test, "columns") else [f"f{i}" for i in range(X_test.shape[1])]
    for idx in top5_idx:
        fig = plt.figure(figsize=(10, 6))
        shap.dependence_plot(idx, shap_values, X_test, show=False)
        plt.tight_layout()
        fname = feature_names[idx].replace("/", "_").replace(" ", "_")
        path = os.path.join(save_dir, f"shap_dep_{fname}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"  → {path}")

    return shap_values


# ── Local explanation ────────────────────────────────────────────────────────

def local_explanation(explainer, X_single, feature_names):
    """
    Explain a single prediction (values are in log-price units).
    Returns dict with shap_values, base_value, feature_contributions.
    """
    sv = explainer.shap_values(X_single)
    if isinstance(sv, list):
        sv = sv[0]
    sv = np.array(sv).flatten()
    base = float(explainer.expected_value) if np.isscalar(explainer.expected_value) else float(explainer.expected_value[0])

    contribs = sorted(
        zip(feature_names, sv.tolist()),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    return {
        "shap_values": sv.tolist(),
        "base_value": base,
        "feature_contributions": contribs,
    }


# ── Natural-language explanation ─────────────────────────────────────────────

def _fmt_price(val):
    """Format an Indian-style price string."""
    sign = "−" if val < 0 else ""  # true minus
    abs_val = abs(val)
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val/1e7:.2f} Cr"
    elif abs_val >= 1e5:
        return f"{sign}₹{abs_val/1e5:.1f}L"
    elif abs_val >= 1e3:
        return f"{sign}₹{abs_val/1e3:.0f}K"
    else:
        return f"{sign}₹{abs_val:.0f}"


def _fmt_pct(log_effect):
    """Format a log-price SHAP value as a signed % effect on price."""
    return f"{(np.exp(log_effect) - 1) * 100:+.0f}%"


def generate_explanation_text(shap_data, listing_info):
    """
    Produce a natural-language paragraph explaining the prediction.

    Parameters
    ----------
    shap_data : dict returned by local_explanation
    listing_info : dict with keys like bhk, locality, city, listed_price, predicted_price

    The model predicts log(price), so each SHAP value is a multiplicative
    effect: e^v − 1 is the % change it makes to the price.
    """
    bhk = listing_info.get("bhk", "?")
    locality = listing_info.get("locality", "unknown locality")
    city = listing_info.get("city", "")
    listed = listing_info.get("listed_price")
    predicted = listing_info.get("predicted_price")

    contribs = shap_data["feature_contributions"][:8]  # top 8

    positive = [(n, v) for n, v in contribs if v > 0]
    negative = [(n, v) for n, v in contribs if v < 0]

    parts = []
    # Opening sentence
    loc_str = f" in {locality}" if locality else ""
    city_str = f", {city}" if city else ""
    if listed is not None and predicted is not None:
        parts.append(
            f"This {bhk}BHK{loc_str}{city_str} is listed at {_fmt_price(listed)} "
            f"but our model predicts {_fmt_price(predicted)}."
        )
    else:
        # Use the full SHAP sum, not just the top-8 contributors shown below.
        fair = predicted if predicted is not None else np.exp(shap_data["base_value"] + sum(shap_data["shap_values"]))
        parts.append(
            f"This {bhk}BHK{loc_str}{city_str} has a predicted fair value of "
            f"{_fmt_price(fair)}."
        )

    # Drivers
    if positive:
        drivers = ", ".join(
            f"{_pretty_feature(n)} ({_fmt_pct(v)})" for n, v in positive[:4]
        )
        parts.append(f"Key factors driving the prediction higher: {drivers}.")

    if negative:
        offsets = ", ".join(
            f"{_pretty_feature(n)} ({_fmt_pct(v)})" for n, v in negative[:4]
        )
        parts.append(f"Factors pulling the price down: {offsets}.")

    return " ".join(parts)


def _pretty_feature(name):
    """Human-readable feature name."""
    if name.startswith("amen_"):
        from scrapers.metro_housing import amenity_label
        return amenity_label(name).lower()
    if name.startswith("city_"):
        return f"city ({name[5:]})"
    if name.startswith("property_type_"):
        return f"property type ({name[14:]})"
    mapping = {
        "area_sqft": "floor area",
        "bedrooms": "number of bedrooms",
        "bathrooms": "number of bathrooms",
        "age": "building age",
        "floor": "floor level",
        "total_floors": "total floors",
        "dist_to_cbd": "distance to CBD",
        "price_per_sqft": "price per sqft",
        "bhk_area_ratio": "BHK-to-area ratio",
        "bath_bed_ratio": "bathroom-to-bedroom ratio",
        "floor_ratio": "floor ratio",
        "is_top_floor": "top-floor unit",
        "is_ground_floor": "ground-floor unit",
        "furnishing_encoded": "furnishing level",
        "has_gym": "gym access",
        "has_pool": "swimming pool",
        "has_parking": "parking availability",
        "has_security": "security features",
        "has_clubhouse": "clubhouse access",
        "age_years": "building age",
        "floor_num": "floor level",
        "amenity_score": "amenities",
        "listing_age_days": "days on market",
        "resale": "resale (vs new)",
        "amenities_known": "amenities recorded",
        "geo_known": "location precision",
        "lat": "latitude",
        "lng": "longitude",
        "locality_encoded": "locality premium",
        "builder_encoded": "builder reputation",
        "locality_target_enc": "locality premium",
        "builder_target_enc": "builder reputation",
    }
    return mapping.get(name, name.replace("_", " "))
