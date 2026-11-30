"""
SHAP plot rendering for Streamlit.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import streamlit as st


def render_shap_waterfall(explainer, features, feature_names, max_display=12):
    """
    Render a SHAP waterfall plot for a single prediction.

    Parameters
    ----------
    explainer : shap.TreeExplainer
    features  : array-like, single row of feature values
    feature_names : list[str]
    max_display : int
    """
    try:
        features_arr = np.array(features).reshape(1, -1)
        sv = explainer.shap_values(features_arr)
        if isinstance(sv, list):
            sv = sv[0]
        sv = np.array(sv).flatten()

        base = float(explainer.expected_value) if np.isscalar(explainer.expected_value) else float(explainer.expected_value[0])

        explanation = shap.Explanation(
            values=sv,
            base_values=base,
            data=np.array(features).flatten(),
            feature_names=feature_names,
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    except Exception as e:
        st.warning(f"Could not render SHAP waterfall plot: {e}")


def render_shap_force(explainer, features, feature_names):
    """
    Render a SHAP force plot for a single prediction.

    Parameters
    ----------
    explainer : shap.TreeExplainer
    features  : array-like, single row of feature values
    feature_names : list[str]
    """
    try:
        features_arr = np.array(features).reshape(1, -1)
        sv = explainer.shap_values(features_arr)
        if isinstance(sv, list):
            sv = sv[0]
        sv = np.array(sv).flatten()

        base = float(explainer.expected_value) if np.isscalar(explainer.expected_value) else float(explainer.expected_value[0])

        # Use matplotlib force plot
        fig = shap.force_plot(
            base,
            sv,
            np.array(features).flatten(),
            feature_names=feature_names,
            matplotlib=True,
            show=False,
        )
        st.pyplot(fig)
        plt.close("all")
    except Exception as e:
        st.warning(f"Could not render SHAP force plot: {e}")


def get_top_shap_reason(explainer, features, feature_names):
    """
    Return a 1-line string explaining the top SHAP contributor.
    """
    try:
        features_arr = np.array(features).reshape(1, -1)
        sv = explainer.shap_values(features_arr)
        if isinstance(sv, list):
            sv = sv[0]
        sv = np.array(sv).flatten()

        top_idx = np.argmax(np.abs(sv))
        name = feature_names[top_idx]
        value = sv[top_idx]
        direction = "↑" if value > 0 else "↓"
        pretty = name.replace("_", " ").title()
        return f"{pretty} {direction} ₹{abs(value)/1e5:.1f}L"
    except Exception:
        return "N/A"
