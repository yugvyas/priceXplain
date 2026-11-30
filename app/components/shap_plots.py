"""
SHAP plot rendering for Streamlit.

The model predicts log(price), so SHAP values add up in log space:
    log(price) = base + Σ shap_i   →   price = e^base × Π e^shap_i
Each feature therefore *multiplies* the price; we show that as a % effect,
(e^shap_i − 1) × 100. Effects compound rather than add.
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from models.explain import _fmt_price, _pretty_feature


def _shap_row(explainer, features):
    """Return (shap values in log-price units, base value) for one row."""
    sv = explainer.shap_values(np.asarray(features, dtype=float).reshape(1, -1))
    if isinstance(sv, list):
        sv = sv[0]
    sv = np.asarray(sv).flatten()
    ev = explainer.expected_value
    base = float(ev) if np.isscalar(ev) else float(np.asarray(ev).flatten()[0])
    return sv, base


def _pct(log_effect: float) -> float:
    return (np.exp(log_effect) - 1) * 100


def render_shap_waterfall(explainer, features, feature_names, max_display=12):
    """
    Bar chart of each feature's % effect on one property's predicted price,
    largest first, with the remaining features combined into one bar.
    """
    try:
        sv, base = _shap_row(explainer, features)
        order = np.argsort(-np.abs(sv))
        top = order[: max_display - 1]
        rest = order[max_display - 1:]

        labels = [_pretty_feature(feature_names[i]) for i in top]
        effects = [_pct(sv[i]) for i in top]
        if len(rest):
            labels.append(f"{len(rest)} other features")
            effects.append(_pct(sv[rest].sum()))

        # Largest at the top
        labels, effects = labels[::-1], effects[::-1]
        fig = go.Figure(go.Bar(
            x=effects,
            y=labels,
            orientation="h",
            marker_color=["#2e7d32" if e >= 0 else "#c62828" for e in effects],
            text=[f"{e:+.1f}%" for e in effects],
            textposition="outside",
            cliponaxis=False,
        ))
        span = max(abs(e) for e in effects) * 1.25 or 1
        fig.update_layout(
            height=max(300, 32 * len(labels) + 80),
            margin=dict(l=10, r=40, t=10, b=40),
            xaxis=dict(title="Effect on price (%)", range=[-span, span], zeroline=True),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"Starting from a typical listing at {_fmt_price(np.exp(base))}, each factor "
            f"scales the price by the % shown (effects compound) to reach "
            f"{_fmt_price(np.exp(base + sv.sum()))}."
        )
    except Exception as e:
        st.warning(f"Could not render SHAP breakdown: {e}")


def get_top_shap_reason(explainer, features, feature_names):
    """Return a 1-line string for the top SHAP contributor, e.g. 'Floor Area ↑ 12%'."""
    try:
        sv, _ = _shap_row(explainer, features)
        top_idx = int(np.argmax(np.abs(sv)))
        pct = _pct(sv[top_idx])
        direction = "↑" if pct > 0 else "↓"
        return f"{_pretty_feature(feature_names[top_idx]).title()} {direction} {abs(pct):.0f}%"
    except Exception:
        return "N/A"
