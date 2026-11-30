"""
Deal Finder — highlights underpriced properties where predicted > listed price.
"""

import numpy as np
import pandas as pd
import streamlit as st

from app.components.charts import create_deal_map, create_deal_table, create_kpi_cards
from app.components.shap_plots import render_shap_waterfall, get_top_shap_reason


def render(df, model, explainer, feature_names):
    """Render the Deal Finder tab."""

    st.markdown("### 🔍 Deal Finder")
    st.caption("Properties priced below our model's predicted fair market value.")

    # ── Threshold slider ────────────────────────────────────────────────
    threshold = st.slider(
        "Minimum discount (% below predicted price)",
        min_value=0,
        max_value=50,
        value=10,
        step=1,
        key="deal_threshold",
    )

    # ── Compute predictions ─────────────────────────────────────────────
    feature_cols = [c for c in feature_names if c in df.columns]
    if not feature_cols:
        st.error("Feature columns not found in data.")
        return

    X = df[feature_cols].copy()
    # Fill any NaN to avoid prediction errors
    X = X.fillna(0)

    predictions = model.predict(X)
    df = df.copy()
    df["predicted_price"] = predictions
    df["gap"] = df["predicted_price"] - df["price"]
    df["gap_pct"] = (df["gap"] / df["predicted_price"]) * 100

    # ── Filter deals ────────────────────────────────────────────────────
    deals = df[df["gap_pct"] >= threshold].sort_values("gap_pct", ascending=False)

    # Add top SHAP reason for each deal (sample for performance)
    if not deals.empty and explainer is not None:
        sample_size = min(100, len(deals))
        sample_idx = deals.head(sample_size).index
        reasons = []
        for idx in sample_idx:
            row_features = df.loc[idx, feature_cols].values
            reason = get_top_shap_reason(explainer, row_features, feature_cols)
            reasons.append(reason)
        deals.loc[sample_idx[:len(reasons)], "top_shap_reason"] = reasons

    # ── KPI Cards ───────────────────────────────────────────────────────
    create_kpi_cards(deals)

    st.markdown("---")

    # ── Map + Table layout ──────────────────────────────────────────────
    view = st.radio("View", ["🗺 Map", "📋 Table", "Both"], horizontal=True, key="deal_view")

    if view in ("🗺 Map", "Both"):
        st.plotly_chart(create_deal_map(deals), use_container_width=True)

    if view in ("📋 Table", "Both"):
        display_df = create_deal_table(deals)
        st.dataframe(
            display_df,
            use_container_width=True,
            height=400,
        )

    # ── Detail expanders for top 5 deals ────────────────────────────────
    if not deals.empty and explainer is not None:
        st.markdown("### 🔬 Top Deal Breakdowns")
        for i, (idx, row) in enumerate(deals.head(5).iterrows()):
            title = row.get("title", f"Property {i+1}")
            gap_pct = row.get("gap_pct", 0)
            with st.expander(f"#{i+1} — {title} (↓ {gap_pct:.1f}% below prediction)"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Listed Price", f"₹{row['price']/1e5:.1f}L")
                with col2:
                    st.metric("Predicted Price", f"₹{row['predicted_price']/1e5:.1f}L")
                with col3:
                    st.metric("You Save", f"₹{row['gap']/1e5:.1f}L")

                details_cols = ["city", "locality", "bedrooms", "area_sqft", "furnishing", "age_years"]
                detail_data = {c.replace("_", " ").title(): row.get(c, "N/A") for c in details_cols if c in row.index}
                st.table(pd.DataFrame(detail_data, index=["Value"]).T.astype(str))

                st.markdown("**SHAP Explanation:**")
                row_features = df.loc[idx, feature_cols].values
                render_shap_waterfall(explainer, row_features, feature_cols)
