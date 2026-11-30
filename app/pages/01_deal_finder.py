"""
Deal Finder — highlights underpriced properties where predicted > listed price.
"""

import numpy as np
import pandas as pd
import streamlit as st

from app.components.artifacts import load_crossfit, load_fold_explainers
from app.components.charts import create_deal_map, create_deal_table, create_kpi_cards
from app.components.shap_plots import render_shap_waterfall, get_top_shap_reason
from models.features import crossfit_predict


def render(df, model, explainer, feature_names):
    """Render the Deal Finder tab."""

    st.markdown("### 🔍 Deal Finder")
    st.caption(
        "Properties priced below our model's fair market value. Each listing is "
        "priced by a model that never saw it during training."
    )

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
    # Out-of-fold ("cross-fitted") predictions: a model scoring listings it
    # was trained on mostly echoes their listed price, hiding real gaps.
    if df.empty:
        st.info("No listings match the current filters.")
        return
    X, predictions, folds = crossfit_predict(df, load_crossfit(), feature_names)
    fold_explainers = load_fold_explainers() if explainer is not None else None

    df = df.copy()
    df["predicted_price"] = predictions
    df["gap"] = df["predicted_price"] - df["price"]
    df["gap_pct"] = (df["gap"] / df["predicted_price"]) * 100

    # ── Filter deals ────────────────────────────────────────────────────
    deals = df[df["gap_pct"] >= threshold].sort_values("gap_pct", ascending=False)

    # Add top SHAP reason for each deal (sample for performance)
    if not deals.empty and fold_explainers is not None:
        sample_size = min(100, len(deals))
        sample_idx = deals.head(sample_size).index
        reasons = []
        for idx in sample_idx:
            reason = get_top_shap_reason(fold_explainers[folds[idx]], X.loc[idx].values, feature_names)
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
    if not deals.empty and fold_explainers is not None:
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
                render_shap_waterfall(fold_explainers[folds[idx]], X.loc[idx].values, feature_names)
