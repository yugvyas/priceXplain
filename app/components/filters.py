"""
Sidebar filters and data filtering utilities.
"""

import streamlit as st
import pandas as pd


def render_sidebar_filters(df: pd.DataFrame) -> dict:
    """Render sidebar filter widgets and return selected values."""
    st.sidebar.markdown("## 🔎 Filters")

    filters = {}

    # City
    if "city" in df.columns:
        cities = sorted(df["city"].dropna().unique().tolist())
        filters["city"] = st.sidebar.multiselect(
            "🏙 City", cities, default=cities, key="filter_city"
        )

    # Budget range (in Lakhs)
    if "price" in df.columns:
        price_min = float(df["price"].min()) / 1e5
        price_max = float(df["price"].max()) / 1e5
        filters["budget_range"] = st.sidebar.slider(
            "💰 Budget (₹ Lakhs)",
            min_value=int(price_min),
            max_value=int(price_max) + 1,
            value=(int(price_min), int(price_max) + 1),
            key="filter_budget",
        )

    # BHK
    if "bedrooms" in df.columns:
        bhk_options = sorted(df["bedrooms"].dropna().unique().astype(int).tolist())
        filters["bhk"] = st.sidebar.multiselect(
            "🛏 BHK", bhk_options, default=bhk_options, key="filter_bhk"
        )

    # Area range
    if "area_sqft" in df.columns:
        area_min = int(df["area_sqft"].min())
        area_max = int(df["area_sqft"].max())
        filters["area_range"] = st.sidebar.slider(
            "📏 Area (sq.ft)",
            min_value=area_min,
            max_value=area_max,
            value=(area_min, area_max),
            key="filter_area",
        )

    # Age range
    if "age_years" in df.columns:
        age_min = float(df["age_years"].min())
        age_max = float(df["age_years"].max())
        filters["age_range"] = st.sidebar.slider(
            "🏗 Property Age (years)",
            min_value=0.0,
            max_value=float(int(age_max) + 1),
            value=(0.0, float(int(age_max) + 1)),
            step=0.5,
            key="filter_age",
        )

    return filters


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply sidebar filter selections to the DataFrame."""
    out = df.copy()

    if "city" in filters and "city" in out.columns:
        out = out[out["city"].isin(filters["city"])]

    if "budget_range" in filters and "price" in out.columns:
        lo, hi = filters["budget_range"]
        out = out[(out["price"] >= lo * 1e5) & (out["price"] <= hi * 1e5)]

    if "bhk" in filters and "bedrooms" in out.columns:
        out = out[out["bedrooms"].isin(filters["bhk"])]

    if "area_range" in filters and "area_sqft" in out.columns:
        lo, hi = filters["area_range"]
        out = out[(out["area_sqft"] >= lo) & (out["area_sqft"] <= hi)]

    if "age_range" in filters and "age_years" in out.columns:
        lo, hi = filters["age_range"]
        out = out[(out["age_years"] >= lo) & (out["age_years"] <= hi)]

    return out
