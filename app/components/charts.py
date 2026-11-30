"""
Plotly chart helpers for the PriceXplain dashboard.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def create_deal_map(df: pd.DataFrame) -> go.Figure:
    """
    Scatter map of underpriced listings.

    Expects columns: lat, lng, title, price, predicted_price, gap_pct
    """
    if df.empty or "lat" not in df.columns:
        return go.Figure()

    plot_df = df.dropna(subset=["lat", "lng"]).copy()
    if plot_df.empty:
        return go.Figure()

    # Deal strength colour
    plot_df["deal_label"] = plot_df["gap_pct"].apply(
        lambda x: "🟢 Great Deal" if x > 15 else ("🟡 Moderate" if x > 5 else "🔴 Overpriced")
    )

    color_map = {
        "🟢 Great Deal": "#2e7d32",
        "🟡 Moderate": "#f9a825",
        "🔴 Overpriced": "#c62828",
    }

    plot_df["hover_text"] = plot_df.apply(
        lambda r: (
            f"<b>{r.get('title', 'N/A')}</b><br>"
            f"Listed: ₹{r['price']/1e5:.1f}L<br>"
            f"Predicted: ₹{r['predicted_price']/1e5:.1f}L<br>"
            f"Gap: {r['gap_pct']:.1f}%"
        ),
        axis=1,
    )

    fig = px.scatter_mapbox(
        plot_df,
        lat="lat",
        lon="lng",
        color="deal_label",
        color_discrete_map=color_map,
        size=plot_df["gap_pct"].abs().clip(lower=2),
        hover_name="title",
        hover_data={
            "lat": False,
            "lng": False,
            "deal_label": False,
            "gap_pct": ":.1f",
        },
        custom_data=["hover_text"],
        zoom=4,
        height=550,
    )
    fig.update_traces(
        hovertemplate="%{customdata[0]}<extra></extra>"
    )
    fig.update_layout(
        mapbox_style="open-street-map",
        margin=dict(l=0, r=0, t=30, b=0),
        legend_title_text="Deal Strength",
    )
    return fig


def create_deal_table(df: pd.DataFrame) -> pd.DataFrame:
    """Format a deals DataFrame for display."""
    if df.empty:
        return df

    display_cols = []
    col_map = {}

    for src, label in [
        ("title", "Property"),
        ("city", "City"),
        ("locality", "Locality"),
        ("bedrooms", "BHK"),
        ("area_sqft", "Area (sqft)"),
    ]:
        if src in df.columns:
            display_cols.append(src)
            col_map[src] = label

    # Price columns
    if "price" in df.columns:
        df = df.copy()
        df["listed_lakhs"] = (df["price"] / 1e5).round(1)
        display_cols.append("listed_lakhs")
        col_map["listed_lakhs"] = "Listed (₹L)"

    if "predicted_price" in df.columns:
        df["predicted_lakhs"] = (df["predicted_price"] / 1e5).round(1)
        display_cols.append("predicted_lakhs")
        col_map["predicted_lakhs"] = "Predicted (₹L)"

    if "gap_pct" in df.columns:
        display_cols.append("gap_pct")
        col_map["gap_pct"] = "Gap %"

    if "top_shap_reason" in df.columns:
        display_cols.append("top_shap_reason")
        col_map["top_shap_reason"] = "Top Factor"

    available = [c for c in display_cols if c in df.columns]
    return df[available].rename(columns=col_map)


def create_yield_benchmark_chart(user_yield: float, city: str) -> go.Figure:
    """
    Bar chart comparing user's yield vs city benchmarks.
    """
    benchmarks = {
        "Mumbai": 2.5,
        "Delhi NCR": 3.0,
        "Bangalore": 3.5,
        "Chennai": 3.5,
        "Hyderabad": 3.8,
        "Pune": 3.8,
    }

    cities = list(benchmarks.keys())
    yields = list(benchmarks.values())

    colors = ["#90caf9"] * len(cities)
    if city in cities:
        idx = cities.index(city)
        colors[idx] = "#1E88E5"

    # Add user's yield
    cities.append("Your Property")
    yields.append(user_yield)
    colors.append("#ff7043")

    fig = go.Figure(
        go.Bar(
            x=cities,
            y=yields,
            marker_color=colors,
            text=[f"{y:.1f}%" for y in yields],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Gross Rental Yield Comparison",
        yaxis_title="Gross Yield (%)",
        xaxis_title="",
        height=400,
        showlegend=False,
        yaxis=dict(range=[0, max(yields) * 1.3]),
    )
    return fig


def create_kpi_cards(deals_df: pd.DataFrame):
    """Render KPI metric cards for the Deal Finder tab."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("🏠 Total Deals", f"{len(deals_df):,}")
    with col2:
        avg_disc = deals_df["gap_pct"].mean() if not deals_df.empty else 0
        st.metric("📉 Avg Discount", f"{avg_disc:.1f}%")
    with col3:
        if not deals_df.empty and "gap_pct" in deals_df.columns:
            best_gap = deals_df["gap_pct"].max()
            st.metric("🔥 Best Deal", f"{best_gap:.1f}%")
        else:
            st.metric("🔥 Best Deal", "N/A")
    with col4:
        if not deals_df.empty and "city" in deals_df.columns:
            top_city = deals_df.groupby("city").size().idxmax()
            st.metric("🏙 Top City", top_city)
        else:
            st.metric("🏙 Top City", "N/A")
