"""
Valuation Calculator — predict a fair price for user-entered property specs.
"""

from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import CITIES
from scrapers.metro_housing import amenity_label
from models.explain import _fmt_price
from models.features import predict_price
from pipeline.feature_engineer import _haversine
from pipeline.target_encoder import TargetEncoder
from app.components.artifacts import load_encoder
from app.components import plan

CONFIDENCE_BAND = 0.15  # = the model's median absolute % error


def amenity_options(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("amen_")]


def build_feature_vector(
    df: pd.DataFrame,
    feature_names: list[str],
    encoder: TargetEncoder,
    *,
    city: str,
    locality: str,
    bedrooms: int,
    area_sqft: float,
    resale: bool,
    amenities: list[str],
) -> pd.DataFrame:
    """Build a single-row DataFrame with the model's features, in order.

    ``amenities`` are ``amen_*`` column names. An empty list is treated as
    "amenities not recorded" — the same as ~70% of the training listings.
    """
    loc_rows = df[(df["city"] == city) & (df["locality"] == locality)]
    if not loc_rows.empty:
        ref = loc_rows.iloc[0]
        lat, lng, geo_known = float(ref["lat"]), float(ref["lng"]), int(ref["geo_known"])
    else:
        lat, lng, geo_known = CITIES[city]["lat"], CITIES[city]["lng"], 0
    dist_to_cbd = round(_haversine(lat, lng, CITIES[city]["lat"], CITIES[city]["lng"]), 2)

    encoded = encoder.transform(pd.DataFrame({
        "locality_key": [f"{city}|{locality}"], "city": [city],
    })).iloc[0]

    values = {
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "resale": int(resale),
        "amenities_known": int(bool(amenities)),
        "amenity_score": len(amenities),
        "lat": lat,
        "lng": lng,
        "geo_known": geo_known,
        "dist_to_cbd": dist_to_cbd,
        **{col: int(col in amenities) for col in amenity_options(df)},
        **encoded.to_dict(),
    }
    for name in feature_names:
        if name.startswith("city_"):
            values[name] = int(name == f"city_{city}")

    return pd.DataFrame([[values.get(n, 0) for n in feature_names]], columns=feature_names)


def _use_in_yield(price: float):
    st.session_state["yield_price"] = int(round(price, -4))
    st.toast(f"Purchase price set to {_fmt_price(price)} on the Rental Yield sheet.")


def render(df, model, explainer, feature_names):
    """Render the Valuation sheet: specification left, the drawn valuation right."""
    st.markdown(
        '<p class="lede">Describe a home to get its fair asking price for the 2020 market, with every '
        'factor drawn as a dimension that adds up to it. Updates as you type.</p>',
        unsafe_allow_html=True,
    )
    spec, result = st.columns([5, 7], gap="large")

    with spec:
        st.markdown(plan.sheet_head("Specification"), unsafe_allow_html=True)
        cities = sorted(df["city"].dropna().unique().tolist())
        city = st.selectbox("City", cities, key="val_city")
        # Most-listed localities first
        localities = df.loc[df["city"] == city, "locality"].value_counts().index.tolist()
        locality = st.selectbox("Locality", localities, key="val_locality")
        bedrooms = st.segmented_control("Bedrooms (BHK)", [1, 2, 3, 4, 5, 6], default=2,
                                        key="val_bhk") or 2
        c1, c2 = st.columns(2)
        with c1:
            area_sqft = st.number_input("Carpet area (sq ft)", min_value=250, max_value=10000,
                                        value=1000, step=50, key="val_area")
        with c2:
            listing_type = st.segmented_control("Listing type", ["New", "Resale"], default="New",
                                                key="val_resale") or "New"
        amenities = st.multiselect(
            "Amenities", amenity_options(df), format_func=amenity_label, key="val_amenities",
            placeholder="Not recorded",
            help="Leave empty if unknown. Most listings in the data don't record amenities, "
                 "and the model treats 'not recorded' differently from 'none'.",
        )

    X = build_feature_vector(
        df, feature_names, load_encoder(),
        city=city, locality=locality, bedrooms=int(bedrooms), area_sqft=area_sqft,
        resale=listing_type == "Resale", amenities=amenities,
    )
    predicted = float(predict_price(model, X)[0])
    lo, hi = predicted * (1 - CONFIDENCE_BAND), predicted * (1 + CONFIDENCE_BAND)
    loc_rows = df[(df["city"] == city) & (df["locality"] == locality)]

    with result:
        st.markdown(plan.sheet_head("Fair value", f"{int(bedrooms)} BHK · {area_sqft:,.0f} sq ft · "
                                    f"{escape(locality)}, {escape(city)}"), unsafe_allow_html=True)
        top_l, top_r = st.columns([5, 7], gap="medium")
        with top_l:
            st.markdown(plan.stamp("focus", "Fair asking price", _fmt_price(predicted)),
                        unsafe_allow_html=True)
            st.button("Check rental yield at this price", key="val_to_yield",
                      on_click=_use_in_yield, args=(predicted,), type="secondary")
        with top_r:
            st.markdown(plan.range_dimension(lo, predicted, hi), unsafe_allow_html=True)
            st.markdown(
                f'<p class="dim-note">±{CONFIDENCE_BAND:.0%} is the model\'s typical error: about half of '
                'real listings land inside this band.</p>', unsafe_allow_html=True)
        st.markdown(plan.statement([
            ("Estimate per sq ft", f"₹{predicted / area_sqft:,.0f}", ""),
            (f"Median listed in {locality}", f"₹{loc_rows['price_per_sqft'].median():,.0f}" if len(loc_rows) else "—",
             f"{len(loc_rows):,} listing{'s' if len(loc_rows) != 1 else ''} in the data"),
        ], head=("Comparison", "₹ / sq ft"), emphasize={0}), unsafe_allow_html=True)

        if explainer is None:
            st.markdown(plan.empty("The factor breakdown needs a tree-based model; this one isn't."),
                        unsafe_allow_html=True)
            return
        sv, base = local_shap(explainer, X.values)
        x = dict(zip(feature_names, X.values[0]))
        st.markdown(plan.sheet_head("Why this price", "each line scales the running price"),
                    unsafe_allow_html=True)
        st.markdown(plan.dimension_string(sv, base, feature_names, x, locality, city), unsafe_allow_html=True)
        st.markdown(f'<p class="dim-note">{plan.explanation_sentence(sv, feature_names)}</p>',
                    unsafe_allow_html=True)


def local_shap(explainer, X_values) -> tuple[np.ndarray, float]:
    sv = np.asarray(explainer.shap_values(X_values)).reshape(-1)
    base = float(np.ravel(explainer.expected_value)[0])
    return sv, base
