"""
Valuation Calculator — predict a fair price for user-entered property specs.
"""

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import CITIES
from pipeline.feature_engineer import _LOCALITY_COORDS, _haversine
from models.explain import local_explanation, generate_explanation_text, _fmt_price
from app.components.artifacts import load_encoder
from app.components.shap_plots import render_shap_waterfall
from pipeline.target_encoder import TargetEncoder
from models.features import predict_price

FURNISHING_MAP = {"Unfurnished": 0, "Semi-Furnished": 1, "Fully Furnished": 2}
PROPERTY_TYPES = ["Apartment", "Builder Floor", "Villa", "Penthouse"]
CONFIDENCE_BAND = 0.10  # ±10% heuristic range


def known_amenities(df: pd.DataFrame) -> list[str]:
    if "amenities" not in df.columns:
        return []
    items = {
        a.strip()
        for s in df["amenities"].dropna()
        for a in str(s).split(",")
        if a.strip()
    }
    return sorted(items)


def build_feature_vector(
    df: pd.DataFrame,
    feature_names: list[str],
    encoder: TargetEncoder,
    *,
    city: str,
    locality: str,
    bedrooms: int,
    area_sqft: float,
    furnishing: str,
    age_years: float,
    floor_num: int,
    total_floors: int,
    amenities: list[str],
    property_type: str = "Apartment",
) -> pd.DataFrame:
    """Build a single-row DataFrame with the model's features, in order."""
    loc_rows = df[(df["city"] == city) & (df["locality"] == locality)]
    ref = loc_rows if not loc_rows.empty else df[df["city"] == city]
    if ref.empty:
        ref = df

    # Bathrooms aren't asked for; use the most common count for this BHK.
    bhk_rows = df[df["bedrooms"] == bedrooms]
    bathrooms = float(bhk_rows["bathrooms"].mode().iloc[0]) if not bhk_rows.empty else float(bedrooms)

    lat, lng = _LOCALITY_COORDS.get(locality, (np.nan, np.nan))
    if pd.isna(lat):
        lat, lng = float(ref["lat"].mean()), float(ref["lng"].mean())
    cbd = CITIES.get(city)
    dist_to_cbd = round(_haversine(lat, lng, cbd["lat"], cbd["lng"]), 2) if cbd else float(ref["dist_to_cbd"].mean())

    total_floors = max(int(total_floors), 1)
    floor_num = min(int(floor_num), total_floors)

    # Locality/builder averages come from the train-fitted encoder. The
    # builder isn't asked for, so encode it as "Unknown".
    encoded = encoder.transform(pd.DataFrame({"locality": [locality], "builder": ["Unknown"]})).iloc[0]

    values = {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "area_sqft": area_sqft,
        "age_years": age_years,
        "floor_num": floor_num,
        "total_floors": total_floors,
        "amenity_score": len(amenities),
        "floor_ratio": floor_num / total_floors,
        "is_top_floor": int(floor_num == total_floors),
        "is_ground_floor": int(floor_num == 0),
        "listing_age_days": 0,
        "lat": lat,
        "lng": lng,
        "dist_to_cbd": dist_to_cbd,
        **encoded.to_dict(),
        "furnishing_encoded": FURNISHING_MAP.get(furnishing, -1),
    }
    for name in feature_names:
        if name.startswith("city_"):
            values[name] = int(name == f"city_{city}")
        elif name.startswith("property_type_"):
            values[name] = int(name == f"property_type_{property_type}")

    return pd.DataFrame([[values.get(n, 0) for n in feature_names]], columns=feature_names)


def render(df, model, explainer, feature_names):
    """Render the Valuation Calculator tab."""
    st.markdown("### 📊 Valuation Calculator")
    st.caption("Enter a property's details to get our model's fair market value estimate.")

    cities = sorted(df["city"].dropna().unique().tolist())
    # City sits outside the form so the locality list updates when it changes.
    city = st.selectbox("🏙 City", cities, key="val_city")
    localities = sorted(df.loc[df["city"] == city, "locality"].dropna().unique().tolist())

    with st.form("valuation_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            locality = st.selectbox("📍 Locality", localities, key="val_locality")
            bedrooms = st.selectbox("🛏 BHK", [1, 2, 3, 4, 5], index=2, key="val_bhk")
            property_type = st.selectbox("🏢 Property Type", PROPERTY_TYPES, key="val_ptype")
        with c2:
            area_sqft = st.number_input("📏 Area (sq.ft)", min_value=200, max_value=10000,
                                        value=1200, step=50, key="val_area")
            furnishing = st.selectbox("🛋 Furnishing", list(FURNISHING_MAP), key="val_furnishing")
            age_years = st.slider("🏗 Age (years)", 0, 20, 5, key="val_age")
        with c3:
            floor_num = st.number_input("Floor number", min_value=0, max_value=50, value=5, key="val_floor")
            total_floors = st.number_input("Total floors", min_value=1, max_value=50, value=15,
                                           key="val_total_floors")
            amenities = st.multiselect("✨ Amenities", known_amenities(df), key="val_amenities")

        submitted = st.form_submit_button("Estimate Fair Price", use_container_width=True)

    if not submitted:
        return

    if floor_num > total_floors:
        st.warning(f"Floor number is above total floors — treating it as the top floor ({total_floors}).")

    X = build_feature_vector(
        df, feature_names, load_encoder(),
        city=city, locality=locality, bedrooms=bedrooms, area_sqft=area_sqft,
        furnishing=furnishing, age_years=age_years, floor_num=floor_num,
        total_floors=total_floors, amenities=amenities, property_type=property_type,
    )
    predicted = float(predict_price(model, X)[0])
    lo, hi = predicted * (1 - CONFIDENCE_BAND), predicted * (1 + CONFIDENCE_BAND)

    st.markdown(f"<div class='price-big'>{_fmt_price(predicted)}</div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Low estimate", _fmt_price(lo))
    m2.metric("Price per sq.ft", f"₹{predicted / area_sqft:,.0f}")
    m3.metric("High estimate", _fmt_price(hi))
    st.caption(f"Range is a ±{CONFIDENCE_BAND:.0%} heuristic, not a statistical interval.")

    if explainer is None:
        st.info("SHAP explainer not found — skipping the breakdown.")
        return

    st.markdown("#### Why this price?")
    shap_data = local_explanation(explainer, X.values, feature_names)
    st.write(generate_explanation_text(shap_data, {
        "bhk": bedrooms, "locality": locality, "city": city, "predicted_price": predicted,
    }))
    render_shap_waterfall(explainer, X.values[0], feature_names)
