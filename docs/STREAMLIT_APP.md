# PriceXplain — Streamlit App

## Overview

The Streamlit dashboard has 3 tabs:
1. **🔍 Deal Finder** — highlights underpriced listings with map, table, and SHAP explanations
2. **📊 Valuation Calculator** — user inputs property specs → gets predicted fair price + SHAP breakdown
3. **💰 Yield Estimator** — calculates rental yield metrics and compares against city benchmarks

**Run the app:**
```bash
cd priceXplain
streamlit run app/app.py
```

---

## Current Build Status

| Component | File | Status |
|-----------|------|--------|
| Main entry point | `app/app.py` | ✅ Complete |
| Deal Finder tab | `app/pages/01_deal_finder.py` | ✅ Complete |
| Valuation Calculator | `app/pages/02_valuation.py` | ✅ Complete |
| Yield Estimator | `app/pages/03_yield.py` | ✅ Complete |
| Sidebar filters | `app/components/filters.py` | ✅ Complete |
| Chart helpers | `app/components/charts.py` | ✅ Complete |
| SHAP plot rendering | `app/components/shap_plots.py` | ✅ Complete |
| Custom CSS | `app/assets/style.css` | ✅ Complete |

---

## What Needs Building

### 1. `app/app.py` — Main Entry Point

This is the Streamlit root file. It should:

```python
import streamlit as st

st.set_page_config(page_title="PriceXplain", page_icon="🏠", layout="wide")
```

**Responsibilities:**
- Load CSS from `app/assets/style.css` via `st.markdown(..., unsafe_allow_html=True)`
- Load model from `models/artifacts/best_model.pkl` using `@st.cache_resource`
- Build the SHAP explainer with `shap.TreeExplainer(model)` using `@st.cache_resource` (not saved to disk)
- Load feature names from `models/artifacts/feature_names.json`
- Load processed data from `data/processed/listings_processed.csv` using `@st.cache_data`
- Render sidebar filters using `app.components.filters.render_sidebar_filters(df)`
- Apply filters using `app.components.filters.apply_filters(df, filters)`
- Create 3 tabs using `st.tabs(["🔍 Deal Finder", "📊 Valuation Calculator", "💰 Yield Estimator"])`
- In each tab, call the corresponding page's `render()` function
- Show footer with data freshness, model R² score, link to GitHub

**Important:** The page files are NOT Streamlit multi-page files in the `pages/` directory (which would auto-create a sidebar nav). They are modules imported and called within tabs. The `app/pages/` directory just organizes the code — `app.py` manually imports and calls `render()` from each.

### 2. `app/pages/02_valuation.py` — Valuation Calculator

**Input form (`st.form`):**
- City: `st.selectbox` from unique cities in data
- Locality: `st.selectbox` filtered by selected city (use unique localities from data)
- BHK: `st.selectbox` [1, 2, 3, 4, 5]
- Area (sqft): `st.number_input` (min=200, max=10000, default=1200)
- Furnishing: `st.selectbox` ["Unfurnished", "Semi-Furnished", "Fully Furnished"]
- Age (years): `st.slider` (0–20, default=5)
- Floor number: `st.number_input` (min=0, max=50, default=5)
- Total floors: `st.number_input` (min=1, max=50, default=15)
- Amenities: `st.multiselect` from known amenity list

**On submit:**
1. Build a feature vector matching the 28 model features
   - Compute `amenity_score` = len(selected_amenities)
   - Compute `floor_ratio` = floor / total_floors
   - Compute `is_top_floor`, `is_ground_floor` = boolean flags
   - Geocode locality → lat, lng (from `feature_engineer._LOCALITY_COORDS`)
   - Compute `dist_to_cbd` using haversine
   - Compute `locality_encoded`, `builder_encoded` with the saved train-only encoder (`models/artifacts/target_encoder.json`); builder is encoded as "Unknown"
   - Set city one-hot, property_type one-hot (assume Apartment), furnishing ordinal
   - Set `listing_age_days` = 0 (new listing)
   - `age_years` = slider value
2. Run `predict_price(model, features)` (from `models/features.py`)
3. Display predicted price in big formatted text: "₹ 1.05 Cr"
4. Display confidence range: ±10% heuristic
5. Render SHAP waterfall plot via `app.components.shap_plots.render_shap_waterfall()`
6. Generate natural language breakdown via `models.explain.generate_explanation_text()`

**Key challenge:** Building the feature vector correctly to match the 28 training features (see `models/artifacts/feature_names.json`). The order and names must match exactly.

### 3. `app/pages/03_yield.py` — Rental Yield Estimator

**Input form:**
- Purchase Price (₹): `st.number_input` (default 1,00,00,000 / ₹1 Cr)
- Expected Monthly Rent (₹): `st.number_input` (default 30,000)
- Monthly Maintenance (₹): `st.number_input` (default 5,000)
- Annual Property Tax (₹): `st.number_input` (default 15,000)
- Annual Insurance (₹): `st.number_input` (default 10,000)
- City: `st.selectbox` (for benchmarking)

**Output metrics (use `st.metric` cards in columns):**

| Metric | Formula |
|--------|---------|
| Gross Yield % | (Monthly Rent × 12 / Purchase Price) × 100 |
| Net Yield % | ((Monthly Rent × 12 - Maintenance × 12 - Tax - Insurance) / Purchase Price) × 100 |
| Price-to-Rent Ratio | Purchase Price / (Monthly Rent × 12) |
| Payback Period (years) | Purchase Price / (Monthly Rent × 12 - Maintenance × 12 - Tax - Insurance) |

**Benchmark chart:** Use `app.components.charts.create_yield_benchmark_chart(user_gross_yield, city)`

City benchmark gross yields (hardcoded in charts.py):
```
Mumbai: 2.5%, Delhi NCR: 3.0%, Bangalore: 3.5%, Chennai: 3.5%, Hyderabad: 3.8%, Pune: 3.8%
```

**Verdict (color-coded):**
- 🟢 Good Investment: Net yield > 3.5%
- 🟡 Average: Net yield 2.0–3.5%
- 🔴 Below Average: Net yield < 2.0%

---

## Existing Components Reference

### `app/components/filters.py`

```python
render_sidebar_filters(df: pd.DataFrame) -> dict
# Returns: {"city": [...], "budget_range": (lo, hi), "bhk": [...], "area_range": (lo, hi), "age_range": (lo, hi)}

apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame
# Applies all filter selections, returns filtered DataFrame
```

### `app/components/charts.py`

```python
create_deal_map(df) -> plotly.Figure
# Expects: lat, lng, title, price, predicted_price, gap_pct columns
# Returns: scatter_mapbox with green/yellow/red color coding

create_deal_table(df) -> pd.DataFrame
# Formats columns for display (price in Lakhs, etc.)

create_yield_benchmark_chart(user_yield: float, city: str) -> plotly.Figure
# Bar chart: user's yield vs 6 city benchmarks

create_kpi_cards(deals_df)
# Renders 4 st.metric cards: Total Deals, Avg Discount, Best Deal, Top City
```

### `app/components/shap_plots.py`

```python
render_shap_waterfall(explainer, features, feature_names, max_display=12)
# Plotly bar chart of each feature's % effect on the price (the model predicts
# log price, so SHAP effects multiply: e^shap − 1). Remaining features combined.

get_top_shap_reason(explainer, features, feature_names) -> str
# Returns: "Floor Area ↑ 12%" — single-line summary of top SHAP contributor
```

### `app/pages/01_deal_finder.py`

```python
render(df, model, explainer, feature_names)
# Full Deal Finder tab: threshold slider, predictions, map, table, SHAP expanders
# Prices come from models/artifacts/crossfit.pkl: each listing is priced (and
# SHAP-explained) by the fold model that never saw it in training. Scoring
# listings with a model trained on them would just echo their listed price.
```

### `app/assets/style.css`

Custom theme with:
- Blue accent color (#1E88E5)
- Gradient KPI metric cards
- `.verdict-good`, `.verdict-avg`, `.verdict-bad` CSS classes
- `.price-big` class for large price display

---

## Design Guidelines

1. **All tabs use the same function signature:** `render(df, model, explainer, feature_names)` — the main app.py passes these to each tab.
2. **Sidebar filters are global** — applied before passing `df` to any tab.
3. **Use `@st.cache_resource`** for model/explainer (loaded once), `@st.cache_data` for CSV data.
4. **Indian price formatting:** Always show prices in Lakhs (L) or Crores (Cr), not raw numbers.
5. **SHAP effects are percentages** — the model predicts log(price), so convert SHAP values with `e^v − 1`; never show them as ₹ amounts.
6. **Predict with `models.features.predict_price(model, X)`**, not `model.predict` — it converts log price back to ₹.
