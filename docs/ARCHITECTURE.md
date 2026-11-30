# PriceXplain — Architecture

## Directory Structure

```
priceXplain/
├── README.md                        # Project intro, setup instructions
├── requirements.txt                 # Exact pinned versions (Python 3.12+)
├── .gitignore                       # Python, data/raw/, pickles outside models/artifacts/
├── .streamlit/config.toml           # Theme for local + Streamlit Cloud
│
├── config/
│   └── settings.py                  # Centralized config (cities, scraper, model, app)
│
├── scrapers/
│   ├── base_scraper.py              # Abstract base class for all scrapers
│   ├── magicbricks_scraper.py       # MagicBricks scraper (framework, needs real selectors)
│   ├── housing_scraper.py           # Housing.com scraper (framework, needs real selectors)
│   ├── metro_housing.py             # ✅ Loader for the real Kaggle dataset (CC0)
│   ├── synthetic_generator.py       # ✅ Synthetic test data (5,500 listings, messy strings)
│   └── utils.py                     # Rate limiting, session setup, checkpoint helpers
│
├── pipeline/
│   ├── cleaner.py                   # ✅ Parse ₹ prices, areas, BHK, age, floor strings
│   ├── imputer.py                   # ✅ KNN imputation (never uses price), mode fill, categorical fills
│   ├── real_pipeline.py             # ✅ Real data: city exclusion, outlier cleaning, features
│   ├── geocode.py                   # ✅ OpenStreetMap geocoding of localities (cached, run once)
│   ├── target_encoder.py            # ✅ Leak-free locality encoding, city-level prior (fit on train folds only)
│   ├── feature_engineer.py          # ✅ 20+ engineered features (geo, encoding, etc.)
│   └── pipeline.py                  # ✅ Entry point: real (default) or --source synthetic
│
├── models/
│   ├── train.py                     # ✅ Trains 5 models, Optuna tunes XGB+LGBM, saves best
│   ├── evaluate.py                  # ✅ RMSE/MAE/MAPE/R², residual/city/bracket plots
│   ├── explain.py                   # ✅ SHAP TreeExplainer, global+local explanations
│   ├── features.py                  # ✅ Leak-free feature selection + cross-fitted predictions
│   └── artifacts/                   # ✅ Saved model, explainer, plots, metrics JSON
│       ├── best_model.pkl           # XGBoost on log(price)
│       ├── model_comparison.json    # All 5 model metrics
│       ├── feature_names.json       # 49 feature names (ordered)
│       ├── target_encoder.json      # Train-fitted locality encoder (Valuation tab)
│       ├── crossfit.pkl             # 5 fold models + encoders → out-of-fold prices (Deal Finder)
│       ├── residuals.png            # Residual scatter plot
│       ├── error_by_city.png        # MAE by city bar chart
│       ├── error_by_price_bracket.png
│       ├── learning_curve.png       # Train vs validation RMSE
│       ├── shap_summary_beeswarm.png
│       ├── shap_feature_importance.png
│       └── shap_dep_*.png           # 5 SHAP dependence plots
│
├── app/                             # Streamlit dashboard
│   ├── app.py                       # ✅ Main entry point
│   ├── pages/
│   │   ├── 01_deal_finder.py        # ✅ Deal Finder tab (map + table + SHAP expanders)
│   │   ├── 02_valuation.py          # ✅ Valuation Calculator tab
│   │   └── 03_yield.py              # ✅ Rental Yield Estimator tab
│   ├── components/
│   │   ├── artifacts.py             # ✅ Cached loaders for model, encoder, crossfit, data
│   │   ├── filters.py               # ✅ Sidebar filter widgets + apply logic
│   │   ├── charts.py                # ✅ Plotly map, deal table, yield benchmark, KPI cards
│   │   └── shap_plots.py            # ✅ SHAP % breakdown chart + top-factor text
│   └── assets/
│       └── style.css                # ✅ Custom CSS theme (blue accents, card style)
│
├── data/
│   ├── raw/                         # git-ignored
│   │   ├── metro_housing/*.csv      # Real dataset from Kaggle (download separately)
│   │   └── synthetic_listings.csv   # Synthetic test data
│   ├── reference/
│   │   └── locality_coords.csv      # ✅ Geocode cache (committed)
│   ├── processed/
│   │   └── listings_processed.csv   # ✅ 14,372 real listings, 55 columns (committed)
│   └── sample/                      # Empty (for small demo datasets)
│
├── notebooks/                       # Empty (for EDA/modeling Jupyter notebooks)
│
├── tests/
│   ├── test_app.py                  # ✅ App logic + headless app run
│   ├── test_leakage.py              # ✅ Target-leakage guards
│   └── test_real_data.py            # ✅ Real-data loader, cleaning, features, encoder priors
│
└── docs/                            # ← YOU ARE HERE
    ├── PROJECT_OVERVIEW.md
    ├── ARCHITECTURE.md
    ├── DATA_PIPELINE.md
    ├── ML_MODELING.md
    ├── STREAMLIT_APP.md
    └── CURRENT_STATUS.md
```

## Data Flow

```
┌──────────────────────────┐
│ scrapers/metro_housing   │  6 Kaggle CSVs → 29,135 listings (duplicates dropped)
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│ pipeline/real_pipeline   │  Exclude Mumbai & Kolkata → 15,935
│   clean_real             │  Bounds + ₹1,500/sqft floor + locality outliers → 14,372
│   add_features           │  Amenities, coords (geocode cache), dist to centre, one-hot
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│ models/train.py          │  log(price); fold-fitted locality encoder; 5 models,
│                          │  Optuna tunes XGB + LGBM; cross-fit 5 fold models
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│ app/app.py               │  Deal Finder (cross-fitted prices), Valuation, Yield;
│                          │  SHAP % breakdowns
└──────────────────────────┘
```

## Key Config (config/settings.py)

```python
CITIES = {   # city-centre coordinates; Mumbai/Pune/Kolkata kept for the synthetic data and geocoder
    "Bangalore": {"lat": 12.9716, "lng": 77.5946},
    "Mumbai":    {"lat": 19.0760, "lng": 72.8777},
    "Pune":      {"lat": 18.5204, "lng": 73.8567},
    "Hyderabad": {"lat": 17.3850, "lng": 78.4867},
    "Delhi NCR": {"lat": 28.6139, "lng": 77.2090},
    "Chennai":   {"lat": 13.0827, "lng": 80.2707},
    "Kolkata":   {"lat": 22.5726, "lng": 88.3639},
}

MODEL_CONFIG = {
    "target_column": "price",
    "test_size": 0.2,
    "cv_folds": 5,
    "random_state": 42,
}

APP_CONFIG = {
    "page_title": "PriceXplain",
    "page_icon": "🏠",
    "default_threshold_pct": 25,
}

PRICE_MULTIPLIERS = {"Cr": 10_000_000, "Lac": 100_000, "L": 100_000, "K": 1_000}
```

## Import Relationships

```
config/settings.py          ← used by pipeline/feature_engineer.py, models/train.py
pipeline/cleaner.py         ← used by pipeline/pipeline.py
pipeline/imputer.py         ← used by pipeline/pipeline.py
pipeline/feature_engineer.py ← used by pipeline/pipeline.py
models/evaluate.py          ← used by models/train.py
models/explain.py           ← used by models/train.py
app/components/*            ← used by app/pages/*
app/pages/*                 ← used by app/app.py (via st.tabs)
```
