# PriceXplain — Architecture

## Directory Structure

```
priceXplain/
├── README.md                        # Project intro, setup instructions
├── requirements.txt                 # 19 Python dependencies
├── .gitignore                       # Python, data/raw/, models/artifacts/, etc.
│
├── config/
│   └── settings.py                  # Centralized config (cities, scraper, model, app)
│
├── scrapers/
│   ├── base_scraper.py              # Abstract base class for all scrapers
│   ├── magicbricks_scraper.py       # MagicBricks scraper (framework, needs real selectors)
│   ├── housing_scraper.py           # Housing.com scraper (framework, needs real selectors)
│   ├── synthetic_generator.py       # ✅ WORKING — generates 5,500 realistic listings
│   └── utils.py                     # Rate limiting, session setup, checkpoint helpers
│
├── pipeline/
│   ├── cleaner.py                   # ✅ Parse ₹ prices, areas, BHK, age, floor strings
│   ├── imputer.py                   # ✅ KNN imputation (never uses price), mode fill, categorical fills
│   ├── target_encoder.py            # ✅ Leak-free locality/builder encoding (fit on train folds only)
│   ├── feature_engineer.py          # ✅ 20+ engineered features (geo, encoding, etc.)
│   └── pipeline.py                  # ✅ Orchestrates: load → clean → impute → engineer → save
│
├── models/
│   ├── train.py                     # ✅ Trains 5 models, Optuna tunes XGB+LGBM, saves best
│   ├── evaluate.py                  # ✅ RMSE/MAE/MAPE/R², residual/city/bracket plots
│   ├── explain.py                   # ✅ SHAP TreeExplainer, global+local explanations
│   ├── features.py                  # ✅ Leak-free feature selection + cross-fitted predictions
│   └── artifacts/                   # ✅ Saved model, explainer, plots, metrics JSON
│       ├── best_model.pkl           # XGBoost (1.2 MB)
│       ├── shap_explainer.pkl       # TreeExplainer (2.9 MB)
│       ├── model_comparison.json    # All 5 model metrics
│       ├── feature_names.json       # 27 feature names (ordered)
│       ├── target_encoder.json      # Train-fitted locality/builder encoder (Valuation tab)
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
│   │   └── shap_plots.py            # ✅ SHAP waterfall + force plot rendering
│   └── assets/
│       └── style.css                # ✅ Custom CSS theme (blue accents, card style)
│
├── data/
│   ├── raw/
│   │   └── synthetic_listings.csv   # ✅ 5,500 rows, 17 columns (raw format)
│   ├── processed/
│   │   └── listings_processed.csv   # ✅ 5,500 rows, 43 columns (feature-engineered)
│   └── sample/                      # Empty (for small demo datasets)
│
├── notebooks/                       # Empty (for EDA/modeling Jupyter notebooks)
│
├── tests/
│   ├── test_app.py                  # ✅ App logic + headless app run
│   └── test_leakage.py              # ✅ Target-leakage guards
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
┌─────────────────────┐
│  synthetic_generator │  (or future: magicbricks/housing scrapers)
│  5,500 raw listings  │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  pipeline/cleaner    │  Parse ₹ prices, areas, BHK, age, floor strings
│  5,500 → 5,500 rows │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  pipeline/imputer    │  KNN impute area/age, mode fill bath, fill categoricals
│  5,500 → 5,500 rows │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  pipeline/engineer   │  +21 columns: price/sqft, geo, one-hot, ordinal; + listing_id
│  21 cols → 43 cols   │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  models/train.py     │  5 models trained, Optuna tunes XGB+LGBM (50 trials each)
│  Best: XGBoost R²=.967
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  models/explain.py   │  SHAP TreeExplainer → global plots + local explanations
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  app/app.py          │  Streamlit: 3 tabs, sidebar filters, SHAP visualizations
│                      │
└─────────────────────┘
```

## Key Config (config/settings.py)

```python
CITIES = {
    "Bangalore": {"lat": 12.9716, "lng": 77.5946},
    "Mumbai":    {"lat": 19.0760, "lng": 72.8777},
    "Pune":      {"lat": 18.5204, "lng": 73.8567},
    "Hyderabad": {"lat": 17.3850, "lng": 78.4867},
    "Delhi NCR": {"lat": 28.6139, "lng": 77.2090},
    "Chennai":   {"lat": 13.0827, "lng": 80.2707},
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
    "default_threshold_pct": 10,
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
