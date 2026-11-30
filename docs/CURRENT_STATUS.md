# PriceXplain — Current Status & What's Left

## ✅ What's Done (Phases 0–3 Complete)

### Phase 0: Scaffolding
- [x] Project directory structure created
- [x] `requirements.txt` with exact pinned versions (Python 3.12+)
- [x] `.gitignore` configured
- [x] `config/settings.py` with all constants
- [x] All `__init__.py` files
- [x] Git repo initialized

### Phase 1: Data Collection
- [x] `scrapers/base_scraper.py` — abstract base class with retry, rate limiting, checkpoint
- [x] `scrapers/magicbricks_scraper.py` — scraper framework (needs real CSS selectors to work)
- [x] `scrapers/housing_scraper.py` — scraper framework (needs real CSS selectors to work)
- [x] `scrapers/utils.py` — session setup, delay, checkpoint helpers
- [x] `scrapers/synthetic_generator.py` — synthetic test data (5,500 listings)
- [x] `scrapers/metro_housing.py` — loader for the real Kaggle dataset (CC0, ~2020) ✅
- [x] `pipeline/geocode.py` + `data/reference/locality_coords.csv` — 892/1,069 localities geocoded (90% of listings) ✅

### Phase 2: Data Pipeline
- [x] `pipeline/cleaner.py` — price/area/BHK/age/floor string parsers
- [x] `pipeline/imputer.py` — KNN + mode + categorical imputation
- [x] `pipeline/feature_engineer.py` — 21 new features (geo, one-hot, ordinal)
- [x] `pipeline/target_encoder.py` — leak-free locality/builder encoding
- [x] `pipeline/real_pipeline.py` — Mumbai/Kolkata exclusion, price floor, locality-level outlier filter, features
- [x] `pipeline/pipeline.py` — entry point (real by default, `--source synthetic`)
- [x] `data/processed/listings_processed.csv` — 14,372 real listings, 55 columns ✅ GENERATED

### Phase 3: ML Modeling
- [x] `models/train.py` — 5 models, Optuna tuning, comparison table
- [x] `models/evaluate.py` — metrics + 4 diagnostic plots
- [x] `models/explain.py` — SHAP global + local + natural language
- [x] `models/artifacts/best_model.pkl` — XGBoost on log(price): typical error 15.3%, R² (log) 0.71 (leak-free) ✅ SAVED
- [x] `models/artifacts/target_encoder.json`, `crossfit.pkl` — train-only encoder, 5 fold models for the Deal Finder ✅ SAVED
- [x] `models/artifacts/model_comparison.json` — all 5 model metrics ✅ SAVED
- [x] `models/artifacts/feature_names.json` — 49 feature names ✅ SAVED
- [x] Evaluation and SHAP PNG plots ✅ SAVED

### Phase 4: Streamlit App ✅
- [x] `app/components/filters.py` — sidebar filter widgets + apply logic
- [x] `app/components/charts.py` — Plotly map, deal table, yield benchmark, KPI cards
- [x] `app/components/shap_plots.py` — SHAP waterfall + force plot rendering
- [x] `app/pages/01_deal_finder.py` — Deal Finder tab with map, table, SHAP expanders
- [x] `app/assets/style.css` — custom theme
- [x] `app/app.py` — entry point: cached loaders, sidebar, 3 tabs, footer
- [x] `app/components/artifacts.py` — shared cached artifact/data loaders
- [x] `app/pages/02_valuation.py` — Valuation Calculator
- [x] `app/pages/03_yield.py` — Yield Estimator
- [x] `tests/test_app.py`, `tests/test_leakage.py` — app logic, leakage guards, headless app run

---

## ❌ What's Left To Build

### Priority 1: Data & model quality

1. **Adjust 2020 prices to today** — scale by the RBI House Price Index (quarterly, city-level, from registered transactions; covers all four cities), or label clearly as 2020 (current)
2. **Correct the pull toward the middle** — the model over-values cheap listings (+18% median) and under-values expensive ones (−17%), so cheap listings over-appear as deals. Try quantile/conformal calibration per price band
3. **Rental data for the Yield Estimator** — benchmarks are hardcoded rules of thumb; a rental listings dataset could replace them
4. **More cities** — Pune isn't in the source dataset; Mumbai/Kolkata need a cleaner source

### Priority 2: Testing

5. **`tests/test_cleaner.py`** — Unit tests for string parsers
   - Test all edge cases: "₹ 1.25 Cr", "₹ 85 Lac", "₹ 85,00,000", "Price on Request"
   - Test area: "1200 sq.ft", "111.5 sq. m.", bare numbers
   - Test age: all 5 categories
   - Test floor: "5 out of 12", "5/12", "Ground"

6. **`tests/test_features.py`** — Unit tests for feature engineering
   - Test haversine distance calculation
   - Test encoding outputs
   - Test edge cases (NaN lat/lng, unknown city)

7. **`tests/test_model.py`** — Integration test
   - Load model, predict on sample, verify output shape
   - Load explainer, compute SHAP values, verify non-zero

### Priority 3: Polish

8. **EDA Notebook** — `notebooks/01_eda.ipynb`
   - Distribution plots (price by city, area by BHK, etc.)
   - Correlation heatmap
   - Missing value analysis

9. **README.md** — Update with screenshots, actual model results, GIF demo

10. **Deployment** — Deploy to Streamlit Community Cloud
   - `.streamlit/config.toml`, committed models/data and pinned versions ✅ — pick Python 3.12+ in the Cloud app settings

---

## How To Run Everything From Scratch

```bash
# 1. Install dependencies (Python 3.12+)
pip install -r requirements.txt

# 2. Download the Kaggle dataset and unzip into data/raw/metro_housing/
#    https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india

# 3. (Only if adding localities) geocode — cache is committed
python -m pipeline.geocode

# 4. Run the data pipeline
python -m pipeline.pipeline
# → data/processed/listings_processed.csv (14,372 rows, 55 cols)

# 5. Train models (~15 minutes with Optuna; OPTUNA_TRIALS=2 for a quick run)
python -m models.train
# → models/artifacts/best_model.pkl + crossfit.pkl + target_encoder.json + plots

# 6. Run the Streamlit app
streamlit run app/app.py
```

---

## Key Files to Read First

If you're picking this up as a new developer/agent, read in this order:

1. `docs/PROJECT_OVERVIEW.md` — what this project is
2. `docs/ARCHITECTURE.md` — file structure and data flow
3. `docs/DATA_PIPELINE.md` — the real data source, its problems and how they're handled
4. `config/settings.py` — all project constants
5. `models/artifacts/feature_names.json` — the 49 features the model expects
6. `app/pages/01_deal_finder.py` — reference implementation of a working tab
7. `app/components/charts.py` — available chart functions you can use
