# PriceXplain — Project Overview

## What Is This?

PriceXplain is a **Real Estate Underpricing & Investment Yield Intelligence Engine** for the Indian market. It:

1. **Uses real listings** — 14,372 asking-price listings (2020) from a public CC0 Kaggle dataset across Bangalore, Chennai, Delhi NCR and Hyderabad. A synthetic generator is kept as test data; scraper frameworks exist for MagicBricks/Housing.com
2. **Cleans** real-world data: duplicates, mistyped prices/areas (locality-level outlier detection), unrecorded amenities, and excludes two cities whose source data is unreliable
3. **Engineers features** including geocoded coordinates (OpenStreetMap), distance to the city centre and a leak-free locality price level
4. **Trains ML models** on log(price) without target leakage (XGBoost wins with R² = 0.931, MAPE = 12.9%) with Optuna hyperparameter tuning
5. **Explains predictions** via SHAP (force plots, waterfall plots, natural language explanations)
6. **Serves a Streamlit dashboard** with 3 tabs: Deal Finder, Valuation Calculator, Yield Estimator

## Why It Stands Out (Portfolio Impact)

- ✅ Web scraping at scale with error handling
- ✅ Messy real-world data cleaning (Indian price formats, mixed units)
- ✅ Feature engineering including spatial/geo features
- ✅ Gradient boosting with proper CV and hyperparameter tuning (Optuna, 50 trials)
- ✅ Explainable AI (SHAP) — not just accuracy, but *why*
- ✅ Full-stack ML app with Streamlit
- ✅ Domain knowledge in Indian real estate
- ✅ End-to-end pipeline from raw data to deployed product

## Target Audience

Indian home buyers and real estate investors who want to:
- Find underpriced properties backed by ML predictions
- Understand *why* a property is priced the way it is
- Estimate rental yield and compare against city benchmarks

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.12+ |
| Data | pandas, numpy, scikit-learn |
| Scraping | requests, BeautifulSoup4, fake-useragent |
| ML | XGBoost, LightGBM, Optuna |
| Explainability | SHAP |
| Spatial | geopy, haversine |
| Dashboard | Streamlit, Plotly, matplotlib |
| Testing | pytest |

## Cities Covered

| City | Listings | Median price/sqft |
|------|----------|-------------------|
| Bangalore | 5,034 | ₹5,300 |
| Chennai | 3,786 | ₹5,400 |
| Delhi NCR | 3,666 | ₹6,900 |
| Hyderabad | 1,886 | ₹5,100 |
| **Total** | **14,372** | 1,027 localities |

Mumbai and Kolkata are in the source dataset but excluded: their prices barely
relate to flat size, which points to scraping errors (see `DATA_PIPELINE.md`).
