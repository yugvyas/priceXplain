# PriceXplain — Project Overview

## What Is This?

PriceXplain is a **Real Estate Underpricing & Investment Yield Intelligence Engine** for the Indian market. It:

1. **Collects** real estate listings (currently via a synthetic data generator; scraper framework exists for MagicBricks/Housing.com)
2. **Cleans** messy Indian price/area strings (₹ 1.25 Cr → 12500000, 1200 sq.ft → 1200)
3. **Engineers features** including spatial/geo features (distance to CBD, locality premium encoding)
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

| City | Listings | Base Price/sqft |
|------|----------|----------------|
| Bangalore | ~1,210 | ₹7,500 |
| Mumbai | ~1,210 | ₹18,000 |
| Pune | ~880 | ₹6,000 |
| Hyderabad | ~880 | ₹6,500 |
| Delhi NCR | ~770 | ₹8,000 |
| Chennai | ~550 | ₹6,800 |
| **Total** | **5,500** | |

Each city has 10-15 real localities with accurate GPS coordinates and realistic premium factors (e.g., Bandra West = 2.2x Mumbai base, Electronic City = 0.85x Bangalore base).
