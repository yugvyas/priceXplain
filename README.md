# 🏠 PriceXplain

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-yellow.svg)](https://lightgbm.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-0.43+-purple.svg)](https://shap.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

PriceXplain is an end-to-end machine learning system that scrapes real-estate listings from major Indian property portals, engineers rich features (distance to CBD, price-per-sqft, locality stats), trains gradient-boosted models with Bayesian hyper-parameter tuning, and serves an interactive Streamlit dashboard where users can explore predictions, understand them through SHAP explanations, and identify over/under-priced properties.

## ✨ Features

- **Multi-city scraping** — Bangalore, Mumbai, Pune, Hyderabad, Delhi NCR, Chennai
- **Automated data pipeline** — cleaning, feature engineering, outlier removal
- **Gradient boosting models** — XGBoost & LightGBM with Optuna hyper-parameter search
- **Explainability** — SHAP force plots, waterfall charts, and feature-importance rankings
- **Deal finder** — flags properties priced significantly above or below model predictions
- **Interactive dashboard** — Streamlit app with Plotly visualizations and map views

## 🚀 Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/priceXplain.git
cd priceXplain

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app/main.py
```

## 📁 Project Structure

```
priceXplain/
├── config/
│   └── settings.py          # Centralized configuration
├── scrapers/                 # Web scraping modules
├── pipeline/                 # Data cleaning & feature engineering
├── models/                   # Model training, tuning & evaluation
│   └── artifacts/            # Saved models & encoders
├── app/                      # Streamlit application
│   ├── pages/                # Multi-page app views
│   ├── components/           # Reusable UI components
│   └── assets/               # Static assets (images, CSS)
├── data/
│   ├── raw/                  # Raw scraped data
│   ├── processed/            # Cleaned & engineered datasets
│   └── sample/               # Sample data for testing
├── notebooks/                # Exploratory analysis notebooks
├── tests/                    # Unit & integration tests
├── requirements.txt
├── .gitignore
└── README.md
```

## 🛠 Tech Stack

| Layer | Tools |
|-------|-------|
| Scraping | `requests`, `BeautifulSoup`, `lxml`, `fake-useragent` |
| Data | `pandas`, `numpy` |
| Geo | `geopy`, `haversine` |
| ML | `scikit-learn`, `XGBoost`, `LightGBM`, `Optuna` |
| Explainability | `SHAP` |
| Visualization | `Streamlit`, `Plotly`, `Matplotlib` |
| Testing | `pytest`, `black` |

## 📄 License

This project is licensed under the MIT License.
