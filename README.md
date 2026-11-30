# 🏠 PriceXplain

**Real Estate Underpricing & Investment Yield Intelligence Engine**

PriceXplain scrapes Indian real estate listings, predicts fair market value using XGBoost (R² = 0.967), and surfaces underpriced deals through an interactive Streamlit dashboard — with full SHAP explainability so users understand *why* a property is flagged as a deal.

---

## Features

- 🔍 **Deal Finder** — Find properties priced below ML-predicted fair value, with map visualization
- 📊 **Valuation Calculator** — Input any property specs → get predicted fair price + SHAP breakdown
- 💰 **Yield Estimator** — Calculate rental yield and compare against city benchmarks
- 🧠 **Explainable AI** — SHAP force plots and natural language explanations for every prediction
- 🏙 **6 Indian Cities** — Bangalore, Mumbai, Pune, Hyderabad, Delhi NCR, Chennai (75 localities)

## Model Performance

| Model | RMSE | MAE | MAPE | R² |
|-------|------|-----|------|----|
| Linear Regression | ₹93.2L | ₹41.2L | 34.69% | 0.804 |
| Random Forest | ₹50.9L | ₹6.1L | 1.74% | 0.942 |
| **XGBoost (Optuna)** | **₹38.2L** | **₹7.0L** | **3.49%** | **0.967** |
| LightGBM (Optuna) | ₹43.2L | ₹8.4L | 3.58% | 0.958 |

## Quick Start

```bash
# Clone and install
git clone <repo-url>
cd priceXplain
pip install -r requirements.txt

# Generate data + train model (one-time, ~10 min)
python -m scrapers.synthetic_generator
python -m pipeline.pipeline
python -m models.train

# Run the dashboard
streamlit run app/app.py
```

## Project Structure

```
priceXplain/
├── config/settings.py           # Centralized config
├── scrapers/
│   ├── synthetic_generator.py   # Generates 5,500 realistic listings
│   ├── base_scraper.py          # Abstract scraper base class
│   └── magicbricks_scraper.py   # MagicBricks scraper framework
├── pipeline/
│   ├── cleaner.py               # Parse ₹ prices, areas, BHK strings
│   ├── imputer.py               # KNN + mode imputation
│   ├── feature_engineer.py      # 20+ engineered features
│   └── pipeline.py              # Orchestrator
├── models/
│   ├── train.py                 # Train 5 models with Optuna tuning
│   ├── evaluate.py              # Metrics and diagnostic plots
│   ├── explain.py               # SHAP explainability
│   └── artifacts/               # Saved model, explainer, plots
├── app/
│   ├── app.py                   # Streamlit entry point
│   ├── pages/                   # Tab modules
│   └── components/              # Reusable UI components
├── docs/                        # Detailed documentation
│   ├── PROJECT_OVERVIEW.md
│   ├── ARCHITECTURE.md
│   ├── DATA_PIPELINE.md
│   ├── ML_MODELING.md
│   ├── STREAMLIT_APP.md
│   └── CURRENT_STATUS.md
└── tests/
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML | XGBoost, LightGBM, Optuna, scikit-learn |
| Explainability | SHAP |
| Data | pandas, numpy |
| Spatial | geopy, haversine |
| Dashboard | Streamlit, Plotly |
| Scraping | requests, BeautifulSoup4 |

## Documentation

Detailed documentation is in the [`docs/`](docs/) directory:

- **[Project Overview](docs/PROJECT_OVERVIEW.md)** — What this project is, why it stands out
- **[Architecture](docs/ARCHITECTURE.md)** — Directory structure, data flow, import relationships
- **[Data Pipeline](docs/DATA_PIPELINE.md)** — Synthetic data generation, cleaning rules, feature engineering
- **[ML Modeling](docs/ML_MODELING.md)** — Model comparison, Optuna tuning, SHAP explainability details
- **[Streamlit App](docs/STREAMLIT_APP.md)** — App layout, component APIs, what needs building
- **[Current Status](docs/CURRENT_STATUS.md)** — What's done, what's left, how to run

## License

MIT
