# 🏠 PriceXplain

**Real Estate Underpricing & Investment Yield Intelligence Engine**

PriceXplain scrapes Indian real estate listings, predicts fair market value using XGBoost (R² = 0.931, 12.9% MAPE on held-out listings), and surfaces underpriced deals through an interactive Streamlit dashboard — with full SHAP explainability so users understand *why* a property is flagged as a deal.

---

## Features

- 🔍 **Deal Finder** — Find properties priced below ML-predicted fair value, with map visualization
- 📊 **Valuation Calculator** — Input any property specs → get predicted fair price + SHAP breakdown
- 💰 **Yield Estimator** — Calculate rental yield and compare against city benchmarks
- 🧠 **Explainable AI** — SHAP % breakdowns and natural language explanations for every prediction
- 🏙 **6 Indian Cities** — Bangalore, Mumbai, Pune, Hyderabad, Delhi NCR, Chennai (75 localities)

## Model Performance

| Model | RMSE | MAE | MAPE | R² |
|-------|------|-----|------|----|
| Linear Regression | ₹134.6L | ₹43.1L | 21.84% | 0.592 |
| Ridge Regression | ₹138.3L | ₹43.6L | 21.87% | 0.569 |
| Random Forest (n=200) | ₹86.2L | ₹32.0L | 15.98% | 0.833 |
| **XGBoost (Optuna)** | **₹55.3L** | **₹24.6L** | **12.85%** | **0.931** |
| LightGBM (Optuna) | ₹67.7L | ₹26.4L | 13.48% | 0.897 |

Test set, 20% held out. Models predict log(price) and use no price-derived inputs
(see `docs/DATA_PIPELINE.md` → Target Leakage). The synthetic data has ±15% random
price noise, so ~12–13% MAPE is close to the best any model can do.

## Quick Start

```bash
# Clone and install (Python 3.12+)
git clone https://github.com/yugvyas/priceXplain.git
cd priceXplain
pip install -r requirements.txt

# Run the dashboard — trained models are committed, no training needed
streamlit run app/app.py

# Optional: regenerate data and retrain (~10 min), then commit models/artifacts/
python -m scrapers.synthetic_generator
python -m pipeline.pipeline
python -m models.train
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
