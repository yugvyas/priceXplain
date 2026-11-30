# 🏠 PriceXplain

**Real Estate Underpricing & Investment Yield Intelligence Engine**

## What It Does

PriceXplain is a tool for people buying a home or investing in property in six major Indian cities: Bangalore, Mumbai, Pune, Hyderabad, Delhi NCR and Chennai. It answers three questions that are normally hard to answer without a broker's gut feeling: "Is this property a good deal?", "What should a home like this actually cost?" and "Will renting it out make me money?" The **Deal Finder** looks at thousands of listings, estimates what each one should be worth, and points out the ones priced well below that, on a map and in a table. The **Valuation Calculator** lets you describe any home (city, neighbourhood, size, age, floor, furnishing, amenities) and gives you a fair price with a reasonable range. The **Yield Estimator** takes a purchase price, the expected rent and the running costs, and tells you your yearly return, how many years until the property pays for itself, and how that compares with typical returns in that city. What makes it trustworthy rather than a black box is that every price comes with plain-English reasons, such as "the neighbourhood pulls the price down 24%" or "being a villa adds 12%", so buyers can understand and challenge the number instead of taking it on faith. That helps them avoid overpaying, negotiate with evidence and judge whether a property makes sense as an investment. One caveat: today it runs on 5,500 realistic but made-up listings, so it shows the idea working rather than real current prices. On the technical side, it's an end-to-end Python machine-learning project. A synthetic data generator stands in for the MagicBricks and Housing.com scrapers, which exist as frameworks but still need real page selectors. Its listings have messy Indian price and area text like "₹ 1.25 Cr" or "111.5 sq. m.". A pandas pipeline parses those into numbers, fills in missing values without ever using price, and builds 27 model inputs, including distance to the city centre and one-hot city and property-type columns. Neighbourhood and builder price levels are worked out only from training data, so no listing's own price leaks into its inputs. Five models (linear, ridge, random forest, XGBoost and LightGBM) are trained on log price, with Optuna tuning the two boosting models over 50 trials each using 5-fold cross-validation. XGBoost wins with R² 0.931 and 12.9% average error on held-out listings, close to the best possible given the ±15% random noise built into the data. The Deal Finder uses "cross-fitted" predictions, meaning each listing is priced by a model that never saw it during training, so the gaps it finds are genuine rather than the model echoing back prices it memorised. SHAP turns each prediction into percentage effects per feature, shown as charts and generated sentences. The dashboard is built in Streamlit with Plotly charts, covered by pytest tests that include leakage checks and a headless run of the whole app, and committed to GitHub with its trained models and exact library versions so it can be deployed to Streamlit Community Cloud as is.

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
