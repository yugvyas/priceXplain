# 🏠 PriceXplain

**Real Estate Underpricing & Investment Yield Intelligence Engine**

## What It Does

PriceXplain is a tool for people buying a home or investing in property in four major Indian cities: Bangalore, Chennai, Delhi NCR and Hyderabad. It answers three questions that are normally hard to answer without a broker's gut feeling: "Is this property a good deal?", "What should a home like this actually cost?" and "Will renting it out make me money?" The **Deal Finder** looks at over 14,000 real listings, estimates what each one should be worth, and points out the ones priced well below that, on a map and in a table, flagging gaps so large they're more likely a data error than a bargain. The **Valuation Calculator** lets you describe any home (city, neighbourhood, size, bedrooms, new or resale, amenities) and gives you a fair price with a reasonable range. The **Yield Estimator** takes a purchase price, the expected rent and the running costs, and tells you your yearly return, how many years until the property pays for itself, and how that compares with typical returns in that city. What makes it trustworthy rather than a black box is that every price comes with plain-English reasons, such as "this neighbourhood adds 8%" or "the smaller floor area takes off 27%", so buyers can understand and challenge the number instead of taking it on faith. That helps them avoid overpaying, negotiate with evidence and judge whether a property makes sense as an investment. One caveat: the listings are 2020 asking prices, so it shows how the market was priced then, not what homes sell for today. On the technical side, it's an end-to-end Python machine-learning project built on a public CC0 dataset of about 33,000 scraped listings. A pandas pipeline removes duplicates, drops two cities (Mumbai and Kolkata) whose prices barely relate to flat size, which points to scraping errors, and filters mistyped prices by comparing each listing with its own neighbourhood. It then geocodes over 1,000 neighbourhoods with OpenStreetMap and builds 49 model inputs, including distance to the city centre, new versus resale and 35 amenity flags. Neighbourhood price levels are worked out only from training data, so no listing's own price leaks into its inputs. Five models (linear, ridge, random forest, XGBoost and LightGBM) are trained on log price, with Optuna tuning the two boosting models over 50 trials each using 5-fold cross-validation. XGBoost wins: its typical error is 15% (10% in Hyderabad) and it explains 71% of the variation in log price. That's in line with what listing attributes alone can predict, since nothing records floor, age or condition. The Deal Finder uses "cross-fitted" predictions, meaning each listing is priced by a model that never saw it during training, so the gaps it finds are genuine rather than the model echoing back prices it memorised. SHAP turns each prediction into percentage effects per feature, shown as charts and generated sentences. The dashboard is built in Streamlit with Plotly charts, covered by pytest tests that include leakage checks and a headless run of the whole app, and committed to GitHub with its trained models and exact library versions so it can be deployed to Streamlit Community Cloud as is.

---

## Features

- 🔍 **Deal Finder** — Find properties priced below ML-predicted fair value on an ink-drawn site plan, with data-error flags
- 📊 **Valuation Calculator** — Input any property specs → get predicted fair price + SHAP breakdown
- 💰 **Yield Estimator** — Calculate rental yield and compare against city benchmarks
- 🧠 **Explainable AI** — SHAP % breakdowns and natural language explanations for every prediction
- 🏙 **Real data** — 14,372 listings, 1,027 geocoded localities across Bangalore, Chennai, Delhi NCR and Hyderabad

## Screenshots

The interface is drawn like a sanctioned building plan: blueline paper, title blocks,
stamps that carry figures, and every price explained as a chain of dimensions.
The design system is documented in [`DESIGN.md`](DESIGN.md).

**Deal Finder** — listings priced well below fair value, plotted on the city's site plan beside the ranked
Area Statement. Selecting a row puts that plot in focus (violet); red rings flag gaps so large they're
likely data errors.

![Deal Finder: Bangalore site plan with deal plots beside the ranked Area Statement](docs/screenshots/deal-finder.png)

**Why it's priced there** — the selected listing's explanation. Each factor scales the running price,
the chain closes exactly on the fair value, and the listed price is drawn against it.

![Explanation for one deal: statement, stamp, and the factor-by-factor dimension string](docs/screenshots/deal-explanation.png)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/valuation.png" alt="Valuation: specification form, stamped fair asking price, ±15% range and factor breakdown"><br>
      <b>Valuation</b> — describe a home and get its fair asking price, range and reasons, live as you type.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/rental-yield.png" alt="Rental Yield: costs, returns statement and city benchmark dimensions"><br>
      <b>Rental Yield</b> — returns after running costs, compared with typical yields by city.
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/mobile-deal-finder.png" width="320" alt="Deal Finder on a phone"><br>
  <b>On a phone</b> — the same sheets stack into one column.
</p>

## Model Performance

Test set (20% held out, 2,875 real listings), models trained on log(price):

| Model | Typical error (MdAPE) | MAPE | R² (log price) | R² (₹) |
|-------|----------------------|------|----------------|--------|
| Linear Regression | 22.8% | 35.2% | 0.603 | 0.530 |
| Random Forest | 14.4% | 29.1% | 0.680 | 0.691 |
| **XGBoost (Optuna)** | **15.3%** | **26.6%** | **0.714** | **0.593** |
| LightGBM (Optuna) | 15.7% | 27.1% | 0.710 | 0.615 |

Typical error by city: Hyderabad 10%, Chennai 14%, Delhi NCR 16%, Bangalore 19%.
Median error is the fairer headline: a long tail of odd asking prices inflates
MAPE and a few very expensive homes dominate R² in ₹. No price-derived inputs
are used (see `docs/DATA_PIPELINE.md` → Target Leakage), and the model tends to
over-value cheap listings and under-value expensive ones (`docs/ML_MODELING.md`).

## Data

[Housing Prices in Metropolitan Areas of India](https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india)
by ruchi798 on Kaggle, **CC0 public domain**, ~2020 asking prices. The processed
data (`data/processed/listings_processed.csv`) and geocoded localities
(`data/reference/locality_coords.csv`, © OpenStreetMap contributors, ODbL) are
committed. Mumbai and Kolkata are excluded because their source data is
unreliable. A synthetic generator (`scrapers/synthetic_generator.py`) is kept as
test data for the string parsers.

## Quick Start

```bash
# Clone and install (Python 3.12+)
git clone https://github.com/yugvyas/priceXplain.git
cd priceXplain
pip install -r requirements.txt

# Run the dashboard — processed data and trained models are committed
streamlit run app/app.py

# Optional: rebuild from the raw dataset (~15 min training)
#   1. Download the Kaggle zip (link above) and unzip into data/raw/metro_housing/
python -m pipeline.pipeline          # clean + features (uses committed geocode cache)
python -m models.train               # retrain, then commit models/artifacts/
```

## Project Structure

```
priceXplain/
├── config/settings.py           # Centralized config
├── scrapers/
│   ├── metro_housing.py         # Loader for the real Kaggle dataset
│   ├── synthetic_generator.py   # Synthetic test data (5,500 listings)
│   ├── base_scraper.py          # Abstract scraper base class
│   └── magicbricks_scraper.py   # MagicBricks scraper framework
├── pipeline/
│   ├── real_pipeline.py         # Real data: city exclusion, outlier cleaning, features
│   ├── geocode.py               # OpenStreetMap geocoding (cached)
│   ├── target_encoder.py        # Leak-free locality price level
│   ├── cleaner.py / imputer.py / feature_engineer.py   # Synthetic-data path
│   └── pipeline.py              # Entry point (real by default)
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
- **[Data Pipeline](docs/DATA_PIPELINE.md)** — Real data source, city exclusion, cleaning rules, geocoding, features
- **[ML Modeling](docs/ML_MODELING.md)** — Model comparison, Optuna tuning, SHAP explainability details
- **[Streamlit App](docs/STREAMLIT_APP.md)** — App layout, component APIs
- **[Current Status](docs/CURRENT_STATUS.md)** — What's done, what's left, how to run

## License

MIT
