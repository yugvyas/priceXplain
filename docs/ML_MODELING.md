# PriceXplain — ML Modeling

## Overview

Five models are trained and compared on **log(price)**. XGBoost and LightGBM get Optuna hyperparameter tuning (50 trials each). The best model (by test MAPE) is saved along with SHAP explanations, a train-only target encoder, and 5 cross-fitted fold models for the Deal Finder.

**Run training:**
```bash
cd priceXplain
python -m models.train
```

**Output artifacts** (all saved to `models/artifacts/`):
- `best_model.pkl` — serialized best model (joblib); predicts log(price)
- `shap_explainer.pkl` — SHAP TreeExplainer (joblib)
- `model_comparison.json` — metrics for all 5 models + out-of-fold (`crossfit_oof`)
- `feature_names.json` — ordered list of 27 feature names
- `target_encoder.json` — locality/builder encoder fitted on training rows only
- `crossfit.pkl` — 5 fold models + their encoders + listing→fold map
- `*.png` — evaluation and SHAP plots

Always predict with `models.features.predict_price(model, X)` — it applies `exp()`.

---

## Model Comparison Results

Test set (20% held out), metrics in ₹:

| Model | RMSE | MAE | MAPE | R² |
|-------|------|-----|------|----|
| Linear Regression | ₹134.6L | ₹43.1L | 21.84% | 0.592 |
| Ridge Regression | ₹138.3L | ₹43.6L | 21.87% | 0.569 |
| Random Forest (n=200) | ₹86.2L | ₹32.0L | 15.98% | 0.833 |
| **XGBoost (Optuna)** | **₹55.3L** | **₹24.6L** | **12.85%** | **0.931** |
| LightGBM (Optuna) | ₹67.7L | ₹26.4L | 13.48% | 0.897 |

**🏆 Winner: XGBoost** — best on every metric.

Out-of-fold predictions over all 5,500 listings (what the Deal Finder uses): MAPE 13.5%, R² 0.936.

### Why these are lower than the old numbers (R² 0.967, MAPE 3.5%)

The old model leaked the target: `price_per_sqft` (= price / area) was an input,
and locality/builder encodings were averaged over every listing including the
row itself. The model was mostly reading the price back out of its inputs.
The synthetic generator multiplies every price by `Normal(1, 0.15)` noise, so
~12–13% MAPE is close to the floor any model can reach — 3.5% was only
possible because of the leak. See `docs/DATA_PIPELINE.md` → Target Leakage.

### Why log(price)

Prices are built multiplicatively (area × rate × premiums × noise) and span
₹11L–₹28 Cr. Trained on raw ₹ with squared error, the model ignored cheap
homes (44% MAPE under ₹30L) and predicted negative prices for some. On
log(price) that band drops to ~17% and every prediction is positive.

---

## Training Details

### Data Split
- **80/20** train/test split
- **Stratified by city** (ensures proportional representation)
- Random state = 42 for reproducibility

### Feature Selection
- 27 features (see `feature_names.json`): 25 numeric columns from the pipeline
  plus `locality_encoded` / `builder_encoded` from the fold-fitted `TargetEncoder`
- Excluded: `price`, `price_per_sqft`, `listing_id`, and non-numeric metadata
  (title, url, posted_date, listing_type, builder, locality, city, amenities, age_bucket, property_type)
- Target: `log(price)`

### Cross-fitted predictions (Deal Finder)

A model scoring listings it was trained on mostly echoes their listed price.
`_crossfit()` splits all listings into 5 city-stratified folds; for each fold
it fits a fresh encoder + model (best model's settings) on the other 4 and
prices the held-out fold. The app shows each listing's price *and* SHAP
explanation from its own fold model, so the two always agree.

### Optuna Hyperparameter Tuning

**XGBoost search space:**
```python
n_estimators:     [100, 1500]
max_depth:        [3, 10]
learning_rate:    [0.01, 0.3]  (log scale)
subsample:        [0.6, 1.0]
colsample_bytree: [0.6, 1.0]
reg_alpha:        [0.0, 10.0]
reg_lambda:       [0.0, 10.0]
min_child_weight: [1, 10]
```

- **50 trials**, TPE sampler, 5-fold CV
- Objective: minimize CV RMSE of log(price) (≈ relative error)
- XGBoost Optuna took ~5 minutes
- LightGBM Optuna took ~3 minutes

---

## Evaluation Plots (Saved)

| Plot | File | What It Shows |
|------|------|---------------|
| Residuals | `residuals.png` | Predicted vs (Actual - Predicted). Should be centered around 0. |
| Error by City | `error_by_city.png` | MAE breakdown per city. Checks for geographic bias. |
| Error by Price | `error_by_price_bracket.png` | MAE by price quintile. Checks for heteroscedasticity. |
| Learning Curve | `learning_curve.png` | Train vs validation RMSE (log ₹) at different training sizes. Checks overfitting. |

---

## SHAP Explainability

### Implementation (`models/explain.py`)

Three levels of explanation:

#### 1. Global Explanations (`global_explanations()`)
- **Beeswarm summary plot** → which features matter most, and in which direction
- **Feature importance bar chart** → magnitude-only ranking
- **Dependence plots** for top 5 features:
  - `area_sqft`
  - `locality_encoded`
  - `age_years`
  - `lng`
  - `property_type_Villa`

SHAP values are in log-price units (the model's output).

#### 2. Local Explanations (`local_explanation()`)
For a single property, returns:
```python
{
    "shap_values": [0.11, -0.27, ...],        # per-feature, log-price units
    "base_value": 16.3,                         # mean log(price) ≈ ₹1.2 Cr
    "feature_contributions": [                  # sorted by |magnitude|
        ("locality_encoded", -0.27),            # e^-0.27 − 1 = −24%
        ("area_sqft", 0.11),                    # +12%
        ...
    ]
}
```

#### 3. Natural Language Explanation (`generate_explanation_text()`)
Produces human-readable text like:
> "This 3BHK in Banashankari, Bangalore has a predicted fair value of ₹85.1L. Key factors driving the prediction higher: city (Bangalore) (+3%), building age (+2%). Factors pulling the price down: locality premium (-24%), furnishing level (-4%)."

Effects are multiplicative (e^shap − 1), so they compound rather than add.

### Feature Name → Human-Readable Mapping

The `_pretty_feature()` function maps internal names to readable labels:
```python
"area_sqft"           → "floor area"
"city_Mumbai"         → "city (Mumbai)"
"dist_to_cbd"         → "distance to CBD"
"furnishing_encoded"  → "furnishing level"
"locality_encoded"    → "locality premium"
"builder_encoded"     → "builder reputation"
"is_top_floor"        → "top-floor unit"
```

---

## How to Retrain

```bash
# 1. (Optional) Regenerate synthetic data with different seed/count
python -m scrapers.synthetic_generator

# 2. Run the pipeline to process raw → features
python -m pipeline.pipeline

# 3. Train all models
python -m models.train
```

All artifacts are overwritten in `models/artifacts/`.

---

## Loading the Model in Code

```python
import joblib
import json
import pandas as pd

# Load model
model = joblib.load("models/artifacts/best_model.pkl")

# Load feature names
with open("models/artifacts/feature_names.json") as f:
    feature_names = json.load(f)

# Load explainer
explainer = joblib.load("models/artifacts/shap_explainer.pkl")

# Predict (build_features adds the locality/builder encodings)
from models.features import build_features, predict_price
from pipeline.target_encoder import TargetEncoder
with open("models/artifacts/target_encoder.json") as f:
    encoder = TargetEncoder.from_dict(json.load(f))
df = pd.read_csv("data/processed/listings_processed.csv")
X = build_features(df, encoder, feature_names)
predictions = predict_price(model, X)  # ₹
```
