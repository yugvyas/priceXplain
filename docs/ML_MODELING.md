# PriceXplain — ML Modeling

## Overview

Five models are trained on **log(price)** using 14,372 real listings (see
`DATA_PIPELINE.md`). XGBoost and LightGBM get Optuna tuning (50 trials each).
The best model (by test MAPE) is saved with a train-only locality encoder and
5 cross-fitted fold models for the Deal Finder.

**Run training** (~15 min):
```bash
python -m models.train
OPTUNA_TRIALS=2 python -m models.train   # quick smoke run
```

**Output artifacts** (`models/artifacts/`, committed; pickles compressed):
- `best_model.pkl` — best model (joblib); predicts log(price)
- `model_comparison.json` — metrics for all 5 models + out-of-fold (`crossfit_oof`)
- `feature_names.json` — ordered list of 49 feature names
- `target_encoder.json` — locality encoder fitted on training rows only
- `crossfit.pkl` — 5 fold models + their encoders + listing→fold map
- `*.png` — evaluation and SHAP plots

Always predict with `models.features.predict_price(model, X)` — it applies `exp()`.

---

## Model Comparison Results

Test set (20% held out, 2,875 listings):

| Model | Typical error (MdAPE) | MAPE | R² (log price) | R² (₹) | MAE |
|-------|----------------------|------|----------------|--------|-----|
| Linear Regression | 22.8% | 35.2% | 0.603 | 0.530 | ₹36.5L |
| Ridge Regression | 22.9% | 35.2% | 0.604 | 0.529 | ₹36.5L |
| Random Forest (n=200) | 14.4% | 29.1% | 0.680 | 0.691 | ₹28.1L |
| **XGBoost (Optuna)** | **15.3%** | **26.6%** | **0.714** | **0.593** | **₹28.2L** |
| LightGBM (Optuna) | 15.7% | 27.1% | 0.710 | 0.615 | ₹28.5L |

**🏆 Winner: XGBoost** — best MAPE and log R². Random Forest has a slightly
lower median error but a worse tail.

**How to read these.** Median absolute % error (MdAPE) is the *typical* miss:
half of predictions are within 15.3% of the asking price. MAPE is pulled up by a
long tail of listings with odd asking prices. R² in ₹ is dominated by a few
very expensive listings; R² on log price is what the model optimises and the
fairer summary.

**Out-of-fold, all 14,372 listings** (what the Deal Finder uses): MdAPE 15.3%,
MAPE 27.6%, R² (log) 0.702.

| City | Typical error (MdAPE) | MAPE |
|------|----------------------|------|
| Hyderabad | 10.0% | 14.9% |
| Chennai | 14.3% | 24.6% |
| Delhi NCR | 15.8% | 34.1% |
| Bangalore | 19.1% | 29.9% |

### Known limitation: pull toward the middle

The model over-predicts cheap listings and under-predicts expensive ones
(median signed error: +18.5% under ₹30L, −16.7% above ₹1.5 Cr). Cheap listings
are therefore more likely to show up as "deals". The source data also drops
everything under ₹20L, which makes the cheap end harder to learn.

### Why these numbers are lower than the synthetic ones (R² 0.93)

The synthetic data had clean ±15% noise. Real asking prices vary for reasons
the data doesn't record (floor, age, condition, view, negotiability) and
include entry errors. ~15% typical error is reasonable for asking-price models
built on listing attributes alone.

### Why log(price)

Prices are multiplicative (area × rate × premiums) and span ₹20L to ₹30 Cr+.
Trained on raw ₹ with squared error, models neglect cheap homes and can
predict negative prices. On log(price) every prediction is positive and the
loss tracks relative error.

---

## Training Details

### Data Split
- **80/20** train/test split, **stratified by city**, random state 42

### Features (49)
- 48 numeric columns from the pipeline (area, bedrooms, new/resale, 35
  amenity flags, amenities_known, amenity_score, lat/lng, geo_known,
  dist_to_cbd, 4 city one-hots) plus `locality_encoded` from the fold-fitted
  `TargetEncoder` (smoothed toward the city mean)
- Excluded: `price`, `price_per_sqft`, `listing_id`, text columns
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
- XGBoost Optuna took ~6 minutes, LightGBM ~7 minutes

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
  - `lat`
  - `dist_to_cbd`
  - `amenities_known`

SHAP values are in log-price units (the model's output).

#### 2. Local Explanations (`local_explanation()`)
For a single property, returns:
```python
{
    "shap_values": [0.11, -0.27, ...],        # per-feature, log-price units
    "base_value": 15.81,                        # mean log(price) ≈ ₹74L
    "feature_contributions": [                  # sorted by |magnitude|
        ("locality_encoded", -0.27),            # e^-0.27 − 1 = −24%
        ("area_sqft", 0.11),                    # +12%
        ...
    ]
}
```

#### 3. Natural Language Explanation (`generate_explanation_text()`)
Produces human-readable text like:
> "This 2BHK in Kondapur, Hyderabad has a predicted fair value of ₹54.4L. Key factors driving the prediction higher: locality premium (+8%), distance to CBD (+1%). Factors pulling the price down: floor area (-27%), amenities recorded (-3%)."

Effects are multiplicative (e^shap − 1), so they compound rather than add.

### Feature Name → Human-Readable Mapping

The `_pretty_feature()` function maps internal names to readable labels:
```python
"area_sqft"           → "floor area"
"city_Chennai"        → "city (Chennai)"
"amen_lift_available" → "lift"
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
import shap
explainer = shap.TreeExplainer(model)  # rebuilt from the model, not saved

# Predict (build_features adds the locality/builder encodings)
from models.features import build_features, predict_price
from pipeline.target_encoder import TargetEncoder
with open("models/artifacts/target_encoder.json") as f:
    encoder = TargetEncoder.from_dict(json.load(f))
df = pd.read_csv("data/processed/listings_processed.csv")
X = build_features(df, encoder, feature_names)
predictions = predict_price(model, X)  # ₹
```
