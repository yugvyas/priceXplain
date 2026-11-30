# PriceXplain — ML Modeling

## Overview

Five models are trained and compared. XGBoost and LightGBM get Optuna hyperparameter tuning (50 trials each). The best model (by RMSE) is saved along with SHAP explanations.

**Run training:**
```bash
cd priceXplain
python -m models.train
```

**Output artifacts** (all saved to `models/artifacts/`):
- `best_model.pkl` — serialized best model (joblib)
- `shap_explainer.pkl` — SHAP TreeExplainer (joblib)
- `model_comparison.json` — metrics for all 5 models
- `feature_names.json` — ordered list of 28 feature names
- `*.png` — evaluation and SHAP plots

---

## Model Comparison Results

| Model | RMSE | MAE | MAPE | R² |
|-------|------|-----|------|----|
| Linear Regression | ₹93.2L | ₹41.2L | 34.69% | 0.8043 |
| Ridge Regression | ₹93.2L | ₹41.2L | 34.69% | 0.8043 |
| Random Forest (n=200) | ₹50.9L | ₹6.1L | 1.74% | 0.9416 |
| **XGBoost (Optuna)** | **₹38.2L** | **₹7.0L** | **3.49%** | **0.9671** |
| LightGBM (Optuna) | ₹43.2L | ₹8.4L | 3.58% | 0.9580 |

**🏆 Winner: XGBoost** — lowest RMSE, highest R², competitive MAPE.

> Note: Random Forest has better MAE/MAPE but worse RMSE, suggesting XGBoost handles high-value outliers better while Random Forest is more accurate on median-priced properties.

---

## Training Details

### Data Split
- **80/20** train/test split
- **Stratified by city** (ensures proportional representation)
- Random state = 42 for reproducibility

### Feature Selection
- 28 numeric features used (see `feature_names.json`)
- Non-numeric columns dropped: title, url, posted_date, listing_type, builder, locality, city, amenities, age_bucket, property_type
- Target: `price` (float, in ₹)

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
- Objective: minimize RMSE
- XGBoost Optuna took ~5 minutes
- LightGBM Optuna took ~3 minutes

---

## Evaluation Plots (Saved)

| Plot | File | What It Shows |
|------|------|---------------|
| Residuals | `residuals.png` | Predicted vs (Actual - Predicted). Should be centered around 0. |
| Error by City | `error_by_city.png` | MAE breakdown per city. Checks for geographic bias. |
| Error by Price | `error_by_price_bracket.png` | MAE by price quintile. Checks for heteroscedasticity. |
| Learning Curve | `learning_curve.png` | Train vs validation RMSE at different training sizes. Checks overfitting. |

---

## SHAP Explainability

### Implementation (`models/explain.py`)

Three levels of explanation:

#### 1. Global Explanations (`global_explanations()`)
- **Beeswarm summary plot** → which features matter most, and in which direction
- **Feature importance bar chart** → magnitude-only ranking
- **Dependence plots** for top 5 features:
  - `price_per_sqft` (highest impact)
  - `area_sqft`
  - `locality_encoded`
  - `bedrooms`
  - `age_years`

#### 2. Local Explanations (`local_explanation()`)
For a single property, returns:
```python
{
    "shap_values": [0.5e6, -0.3e6, ...],      # per-feature contributions
    "base_value": 15000000.0,                   # expected/average prediction
    "feature_contributions": [                  # sorted by |magnitude|
        ("price_per_sqft", 5000000.0),
        ("area_sqft", 3000000.0),
        ("locality_encoded", -2000000.0),
        ...
    ]
}
```

#### 3. Natural Language Explanation (`generate_explanation_text()`)
Produces human-readable text like:
> "This 3BHK in Whitefield, Bangalore is listed at ₹85.0L but our model predicts ₹98.0L. Key factors driving the prediction higher: larger area (+₹8.0L), locality premium (+₹5.0L). Factors pulling the price down: building age (-₹6.0L), furnishing level (-₹4.0L)."

### Feature Name → Human-Readable Mapping

The `_pretty_feature()` function maps internal names to readable labels:
```python
"area_sqft"           → "larger area"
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

# Predict
df = pd.read_csv("data/processed/listings_processed.csv")
X = df[feature_names].fillna(0)
predictions = model.predict(X)
```
