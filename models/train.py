"""
Main training script — train five models, Optuna-tune XGBoost & LightGBM, save best.
"""

import sys
import os
import json
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Project imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import MODEL_CONFIG
from models.evaluate import evaluate_model, plot_residuals, plot_error_by_city, plot_error_by_price_bracket, plot_learning_curve
from models.explain import create_explainer, global_explanations

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "listings_processed.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "models", "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ── Config ───────────────────────────────────────────────────────────────────
TARGET = MODEL_CONFIG["target_column"]
TEST_SIZE = MODEL_CONFIG["test_size"]
CV_FOLDS = MODEL_CONFIG["cv_folds"]
RANDOM_STATE = MODEL_CONFIG["random_state"]
OPTUNA_TRIALS = 50  # may be lowered to 30 if too slow


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_city_column(df):
    """Return the city column name — could be one-hot or raw."""
    # Check for one-hot city columns
    city_cols = [c for c in df.columns if c.startswith("city_")]
    if city_cols:
        return city_cols
    if "city" in df.columns:
        return ["city"]
    return []


def _load_data():
    """Load processed CSV, separate features / target, return split."""
    print(f"Loading data from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"  → {df.shape[0]} rows, {df.shape[1]} columns")

    # Keep the city column(s) separately for stratification & evaluation
    city_cols = _get_city_column(df)

    # Identify the city for stratification
    if "city" in df.columns:
        city_series = df["city"].copy()
    elif city_cols:
        # reconstruct city from one-hot
        city_df = df[city_cols]
        city_series = city_df.idxmax(axis=1).str.replace("city_", "", regex=False)
    else:
        city_series = pd.Series(["unknown"] * len(df), index=df.index)

    # Drop non-numeric / identifier columns from features
    drop_cols = [TARGET]
    meta_cols = ["title", "url", "posted_date", "listing_type", "builder",
                 "locality", "city", "amenities", "age_bucket", "property_type"]
    for c in meta_cols:
        if c in df.columns:
            drop_cols.append(c)

    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[TARGET]

    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])
    print(f"  → Feature matrix: {X.shape[1]} features")
    print(f"  → Features: {list(X.columns)}")

    # Stratified split by city
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=city_series,
    )
    city_test = city_series.loc[X_test.index].values

    return X_train, X_test, y_train, y_test, city_test, X.columns.tolist()


# ── Optuna objective factories ───────────────────────────────────────────────

def _xgb_objective(X_train, y_train):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": 0,
        }
        model = XGBRegressor(**params)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=CV_FOLDS,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        return -scores.mean()
    return objective


def _lgbm_objective(X_train, y_train):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = LGBMRegressor(**params)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=CV_FOLDS,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        return -scores.mean()
    return objective


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    X_train, X_test, y_train, y_test, city_test, feature_names = _load_data()

    results = {}

    # ── 1. Linear Regression ─────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  1/5  Linear Regression (baseline)   ║")
    print("╚══════════════════════════════════════╝")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    results["linear_regression"] = evaluate_model(lr, X_test, y_test)
    _print_metrics("Linear Regression", results["linear_regression"])

    # ── 2. Ridge Regression ──────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  2/5  Ridge Regression               ║")
    print("╚══════════════════════════════════════╝")
    ridge = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    ridge.fit(X_train, y_train)
    results["ridge"] = evaluate_model(ridge, X_test, y_test)
    _print_metrics("Ridge", results["ridge"])

    # ── 3. Random Forest ─────────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  3/5  Random Forest (n=200)           ║")
    print("╚══════════════════════════════════════╝")
    rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    results["random_forest"] = evaluate_model(rf, X_test, y_test)
    _print_metrics("Random Forest", results["random_forest"])

    # ── 4. XGBoost + Optuna ──────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  4/5  XGBoost + Optuna Tuning         ║")
    print("╚══════════════════════════════════════╝")
    t0 = time.time()
    trials = OPTUNA_TRIALS
    study_xgb = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study_xgb.optimize(_xgb_objective(X_train, y_train), n_trials=trials, show_progress_bar=True)
    elapsed = time.time() - t0
    print(f"  XGBoost Optuna done in {elapsed:.0f}s — best trial RMSE: {study_xgb.best_value:,.0f}")
    if elapsed > 600 and OPTUNA_TRIALS > 30:
        print("  ⚠ slow — will reduce LightGBM to 30 trials")
        trials = 30

    xgb_best = XGBRegressor(**study_xgb.best_params, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    xgb_best.fit(X_train, y_train)
    results["xgboost"] = evaluate_model(xgb_best, X_test, y_test)
    _print_metrics("XGBoost", results["xgboost"])

    # ── 5. LightGBM + Optuna ─────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  5/5  LightGBM + Optuna Tuning        ║")
    print("╚══════════════════════════════════════╝")
    t0 = time.time()
    study_lgbm = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study_lgbm.optimize(_lgbm_objective(X_train, y_train), n_trials=trials, show_progress_bar=True)
    elapsed = time.time() - t0
    print(f"  LightGBM Optuna done in {elapsed:.0f}s — best trial RMSE: {study_lgbm.best_value:,.0f}")

    lgbm_best = LGBMRegressor(**study_lgbm.best_params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgbm_best.fit(X_train, y_train)
    results["lightgbm"] = evaluate_model(lgbm_best, X_test, y_test)
    _print_metrics("LightGBM", results["lightgbm"])

    # ── Comparison table ─────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("MODEL COMPARISON")
    print("=" * 72)
    print(f"{'Model':<22} {'RMSE':>14} {'MAE':>14} {'MAPE':>8} {'R²':>8}")
    print("-" * 72)
    for name, m in results.items():
        print(f"{name:<22} {m['rmse']:>14,.0f} {m['mae']:>14,.0f} {m['mape']:>7.2f}% {m['r2']:>7.4f}")
    print("-" * 72)

    # ── Determine best model ─────────────────────────────────────────────
    best_name = min(results, key=lambda k: results[k]["rmse"])
    print(f"\n🏆 Best model: {best_name}  (RMSE = {results[best_name]['rmse']:,.0f})")

    models_map = {
        "linear_regression": lr,
        "ridge": ridge,
        "random_forest": rf,
        "xgboost": xgb_best,
        "lightgbm": lgbm_best,
    }
    best_model = models_map[best_name]

    # ── Save best model ──────────────────────────────────────────────────
    model_path = os.path.join(ARTIFACTS_DIR, "best_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"  → saved best model to {model_path}")

    # ── Save comparison JSON ─────────────────────────────────────────────
    results["best_model"] = best_name
    json_path = os.path.join(ARTIFACTS_DIR, "model_comparison.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  → saved comparison to {json_path}")

    # ── Evaluation plots (best model) ────────────────────────────────────
    print("\n── Generating evaluation plots ──")
    y_pred = best_model.predict(X_test)

    plot_residuals(y_test.values, y_pred,
                   os.path.join(ARTIFACTS_DIR, "residuals.png"))
    plot_error_by_city(y_test.values, y_pred, city_test,
                       os.path.join(ARTIFACTS_DIR, "error_by_city.png"))
    plot_error_by_price_bracket(y_test.values, y_pred,
                                os.path.join(ARTIFACTS_DIR, "error_by_price_bracket.png"))
    # Learning curve on a lighter estimator for speed
    if best_name in ("xgboost", "lightgbm"):
        lc_model = models_map[best_name]
    else:
        lc_model = best_model
    plot_learning_curve(lc_model, X_train, y_train,
                        os.path.join(ARTIFACTS_DIR, "learning_curve.png"),
                        cv=3)

    # ── SHAP explanations ────────────────────────────────────────────────
    print("\n── Generating SHAP explanations ──")
    # Use a tree model for TreeExplainer
    if best_name in ("random_forest", "xgboost", "lightgbm"):
        shap_model = best_model
    else:
        # fallback: use the best tree model
        for fallback in ("xgboost", "lightgbm", "random_forest"):
            if fallback in models_map:
                shap_model = models_map[fallback]
                print(f"  (using {fallback} for SHAP since best model is linear)")
                break

    explainer = create_explainer(shap_model, X_train)
    global_explanations(explainer, X_test, ARTIFACTS_DIR)

    # Save explainer
    explainer_path = os.path.join(ARTIFACTS_DIR, "shap_explainer.pkl")
    joblib.dump(explainer, explainer_path)
    print(f"  → saved SHAP explainer to {explainer_path}")

    # Save feature names for the app
    feature_names_path = os.path.join(ARTIFACTS_DIR, "feature_names.json")
    with open(feature_names_path, "w") as f:
        json.dump(feature_names, f)
    print(f"  → saved feature names to {feature_names_path}")

    print("\n✅ All done!")
    return results, best_name


def _print_metrics(name, m):
    print(f"  RMSE  = {m['rmse']:>14,.0f}")
    print(f"  MAE   = {m['mae']:>14,.0f}")
    print(f"  MAPE  = {m['mape']:>7.2f}%")
    print(f"  R²    = {m['r2']:>7.4f}")


if __name__ == "__main__":
    main()
