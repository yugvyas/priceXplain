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
from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Project imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import MODEL_CONFIG
from models.evaluate import evaluate_model, evaluate_model_from_preds, plot_residuals, plot_error_by_city, plot_error_by_price_bracket, plot_learning_curve
from models.explain import create_explainer, global_explanations
from models.features import base_feature_names, build_features, make_encoder, predict_price, to_model_target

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
OPTUNA_TRIALS = int(os.environ.get("OPTUNA_TRIALS", 50))


# ── Helpers ──────────────────────────────────────────────────────────────────

def _encoded_matrix(df_fit, base_cols, encoder):
    """Feature matrix for rows the encoder is fitted on (out-of-fold encodings)."""
    enc = encoder.fit_transform_oof(df_fit, n_splits=CV_FOLDS, random_state=RANDOM_STATE)
    return pd.concat([df_fit[base_cols], enc], axis=1)


def _load_data():
    """
    Load processed CSV and return a leak-free train/test split.

    - Inputs exclude the target and anything derived from it (price_per_sqft).
    - Locality/builder encodings are fitted on training rows only: training
      rows get out-of-fold encodings, test rows get the train-fitted encoder.
    """
    print(f"Loading data from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"  → {df.shape[0]} rows, {df.shape[1]} columns")

    base_cols = base_feature_names(df)
    encoder = make_encoder(df)
    feature_names = base_cols + encoder.encoded_names

    df_train, df_test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["city"],
    )
    X_train = _encoded_matrix(df_train, base_cols, encoder)[feature_names]
    X_test = build_features(df_test, encoder, feature_names)
    y_train, y_test = df_train[TARGET], df_test[TARGET]

    print(f"  → Feature matrix: {len(feature_names)} features")
    print(f"  → Features: {feature_names}")
    return df, X_train, X_test, y_train, y_test, df_test["city"].values, feature_names, encoder


def _crossfit(df, template_model, feature_names):
    """
    Out-of-fold predictions for every listing, for the Deal Finder.

    A model's prediction on a row it was trained on is close to that row's
    listed price, so scoring the full dataset with one model hides real
    mispricing. Instead each listing is priced by a fold model that never saw
    it (encoder included). The fold models are saved so the app can show SHAP
    explanations that match the price it displays.
    """
    base_cols = [c for c in feature_names if c in df.columns]
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models, encoders, fold_of = [], [], {}
    oof = pd.Series(np.nan, index=df.index)
    for k, (fit_idx, out_idx) in enumerate(skf.split(df, df["city"])):
        df_fit, df_out = df.iloc[fit_idx], df.iloc[out_idx]
        enc = make_encoder(df)
        X_fit = _encoded_matrix(df_fit, base_cols, enc)[feature_names]
        model = clone(template_model).fit(X_fit, to_model_target(df_fit[TARGET]))
        oof.iloc[out_idx] = predict_price(model, build_features(df_out, enc, feature_names))
        models.append(model)
        encoders.append(enc.to_dict())
        fold_of.update({int(i): k for i in df_out["listing_id"]})
        print(f"  fold {k + 1}/{CV_FOLDS} done")
    return {"models": models, "encoders": encoders, "fold": fold_of}, oof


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
    df, X_train, X_test, y_train, y_test, city_test, feature_names, encoder = _load_data()
    # Models learn log(price); evaluate_model / predict_price convert back to ₹.
    t_train = pd.Series(to_model_target(y_train), index=y_train.index)

    results = {}

    # ── 1. Linear Regression ─────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  1/5  Linear Regression (baseline)   ║")
    print("╚══════════════════════════════════════╝")
    lr = LinearRegression()
    lr.fit(X_train, t_train)
    results["linear_regression"] = evaluate_model(lr, X_test, y_test)
    _print_metrics("Linear Regression", results["linear_regression"])

    # ── 2. Ridge Regression ──────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  2/5  Ridge Regression               ║")
    print("╚══════════════════════════════════════╝")
    ridge = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    ridge.fit(X_train, t_train)
    results["ridge"] = evaluate_model(ridge, X_test, y_test)
    _print_metrics("Ridge", results["ridge"])

    # ── 3. Random Forest ─────────────────────────────────────────────────
    print("\n╔══════════════════════════════════════╗")
    print("║  3/5  Random Forest (n=200)           ║")
    print("╚══════════════════════════════════════╝")
    rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, t_train)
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
    study_xgb.optimize(_xgb_objective(X_train, t_train), n_trials=trials, show_progress_bar=True)
    elapsed = time.time() - t0
    print(f"  XGBoost Optuna done in {elapsed:.0f}s — best trial CV RMSE (log price): {study_xgb.best_value:.4f}")
    if elapsed > 600 and OPTUNA_TRIALS > 30:
        print("  ⚠ slow — will reduce LightGBM to 30 trials")
        trials = 30

    xgb_best = XGBRegressor(**study_xgb.best_params, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    xgb_best.fit(X_train, t_train)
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
    study_lgbm.optimize(_lgbm_objective(X_train, t_train), n_trials=trials, show_progress_bar=True)
    elapsed = time.time() - t0
    print(f"  LightGBM Optuna done in {elapsed:.0f}s — best trial CV RMSE (log price): {study_lgbm.best_value:.4f}")

    lgbm_best = LGBMRegressor(**study_lgbm.best_params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgbm_best.fit(X_train, t_train)
    results["lightgbm"] = evaluate_model(lgbm_best, X_test, y_test)
    _print_metrics("LightGBM", results["lightgbm"])

    # ── Comparison table ─────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("MODEL COMPARISON")
    print("=" * 72)
    print(f"{'Model':<22} {'RMSE':>14} {'MAE':>14} {'MAPE':>8} {'MdAPE':>8} {'R²':>8} {'R²log':>8}")
    print("-" * 72)
    for name, m in results.items():
        print(f"{name:<22} {m['rmse']:>14,.0f} {m['mae']:>14,.0f} {m['mape']:>7.2f}% {m['median_ape']:>7.2f}% {m['r2']:>7.4f} {m['r2_log']:>7.4f}")
    print("-" * 72)

    # ── Determine best model ─────────────────────────────────────────────
    # Pick by MAPE: models are trained on log price (relative error), and the
    # Deal Finder ranks listings by % gap, so relative accuracy is what matters.
    best_name = min(results, key=lambda k: results[k]["mape"])
    print(f"\n🏆 Best model: {best_name}  (MAPE = {results[best_name]['mape']:.2f}%)")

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
    joblib.dump(best_model, model_path, compress=3)
    print(f"  → saved best model to {model_path}")

    # ── Save comparison JSON ─────────────────────────────────────────────
    results["best_model"] = best_name
    json_path = os.path.join(ARTIFACTS_DIR, "model_comparison.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  → saved comparison to {json_path}")

    # ── Evaluation plots (best model) ────────────────────────────────────
    print("\n── Generating evaluation plots ──")
    y_pred = predict_price(best_model, X_test)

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
    plot_learning_curve(lc_model, X_train, t_train,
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

    # The explainer isn't saved: the app rebuilds it with
    # shap.TreeExplainer(best_model), which is identical and avoids pickling it.

    # Save feature names for the app
    feature_names_path = os.path.join(ARTIFACTS_DIR, "feature_names.json")
    with open(feature_names_path, "w") as f:
        json.dump(feature_names, f)
    print(f"  → saved feature names to {feature_names_path}")

    # Save the train-fitted encoder for the Valuation Calculator
    encoder_path = os.path.join(ARTIFACTS_DIR, "target_encoder.json")
    with open(encoder_path, "w") as f:
        json.dump(encoder.to_dict(), f)
    print(f"  → saved target encoder to {encoder_path}")

    # ── Cross-fitted predictions for the Deal Finder ─────────────────────
    print("\n── Cross-fitting out-of-fold predictions ──")
    bundle, oof = _crossfit(df, shap_model, feature_names)
    crossfit_path = os.path.join(ARTIFACTS_DIR, "crossfit.pkl")
    joblib.dump(bundle, crossfit_path, compress=3)
    print(f"  → saved {len(bundle['models'])} fold models to {crossfit_path}")

    oof_metrics = evaluate_model_from_preds(df[TARGET].values, oof.values)
    _print_metrics("Out-of-fold (all listings)", oof_metrics)
    results["crossfit_oof"] = oof_metrics
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n✅ All done!")
    return results, best_name


def _print_metrics(name, m):
    print(f"  RMSE  = {m['rmse']:>14,.0f}")
    print(f"  MAE   = {m['mae']:>14,.0f}")
    print(f"  MAPE  = {m['mape']:>7.2f}%")
    print(f"  MdAPE = {m['median_ape']:>7.2f}%")
    print(f"  R²    = {m['r2']:>7.4f}")


if __name__ == "__main__":
    main()
