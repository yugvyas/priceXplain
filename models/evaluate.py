"""
Model evaluation utilities — metrics, residual plots, error breakdowns, learning curves.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import learning_curve
import os


# ── Metrics ──────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test):
    """Return dict with RMSE, MAE, MAPE, R² for *model* on *X_test*/*y_test*."""
    from models.features import predict_price
    return evaluate_model_from_preds(np.asarray(y_test), predict_price(model, X_test))


def evaluate_model_from_preds(y_true, y_pred):
    """Return dict with RMSE, MAE, MAPE, R² for given true/predicted arrays."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    # MAPE — guard against zeros
    mask = y_true != 0
    ape = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    mape = float(np.mean(ape) * 100)
    # Median APE: the typical error. Real listings have a long tail of odd
    # asking prices that dominates the mean.
    median_ape = float(np.median(ape) * 100)
    r2 = float(r2_score(y_true, y_pred))
    # R² on log price: what the model optimises, and not dominated by a few
    # very expensive listings the way R² in ₹ is.
    r2_log = float(r2_score(np.log(y_true[mask]), np.log(np.clip(y_pred[mask], 1, None))))
    return {"rmse": rmse, "mae": mae, "mape": mape, "median_ape": median_ape,
            "r2": r2, "r2_log": r2_log}


# ── Plots ────────────────────────────────────────────────────────────────────

def plot_residuals(y_true, y_pred, save_path):
    """Residual scatter plot: predicted vs residuals."""
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_pred, residuals, alpha=0.35, s=12, edgecolors="none")
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted Price (₹)")
    ax.set_ylabel("Residual (Actual − Predicted)")
    ax.set_title("Residual Plot")
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  → saved residual plot to {save_path}")


def plot_error_by_city(y_true, y_pred, cities, save_path):
    """Bar chart of MAE broken down by city."""
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "city": cities})
    city_mae = df.groupby("city").apply(
        lambda g: mean_absolute_error(g["y_true"], g["y_pred"])
    ).sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    city_mae.plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("Mean Absolute Error (₹)")
    ax.set_title("MAE by City")
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  → saved city error plot to {save_path}")


def plot_error_by_price_bracket(y_true, y_pred, save_path):
    """MAE broken down by price bracket."""
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    # Create brackets based on actual price quantiles
    df["bracket"] = pd.qcut(df["y_true"], q=5, duplicates="drop")
    bracket_mae = df.groupby("bracket", observed=True).apply(
        lambda g: mean_absolute_error(g["y_true"], g["y_pred"])
    ).sort_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    bracket_mae.plot.bar(ax=ax, color="coral")
    ax.set_xlabel("Price Bracket (₹)")
    ax.set_ylabel("MAE (₹)")
    ax.set_title("MAE by Price Bracket")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  → saved price-bracket error plot to {save_path}")


def plot_learning_curve(model, X, y, save_path, cv=5, ylabel="RMSE (log ₹)"):
    """Learning curve to check overfitting."""
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=cv,
        train_sizes=np.linspace(0.1, 1.0, 8),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    train_rmse = -train_scores.mean(axis=1)
    test_rmse = -test_scores.mean(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_sizes, train_rmse, "o-", label="Train RMSE")
    ax.plot(train_sizes, test_rmse, "o-", label="Validation RMSE")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel(ylabel)
    ax.set_title("Learning Curve")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  → saved learning curve to {save_path}")
