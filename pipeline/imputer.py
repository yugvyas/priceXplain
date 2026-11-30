"""
Impute missing values in the cleaned listings DataFrame.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

logger = logging.getLogger(__name__)


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values and drop rows where price is NaN.

    Strategy
    --------
    1. Drop rows with NaN price (target column — cannot impute).
    2. KNN imputation (k=5) for ``area_sqft`` and ``age_years`` (neighbours by
       BHK and each other — never by price).
    3. Mode imputation for ``bathrooms`` grouped by ``bedrooms`` (BHK).
    4. Fill ``furnishing`` NaN → "Unknown".
    5. Fill ``builder`` NaN → "Unknown".
    """
    out = df.copy()
    n_before = len(out)

    # 1. Drop NaN prices --------------------------------------------------- #
    out = out.dropna(subset=["price"]).reset_index(drop=True)
    logger.info("Dropped %d rows with NaN price (%d → %d)", n_before - len(out), n_before, len(out))

    # 2. KNN imputation for area_sqft and age_years ------------------------ #
    knn_cols = [c for c in ("area_sqft", "age_years") if c in out.columns]
    if knn_cols:
        imputer = KNNImputer(n_neighbors=5)
        # Neighbour signals must not include price: it's the target, and
        # imputing features from it leaks the answer into the inputs.
        aux_cols = [c for c in ("bedrooms",) if c in out.columns]
        fit_cols = knn_cols + [c for c in aux_cols if c not in knn_cols]
        sub = out[fit_cols].copy()
        imputed = pd.DataFrame(imputer.fit_transform(sub), columns=fit_cols, index=out.index)
        for col in knn_cols:
            out[col] = imputed[col]
        logger.info("KNN-imputed columns: %s", knn_cols)

    # 3. Mode imputation for bathrooms grouped by BHK ---------------------- #
    if "bathrooms" in out.columns and "bedrooms" in out.columns:
        bath_null = out["bathrooms"].isna()
        if bath_null.any():
            mode_map = (
                out.dropna(subset=["bathrooms"])
                .groupby("bedrooms")["bathrooms"]
                .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else np.nan)
            )
            overall_mode = out["bathrooms"].mode()
            overall_mode_val = overall_mode.iloc[0] if len(overall_mode) > 0 else 2

            def _fill(row):
                if pd.isna(row["bathrooms"]):
                    return mode_map.get(row.get("bedrooms"), overall_mode_val)
                return row["bathrooms"]

            out["bathrooms"] = out.apply(_fill, axis=1)
            logger.info("Mode-imputed %d missing bathrooms values", bath_null.sum())

    # 4 & 5. Categorical fills --------------------------------------------- #
    if "furnishing" in out.columns:
        n_furn = out["furnishing"].isna().sum()
        out["furnishing"] = out["furnishing"].fillna("Unknown")
        if n_furn:
            logger.info("Filled %d NaN furnishing → 'Unknown'", n_furn)

    if "builder" in out.columns:
        n_bld = out["builder"].isna().sum()
        out["builder"] = out["builder"].fillna("Unknown")
        if n_bld:
            logger.info("Filled %d NaN builder → 'Unknown'", n_bld)

    return out
