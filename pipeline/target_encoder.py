"""
Leak-free target encoding for high-cardinality categoricals (locality, builder).

Encodes each category as the smoothed mean ``price_per_sqft`` of *other*
listings. Fit it on training rows only; use ``fit_transform_oof`` for the
training rows themselves so no row's encoding includes its own price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

DEFAULT_COLUMNS = {"locality": "locality_encoded", "builder": "builder_encoded"}


class TargetEncoder:
    def __init__(self, columns: dict[str, str] | None = None,
                 target: str = "price_per_sqft", smoothing: float = 20.0):
        self.columns = dict(columns or DEFAULT_COLUMNS)
        self.target = target
        self.smoothing = smoothing
        self.global_mean_: float | None = None
        self.maps_: dict[str, dict[str, float]] = {}

    # ── Fit / transform ───────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "TargetEncoder":
        y = df[self.target]
        self.global_mean_ = float(y.mean())
        m = self.smoothing
        self.maps_ = {}
        for col in self.columns:
            stats = y.groupby(df[col].astype(str)).agg(["sum", "count"])
            smoothed = (stats["sum"] + m * self.global_mean_) / (stats["count"] + m)
            self.maps_[col] = {k: float(v) for k, v in smoothed.items()}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of encoded columns; unseen categories get the global mean."""
        if self.global_mean_ is None:
            raise RuntimeError("TargetEncoder is not fitted")
        out = pd.DataFrame(index=df.index)
        for col, enc_name in self.columns.items():
            out[enc_name] = (
                df[col].astype(str).map(self.maps_[col]).fillna(self.global_mean_).astype(float)
            )
        return out

    def fit_transform_oof(self, df: pd.DataFrame, n_splits: int = 5,
                          random_state: int = 42) -> pd.DataFrame:
        """
        Out-of-fold encodings for the rows used to fit, then fit on all of them.

        Each row is encoded by an encoder that never saw that row, so the
        model can't read a row's own price back out of its encoding.
        """
        out = pd.DataFrame(index=df.index, columns=list(self.columns.values()), dtype=float)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for fit_idx, enc_idx in kf.split(df):
            fold_enc = TargetEncoder(self.columns, self.target, self.smoothing)
            fold_enc.fit(df.iloc[fit_idx])
            out.iloc[enc_idx] = fold_enc.transform(df.iloc[enc_idx]).values
        self.fit(df)
        return out

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "target": self.target,
            "smoothing": self.smoothing,
            "global_mean": self.global_mean_,
            "maps": self.maps_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TargetEncoder":
        enc = cls(d["columns"], d["target"], d["smoothing"])
        enc.global_mean_ = d["global_mean"]
        enc.maps_ = d["maps"]
        return enc

    @property
    def encoded_names(self) -> list[str]:
        return list(self.columns.values())
