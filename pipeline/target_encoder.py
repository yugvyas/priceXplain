"""
Leak-free target encoding for high-cardinality categoricals (locality, builder).

Encodes each category as the smoothed mean ``price_per_sqft`` of *other*
listings. Fit it on training rows only; use ``fit_transform_oof`` for the
training rows themselves so no row's encoding includes its own price.

With ``prior_col="city"``, small categories shrink toward their *city's*
mean rather than the all-India mean, and unseen ones get the city mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

DEFAULT_COLUMNS = {"locality_key": "locality_encoded", "builder": "builder_encoded"}


class TargetEncoder:
    def __init__(self, columns: dict[str, str] | None = None,
                 target: str = "price_per_sqft", smoothing: float = 10.0,
                 prior_col: str | None = None):
        self.columns = dict(columns or DEFAULT_COLUMNS)
        self.target = target
        self.smoothing = smoothing
        self.prior_col = prior_col
        self.global_mean_: float | None = None
        self.prior_means_: dict[str, float] = {}
        self.maps_: dict[str, dict[str, float]] = {}

    def _params(self):
        return dict(columns=self.columns, target=self.target,
                    smoothing=self.smoothing, prior_col=self.prior_col)

    def _priors(self, df: pd.DataFrame) -> pd.Series:
        """Per-row prior: the row's prior-group mean, else the global mean."""
        if self.prior_col is None:
            return pd.Series(self.global_mean_, index=df.index)
        return df[self.prior_col].astype(str).map(self.prior_means_).fillna(self.global_mean_)

    # ── Fit / transform ───────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "TargetEncoder":
        y = df[self.target]
        self.global_mean_ = float(y.mean())
        if self.prior_col is not None:
            self.prior_means_ = {str(k): float(v) for k, v in y.groupby(df[self.prior_col].astype(str)).mean().items()}
        prior = self._priors(df)
        m = self.smoothing
        self.maps_ = {}
        for col in self.columns:
            key = df[col].astype(str)
            stats = pd.DataFrame({"y": y, "prior": prior}).groupby(key).agg(
                sum=("y", "sum"), count=("y", "count"), prior=("prior", "first"))
            smoothed = (stats["sum"] + m * stats["prior"]) / (stats["count"] + m)
            self.maps_[col] = {k: float(v) for k, v in smoothed.items()}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encoded columns; unseen categories get their prior (city or global mean)."""
        if self.global_mean_ is None:
            raise RuntimeError("TargetEncoder is not fitted")
        prior = self._priors(df)
        out = pd.DataFrame(index=df.index)
        for col, enc_name in self.columns.items():
            out[enc_name] = df[col].astype(str).map(self.maps_[col]).fillna(prior).astype(float)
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
            fold_enc = TargetEncoder(**self._params())
            fold_enc.fit(df.iloc[fit_idx])
            out.iloc[enc_idx] = fold_enc.transform(df.iloc[enc_idx]).values
        self.fit(df)
        return out

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            **self._params(),
            "global_mean": self.global_mean_,
            "prior_means": self.prior_means_,
            "maps": self.maps_,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TargetEncoder":
        enc = cls(d["columns"], d["target"], d["smoothing"], d.get("prior_col"))
        enc.global_mean_ = d["global_mean"]
        enc.prior_means_ = d.get("prior_means", {})
        enc.maps_ = d["maps"]
        return enc

    @property
    def encoded_names(self) -> list[str]:
        return list(self.columns.values())
