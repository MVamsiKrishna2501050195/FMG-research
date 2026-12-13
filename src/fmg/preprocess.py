"""Preprocessing arms. All transformers are fit on clean training data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def typeaware(num, cat, sparse: bool = False):
    """PRIMARY: raw-space median/mode imputation, then standardize/one-hot.
    sparse=True keeps the one-hot block sparse (identical values; lower peak memory)."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse))]), cat),
    ], remainder="drop", sparse_threshold=1.0 if sparse else 0.3)


def ordinal_typeaware(num, cat):
    """Raw-space median/mode imputation then ordinal codes (used in the LightGBM test)."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat),
    ], remainder="drop")


def native_nan(num, cat):
    """Native-NaN arm: numerics passed through with NaN, categoricals ordinal with NaN kept."""
    return ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan), cat),
    ], remainder="drop")


class LegacyArm:
    """SECONDARY (original paper): integer-encode, min-max scale, median impute in that space."""

    def fit(self, X: pd.DataFrame, cat):
        self.cols, self.cat = list(X.columns), list(cat)
        self.maps = {c: {v: i for i, v in enumerate(sorted(X[c].astype(str).unique()))} for c in cat}
        Z = self._encode(X)
        self.lo, self.hi = np.nanmin(Z, 0), np.nanmax(Z, 0)
        self.rng_ = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        Zs = (Z - self.lo) / self.rng_
        self.med = np.nanmedian(Zs, 0)
        return self

    def _encode(self, X):
        Z = np.empty(X.shape, dtype=float)
        for j, c in enumerate(self.cols):
            if c in self.cat:
                s = X[c]
                Z[:, j] = [np.nan if (v is None or (isinstance(v, float) and np.isnan(v)))
                           else self.maps[c].get(str(v), -1) for v in s]
            else:
                Z[:, j] = X[c].astype(float).to_numpy()
        return Z

    def transform(self, X):
        Zs = (self._encode(X) - self.lo) / self.rng_
        r, c = np.where(np.isnan(Zs))
        Zs[r, c] = self.med[c]
        return Zs


class RawImputer:
    """Raw-space imputer used by recovery candidates; output is a complete raw frame."""

    def __init__(self, kind: str, num, cat, max_ref: int = 2000, seed: int = 0):
        self.kind, self.num, self.cat, self.max_ref, self.seed = kind, list(num), list(cat), max_ref, seed

    def fit(self, X: pd.DataFrame):
        Xr = X if len(X) <= self.max_ref else X.sample(self.max_ref, random_state=self.seed)
        if self.kind == "knn":
            self.num_imp = Pipeline([("sc", StandardScaler()), ("knn", KNNImputer(n_neighbors=5))])
        elif self.kind == "iterative":
            self.num_imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=self.seed)
        else:
            self.num_imp = SimpleImputer(strategy="median")
        if self.num:
            self.num_imp.fit(Xr[self.num].astype(float))
        self.modes = {c: X[c].mode().iloc[0] for c in self.cat}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self.num and X[self.num].isna().any().any():
            v = self.num_imp.transform(X[self.num].astype(float))
            if self.kind == "knn":  # undo scaling
                sc = self.num_imp.named_steps["sc"]
                v = v * sc.scale_ + sc.mean_
            out[self.num] = v
        for c in self.cat:
            out[c] = out[c].where(out[c].notna(), self.modes[c])
        return out
