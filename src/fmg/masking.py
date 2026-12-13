"""Test-time missingness generators.

All generators return a boolean mask of shape (n, p) over the raw feature
columns. Non-maskable columns (the always-observed driver) are never masked.
`rate` is the target expected fraction of maskable cells (MCAR/MAR/MNAR) or
the fraction of rows losing the top-k block (block).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def calibrate_intercept(score: np.ndarray, rate: float, tol: float = 1e-10) -> float:
    """Bisection for alpha such that mean(sigmoid(alpha + score)) == rate."""
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _sigmoid(mid + score).mean() < rate:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


class MaskSpec:
    """Train-fitted reference statistics needed by MAR/MNAR generators."""

    def __init__(self, X_train: pd.DataFrame, categorical: list[str], driver: str,
                 mar_log_or: float = np.log(2.0), mnar_slope: float = 1.0):
        self.columns = list(X_train.columns)
        self.categorical = list(categorical)
        self.driver = driver
        self.maskable = np.array([c != driver for c in self.columns])
        d = X_train[driver].astype(float)
        self.drv_mu, self.drv_sd = float(d.mean()), float(d.std() or 1.0)
        self.mar_log_or, self.mnar_slope = mar_log_or, mnar_slope
        self.num_stats, self.cat_scores = {}, {}
        for c in self.columns:
            if c in self.categorical:
                freq = X_train[c].astype(str).value_counts(normalize=True)
                s = -np.log(freq)
                self.cat_scores[c] = ((s - s.mean()) / (s.std() or 1.0)).to_dict()
            else:
                v = X_train[c].astype(float)
                self.num_stats[c] = (float(v.median()), float(v.std() or 1.0))

    def driver_z(self, X: pd.DataFrame) -> np.ndarray:
        return (X[self.driver].astype(float).to_numpy() - self.drv_mu) / self.drv_sd

    def mnar_score(self, X: pd.DataFrame) -> np.ndarray:
        """Per-cell self-masking score: depends only on that cell's own value."""
        S = np.zeros(X.shape)
        for j, c in enumerate(self.columns):
            if c in self.categorical:
                S[:, j] = X[c].astype(str).map(self.cat_scores[c]).fillna(0.0).to_numpy()
            else:
                med, sd = self.num_stats[c]
                S[:, j] = (X[c].astype(float).to_numpy() - med) / sd
        return np.clip(S, -5, 5) * self.mnar_slope


def mask_mcar(X, spec: MaskSpec, rate, rng):
    m = rng.rand(*X.shape) < rate
    m[:, ~spec.maskable] = False
    return m


def mask_mar(X, spec: MaskSpec, rate, rng):
    """Row propensity = logistic(alpha + log(OR) * z_driver); driver never masked."""
    score = spec.mar_log_or * spec.driver_z(X)
    alpha = calibrate_intercept(score, rate)
    p_row = _sigmoid(alpha + score)
    m = rng.rand(*X.shape) < p_row[:, None]
    m[:, ~spec.maskable] = False
    return m


def mask_mnar(X, spec: MaskSpec, rate, rng):
    """Self-masking: cell propensity = logistic(alpha + slope * z_ij(own value))."""
    S = spec.mnar_score(X)[:, spec.maskable]
    alpha = calibrate_intercept(S.ravel(), rate)
    m = np.zeros(X.shape, dtype=bool)
    m[:, spec.maskable] = rng.rand(*S.shape) < _sigmoid(alpha + S)
    return m


def mask_block(X, spec: MaskSpec, rate, rng, block_cols: list[str]):
    """Top-k important features missing together for a `rate` fraction of rows."""
    m = np.zeros(X.shape, dtype=bool)
    rows = rng.rand(X.shape[0]) < rate
    idx = [spec.columns.index(c) for c in block_cols if c != spec.driver]
    m[np.ix_(rows, idx)] = True
    return m


def apply_mask(X: pd.DataFrame, m: np.ndarray) -> pd.DataFrame:
    out = X.copy()
    for j, c in enumerate(X.columns):
        if m[:, j].any():
            col = out[c].astype(object) if c in X.select_dtypes(exclude="number").columns else out[c]
            col = col.copy()
            col[m[:, j]] = np.nan
            out[c] = col
    return out


def make_mask(mech: str, X, spec, rate, rng, block_cols=None):
    if mech == "MCAR":
        return mask_mcar(X, spec, rate, rng)
    if mech == "MAR":
        return mask_mar(X, spec, rate, rng)
    if mech == "MNAR":
        return mask_mnar(X, spec, rate, rng)
    if mech == "BLOCK":
        return mask_block(X, spec, rate, rng, block_cols)
    raise ValueError(mech)
