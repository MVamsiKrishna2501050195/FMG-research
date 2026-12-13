"""Shared protocol pieces: splitting, seeding, importance, prediction helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MECH_ID = {"MCAR": 1, "MAR": 2, "MNAR": 3, "BLOCK": 4}


def split(ds, seed: int, frac=(0.6, 0.2, 0.2)):
    """Stratified (label x group) train/calibration/test split."""
    strata = ds.y * 2 + ds.g
    idx = np.arange(len(ds.y))
    tr, rest = train_test_split(idx, train_size=frac[0], random_state=seed, stratify=strata)
    cal, te = train_test_split(rest, test_size=frac[2] / (frac[1] + frac[2]), random_state=seed,
                               stratify=strata[rest])
    assert not (set(tr) & set(cal) or set(tr) & set(te) or set(cal) & set(te))
    return tr, cal, te


def mask_rng(seed: int, mech: str, rate: float, draw: int, stream: int = 0) -> np.random.RandomState:
    """Deterministic RNG per (seed, mechanism, rate, draw, stream); shared across models/arms."""
    return np.random.RandomState(
        (seed * 1_000_003 + MECH_ID[mech] * 10_007 + int(round(rate * 1000)) * 101 + draw * 7 + stream)
        % (2**31 - 1))


def block_columns(predict_fn, X_cal: pd.DataFrame, y_cal, driver: str, k: int, seed: int,
                  n_sub: int = 800) -> list[str]:
    """Top-k raw features by permutation importance (accuracy drop) on calibration."""
    rng = np.random.RandomState(seed)
    sub = rng.choice(len(X_cal), size=min(n_sub, len(X_cal)), replace=False)
    Xs, ys = X_cal.iloc[sub].reset_index(drop=True), np.asarray(y_cal)[sub]
    base = np.mean(predict_fn(Xs) == ys)
    imp = {}
    for c in Xs.columns:
        if c == driver:
            continue
        Xp = Xs.copy()
        Xp[c] = Xp[c].to_numpy()[rng.permutation(len(Xp))]
        imp[c] = base - np.mean(predict_fn(Xp) == ys)
    return [c for c, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:k]]
