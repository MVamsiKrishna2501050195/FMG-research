"""Replay-MNAR: label-free mask replay that can identify self-masking (value-dependent) missingness.

Setting: clean calibration set (full feature distribution f_cal) and a masked, unlabelled test batch.
Assume no covariate shift other than the missingness. For a partially missing feature j with observed
test missing rate r_j, the observed test values satisfy f_obs(x) = f_cal(x) (1 - p_j(x)) / (1 - r_j), so

    p_j(x) = 1 - (1 - r_j) * f_obs(x) / f_cal(x)          (identifiable from unlabelled data)

where x = (x_j, z) and z = always-observed numeric "driver" columns of the batch (so the model nests MAR).

1. Density ratio: logistic regression of [observed test rows (label 1)] vs [calibration rows (label 0)] on
   B(x_j) (quantile-bin one-hot for numeric, level one-hot with rare levels pooled for categorical) plus
   standardised z. Class-prior correction: f_obs/f_cal = odds * n_cal / n_obs. p_j is clipped to
   [0, 0.99] and renormalised (logit-intercept shift) so mean_cal(p_j) = r_j.
2. Detector: per feature, likelihood-ratio test of the nested logistic models z-only vs z + B(x_j)
   (chi^2 with dim(B)-1 df; H0: missingness of x_j does not depend on x_j given z, i.e. MCAR/MAR).
   Holm correction over the partially missing features at level ALPHA.
3. Gated replay: if no feature is flagged, use the existing EmpiricalPattern replay unchanged. If any
   feature is flagged, simulate calibration masks cell-wise: flagged features with p_j(x_j, z),
   unflagged features with p_j(z) (z-only model), independent Bernoulli across cells. (Co-missingness
   patterns are not modelled in the flagged branch.)
No test labels are used anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from .masking import calibrate_intercept

ALPHA = 0.05
N_BINS = 8
MIN_LEVEL_FRAC = 0.01
MIN_MISSING = 20      # features with fewer missing test cells are not modelled/tested


def _design_x(xcal: pd.Series, numeric: bool):
    """Return a function mapping a column to a one-hot basis (bins fitted on calibration)."""
    if numeric:
        v = xcal.astype(float).to_numpy()
        edges = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]))
        k = len(edges) + 1
        return lambda s: np.eye(k)[np.searchsorted(edges, s.astype(float).to_numpy(), side="right")], k
    s = xcal.astype(str)
    freq = s.value_counts(normalize=True)
    levels = list(freq.index[freq >= MIN_LEVEL_FRAC])
    pos = {l: i for i, l in enumerate(levels)}
    k = len(levels) + 1  # last = pooled rare / unseen

    def f(col):
        idx = col.astype(str).map(pos).fillna(len(levels)).astype(int).to_numpy()
        return np.eye(k)[idx]
    return f, k


def _fit_lr(F, y):
    lr = LogisticRegression(C=1e4, max_iter=500)
    lr.fit(F, y)
    p = np.clip(lr.predict_proba(F)[:, 1], 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return lr, ll


def _renorm(p, rate):
    p = np.clip(p, 1e-6, 0.99)
    a = calibrate_intercept(np.log(p / (1 - p)), rate)
    return np.clip(1 / (1 + np.exp(-(a + np.log(p / (1 - p))))), 0.0, 0.99)


class ReplayMNAR:
    """Fit on (calibration X, masked test X, test mask M); see module docstring."""

    def fit(self, Xcal: pd.DataFrame, Xte_masked: pd.DataFrame, M: np.ndarray, numeric: list[str]):
        self.cols = list(Xcal.columns)
        num = set(numeric)
        drv = [c for j, c in enumerate(self.cols) if not M[:, j].any() and c in num]
        mu = Xcal[drv].astype(float).mean().to_numpy() if drv else np.zeros(0)
        sd = (Xcal[drv].astype(float).std().to_numpy() + 1e-9) if drv else np.zeros(0)
        zc = (Xcal[drv].astype(float).to_numpy() - mu) / sd if drv else np.zeros((len(Xcal), 0))
        zt = (Xte_masked[drv].astype(float).to_numpy() - mu) / sd if drv else np.zeros((len(M), 0))
        self.drivers, self.feats = drv, []
        n_cal = len(Xcal)
        self.P_full, self.P_z, pvals = {}, {}, []
        for j, c in enumerate(self.cols):
            mj = M[:, j]
            if mj.sum() < MIN_MISSING or (~mj).sum() < MIN_MISSING:
                continue
            r = float(mj.mean())
            obs = ~mj
            basis, k = _design_x(Xcal[c], c in num)
            Bc, Bt = basis(Xcal[c]), basis(Xte_masked[c][obs])
            y = np.r_[np.zeros(n_cal), np.ones(obs.sum())]
            Fz = np.vstack([zc, zt[obs]])
            Ff = np.hstack([np.vstack([Bc, Bt])[:, 1:], Fz])  # drop one bin column (intercept)
            prior = n_cal / obs.sum()
            lr_f, ll_f = _fit_lr(Ff, y)
            if Fz.shape[1]:
                lr_z, ll_z = _fit_lr(Fz, y)
                odds_z = np.exp(lr_z.decision_function(zc))
            else:
                ll_z = float(len(y) * (np.mean(y) * np.log(np.mean(y)) + (1 - np.mean(y)) * np.log(1 - np.mean(y))))
                odds_z = np.full(n_cal, obs.sum() / n_cal)
            lrt = max(2 * (ll_f - ll_z), 0.0)
            pvals.append(float(stats.chi2.sf(lrt, df=max(k - 1, 1))))
            self.feats.append(j)
            odds_f = np.exp(lr_f.decision_function(np.hstack([Bc[:, 1:], zc])))
            self.P_full[j] = _renorm(1 - (1 - r) * odds_f * prior, r)
            self.P_z[j] = _renorm(1 - (1 - r) * odds_z * prior, r)
        self.pvals = np.array(pvals)
        self.flags = _holm(self.pvals, ALPHA)
        self.fired = bool(self.flags.any())
        self.min_p = float(self.pvals.min()) if len(self.pvals) else 1.0
        return self

    def p_matrix(self) -> np.ndarray:
        """Per-cell missingness probabilities on the calibration rows used in fit()."""
        n = len(next(iter(self.P_full.values()))) if self.P_full else 0
        P = np.zeros((n, len(self.cols)))
        for f, j in zip(self.flags, self.feats):
            P[:, j] = self.P_full[j] if f else self.P_z[j]
        return P

    def sample(self, rng) -> np.ndarray:
        P = self.p_matrix()
        return rng.rand(*P.shape) < P


def _holm(p: np.ndarray, alpha: float) -> np.ndarray:
    m = len(p)
    out = np.zeros(m, dtype=bool)
    for rank, i in enumerate(np.argsort(p)):
        if p[i] <= alpha / (m - rank):
            out[i] = True
        else:
            break
    return out
