"""Label-free monitoring estimator of dR(g0) / FMG from the observed test missingness.

Uses only (i) the observed missingness pattern of the unlabeled masked test batch
and its observed driver feature, and (ii) the labeled clean calibration split.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class PatternModel:
    def fit(self, M: np.ndarray, z_driver: np.ndarray, maskable: np.ndarray):
        """M: observed boolean missingness of the test batch; z_driver: observed driver."""
        Mm = M[:, maskable]
        self.maskable = maskable
        self.feat_rate = Mm.mean(0)
        self.rbar = max(self.feat_rate.mean(), 1e-9)
        k = Mm.sum(1)
        p = Mm.shape[1]
        # binomial logistic of row missing count on driver, via stacked cells
        yy = np.concatenate([np.ones(k.sum()), np.zeros(len(k) * p - k.sum())])
        xx = np.concatenate([np.repeat(z_driver, k), np.repeat(z_driver, p - k)])[:, None]
        if 0 < yy.mean() < 1:
            lr = LogisticRegression(C=1e6, max_iter=200).fit(xx, yy)
            self.a, self.b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
        else:
            self.a, self.b = (-50.0 if yy.mean() == 0 else 50.0), 0.0
        return self

    def sample(self, z_driver_cal: np.ndarray, rng) -> np.ndarray:
        n = len(z_driver_cal)
        p_row = 1 / (1 + np.exp(-(self.a + self.b * z_driver_cal)))
        P = np.clip(p_row[:, None] * (self.feat_rate / self.rbar)[None, :], 0, 1)
        M = np.zeros((n, len(self.maskable)), dtype=bool)
        M[:, self.maskable] = rng.rand(n, P.shape[1]) < P
        return M
