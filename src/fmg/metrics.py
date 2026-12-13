"""Audit metrics. Losses are clean minus masked (positive = degradation)."""
from __future__ import annotations

import numpy as np


def _rate(num_mask, den_mask):
    d = den_mask.sum()
    return float(num_mask.sum() / d) if d else np.nan


def point(y, g, pred) -> dict:
    y, g, pred = np.asarray(y), np.asarray(g), np.asarray(pred)
    pos, neg = y == 1, y == 0
    return {
        "acc": float(np.mean(pred == y)),
        "tpr_all": _rate(pos & (pred == 1), pos),
        "rec_g0": _rate(pos & (g == 0) & (pred == 1), pos & (g == 0)),
        "rec_g1": _rate(pos & (g == 1) & (pred == 1), pos & (g == 1)),
        "fpr_g0": _rate(neg & (g == 0) & (pred == 1), neg & (g == 0)),
        "fpr_g1": _rate(neg & (g == 1) & (pred == 1), neg & (g == 1)),
    }


def contrast(clean: dict, masked: dict) -> dict:
    dA = clean["acc"] - masked["acc"]
    dR0 = clean["rec_g0"] - masked["rec_g0"]
    dR1 = clean["rec_g1"] - masked["rec_g1"]
    dT = clean["tpr_all"] - masked["tpr_all"]
    eo_clean = clean["rec_g1"] - clean["rec_g0"]
    eo_masked = masked["rec_g1"] - masked["rec_g0"]
    return {
        "dA": dA, "dR_g0": dR0, "dR_g1": dR1, "dTPR_all": dT,
        "dFPR_g0": masked["fpr_g0"] - clean["fpr_g0"],  # increase in FPR (masked - clean)
        "dEO_gap": eo_masked - eo_clean,
        "FMG": dR0 - dA,
        "prevalence_term": dT - dA,        # [dTPR_all - dA]
        "subgroup_excess": dR0 - dT,       # [dR(g0) - dTPR_all]
        "between_group": dR0 - dR1,
    }
