"""FROZEN final label-free estimator of the masking-induced g0 recall drop (chosen on COMPAS seeds 0-9,
P2b-P2d; frozen 2026-12-07 before the held-out P2e evaluation; do not tune on P2e).

Inputs: a fitted classifier's positive-class score function, the clean labelled calibration set, the
masked unlabelled test batch and its missingness mask. Steps (threshold t = 0.5 everywhere):
  1. Plain replay: EmpiricalPattern (units.py) fit on the masked test batch, one mask per calibration row,
     dR_replay = R_g0(clean cal) - R_g0(masked cal).
  2. MNAR detector: ReplayMNAR (replay_mnar.py; N_BINS=8, MIN_LEVEL_FRAC=0.01, MIN_MISSING=20, LRT per
     partially missing feature, Holm at ALPHA=0.05). If it fires, replay-MNAR replaces plain replay:
     dR_core = replay-MNAR; else dR_core = dR_replay.
  3. Guards (only label-free quantities):
     G1 = always-observed shift test, guards.g1_perm_test with N_PERM=100 permutations (2-fold
          cross-fitted logistic AUC, calibration vs full test batch on the fully observed columns),
          fires at p < 0.05. Evaluated on every batch.
     G2 = guards.g2_falsify (slope rule, B0 = 0.5, Holm at 0.05), evaluated only if the detector fired.
  4. ATC adapted to g0 recall (units.LabelFreeBaselines, fit on clean calibration).
  5. Output: if G1 or G2 fires -> dR = max(dR_replay, dR_ATC) and flag = "population shift / self-masking
     falsified; estimates unreliable"; else dR = dR_core, flag = None. Alarm iff dR >= 0.05.
"""
from __future__ import annotations

import numpy as np

from . import masking, metrics
from .guards import _obs_design, g1_perm_test, g2_falsify
from .replay_mnar import ReplayMNAR
from .units import EmpiricalPattern, LabelFreeBaselines

CONFIG = {"threshold": 0.5, "alert_dR": 0.05, "detector": "ReplayMNAR LRT + Holm, alpha 0.05",
          "G1": "g1_perm_test, 100 permutations, alpha 0.05", "G2": "g2_falsify, B0 0.5, Holm alpha 0.05",
          "fallback": "max(plain replay, ATC) when G1 or G2 fires"}
N_PERM = 100
ALERT = 0.05


def _recall_drop(score, Xcal, ycal, gcal, Mcal, clean, t=0.5):
    masked = metrics.point(ycal, gcal, (score(masking.apply_mask(Xcal, Mcal)) >= t).astype(int))
    return metrics.contrast(clean, masked)["dR_g0"]


def final_policy(score, Xcal, ycal, gcal, Xm, M, g_te, numeric, seed=0, rng=None):
    """score: positive-class score function on raw frames; (Xcal, ycal, gcal) clean labelled calibration;
    Xm, M: masked test batch and its mask; g_te: the batch's group attribute (not its labels).
    Returns a dict with the final dR, alarm, flag and all components."""
    rng = np.random.RandomState(seed) if rng is None else rng
    s_cal = score(Xcal)
    clean = metrics.point(ycal, gcal, (s_cal >= 0.5).astype(int))
    ep = EmpiricalPattern().fit(Xm, M, numeric, seed=seed)
    dr_replay = _recall_drop(score, Xcal, ycal, gcal, ep.sample(Xcal, rng), clean)
    rm = ReplayMNAR().fit(Xcal, Xm, M, numeric)
    dr_core = _recall_drop(score, Xcal, ycal, gcal, rm.sample(rng), clean) if rm.fired else dr_replay
    _, Fc, Ft = _obs_design(Xcal, Xm, M, numeric)
    g1_auc, g1_p = g1_perm_test(Fc, Ft, seed, N_PERM)
    g1 = bool(g1_p < 0.05)
    g2, g2_p = g2_falsify(rm, Xcal, Xm, M, numeric) if rm.fired else (False, np.nan)
    b = LabelFreeBaselines().fit(s_cal, ycal, gcal).predict(score(Xm), g_te)
    flagged = bool(g1 or g2)
    dR = max(dr_replay, b["ATC_dR_g0"]) if flagged else dr_core
    return {"dR": dR, "alarm": bool(dR >= ALERT), "flagged": flagged,
            "flag": "population shift / self-masking falsified; estimates unreliable" if flagged else None,
            "replay": dr_replay, "core": dr_core, "detector": bool(rm.fired), "g1": g1, "g1_p": g1_p,
            "g1_auc": g1_auc, "g2": bool(g2), "g2_p": g2_p, "ATC": b["ATC_dR_g0"], "DoC": b["DoC_dR_g0"]}
