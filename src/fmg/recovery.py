"""Recovery candidates, threshold rules and FARS selection (calibration only)."""
from __future__ import annotations

import numpy as np

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def curves(y, g, score):
    """Accuracy and g0 recall as a function of a global threshold."""
    y, g = np.asarray(y), np.asarray(g)
    P = score[None, :] >= GRID[:, None]
    acc = (P == (y == 1)[None, :]).mean(1)
    pos0 = (y == 1) & (g == 0)
    rec0 = P[:, pos0].mean(1) if pos0.any() else np.full(len(GRID), np.nan)
    return acc, rec0


def thr_acc_max(y, g, score):
    acc, _ = curves(y, g, score)
    return float(GRID[int(np.argmax(acc))])


def thr_constrained(y, g, score, rec0_clean, eps):
    """Global threshold minimising dR(g0) subject to accuracy >= best - eps."""
    acc, rec0 = curves(y, g, score)
    feas = acc >= acc.max() - eps
    dR = np.where(feas, rec0_clean - rec0, np.inf)
    best = np.flatnonzero(dR == dR.min())
    return float(GRID[best[np.argmax(acc[best])]])


def thr_group_g0(y, g, score, rec0_clean):
    """Largest g0 threshold whose masked calibration g0 recall >= clean g0 recall."""
    _, rec0 = curves(y, g, score)
    ok = np.flatnonzero(rec0 >= rec0_clean)
    return float(GRID[ok.max()]) if len(ok) else float(GRID[0])


def fars_select(cal: dict, eps: float, objective: str = "dR_g0") -> str:
    """cal: {candidate: {"acc": masked calibration accuracy, "dR_g0": calibration loss}}.

    Feasible set = candidates with acc >= max acc - eps; choose min calibration dR(g0).
    Uses calibration quantities only.
    """
    best = max(v["acc"] for v in cal.values())
    feas = {k: v for k, v in cal.items() if v["acc"] >= best - eps - 1e-12}
    return min(feas, key=lambda k: (feas[k][objective], -feas[k]["acc"], k))


def acc_select(cal: dict) -> str:
    return max(cal, key=lambda k: (cal[k]["acc"], k))
