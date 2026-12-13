"""Hybrid label-free estimators combining mask replay (estimated version (b)) with ATC.

Computed post hoc from the per-draw predictions stored in P2 estimator unit CSVs
(`est_*` = mask replay with mechanism/rate unknown, `ATC_*` = ATC adapted to g0 recall).
Uses only these label-free predictions; no test labels or clean test scores.

  hyb_max : dR = max(replay, ATC)                  dA taken from the same source as dR
  hyb_avg : dR = (replay + ATC) / 2                dA = (replay + ATC) / 2
  hyb_gate: use ATC when ATC_dR - replay_dR > MARGIN, else replay (MARGIN = 0.05 fixed a priori,
            equal to the alert threshold; NOT tuned on test data). Rationale: replay cannot see
            value-dependent (MNAR) missingness, so a large ATC excess signals such a shift.
FMG = dR - dA for every hybrid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MARGIN = 0.05
HYBRIDS = ("hyb_max", "hyb_avg", "hyb_gate")


def add_hybrids(df: pd.DataFrame, margin: float = MARGIN) -> pd.DataFrame:
    df = df.copy()
    rR, aR = df["est_dR_g0"].to_numpy(), df["ATC_dR_g0"].to_numpy()
    rA, aA = df["est_dA"].to_numpy(), df["ATC_dA"].to_numpy()
    use_atc_max = aR > rR
    use_atc_gate = (aR - rR) > margin
    for name, R, A in (
        ("hyb_max", np.where(use_atc_max, aR, rR), np.where(use_atc_max, aA, rA)),
        ("hyb_avg", (rR + aR) / 2, (rA + aA) / 2),
        ("hyb_gate", np.where(use_atc_gate, aR, rR), np.where(use_atc_gate, aA, rA)),
    ):
        df[f"{name}_dR_g0"], df[f"{name}_dA"], df[f"{name}_FMG"] = R, A, R - A
    df["hyb_gate_switched"] = use_atc_gate.astype(float)
    return df
