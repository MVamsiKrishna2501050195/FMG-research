"""P2b analysis: replay-realistic vs gated replay-MNAR vs ATC vs calibration-tuned replay+ATC gate.

Calibration-tuned gate (per unit = dataset x model x seed; no test labels): on the unit's `calsim`
rows (masks simulated on held-out calibration half B, truth from calibration labels) choose the margin
m in MARGIN_GRID maximising alert F1 of rule "use ATC if ATC_dR - replay_dR > m else replay"
(target dR(g0) >= 0.05; ties -> the larger margin, i.e. the more conservative switch). The chosen m is
then applied to the unit's test rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THR = 0.05
MARGIN_GRID = np.round(np.arange(-0.05, 0.301, 0.01), 2)


def _f1(est, truth):
    al = est >= THR; tp = (al & truth).sum()
    P = tp / max(al.sum(), 1); R = tp / max(truth.sum(), 1)
    return P, R, 2 * P * R / max(P + R, 1e-12)


def _gate(df, m):
    sw = (df.ATC_dR_g0 - df.est_dR_g0) > m
    return np.where(sw, df.ATC_dR_g0, df.est_dR_g0), sw


def tune_margin(cs: pd.DataFrame) -> float:
    truth = cs.dR_g0.to_numpy() >= THR
    best = max(MARGIN_GRID, key=lambda m: (round(_f1(_gate(cs, m)[0], truth)[2], 9), m))
    return float(best)


def add_tuned_gate(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "model", "seed"]
    margins = (df[df.side == "calsim"].groupby(keys).apply(tune_margin).rename("gate_margin").reset_index())
    t = df[df.side == "test"].merge(margins, on=keys, how="left")
    R, sw = _gate(t, t.gate_margin.to_numpy())
    t["calgate_dR_g0"], t["calgate_switched"] = R, sw.astype(float)
    return t


METHODS = (("est", "replay-realistic"), ("mnar", "replay-MNAR (gated)"), ("ATC", "ATC"),
           ("calgate", "replay+ATC gate (cal-tuned)"))


def tables(df: pd.DataFrame):
    t = add_tuned_gate(df)
    E = t.groupby(["model", "mechanism", "rate", "seed"], as_index=False).mean(numeric_only=True)
    rows = []
    for mech, x in E.groupby("mechanism"):
        truth = x.dR_g0 >= THR
        for k, name in METHODS:
            e = x[f"{k}_dR_g0"]; P, R, F = _f1(e, truth)
            rows.append({"mechanism": mech, "estimator": name, "MAE dR(g0)": round((e - x.dR_g0).abs().mean(), 3),
                         "Spearman": round(x.dR_g0.corr(e, method="spearman"), 3), "alert P": round(P, 3),
                         "alert R": round(R, 3), "alert F1": round(F, 3)})
    det = (t.groupby(["mechanism", "rate"]).det_fired.mean().unstack("rate").round(3))
    det.columns = [f"rate {c}" for c in det.columns]
    det["all rates"] = t.groupby("mechanism").det_fired.mean().round(3)
    det["cal-gate switch rate"] = t.groupby("mechanism").calgate_switched.mean().round(3)
    marg = t.drop_duplicates(["model", "seed"]).gate_margin.describe()[["mean", "min", "50%", "max"]].round(3)
    return pd.DataFrame(rows), det.reset_index(), marg
