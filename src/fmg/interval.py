"""POST-HOC reporting variant "flag-as-interval" (NOT the pre-registered frozen policy; nothing tuned).

When a guard fires, report the interval [min(plain replay, ATC), max(plain replay, ATC)] for the g0 recall
drop instead of a point. Evaluated per flagged test batch (draw) from stored label-free predictions:
coverage = fraction of flagged batches with min <= true dR(g0) <= max; median interval width.
P2d COMPAS uses its stored guards (G1 = normal-approximation version, G2), P2e uses the frozen-policy
guards (G1 permutation, G2).
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd


def _norm(df, source):
    if source == "P2d":
        return pd.DataFrame({"scenario": df.scenario, "truth": df.dR_g0, "replay": df.est_dR_g0,
                             "ATC": df.ATC_dR_g0, "flagged": (df.g1_fired > 0) | (df.g2_fired > 0), "seed": df.seed})
    return pd.DataFrame({"scenario": df.scenario, "truth": df.dR_g0, "replay": df.replay_dR_g0,
                         "ATC": df.ATC_dR_g0, "flagged": df.flagged > 0, "seed": df.seed})


def interval_table(root):
    parts = []
    for name, pat, src in (("P2d COMPAS (seeds 0-9, 6 models)", "guard/COMPAS", "P2d"),
                           ("P2e German (seeds 10-19, LR+XGB)", "heldout/German", "P2e"),
                           ("P2e Taiwan (seeds 10-19, LR+XGB)", "heldout/Taiwan", "P2e")):
        fs = sorted(glob.glob(f"{root}/{pat}/*.csv"))
        if not fs:
            continue
        d = _norm(pd.concat([pd.read_csv(f) for f in fs]), src)
        d["lo"], d["hi"] = np.minimum(d.replay, d.ATC), np.maximum(d.replay, d.ATC)
        d["inside"] = (d.truth >= d.lo) & (d.truth <= d.hi)
        d["width"] = d.hi - d.lo
        f = d[d.flagged]
        for scen, x in [("ALL flagged", f)] + list(f.groupby("scenario")):
            if len(x):
                rows = {"dataset": name, "scenario": scen, "flagged batches": len(x),
                        "flag rate": round(len(x) / max((d.scenario == scen).sum() if scen != "ALL flagged" else len(d), 1), 3),
                        "coverage": round(x.inside.mean(), 3), "median width": round(x.width.median(), 3),
                        "below interval": round((x.truth < x.lo).mean(), 3), "above interval": round((x.truth > x.hi).mean(), 3)}
                parts.append(rows)
    return pd.DataFrame(parts)
