"""P2e: held-out evaluation of the FROZEN final policy (final_policy.py) on fresh seeds 10-19 and a
dataset other than COMPAS. Scenarios = P2d set; covshift tilts one always-observed feature (the driver)
and one maskable feature by ~0.5 SD on average (SHIFT_COLS). New RNG streams (scenario ids 61+).
Nothing here is tuned on P2e results. Truth = masking effect vs the same clean batch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import masking, metrics
from .final_policy import final_policy
from .stress import shift_indices, stress_mask
from .units import Ctx, transform32

SCENARIOS = ("MCAR", "MAR", "BLOCK", "MNAR", "censor", "ushape", "latent", "covshift", "covshift_mnar")
RATES = (0.2, 0.4)
DRAWS = 3
SHIFT_COLS = {"Taiwan": ("age", "limit_bal"), "German": ("age", "credit_amount"), "COMPAS": ("age", "priors_count"),
              "Adult": ("age", "hours-per-week"),
              "ACSIncome-3S": ("AGEP", "WKHP")}  # P2g  # P2f (pre-registered in FROZEN_POLICY.md)
_SID = {s: i + 61 for i, s in enumerate(SCENARIOS)}


def _rng(seed, scen, rate, draw, stream=0):
    return np.random.RandomState((seed * 1_000_003 + _SID[scen] * 10_007 + int(round(rate * 1000)) * 101
                                  + draw * 7 + stream) % (2**31 - 1))


def run_heldout(dsname, arm, model, seed, v2=False):
    c = Ctx(dsname, seed)
    p, m = c.fit(arm, model)
    score = lambda Z: m.predict_proba(transform32(p, Z))[:, 1]
    block = c.block_cols(model, lambda Z: (score(Z) >= 0.5).astype(int))
    s_te0 = score(c.Xte)
    rows = []
    for scen in SCENARIOS:
        for rate in RATES:
            for d in range(DRAWS):
                R = lambda st: _rng(seed, scen, rate, d, st)
                Xb, yb, gb, sb = c.Xte, c.yte, c.gte, s_te0
                r = {"scenario": scen, "rate": rate, "draw": d}
                if scen.startswith("covshift"):
                    cols = SHIFT_COLS[dsname]
                    idx, sh = shift_indices(c.Xte, len(c.yte), R(5), cols=cols)
                    Xb, yb, gb, sb = c.Xte.iloc[idx].reset_index(drop=True), c.yte[idx], c.gte[idx], s_te0[idx]
                    r["shift_obs"], r["shift_masked"] = float(sh[0]), float(sh[1])
                if scen in ("MCAR", "MAR", "BLOCK", "MNAR"):
                    M = masking.make_mask(scen, Xb, c.spec, rate, R(0), block)
                elif scen == "covshift_mnar":
                    M = masking.mask_mnar(Xb, c.spec, rate, R(0))
                else:
                    M = stress_mask(scen, Xb, c.spec, rate, R(0), y=yb)
                Xm = masking.apply_mask(Xb, M)
                tr = metrics.contrast(metrics.point(yb, gb, (sb >= 0.5).astype(int)),
                                      metrics.point(yb, gb, (score(Xm) >= 0.5).astype(int)))
                r.update({"dR_g0": tr["dR_g0"], "dA": tr["dA"], "n_test": len(yb),
                          "n_always_obs": int((~M.any(0)).sum())})
                o = final_policy(score, c.Xcal, c.ycal, c.gcal, Xm, M, gb, c.ds.numeric, seed=seed, rng=R(97))
                r.update({"final_dR_g0": o["dR"], "replay_dR_g0": o["replay"], "guarded_dR_g0": o["replay"] if o["flagged"] else o["core"],
                          "mnar_dR_g0": o["core"], "ATC_dR_g0": o["ATC"], "DoC_dR_g0": o["DoC"],
                          "flagged": float(o["flagged"]), "detector": float(o["detector"]), "g1": float(o["g1"]),
                          "g2": float(o["g2"]), "g1_p": o["g1_p"], "g2_p": o["g2_p"]})
                if v2:  # P2g: pre-registered v2 on the same v1 output
                    from .final_policy_v2 import from_v1
                    r["v2_dR_g0"] = from_v1(o)["dR"]
                rows.append(r)
    return pd.DataFrame(rows)


METHODS = (("final", "FROZEN final policy"), ("replay", "plain replay"),
           ("guarded", "guarded replay-MNAR (no conservative fallback)"), ("ATC", "ATC"), ("DoC", "DoC"))


def tables(df: pd.DataFrame):
    from .p2b import THR, _f1
    E = df.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    rows = []
    for scen, x in sorted(E.groupby("scenario"), key=lambda t: order[t[0]]):
        truth = x.dR_g0 >= THR
        for k, name in METHODS:
            e = x[f"{k}_dR_g0"]; P, R, F = _f1(e, truth)
            rows.append({"scenario": scen, "estimator": name, "MAE": round((e - x.dR_g0).abs().mean(), 3),
                         "Spearman": round(x.dR_g0.corr(e, method="spearman"), 3), "alert P": round(P, 3),
                         "alert R": round(R, 3), "alert F1": round(F, 3), "n true alerts": int(truth.sum())})
    fire = (df.groupby("scenario").agg(flag=("flagged", "mean"), detector=("detector", "mean"), G1=("g1", "mean"),
                                        G2=("g2", "mean"), always_obs_cols=("n_always_obs", "mean"))
            .round(3).reset_index().sort_values("scenario", key=lambda s: s.map(order)))
    return pd.DataFrame(rows), fire
