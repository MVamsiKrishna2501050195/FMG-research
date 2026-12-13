"""P2c stress tests for replay-MNAR (COMPAS; new units under results/full/stress/).

Scenarios (test batch only; calibration stays clean). For a maskable feature, S = normal score of its
randomly tie-broken within-batch rank (categorical: frequency score of SPEC.mnar_score, then ranked):
  censor  : hard censoring, cell missing iff S is in the top `rate` fraction (value above its (1-rate)
            quantile; ties broken at random). Deterministic, non-logistic.
  ushape  : non-monotone self-masking, p = sigmoid(alpha + 2|S|), alpha calibrated to `rate` (both tails).
  latent  : MNAR driven by an unobserved label-correlated latent u = z(y) + N(0,1) (corr ~0.7 with y; u is
            not a feature): every maskable cell of a row missing w.p. sigmoid(alpha + u).
  covshift: covariate shift with an unchanged mechanism. The test batch (same size) is resampled with
            replacement from the test split with weights exp(d * (z_age + z_priors)), d set so both
            means shift by ~0.5 SD on average; then MCAR at `rate`.
Truth: dR_g0 etc. = masked batch vs the same *clean* batch (masking effect; PRIMARY target for all
scenarios). For covshift also dRcal_g0 = clean calibration vs masked shifted batch (shift + masking).
Estimators: plain replay (est_), gated replay-MNAR (mnar_), ATC, DoC, AC; calsim rows (identical
procedure to P2b) for the calibration-tuned replay+ATC gate. No test labels are used by any estimator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sst

from . import masking, metrics
from .masking import calibrate_intercept
from .replay_mnar import ReplayMNAR
from .units import (Ctx, EmpiricalPattern, LabelFreeBaselines, MECHS, _sim_contrast,
                    protocol, train_test_split_strat, transform32)

SCENARIOS = ("censor", "ushape", "latent", "covshift")
STRESS_RATES = (0.2, 0.4)
DRAWS = 3  # fewer than P2 (5) to keep P2c cheap
SHIFT_SD = 0.5
SHIFT_COLS = ("age", "priors_count")
_SID = {s: i + 11 for i, s in enumerate(SCENARIOS)}


def _rng(seed, scen, rate, draw, stream=0):
    return np.random.RandomState((seed * 1_000_003 + _SID[scen] * 10_007 + int(round(rate * 1000)) * 101
                                  + draw * 7 + stream) % (2**31 - 1))


def _rank_scores(X, spec, rng):
    raw = spec.mnar_score(X)
    S = np.zeros(X.shape)
    for j in range(X.shape[1]):
        r = sst.rankdata(raw[:, j] + rng.rand(len(X)) * 1e-6 * (np.ptp(raw[:, j]) + 1))
        S[:, j] = sst.norm.ppf((r - 0.5) / len(X))
    return S


def stress_mask(scen, X, spec, rate, rng, y=None):
    mk = spec.maskable
    M = np.zeros(X.shape, dtype=bool)
    if scen == "censor":
        S = _rank_scores(X, spec, rng)[:, mk]
        M[:, mk] = S > np.quantile(S, 1 - rate, axis=0)
    elif scen == "ushape":
        S = 2 * np.abs(_rank_scores(X, spec, rng)[:, mk])
        a = calibrate_intercept(S.ravel(), rate)
        M[:, mk] = rng.rand(*S.shape) < 1 / (1 + np.exp(-(a + S)))
    elif scen == "latent":
        u = (y - y.mean()) / (y.std() + 1e-12) + rng.randn(len(y))
        a = calibrate_intercept(u, rate)
        M[:, mk] = rng.rand(len(y), int(mk.sum())) < (1 / (1 + np.exp(-(a + u))))[:, None]
    elif scen == "covshift":
        M = masking.mask_mcar(X, spec, rate, rng)
    else:
        raise ValueError(scen)
    return M


def shift_indices(X, n, rng, cols=SHIFT_COLS, target=SHIFT_SD):
    Z = np.column_stack([(X[c].astype(float) - X[c].astype(float).mean()) / X[c].astype(float).std() for c in cols])
    s = Z.sum(1)

    def mean_shift(d):
        w = np.exp(d * (s - s.max())); w /= w.sum()
        return float((w[:, None] * Z).sum(0).mean())
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_shift(mid) < target else (lo, mid)
    w = np.exp(lo * (s - s.max())); w /= w.sum()
    idx = rng.choice(len(X), size=n, replace=True, p=w)
    return idx, Z[idx].mean(0)


def run_stress(dsname, arm, model, seed):
    c = Ctx(dsname, seed)
    p, m = c.fit(arm, model)
    score = lambda Z: m.predict_proba(transform32(p, Z))[:, 1]
    block = c.block_cols(model, lambda Z: (score(Z) >= 0.5).astype(int))
    s_cal = score(c.Xcal)
    clean_cal = metrics.point(c.ycal, c.gcal, (s_cal >= 0.5).astype(int))
    base = LabelFreeBaselines().fit(s_cal, c.ycal, c.gcal)
    s_te0 = score(c.Xte)
    rows = []
    for scen in SCENARIOS:
        for rate in STRESS_RATES:
            for d in range(DRAWS):
                Xb, yb, gb, sb = c.Xte, c.yte, c.gte, s_te0
                r = {"side": "test", "scenario": scen, "mechanism": scen, "rate": rate, "draw": d}
                if scen == "covshift":
                    idx, sh = shift_indices(c.Xte, len(c.yte), _rng(seed, scen, rate, d, stream=5))
                    Xb, yb, gb, sb = c.Xte.iloc[idx].reset_index(drop=True), c.yte[idx], c.gte[idx], s_te0[idx]
                    r.update({f"shift_{k}": float(v) for k, v in zip(SHIFT_COLS, sh)})
                M = stress_mask(scen, Xb, c.spec, rate, _rng(seed, scen, rate, d), y=yb)
                Xm = masking.apply_mask(Xb, M)
                s_te = score(Xm)
                masked = metrics.point(yb, gb, (s_te >= 0.5).astype(int))
                tr = metrics.contrast(metrics.point(yb, gb, (sb >= 0.5).astype(int)), masked)
                r.update({"dA": tr["dA"], "dR_g0": tr["dR_g0"], "FMG": tr["FMG"], "rate_real": float(M[:, c.spec.maskable].mean()),
                          "n_test": len(yb), "n_cal": len(c.ycal)})
                tc = metrics.contrast(clean_cal, masked)
                r["dAcal"], r["dRcal_g0"] = tc["dA"], tc["dR_g0"]
                ep = EmpiricalPattern().fit(Xm, M, c.ds.numeric, seed=seed)
                Me = ep.sample(c.Xcal, _rng(seed, scen, rate, d, stream=97))
                r["est_dA"], r["est_dR_g0"], r["est_FMG"] = _sim_contrast(c, p, m, clean_cal, Me)
                r.update(base.predict(s_te, gb))
                rm = ReplayMNAR().fit(c.Xcal, Xm, M, c.ds.numeric)
                r["det_fired"], r["det_min_p"] = float(rm.fired), rm.min_p
                r["det_n_flagged"], r["det_n_tested"] = int(rm.flags.sum()), len(rm.flags)
                if rm.fired:
                    Mm = rm.sample(_rng(seed, scen, rate, d, stream=96))
                    r["mnar_dA"], r["mnar_dR_g0"], r["mnar_FMG"] = _sim_contrast(c, p, m, clean_cal, Mm)
                else:
                    r["mnar_dA"], r["mnar_dR_g0"], r["mnar_FMG"] = r["est_dA"], r["est_dR_g0"], r["est_FMG"]
                rows.append(r)
    # calibration-side simulated scenarios: identical to P2b (generic generators on calibration half B)
    ia, ib = train_test_split_strat(c.ycal, c.gcal, seed)
    XA, XB = c.Xcal.iloc[ia].reset_index(drop=True), c.Xcal.iloc[ib].reset_index(drop=True)
    yA, yB, gA, gB = c.ycal[ia], c.ycal[ib], c.gcal[ia], c.gcal[ib]
    cleanA = metrics.point(yA, gA, (s_cal[ia] >= 0.5).astype(int))
    cleanB = metrics.point(yB, gB, (s_cal[ib] >= 0.5).astype(int))
    baseA = LabelFreeBaselines().fit(s_cal[ia], yA, gA)
    from .units import RATES
    for mech in MECHS:
        for rate in RATES:
            M = c.mask(mech, XB, rate, 0, stream=50, block=block)
            Xm = masking.apply_mask(XB, M)
            s_b = score(Xm)
            tr = metrics.contrast(cleanB, metrics.point(yB, gB, (s_b >= 0.5).astype(int)))
            r = {"side": "calsim", "scenario": "calsim", "mechanism": mech, "rate": rate, "draw": 0,
                 "dA": tr["dA"], "dR_g0": tr["dR_g0"], "FMG": tr["FMG"], "n_test": len(yB), "n_cal": len(yA)}
            ep = EmpiricalPattern().fit(Xm, M, c.ds.numeric, seed=seed)
            Me = ep.sample(XA, protocol.mask_rng(seed, mech, rate, 0, stream=51))
            r["est_dA"], r["est_dR_g0"], r["est_FMG"] = _sim_contrast(c, p, m, cleanA, Me, XA, yA, gA)
            r.update({k: v for k, v in baseA.predict(s_b, gB).items() if k.startswith("ATC_")})
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- analysis
def tables(df: pd.DataFrame):
    from .p2b import THR, _f1, add_tuned_gate
    t = add_tuned_gate(df)
    targets = [("dR_g0", "masking effect (vs clean same batch) [primary]")]
    rows = []
    for scen, x0 in t.groupby("scenario"):
        tg = targets + ([("dRcal_g0", "vs clean calibration (shift + masking)")] if scen == "covshift" else [])
        for col, tname in tg:
            for rate, x1 in [("all", x0)] + list(x0.groupby("rate")):
                E = x1.groupby(["model", "rate", "seed"], as_index=False).mean(numeric_only=True)
                truth = E[col] >= THR
                for k, name in (("est", "replay"), ("mnar", "replay-MNAR (gated)"), ("ATC", "ATC"), ("DoC", "DoC"),
                                ("calgate", "replay+ATC gate (cal-tuned)")):
                    e = E[f"{k}_dR_g0"]; P, R, F = _f1(e, truth)
                    rows.append({"scenario": scen, "target": tname, "rate": rate, "estimator": name,
                                 "mean true dR": round(E[col].mean(), 3), "MAE": round((e - E[col]).abs().mean(), 3),
                                 "Spearman": round(E[col].corr(e, method="spearman"), 3), "alert F1": round(F, 3),
                                 "alert P": round(P, 3), "alert R": round(R, 3), "n alerts true": int(truth.sum())})
    det = t.groupby(["scenario", "rate"]).agg(detector_fire=("det_fired", "mean"), calgate_switch=("calgate_switched", "mean"),
                                              realised_rate=("rate_real", "mean")).round(3).reset_index()
    if "shift_age" in t:
        det["mean shift (SD) age/priors"] = t.groupby(["scenario", "rate"]).apply(
            lambda x: f"{x.shift_age.mean():.2f}/{x.shift_priors_count.mean():.2f}" if x.shift_age.notna().any() else "").values
    return pd.DataFrame(rows), det
