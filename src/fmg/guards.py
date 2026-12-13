"""P2d: label-free shift guards for replay-MNAR (COMPAS; new units under results/full/guard/).

G1  Always-observed shift test. Logistic classifier calibration vs full test batch on the columns that are
    fully observed in the batch (numeric standardised, categorical one-hot). 2-fold cross-fitted
    out-of-fold scores; one-sided Mann-Whitney test of AUC > 0.5 (normal approximation, used instead of a
    permutation test for cost). Fires at p < ALPHA -> replay-MNAR is not used (plain replay) and the unit
    is flagged "population shift; estimates unreliable".
G2  Within-test falsification of the self-masking explanation (only evaluated when the MNAR detector
    fired). For each flagged feature j the fitted model gives q_i = p_j(x_ij, z_i) on calibration rows.
    For each other feature k (binned as in replay_mnar), the model predicts the test missingness of j
    within bins of x_k as mean_cal(q | bin of x_k). Among test rows with x_k observed, a logistic
    regression of R_j on logit(predicted) estimates the slope b (b = 1 if the model is right; b = 0 if R_j
    is independent of x_k, e.g. MCAR under covariate shift). One-sided Wald test of H0: b >= B0 (B0 = 0.5,
    i.e. falsified only if the observed dependence is less than half the predicted one). k is the
    feature with the largest predicted between-bin spread (chosen on calibration + model only).
    Holm over flagged features; any rejection -> falsified -> plain replay + flag.
G3  Shift-corrected variant: density-ratio classifier (calibration vs test on the always-observed
    columns, class-prior corrected, weights clipped to [0.1, 10]); calibration is resampled with
    probability proportional to the weights (same size), then the MNAR detector, plain replay and gated
    replay-MNAR are re-run on the reweighted calibration (G3 = gated replay-MNAR on reweighted cal).
COMPAS: the MCAR/MAR/MNAR/censor/ushape/latent/covshift generators mask every column except the driver
`age`, so `age` is the only always-observed column there (priors_count is partially observed): G1 sees
the age half of the shift only. Under BLOCK, all non-block columns are always observed.
No test labels are used by any guard or estimator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sst
from sklearn.linear_model import LogisticRegression

from . import masking, metrics
from .replay_mnar import ReplayMNAR, _design_x, _holm
from .stress import shift_indices, stress_mask
from .units import Ctx, EmpiricalPattern, LabelFreeBaselines, _sim_contrast, transform32

ALPHA = 0.05
B0 = 0.5
SCENARIOS = ("MCAR", "MAR", "BLOCK", "MNAR", "censor", "ushape", "latent", "covshift", "covshift_mnar")
RATES = (0.2, 0.4)
DRAWS = 3
_SID = {s: i + 31 for i, s in enumerate(SCENARIOS)}


def _rng(seed, scen, rate, draw, stream=0):
    return np.random.RandomState((seed * 1_000_003 + _SID[scen] * 10_007 + int(round(rate * 1000)) * 101
                                  + draw * 7 + stream) % (2**31 - 1))


def _obs_design(Xcal, Xte, M, numeric):
    cols = [c for j, c in enumerate(Xcal.columns) if not M[:, j].any()]
    parts_c, parts_t = [], []
    for c in cols:
        if c in numeric:
            v = Xcal[c].astype(float); mu, sd = v.mean(), v.std() + 1e-9
            parts_c.append(((v - mu) / sd).to_numpy()[:, None]); parts_t.append(((Xte[c].astype(float) - mu) / sd).to_numpy()[:, None])
        else:
            f, _ = _design_x(Xcal[c], False)
            parts_c.append(f(Xcal[c])[:, 1:]); parts_t.append(f(Xte[c])[:, 1:])
    if not parts_c:
        return cols, None, None
    return cols, np.hstack(parts_c), np.hstack(parts_t)


def g1_shift_test(Fc, Ft, seed=0):
    """Cross-fitted AUC (cal=0, test=1) and one-sided Mann-Whitney p-value."""
    if Fc is None:
        return 0.5, 1.0
    F = np.vstack([Fc, Ft]); y = np.r_[np.zeros(len(Fc)), np.ones(len(Ft))]
    fold = np.random.RandomState(seed).rand(len(y)) < 0.5
    s = np.zeros(len(y))
    for f in (fold, ~fold):
        lr = LogisticRegression(C=1.0, max_iter=300).fit(F[~f], y[~f])
        s[f] = lr.decision_function(F[f])
    n1, n0 = int(y.sum()), int((1 - y).sum())
    auc = float((sst.rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    z = (auc - 0.5) / np.sqrt((n0 + n1 + 1) / (12 * n0 * n1))
    return auc, float(sst.norm.sf(z))


def density_weights(Fc, Ft):
    if Fc is None:
        return np.ones(len(Fc) if Fc is not None else 0)
    F = np.vstack([Fc, Ft]); y = np.r_[np.zeros(len(Fc)), np.ones(len(Ft))]
    lr = LogisticRegression(C=1.0, max_iter=300).fit(F, y)
    w = np.exp(lr.decision_function(Fc)) * len(Fc) / len(Ft)
    w = np.clip(w, 0.1, 10)
    return w / w.sum()


def g2_falsify(rm: ReplayMNAR, Xcal, Xm, M, numeric):
    """Returns (falsified, min p) for the fitted, fired ReplayMNAR model; see module docstring."""
    cols = list(Xcal.columns)
    pvals = []
    for flag, j in zip(rm.flags, rm.feats):
        if not flag:
            continue
        q = np.clip(rm.P_full[j], 1e-4, 1 - 1e-4)
        best = None
        for k, ck in enumerate(cols):
            if k == j:
                continue
            basis, nb = _design_x(Xcal[ck], ck in numeric)
            bc = basis(Xcal[ck]).argmax(1)
            pred = np.array([q[bc == b].mean() if (bc == b).any() else q.mean() for b in range(nb)])
            spread = float(np.average((pred[bc] - q.mean()) ** 2))
            if best is None or spread > best[0]:
                best = (spread, k, basis, pred)
        if best is None:
            continue
        _, k, basis, pred = best
        ok = ~M[:, k]
        bt = basis(Xm[cols[k]][ok]).argmax(1)
        x = np.log(pred[bt] / (1 - pred[bt])); r = M[ok, j].astype(float)
        if np.ptp(x) < 1e-6 or r.min() == r.max():
            continue
        X1 = np.column_stack([np.ones_like(x), x])
        lr = LogisticRegression(C=1e6, max_iter=300).fit(x[:, None], r)
        b = float(lr.coef_[0, 0])
        pr = lr.predict_proba(x[:, None])[:, 1]
        cov = np.linalg.pinv(X1.T @ (X1 * (pr * (1 - pr))[:, None]))
        se = float(np.sqrt(cov[1, 1]))
        pvals.append(float(sst.norm.cdf((b - B0) / se)))
    if not pvals:
        return False, 1.0
    return bool(_holm(np.array(pvals), ALPHA).any()), float(min(pvals))


def _replay_pair(c, p, m, Xcal, ycal, gcal, Xm, M, seed, rng_e, rng_m):
    """Plain replay and gated replay-MNAR against a given (possibly reweighted) calibration set."""
    clean = metrics.point(ycal, gcal, m.predict(transform32(p, Xcal)))
    ep = EmpiricalPattern().fit(Xm, M, c.ds.numeric, seed=seed)
    est = _sim_contrast(c, p, m, clean, ep.sample(Xcal, rng_e), Xcal, ycal, gcal)
    rm = ReplayMNAR().fit(Xcal, Xm, M, c.ds.numeric)
    mn = _sim_contrast(c, p, m, clean, rm.sample(rng_m), Xcal, ycal, gcal) if rm.fired else est
    return est, mn, rm


def run_guard(dsname, arm, model, seed):
    c = Ctx(dsname, seed)
    p, m = c.fit(arm, model)
    score = lambda Z: m.predict_proba(transform32(p, Z))[:, 1]
    block = c.block_cols(model, lambda Z: (score(Z) >= 0.5).astype(int))
    s_cal = score(c.Xcal)
    base = LabelFreeBaselines().fit(s_cal, c.ycal, c.gcal)
    s_te0 = score(c.Xte)
    rows = []
    for scen in SCENARIOS:
        for rate in RATES:
            for d in range(DRAWS):
                R = lambda st: _rng(seed, scen, rate, d, st)
                Xb, yb, gb, sb = c.Xte, c.yte, c.gte, s_te0
                r = {"scenario": scen, "rate": rate, "draw": d}
                if scen.startswith("covshift"):
                    idx, sh = shift_indices(c.Xte, len(c.yte), R(5))
                    Xb, yb, gb, sb = c.Xte.iloc[idx].reset_index(drop=True), c.yte[idx], c.gte[idx], s_te0[idx]
                    r["shift_age"], r["shift_priors_count"] = float(sh[0]), float(sh[1])
                if scen in ("MCAR", "MAR", "BLOCK", "MNAR"):
                    M = masking.make_mask(scen, Xb, c.spec, rate, R(0), block)
                elif scen == "covshift_mnar":
                    M = masking.mask_mnar(Xb, c.spec, rate, R(0))
                else:
                    M = stress_mask(scen, Xb, c.spec, rate, R(0), y=yb)
                Xm = masking.apply_mask(Xb, M)
                s_te = score(Xm)
                tr = metrics.contrast(metrics.point(yb, gb, (sb >= 0.5).astype(int)),
                                      metrics.point(yb, gb, (s_te >= 0.5).astype(int)))
                r.update({"dA": tr["dA"], "dR_g0": tr["dR_g0"], "FMG": tr["FMG"], "n_test": len(yb)})
                r.update({k: v for k, v in base.predict(s_te, gb).items() if k.startswith(("ATC_", "DoC_"))})
                est, mn, rm = _replay_pair(c, p, m, c.Xcal, c.ycal, c.gcal, Xm, M, seed, R(97), R(96))
                r["est_dA"], r["est_dR_g0"] = est[0], est[1]
                r["mnar_dA"], r["mnar_dR_g0"] = mn[0], mn[1]
                r["det_fired"] = float(rm.fired)
                ocols, Fc, Ft = _obs_design(c.Xcal, Xm, M, c.ds.numeric)
                r["n_always_obs"] = len(ocols)
                r["g1_auc"], r["g1_p"] = g1_shift_test(Fc, Ft, seed)
                g1 = r["g1_p"] < ALPHA
                g2, r["g2_p"] = g2_falsify(rm, c.Xcal, Xm, M, c.ds.numeric) if rm.fired else (False, np.nan)
                r["g1_fired"], r["g2_fired"] = float(g1), float(g2)
                for name, fb in (("G1", g1), ("G2", g2), ("G12", g1 or g2)):
                    r[f"mnar{name}_dR_g0"] = est[1] if fb else mn[1]
                    r[f"mnar{name}_dA"] = est[0] if fb else mn[0]
                # G3: reweight calibration towards the test batch on always-observed columns
                if Fc is not None:
                    w = density_weights(Fc, Ft)
                    iw = R(7).choice(len(c.ycal), size=len(c.ycal), replace=True, p=w)
                    Xw = c.Xcal.iloc[iw].reset_index(drop=True)
                    est3, mn3, rm3 = _replay_pair(c, p, m, Xw, c.ycal[iw], c.gcal[iw], Xm, M, seed, R(95), R(94))
                    r["g3_ess"] = float(1 / np.sum(w ** 2))
                else:
                    est3, mn3, rm3 = est, mn, rm
                r["est3_dR_g0"], r["G3_dR_g0"], r["G3_dA"] = est3[1], mn3[1], mn3[0]
                r["g3_det_fired"] = float(rm3.fired)
                rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- analysis
METHODS = (("est", "plain replay"), ("mnar", "replay-MNAR (no guard)"), ("mnarG1", "replay-MNAR + G1"),
           ("mnarG2", "replay-MNAR + G2"), ("mnarG12", "replay-MNAR + G1&G2"), ("G3", "G3 reweighted replay-MNAR"),
           ("est3", "G3 reweighted plain replay"), ("ATC", "ATC"), ("DoC", "DoC"))


def tables(df: pd.DataFrame):
    from .p2b import _f1, THR
    E = df.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    rows = []
    for scen, x in E.groupby("scenario", sort=False):
        truth = x.dR_g0 >= THR
        for k, name in METHODS:
            e = x[f"{k}_dR_g0"]; P, R, F = _f1(e, truth)
            rows.append({"scenario": scen, "estimator": name, "MAE": round((e - x.dR_g0).abs().mean(), 3),
                         "Spearman": round(x.dR_g0.corr(e, method="spearman"), 3), "alert F1": round(F, 3)})
    fire = df.groupby("scenario", sort=False).agg(
        MNAR_detector=("det_fired", "mean"), G1=("g1_fired", "mean"), G2=("g2_fired", "mean"),
        G1_or_G2=("g2_fired", lambda s: np.nan), G3_detector=("g3_det_fired", "mean"),
        n_always_observed=("n_always_obs", "mean")).reset_index()
    fire["G1_or_G2"] = df.assign(o=np.maximum(df.g1_fired, df.g2_fired)).groupby("scenario", sort=False).o.mean().values
    order = {s: i for i, s in enumerate(SCENARIOS)}
    fire = fire.sort_values("scenario", key=lambda s: s.map(order)).round(3)
    tab = pd.DataFrame(rows).sort_values("scenario", key=lambda s: s.map(order), kind="stable")
    return tab, fire


# ----------------------------------------------------------------- post-hoc "flagged -> conservative" policy
def add_conservative(df: pd.DataFrame) -> pd.DataFrame:
    """Final estimator = replay-MNAR with G1&G2 guards; if either guard fires (population shift / falsified
    self-masking), output the conservative max(plain replay, ATC) as the predicted drop and alarm on it.
    Uses only stored label-free predictions."""
    df = df.copy()
    flag = (df.g1_fired > 0) | (df.g2_fired > 0)
    df["cons_dR_g0"] = np.where(flag, np.maximum(df.est_dR_g0, df.ATC_dR_g0), df.mnarG12_dR_g0)
    df["flagged"] = flag.astype(float)
    return df


def conservative_tables(df: pd.DataFrame):
    from .p2b import _f1, THR
    d = add_conservative(df)
    E = d.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    rows = []
    for scen, x in sorted(E.groupby("scenario"), key=lambda t: order[t[0]]):
        truth = x.dR_g0 >= THR
        for k, name in (("cons", "flagged->max(replay, ATC)"), ("mnarG12", "replay-MNAR + G1&G2"), ("ATC", "ATC")):
            e = x[f"{k}_dR_g0"]; P, R, F = _f1(e, truth)
            rows.append({"scenario": scen, "estimator": name, "MAE": round((e - x.dR_g0).abs().mean(), 3),
                         "Spearman": round(x.dR_g0.corr(e, method="spearman"), 3), "alert P": round(P, 3),
                         "alert R": round(R, 3), "alert F1": round(F, 3), "flag rate": round(x.flagged.mean(), 3)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- G1 with a permutation null (fix)
G1_PERM = 200


def g1_perm_test(Fc, Ft, seed=0, n_perm=G1_PERM):
    """G1 with a proper null: the same 2-fold cross-fitted AUC statistic recomputed after permuting the
    calibration/test labels (fold split held fixed); p = (1 + #{AUC_perm >= AUC}) / (1 + n_perm).
    Replaces the Mann-Whitney normal approximation in g1_shift_test, which ignores that the two folds'
    out-of-fold scores come from different fitted models (anti-conservative in the stored P2d units)."""
    if Fc is None:
        return 0.5, 1.0
    F = np.vstack([Fc, Ft]); y0 = np.r_[np.zeros(len(Fc)), np.ones(len(Ft))]
    rng = np.random.RandomState(seed)
    fold = rng.rand(len(y0)) < 0.5

    def auc(y):
        s = np.zeros(len(y))
        for f in (fold, ~fold):
            s[f] = LogisticRegression(C=1.0, max_iter=200).fit(F[~f], y[~f]).decision_function(F[f])
        n1 = int(y.sum()); n0 = len(y) - n1
        return float((sst.rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    a = auc(y0)
    null = np.array([auc(rng.permutation(y0)) for _ in range(n_perm)])
    return a, float((1 + np.sum(null >= a)) / (1 + n_perm))
