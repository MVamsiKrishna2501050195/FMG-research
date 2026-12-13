"""Full-grid work units. One unit = (experiment, dataset, arm, model, seed).

Each unit is self-contained (loads data from the processed cache, fits on train,
loops over mechanism x rate x draw holding a single masked frame at a time) and
returns a DataFrame; `scripts/run_unit.py` writes it atomically.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, masking, metrics, models, preprocess, protocol, recovery
from .estimator import PatternModel

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "results" / "full"
MECHS = ("MCAR", "MAR", "MNAR", "BLOCK")
RATES = (0.1, 0.2, 0.3, 0.4)
DRAWS = 5
BLOCK_K = 3
KNN_MAX_REF = 2000        # KNN / Iterative reference (fit) subsample, rows of train
RECOVERY_MAX_EVAL = 5000  # recovery: cap on calibration / test rows evaluated (stratified)
F32 = np.float32
TRAIN_CAP = None          # set by run_unit.py --train-cap after an OOM (recorded in the unit CSV)


# ----------------------------------------------------------------- shared setup
class Ctx:
    """Split, mask spec and fitted preprocessing for one (dataset, seed)."""

    def __init__(self, dsname: str, seed: int):
        ds = data.load_cached(dsname)
        self.ds, self.seed = ds, seed
        tr, cal, te = protocol.split(ds, seed)
        if TRAIN_CAP and len(tr) > TRAIN_CAP:  # OOM fallback: stratified (label x group) train cap
            keep = _strat_sub(ds.y[tr], ds.g[tr], TRAIN_CAP, seed)
            tr = tr[keep]
        self.Xtr, self.Xcal, self.Xte = (ds.X.iloc[i].reset_index(drop=True) for i in (tr, cal, te))
        self.ytr, self.ycal, self.yte = ds.y[tr], ds.y[cal], ds.y[te]
        self.gcal, self.gte = ds.g[cal], ds.g[te]
        self.spec = masking.MaskSpec(self.Xtr, ds.categorical, ds.driver)

    def arm(self, arm: str):
        ds = self.ds
        if arm == "typeaware":
            p = preprocess.typeaware(ds.numeric, ds.categorical, sparse=True).fit(self.Xtr)
        elif arm == "legacy":
            p = preprocess.LegacyArm().fit(self.Xtr, ds.categorical)
        elif arm == "ordinal":
            p = preprocess.ordinal_typeaware(ds.numeric, ds.categorical).fit(self.Xtr)
        elif arm == "native_categorical":
            p = NativeCat(ds.numeric, ds.categorical).fit(self.Xtr)
        else:
            raise ValueError(arm)
        return p

    def fit(self, arm: str, model: str):
        p = self.arm(arm)
        A = transform32(p, self.Xtr, out_dtype=np.float64 if model == "HGB" else F32)
        m = models.build(model, self.seed, n_jobs=2).fit(A if model == "HGB" else _f32(A), self.ytr)
        del A; gc.collect()
        return p, m

    def block_cols(self, model: str, predict_fn=None) -> list[str]:
        """Top-k columns by permutation importance of the type-aware model on calibration.
        Cached per (dataset, model, seed) so every arm/experiment masks the same block."""
        path = FULL / "blockcols" / f"{self.ds.name}__{model}__seed{self.seed}.json"
        if path.exists():
            return json.loads(path.read_text())
        if predict_fn is None:
            p, m = self.fit("typeaware", model)
            predict_fn = lambda Z: m.predict(transform32(p, Z))
        cols = protocol.block_columns(predict_fn, self.Xcal, self.ycal, self.ds.driver, BLOCK_K, self.seed)
        _atomic_text(path, json.dumps(cols))
        return cols

    def mask(self, mech, X, rate, draw, stream=0, block=None):
        return masking.make_mask(mech, X, self.spec, rate,
                                 protocol.mask_rng(self.seed, mech, rate, draw, stream), block)


class NativeCat:
    """LightGBM native categorical arm: train median/mode imputation, pandas category dtype."""

    def __init__(self, num, cat):
        self.num, self.cat = list(num), list(cat)

    def fit(self, X):
        self.med = X[self.num].median()
        self.mode = {c: X[c].mode().iloc[0] for c in self.cat}
        self.levels = {c: sorted(X[c].dropna().unique()) for c in self.cat}
        return self

    def transform(self, X):
        Z = X.copy()
        Z[self.num] = Z[self.num].astype(F32).fillna(self.med.astype(F32))
        for c in self.cat:
            Z[c] = pd.Categorical(Z[c].fillna(self.mode[c]), categories=self.levels[c])
        return Z


def _f32(A):
    return A if isinstance(A, pd.DataFrame) else np.asarray(A, dtype=F32)


def transform32(p, X: pd.DataFrame, chunk: int = 4000, out_dtype=F32):
    """Transform in row chunks straight into a float32 array (avoids a full float64 copy).
    out_dtype=float64 stores the same float32-rounded values in a float64 array (for HGB, which
    would otherwise make its own float64 copy of a float32 input)."""
    if isinstance(p, NativeCat):
        return p.transform(X)
    dense = lambda Z: np.asarray(Z.toarray() if hasattr(Z, "toarray") else Z, dtype=F32)
    first = dense(p.transform(X.iloc[:min(chunk, len(X))]))
    if len(X) <= chunk:
        return first.astype(out_dtype, copy=False)
    out = np.empty((len(X), first.shape[1]), dtype=out_dtype)
    out[:len(first)] = first
    for i in range(chunk, len(X), chunk):
        out[i:i + chunk] = dense(p.transform(X.iloc[i:i + chunk]))
    return out


def _atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text); tmp.replace(path)


# ----------------------------------------------------------------- audit / lgb
def run_audit(dsname, arm, model, seed):
    c = Ctx(dsname, seed)
    p, m = c.fit(arm, model)
    pred = lambda Z: m.predict(transform32(p, Z))
    if arm == "typeaware":
        block = c.block_cols(model, pred)
    else:
        block = c.block_cols(model)
    clean = metrics.point(c.yte, c.gte, pred(c.Xte))
    rows = []
    for mech in MECHS:
        for rate in RATES:
            for d in range(DRAWS):
                M = c.mask(mech, c.Xte, rate, d, block=block)
                ct = metrics.contrast(clean, metrics.point(c.yte, c.gte, pred(masking.apply_mask(c.Xte, M))))
                rows.append({"mechanism": mech, "rate": rate, "draw": d,
                             "cell_missing_rate": float(M[:, c.spec.maskable].mean()),
                             **{f"clean_{k}": v for k, v in clean.items()}, **ct})
                del M
    df = pd.DataFrame(rows)
    df["n_test"], df["n_train"] = len(c.yte), len(c.ytr)
    df["g0_pos_test"] = int(((c.gte == 0) & (c.yte == 1)).sum())
    df["block_cols"] = "|".join(block)
    return df


def run_lgb(dsname, arm, model, seed):
    assert model == "LGB"
    return run_audit(dsname, arm, model, seed)


# ----------------------------------------------------------------- estimators
class EmpiricalPattern:
    """Label-free, mechanism-agnostic missingness model fit on the masked test batch only.

    1. Always-observed columns = columns with no missing value in the batch (numeric ones,
       standardised with batch statistics; the driver is always among them by design).
    2. Logistic regression of cell missingness (stacked over maskable-looking columns) on the
       always-observed columns -> row propensity score (nests MCAR: slope ~ 0).
    3. Test rows are binned into quintiles of the propensity score; a calibration row receives
       the *entire* observed mask row of a random test row from its bin (empirical pattern
       resampling), so per-feature rates and co-missingness (e.g. BLOCK) are preserved.
    """

    def fit(self, X: pd.DataFrame, M: np.ndarray, numeric: list[str], n_bins: int = 5, seed: int = 0):
        from sklearn.linear_model import LogisticRegression
        self.cols = list(X.columns)
        obs = [c for j, c in enumerate(self.cols) if not M[:, j].any() and c in numeric]
        self.obs = obs
        Z = X[obs].astype(float).to_numpy()
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        Z = (Z - self.mu) / self.sd
        cand = M.any(0)
        k = M[:, cand].sum(1); p = int(cand.sum())
        self.lr = None
        if p and 0 < k.sum() < len(k) * p and Z.shape[1]:
            # binomial logistic of per-row missing count on observed covariates (weighted stacking)
            Zs = np.vstack([Z, Z]); ys = np.r_[np.ones(len(Z)), np.zeros(len(Z))]
            w = np.r_[k, p - k].astype(float)
            keep = w > 0
            self.lr = LogisticRegression(C=1e4, max_iter=300).fit(Zs[keep], ys[keep], sample_weight=w[keep])
        s = self._score(Z)
        self.edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)[1:-1]))
        b = np.searchsorted(self.edges, s)
        self.M = M
        self.bins = {i: np.flatnonzero(b == i) for i in np.unique(b)}
        self.rates = M.mean(0)
        return self

    def _score(self, Z):
        return self.lr.decision_function(Z) if self.lr is not None else np.zeros(len(Z))

    def sample(self, Xcal: pd.DataFrame, rng) -> np.ndarray:
        Z = (Xcal[self.obs].astype(float).to_numpy() - self.mu) / self.sd
        b = np.searchsorted(self.edges, self._score(Z))
        out = np.zeros((len(Xcal), len(self.cols)), dtype=bool)
        for i in np.unique(b):
            idx = np.flatnonzero(b == i)
            pool = self.bins.get(i)
            if pool is None or not len(pool):
                pool = np.arange(len(self.M))
            out[idx] = self.M[rng.choice(pool, size=len(idx), replace=True)]
        return out


def _conf_recall(s, g, t=0.5):
    """Confidence-based expected recall of g0: E[TP]/E[P] with E[y]=s (AC adaptation)."""
    s0 = s[g == 0]
    return float((s0 * (s0 >= t)).sum() / max(s0.sum(), 1e-12))


def _conf_acc(s, t=0.5):
    return float(np.mean(np.where(s >= t, s, 1 - s)))


def _atc_threshold(conf, correct):
    """ATC (Garg et al. 2022): tau such that P(conf > tau) on source equals source accuracy."""
    return float(np.quantile(conf, 1 - np.mean(correct)))


class LabelFreeBaselines:
    """AC, DoC and ATC adapted to group-0 recall (and accuracy), fit on clean calibration.

    Recall adaptations (g0 only, threshold t = 0.5, s = positive-class score):
      AC : R_hat = sum_{g0} s*1[s>=t] / sum_{g0} s on the masked test batch;
           dR_hat = R_cal(true, clean calibration) - R_hat.
      DoC: dR_hat = AC-recall(clean calibration) - AC-recall(masked test) (difference of confidences).
      ATC: on clean calibration g0, tau_R is chosen so that P_g0(s > tau_R) = TP_g0 / n_g0; the masked
           recall is R_hat = P_g0,test(s > tau_R) / pi_g0, pi_g0 = calibration g0 prevalence (labels are
           not changed by test-time masking). dR_hat = R_cal - R_hat.
    Accuracy: AC = mean max-confidence; DoC = acc_cal - (conf_cal - conf_test); ATC with max-confidence.
    """

    def fit(self, s_cal, y_cal, g_cal, t=0.5):
        pred = (s_cal >= t).astype(int)
        cm = metrics.point(y_cal, g_cal, pred)
        self.acc_cal, self.rec_cal = cm["acc"], cm["rec_g0"]
        self.conf_cal = _conf_acc(s_cal, t)
        self.acrec_cal = _conf_recall(s_cal, g_cal, t)
        conf = np.where(s_cal >= t, s_cal, 1 - s_cal)
        self.tau_acc = _atc_threshold(conf, pred == y_cal)
        g0 = g_cal == 0
        self.pi0 = float(y_cal[g0].mean())
        tp_frac = float(((pred == 1) & (y_cal == 1))[g0].mean())
        self.tau_rec = float(np.quantile(s_cal[g0], 1 - tp_frac))
        self.t = t
        return self

    def predict(self, s_te, g_te):
        t = self.t
        conf = np.where(s_te >= t, s_te, 1 - s_te)
        ac_acc, ac_rec = _conf_acc(s_te, t), _conf_recall(s_te, g_te, t)
        atc_acc = float(np.mean(conf > self.tau_acc))
        atc_rec = float(np.mean(s_te[g_te == 0] > self.tau_rec) / max(self.pi0, 1e-12))
        out = {}
        for k, dA, dR in (("AC", self.acc_cal - ac_acc, self.rec_cal - ac_rec),
                          ("DoC", self.conf_cal - ac_acc, self.acrec_cal - ac_rec),
                          ("ATC", self.acc_cal - atc_acc, self.rec_cal - atc_rec)):
            out.update({f"{k}_dA": dA, f"{k}_dR_g0": dR, f"{k}_FMG": dR - dA})
        return out


def _sim_contrast(c, p, m, clean_cal, M_cal, Xcal=None, ycal=None, gcal=None):
    Xcal = c.Xcal if Xcal is None else Xcal
    ycal = c.ycal if ycal is None else ycal
    gcal = c.gcal if gcal is None else gcal
    e = metrics.contrast(clean_cal, metrics.point(ycal, gcal, m.predict(transform32(p, masking.apply_mask(Xcal, M_cal)))))
    return e["dA"], e["dR_g0"], e["FMG"]


def run_estimator(dsname, arm, model, seed):
    c = Ctx(dsname, seed)
    p, m = c.fit(arm, model)
    score = lambda Z: m.predict_proba(transform32(p, Z))[:, 1]
    block = c.block_cols(model, lambda Z: (score(Z) >= 0.5).astype(int))
    s_cal = score(c.Xcal)
    clean_cal = metrics.point(c.ycal, c.gcal, (s_cal >= 0.5).astype(int))
    clean_te = metrics.point(c.yte, c.gte, (score(c.Xte) >= 0.5).astype(int))  # truth only
    base = LabelFreeBaselines().fit(s_cal, c.ycal, c.gcal)
    zcal = c.spec.driver_z(c.Xcal)
    rows = []
    for mech in MECHS:
        for rate in RATES:
            for d in range(DRAWS):
                M = c.mask(mech, c.Xte, rate, d, block=block)
                Xm = masking.apply_mask(c.Xte, M)
                s_te = score(Xm)
                tr = metrics.contrast(clean_te, metrics.point(c.yte, c.gte, (s_te >= 0.5).astype(int)))
                r = {"mechanism": mech, "rate": rate, "draw": d, "dA": tr["dA"], "dR_g0": tr["dR_g0"],
                     "FMG": tr["FMG"], "n_test": len(c.yte), "n_cal": len(c.ycal)}
                # (a) oracle: mechanism + rate known, simulated on calibration
                Mo = c.mask(mech, c.Xcal, rate, d, stream=99, block=block)
                r["oracle_dA"], r["oracle_dR_g0"], r["oracle_FMG"] = _sim_contrast(c, p, m, clean_cal, Mo)
                # (a') previous driver-only parametric pattern model (kept for comparison)
                pm = PatternModel().fit(M, c.spec.driver_z(c.Xte), c.spec.maskable)
                Mp = pm.sample(zcal, protocol.mask_rng(seed, mech, rate, d, stream=98))
                r["param_dA"], r["param_dR_g0"], r["param_FMG"] = _sim_contrast(c, p, m, clean_cal, Mp)
                # (b) estimated: mechanism/rate unknown, empirical pattern resampling
                ep = EmpiricalPattern().fit(Xm, M, c.ds.numeric, seed=seed)
                Me = ep.sample(c.Xcal, protocol.mask_rng(seed, mech, rate, d, stream=97))
                r["est_dA"], r["est_dR_g0"], r["est_FMG"] = _sim_contrast(c, p, m, clean_cal, Me)
                r["est_rate_hat"] = float(M[:, c.spec.maskable].mean())
                # (c) label-free performance-estimation baselines
                r.update(base.predict(s_te, c.gte))
                rows.append(r)
                del M, Xm, Mo, Mp, Me
    return pd.DataFrame(rows)


CALSIM_RATES = RATES  # calibration-side simulated scenarios: MECHS x CALSIM_RATES, one draw each


def run_estimator_mnar(dsname, arm, model, seed):
    """P2b: replay-realistic vs gated replay-MNAR vs ATC on the test batch (side='test'), plus
    calibration-side simulated scenarios (side='calsim') for tuning the replay+ATC gate margin.

    calsim: calibration is split in halves A/B (stratified label x group). Masks from the generic
    generators (MECHS x CALSIM_RATES) are applied to B; truth uses B's labels (calibration labels,
    never test labels); replay fits EmpiricalPattern on masked B and replays on clean A; ATC is fit on
    A and applied to masked B."""
    from .replay_mnar import ReplayMNAR
    c = Ctx(dsname, seed)
    p, m = c.fit(arm, model)
    score = lambda Z: m.predict_proba(transform32(p, Z))[:, 1]
    block = c.block_cols(model, lambda Z: (score(Z) >= 0.5).astype(int))
    s_cal = score(c.Xcal)
    clean_cal = metrics.point(c.ycal, c.gcal, (s_cal >= 0.5).astype(int))
    clean_te = metrics.point(c.yte, c.gte, (score(c.Xte) >= 0.5).astype(int))  # truth only
    base = LabelFreeBaselines().fit(s_cal, c.ycal, c.gcal)
    rows = []
    for mech in MECHS:
        for rate in RATES:
            for d in range(DRAWS):
                M = c.mask(mech, c.Xte, rate, d, block=block)
                Xm = masking.apply_mask(c.Xte, M)
                s_te = score(Xm)
                tr = metrics.contrast(clean_te, metrics.point(c.yte, c.gte, (s_te >= 0.5).astype(int)))
                r = {"side": "test", "mechanism": mech, "rate": rate, "draw": d, "dA": tr["dA"],
                     "dR_g0": tr["dR_g0"], "FMG": tr["FMG"], "n_test": len(c.yte), "n_cal": len(c.ycal)}
                ep = EmpiricalPattern().fit(Xm, M, c.ds.numeric, seed=seed)
                Me = ep.sample(c.Xcal, protocol.mask_rng(seed, mech, rate, d, stream=97))
                r["est_dA"], r["est_dR_g0"], r["est_FMG"] = _sim_contrast(c, p, m, clean_cal, Me)
                b = base.predict(s_te, c.gte)
                r.update({k: v for k, v in b.items() if k.startswith("ATC_")})
                rm = ReplayMNAR().fit(c.Xcal, Xm, M, c.ds.numeric)
                r["det_fired"], r["det_min_p"] = float(rm.fired), rm.min_p
                r["det_n_flagged"], r["det_n_tested"] = int(rm.flags.sum()), len(rm.flags)
                if rm.fired:
                    Mm = rm.sample(protocol.mask_rng(seed, mech, rate, d, stream=96))
                    r["mnarU_dA"], r["mnarU_dR_g0"], r["mnarU_FMG"] = _sim_contrast(c, p, m, clean_cal, Mm)
                    for k in ("dA", "dR_g0", "FMG"):
                        r[f"mnar_{k}"] = r[f"mnarU_{k}"]
                    del Mm
                else:  # gate: no shift detected -> realistic replay unchanged
                    for k in ("dA", "dR_g0", "FMG"):
                        r[f"mnar_{k}"] = r[f"est_{k}"]
                        r[f"mnarU_{k}"] = np.nan
                rows.append(r)
                del M, Xm, Me, rm
    # ---- calibration-side simulated scenarios (for a calibration-tuned gate margin)
    ia, ib = train_test_split_strat(c.ycal, c.gcal, seed)
    XA, XB = c.Xcal.iloc[ia].reset_index(drop=True), c.Xcal.iloc[ib].reset_index(drop=True)
    yA, yB, gA, gB = c.ycal[ia], c.ycal[ib], c.gcal[ia], c.gcal[ib]
    cleanA = metrics.point(yA, gA, (s_cal[ia] >= 0.5).astype(int))
    cleanB = metrics.point(yB, gB, (s_cal[ib] >= 0.5).astype(int))
    baseA = LabelFreeBaselines().fit(s_cal[ia], yA, gA)
    for mech in MECHS:
        for rate in CALSIM_RATES:
            M = c.mask(mech, XB, rate, 0, stream=50, block=block)
            Xm = masking.apply_mask(XB, M)
            s_b = score(Xm)
            tr = metrics.contrast(cleanB, metrics.point(yB, gB, (s_b >= 0.5).astype(int)))
            r = {"side": "calsim", "mechanism": mech, "rate": rate, "draw": 0, "dA": tr["dA"],
                 "dR_g0": tr["dR_g0"], "FMG": tr["FMG"], "n_test": len(yB), "n_cal": len(yA)}
            ep = EmpiricalPattern().fit(Xm, M, c.ds.numeric, seed=seed)
            Me = ep.sample(XA, protocol.mask_rng(seed, mech, rate, 0, stream=51))
            r["est_dA"], r["est_dR_g0"], r["est_FMG"] = _sim_contrast(c, p, m, cleanA, Me, XA, yA, gA)
            b = baseA.predict(s_b, gB)
            r.update({k: v for k, v in b.items() if k.startswith("ATC_")})
            rows.append(r)
            del M, Xm, Me
    return pd.DataFrame(rows)


def train_test_split_strat(y, g, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=0.5, random_state=seed + 7, stratify=np.asarray(y) * 2 + np.asarray(g))


SENS_CAL = (0.25, 0.5, 1.0)
SENS_BATCH = (200, 500, None)
SENS_DRAWS = 3


def run_sensitivity(dsname, arm, model, seed):
    """Estimated (b) estimator under reduced calibration size and smaller unlabeled test batches."""
    c = Ctx(dsname, seed)
    p, m = c.fit(arm, model)
    score = lambda Z: m.predict_proba(transform32(p, Z))[:, 1]
    block = c.block_cols(model, lambda Z: (score(Z) >= 0.5).astype(int))
    rs = np.random.RandomState(seed + 31)
    rows = []
    for frac in SENS_CAL:
        ic = rs.permutation(len(c.ycal))[: max(50, int(frac * len(c.ycal)))]
        Xc, yc, gc = c.Xcal.iloc[ic].reset_index(drop=True), c.ycal[ic], c.gcal[ic]
        clean_cal = metrics.point(yc, gc, (score(Xc) >= 0.5).astype(int))
        for bsz in SENS_BATCH:
            for mech in MECHS:
                for rate in RATES:
                    for d in range(SENS_DRAWS):
                        rng = np.random.RandomState(seed * 7919 + d * 13 + (bsz or 0))
                        ib = np.arange(len(c.yte)) if bsz is None or bsz >= len(c.yte) else rng.choice(len(c.yte), bsz, replace=False)
                        Xb, yb, gb = c.Xte.iloc[ib].reset_index(drop=True), c.yte[ib], c.gte[ib]
                        M = c.mask(mech, Xb, rate, d, block=block)
                        Xm = masking.apply_mask(Xb, M)
                        tr = metrics.contrast(metrics.point(yb, gb, (score(Xb) >= 0.5).astype(int)),
                                              metrics.point(yb, gb, (score(Xm) >= 0.5).astype(int)))
                        ep = EmpiricalPattern().fit(Xm, M, c.ds.numeric, seed=seed)
                        Me = ep.sample(Xc, protocol.mask_rng(seed, mech, rate, d, stream=97))
                        eA, eR, eF = _sim_contrast(c, p, m, clean_cal, Me, Xc, yc, gc)
                        rows.append({"cal_frac": frac, "batch": bsz or len(c.yte), "mechanism": mech, "rate": rate,
                                     "draw": d, "dA": tr["dA"], "dR_g0": tr["dR_g0"], "FMG": tr["FMG"],
                                     "est_dA": eA, "est_dR_g0": eR, "est_FMG": eF})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- recovery / FARS
def _strat_sub(y, g, n, seed):
    if len(y) <= n:
        return np.arange(len(y))
    from sklearn.model_selection import train_test_split
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, random_state=seed, stratify=y * 2 + g)
    return np.sort(idx)


def run_recovery(dsname, arm, model, seed, cal_draws=2, test_draws=3, thr_eps=0.01, fars_eps=(0.005, 0.01, 0.02)):
    c = Ctx(dsname, seed)
    ds = c.ds
    num, cat = ds.numeric, ds.categorical
    prim = c.arm("typeaware")
    nat = preprocess.native_nan(num, cat).fit(c.Xtr)
    imps = {k: preprocess.RawImputer(k, num, cat, max_ref=KNN_MAX_REF, seed=seed).fit(c.Xtr) for k in ("knn", "iterative")}
    ic, it = _strat_sub(c.ycal, c.gcal, RECOVERY_MAX_EVAL, seed), _strat_sub(c.yte, c.gte, RECOVERY_MAX_EVAL, seed)
    Xcal, ycal, gcal = c.Xcal.iloc[ic].reset_index(drop=True), c.ycal[ic], c.gcal[ic]
    Xte, yte, gte = c.Xte.iloc[it].reset_index(drop=True), c.yte[it], c.gte[it]
    maskable = c.spec.maskable
    ind = lambda Xr: Xr.isna().to_numpy()[:, maskable].astype(F32)
    fitm = lambda A, y: models.build(model, seed, n_jobs=2).fit(_f32(A), y)
    base = fitm(transform32(prim, c.Xtr), c.ytr)
    block = c.block_cols(model, lambda Z: base.predict(transform32(prim, Z)))
    natm = fitm(nat.transform(c.Xtr).astype(F32), c.ytr) if model in models.NATIVE_NAN else None
    rows = []
    for rate in RATES:
        Maug = masking.mask_mcar(c.Xtr, c.spec, rate, np.random.RandomState(seed + 7919))
        Xaug = pd.concat([c.Xtr, masking.apply_mask(c.Xtr, Maug)], ignore_index=True); del Maug
        yaug = np.concatenate([c.ytr, c.ytr])
        aug = fitm(transform32(prim, Xaug), yaug)
        augi = fitm(np.hstack([transform32(prim, Xaug), ind(Xaug)]), yaug)
        del Xaug, yaug; gc.collect()

        def cand_scores(Xr):
            out = {"simple": base.predict_proba(transform32(prim, Xr))[:, 1]}
            for k in ("knn", "iterative"):
                out[k] = base.predict_proba(transform32(prim, imps[k].transform(Xr)))[:, 1]
            out["augment"] = aug.predict_proba(transform32(prim, Xr))[:, 1]
            out["augment_indicator"] = augi.predict_proba(np.hstack([transform32(prim, Xr), ind(Xr)]))[:, 1]
            if natm is not None:
                out["native_nan"] = natm.predict_proba(_f32(nat.transform(Xr)))[:, 1]
            return out

        clean_cal = metrics.point(ycal, gcal, (cand_scores(Xcal)["simple"] >= 0.5).astype(int))
        clean_te = metrics.point(yte, gte, (base.predict_proba(transform32(prim, Xte))[:, 1] >= 0.5).astype(int))
        for mech in MECHS:
            cal_scores = None
            for d in range(cal_draws):
                sc = cand_scores(masking.apply_mask(Xcal, c.mask(mech, Xcal, rate, d, stream=500, block=block)))
                cal_scores = {k: [v] for k, v in sc.items()} if cal_scores is None else {k: cal_scores[k] + [sc[k]] for k in sc}
            yc, gc_ = np.tile(ycal, cal_draws), np.tile(gcal, cal_draws)
            thr, calstat = {}, {}
            for k, lst in cal_scores.items():
                s = np.concatenate(lst)
                thr[k] = recovery.thr_constrained(yc, gc_, s, clean_cal["rec_g0"], thr_eps)
                for tk, t in (("0.5", 0.5), ("b", thr[k])):
                    e = metrics.contrast(clean_cal, metrics.point(yc, gc_, (s >= t).astype(int)))
                    calstat[(k, tk)] = {"acc": clean_cal["acc"] - e["dA"], "dR_g0": e["dR_g0"]}
            ss = np.concatenate(cal_scores["simple"])
            thr_a = recovery.thr_acc_max(yc, gc_, ss)
            thr_c = recovery.thr_group_g0(yc[gc_ == 0], gc_[gc_ == 0], ss[gc_ == 0], clean_cal["rec_g0"])
            del cal_scores
            pipe = {k: calstat[(k, "0.5")] for k in thr}
            pipeT = {f"{k}|{t}": calstat[(k, t)] for k in thr for t in ("0.5", "b")}
            sel = {f"FARS_eps{e}": recovery.fars_select(pipe, e) for e in fars_eps}
            sel["FARS+T_eps0.01"] = recovery.fars_select(pipeT, 0.01)
            sel["accmax_select"] = recovery.acc_select(pipe)
            acc = {}
            for d in range(test_draws):
                sc = cand_scores(masking.apply_mask(Xte, c.mask(mech, Xte, rate, d, block=block)))
                preds = {k: (v >= 0.5).astype(int) for k, v in sc.items()}
                preds["thr_a_accmax"] = (sc["simple"] >= thr_a).astype(int)
                preds["thr_b_constrained"] = (sc["simple"] >= thr["simple"]).astype(int)
                preds["thr_c_group_g0"] = np.where(gte == 0, sc["simple"] >= thr_c, sc["simple"] >= 0.5).astype(int)
                for name, choice in sel.items():
                    k, t = (choice.split("|") + ["0.5"])[:2]
                    preds[name] = (sc[k] >= (0.5 if t == "0.5" else thr[k])).astype(int)
                for meth, pr in preds.items():
                    acc.setdefault(meth, []).append(metrics.contrast(clean_te, metrics.point(yte, gte, pr)))
            for meth, cs in acc.items():
                rows.append({"mechanism": mech, "rate": rate, "method": meth, "selected": sel.get(meth, ""),
                             "thr_a": thr_a, "thr_b": thr["simple"], "thr_c_g0": thr_c,
                             "n_eval_test": len(yte), "n_eval_cal": len(ycal),
                             **{k: float(np.mean([x[k] for x in cs])) for k in cs[0]}})
        del aug, augi; gc.collect()
    return pd.DataFrame(rows)


RUNNERS = {"audit": run_audit, "estimator": run_estimator, "estimator_mnar": run_estimator_mnar, "recovery": run_recovery,
           "sensitivity": run_sensitivity, "lgb": run_lgb}
