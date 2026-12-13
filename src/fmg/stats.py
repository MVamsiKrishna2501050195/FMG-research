"""Inference utilities. The replication unit is the seed (mask draws are averaged within seed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st


def t_ci(x, level=0.95):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    n = len(x); m = x.mean() if n else np.nan
    if n < 2:
        return m, np.nan, np.nan
    h = st.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def nb_ttest(diff, test_train_ratio):
    """Nadeau-Bengio corrected resampled t-test on per-seed paired differences."""
    d = np.asarray(diff, float); d = d[~np.isnan(d)]
    J = len(d)
    if J < 2:
        return np.nan, np.nan
    var = d.var(ddof=1)
    if var == 0:
        return (np.inf if d.mean() else 0.0), (0.0 if d.mean() else 1.0)
    t = d.mean() / np.sqrt((1 / J + test_train_ratio) * var)
    return float(t), float(2 * st.t.sf(abs(t), J - 1))


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan)
    ok = ~np.isnan(p); pv = p[ok]; order = np.argsort(pv); m = len(pv)
    adj = np.maximum.accumulate((m - np.arange(m)) * pv[order]).clip(max=1)
    res = np.empty(m); res[order] = adj; out[ok] = res
    return out


def cohens_dz(diff):
    d = np.asarray(diff, float); d = d[~np.isnan(d)]
    s = d.std(ddof=1) if len(d) > 1 else np.nan
    return float(d.mean() / s) if s and s > 0 else np.nan


def hier_bootstrap(df, value, cluster="dataset", unit="seed", B=2000, seed=0):
    """Resample datasets, then seeds within dataset; returns mean and 95% percentile CI."""
    rng = np.random.RandomState(seed)
    groups = {k: v.groupby(unit)[value].mean().to_numpy() for k, v in df.groupby(cluster)}
    keys = list(groups)
    est = []
    for _ in range(B):
        ks = rng.choice(len(keys), len(keys), replace=True)
        est.append(np.mean([rng.choice(groups[keys[k]], len(groups[keys[k]]), replace=True).mean() for k in ks]))
    m = np.mean([g.mean() for g in groups.values()])
    return float(m), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def mixedlm_intercept(df, value):
    """value ~ 1 with random intercept for dataset and variance component for seed within dataset."""
    import statsmodels.formula.api as smf
    d = df[["dataset", "seed", value]].dropna().copy()
    d["seed_in_ds"] = d["dataset"].astype(str) + ":" + d["seed"].astype(str)
    try:
        import warnings; warnings.simplefilter("ignore")
        r = smf.mixedlm(f"{value} ~ 1", d, groups="dataset", re_formula="1",
                        vc_formula={"seed": "0 + C(seed_in_ds)"}).fit(reml=True, method="lbfgs")
        ci = r.conf_int().loc["Intercept"]
        return float(r.params["Intercept"]), float(ci[0]), float(ci[1]), float(r.pvalues["Intercept"])
    except Exception:
        return (np.nan,) * 4
