"""Stats pack: every inferential claim of the Methods & Results re-tested with the Nadeau & Bengio (2003)
corrected resampled t-test (ratio n_test/n_train = 0.2/0.6, J = 10 seeds, df = 9) on seed-level paired
differences. Read-only on results/full; writes analysis/soic_revision/stats_pack/out/stats_pack_rows.csv and tables.pkl."""
import sys, glob, pickle
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from fmg.stats import holm
from fmg.v2_posthoc import _paired_seeds
from fmg.heldout import SCENARIOS
F = ROOT / "results" / "full"; OUT = ROOT / "analysis/soic_revision" / "stats_pack" / "out"
DS = ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S")
RATIO = 0.2 / 0.6
ROWS = []


def load(pat, usecols=None):
    out = []
    for f in sorted(glob.glob(str(F / pat))):
        d = pd.read_csv(f, usecols=usecols); p = Path(f).stem.split("__")
        d["arm"], d["model"], d["seed"] = p[0], p[1], int(p[2].replace("seed", "")); out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def wil(x):
    x = np.asarray(x, float)
    return np.nan if len(x) < 2 or np.allclose(x, 0) else float(st.wilcoxon(x).pvalue)


def nb(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; J = len(d)
    if J < 2: return J, np.nan, np.nan, np.nan, np.nan
    v = d.var(ddof=1); se = np.sqrt((1 / J + RATIO) * v)
    if se == 0: return J, np.nan, np.nan, d.mean(), d.mean()
    t = d.mean() / se; h = st.t.ppf(.975, J - 1) * se
    return J, t, float(2 * st.t.sf(abs(t), J - 1)), d.mean() - h, d.mean() + h


def add(item, dataset, cell, quantity, d, favour, family, old_test="Wilcoxon (exact)", old_p=None, **extra):
    """d = seed-level values (paired differences or one-sample values); favour = boolean per seed."""
    d = pd.Series(d).astype(float).dropna()
    J, t, p, lo, hi = nb(d)
    ROWS.append({"item": item, "dataset": dataset, "cell": cell, "quantity": quantity, "J": J, "mean": d.mean(),
                 "seeds in favour": int(np.sum(favour)), "favour means": extra.pop("fav_desc", ""),
                 "corrected t": t, "corrected p": p, "CI low": lo, "CI high": hi, "family": family,
                 "old test": old_test, "old p": wil(d) if old_p is None else old_p, **extra})
    return ROWS[-1]


def finish_holm():
    D = pd.DataFrame(ROWS)
    D["corrected Holm p"] = np.nan; D["old Holm p"] = np.nan
    for fam, idx in D.groupby("family").groups.items():
        if fam == "none": continue
        D.loc[idx, "corrected Holm p"] = holm(D.loc[idx, "corrected p"].to_numpy())
        D.loc[idx, "old Holm p"] = holm(D.loc[idx, "old p"].to_numpy())
    return D


T = {}  # extra tables for the markdown
# ===== 1. P3 recovery ======================================================================================
ARMS = ["knn", "iterative", "augment", "augment_indicator", "native_nan", "thr_a_accmax", "thr_b_constrained",
        "thr_c_group_g0", "FARS_eps0.005", "FARS_eps0.01", "FARS_eps0.02", "FARS+T_eps0.01", "accmax_select"]
R = load("recovery/*/typeaware__*.csv", usecols=["dataset", "mechanism", "rate", "method", "FMG", "dA", "dR_g0", "dFPR_g0"])
k = ["model", "seed", "mechanism", "rate"]
base, p3seed = {}, {}
for ds in DS:
    x = R[R.dataset == ds]; ms = x.groupby("model").seed.nunique(); x = x[x.model.isin(ms[ms == 10].index)]
    b = x[x.method == "simple"].set_index(k)
    base[ds] = b.groupby("seed").FMG.mean().mean()
    for meth in ARMS:
        a = x[x.method == meth].set_index(k)
        if not len(a): continue
        j = a[["FMG", "dA", "dR_g0", "dFPR_g0"]].join(b[["FMG", "dA", "dR_g0", "dFPR_g0"]].add_suffix("_b"), how="inner")
        j["dFMG"] = j.FMG - j.FMG_b; j["dAcc"] = j.dA_b - j.dA; j["dFPR0"] = j.dFPR_g0 - j.dFPR_g0_b; j["dRec0"] = j.dR_g0_b - j.dR_g0
        s = j.groupby(level="seed")[["dFMG", "dAcc", "dFPR0", "dRec0"]].mean()
        p3seed[(ds, meth)] = s
        add("1 P3", ds, meth, "ΔFMG (method − simple)", s.dFMG, s.dFMG < 0, f"P3 {ds}", fav_desc="ΔFMG<0",
            dacc=s.dAcc.mean(), dfpr0=s.dFPR0.mean(), drec0=s.dRec0.mean(),
            models=",".join(sorted(j.index.get_level_values("model").unique())))
        if meth == "native_nan":
            add("1g P3 native accuracy", ds, meth, "Δaccuracy (native − simple)", s.dAcc, s.dAcc < 0, "P3 native Δacc (5 datasets)", fav_desc="native less accurate")
# native by model (item 2)
nat = R[R.method.isin(["simple", "native_nan"])]
for ds in DS:
    for m in ("LGB", "XGB", "HGB"):
        x = nat[(nat.dataset == ds) & (nat.model == m)]
        if not (x.method == "native_nan").any(): continue
        a = x[x.method == "native_nan"].set_index(k); b = x[x.method == "simple"].set_index(k)
        j = a.join(b.add_suffix("_b"), how="inner")
        s = pd.DataFrame({"dFMG": j.FMG - j.FMG_b, "dAcc": j.dA_b - j.dA, "FMG": j.FMG}).groupby(level="seed").mean()
        add("2 native by model", ds, m, "ΔFMG (native − simple)", s.dFMG, s.dFMG > 0, f"native ΔFMG by model (15 cells)", fav_desc="ΔFMG>0",
            dacc=s.dAcc.mean(), fmg_native=s.FMG.mean(), seeds_fmg_native_pos=int((s.FMG > 0).sum()))
        add("2 native by model", ds, m, "Δaccuracy (native − simple)", s.dAcc, s.dAcc < 0, f"native Δacc by model (15 cells)", fav_desc="native less accurate")
del R, nat

# ===== 3. P4 ===============================================================================================
A = load("audit/*/*__*.csv", usecols=["dataset", "mechanism", "rate", "draw", "FMG", "dA", "dR_g0", "prevalence_term", "subgroup_excess", "clean_acc"])
kk = ["dataset", "model", "seed", "mechanism", "rate", "draw"]
J4 = A[A.arm == "typeaware"][kk + ["FMG"]].merge(A[A.arm == "legacy"][kk + ["FMG"]], on=kk, suffixes=("_ta", "_leg"))
J4["d"] = J4.FMG_leg - J4.FMG_ta
for ds in DS:
    x = J4[J4.dataset == ds]
    s = x.groupby("seed").d.mean()
    add("3 P4", ds, "all mechanisms", "FMG legacy − type-aware", s, s > 0, "P4 pooled (5 datasets)", fav_desc="legacy higher",
        units=x.groupby(["model", "seed"]).ngroups)
    for mech, y in x.groupby("mechanism"):
        s = y.groupby("seed").d.mean()
        add("3 P4", ds, mech, "FMG legacy − type-aware", s, s > 0, "P4 (20 cells)", fav_desc="legacy higher", units=y.groupby(["model", "seed"]).ngroups)

# ===== 8. P1 audit =========================================================================================
P1 = A[A.arm == "typeaware"]
for ds in DS:
    for mech, y in P1[P1.dataset == ds].groupby("mechanism"):
        s = y.groupby("seed").FMG.mean()
        add("8 P1", ds, mech, "FMG (all rates, models, draws)", s, s > 0, "P1 dataset x mechanism (20 cells)", "t-CI / none",
            fav_desc="FMG>0", draw_mean=y.FMG.mean())
        s4 = y[y.rate == y.rate.max()].groupby("seed").FMG.mean()
        add("8 P1 rate 0.4", ds, mech, "FMG at rate 0.4 (fig1 pooling)", s4, s4 > 0, "P1 rate 0.4 (20 cells)", "t-CI (fig1)",
            old_p=float(st.ttest_1samp(s4, 0).pvalue), fav_desc="FMG>0")
    for m, y in P1[P1.dataset == ds].groupby("model"):
        s = y.groupby("seed").FMG.mean()
        add("8 P1 by model", ds, m, "FMG (all mechanisms, rates)", s, s > 0, "P1 model x dataset (30 cells)", "none", fav_desc="FMG>0")
# reconciliation table for Adult
ad = P1[P1.dataset == "Adult"]
rec = []
for mech in ("MCAR", "MAR"):
    y = ad[ad.mechanism == mech]
    rec.append({"mechanism": mech, "P1 table (draft_numbers p1_audit: mean over all 4 rates, 6 models, 10 seeds, 5 draws)": y.FMG.mean(),
                **{f"rate {r}": y[y.rate == r].FMG.mean() for r in sorted(y.rate.unique())},
                "fig1 (rate 0.4, seed-level mean of model x draw means)": y[y.rate == 0.4].groupby("seed").FMG.mean().mean()})
T["adult_reconcile"] = pd.DataFrame(rec)
del A, J4, P1

# ===== 4. P6 ===============================================================================================
A6 = pd.concat([load("audit/Adult/typeaware__LGB__seed*.csv"), load("lgb/Adult/*__LGB__seed*.csv")])
A6["arm"] = A6.arm.replace({"typeaware": "one-hot", "native_categorical": "native categorical"})
W = A6.pivot_table(index=["seed", "mechanism", "rate", "draw"], columns="arm", values=["FMG", "clean_acc"])
for a in ("ordinal", "native categorical"):
    for what, lab in (("FMG", "ΔFMG"), ("clean_acc", "Δ clean accuracy")):
        d = (W[what][a] - W[what]["one-hot"]).groupby(level="seed").mean()
        add("4 P6", "Adult", f"{a} − one-hot", lab, d, d > 0, "P6 (4 tests)", fav_desc=">0")

# ===== 5. P5 ===============================================================================================
S = load("sensitivity/*/typeaware__*.csv", usecols=["dataset", "mechanism", "rate", "cal_frac", "batch", "FMG", "est_FMG"])
NT = {ds: int(pd.read_csv(F / "audit" / ds / "typeaware__LR__seed0.csv", usecols=["n_test"]).n_test.iloc[0]) for ds in DS}
S["eF"] = S.est_FMG - S.FMG; S["full"] = S.batch >= S.dataset.map(NT)
for ds in ("Adult", "COMPAS"):
    y = S[(S.dataset == ds) & S.full & (S.cal_frac == 1.0) & (S.mechanism == "MNAR")]
    s = y.groupby("seed").eF.mean()
    add("5a P5 MNAR bias", ds, "MNAR, full batch, cal 100%", "FMG bias (est − true)", s, s < 0, "P5a (2 datasets)", fav_desc="bias<0",
        draw_mean=y.eF.mean())
for ds in DS:
    x = S[S.dataset == ds]
    a = x[x.batch == 200].groupby("seed").eF.apply(lambda v: v.abs().mean()); f = x[x.full].groupby("seed").eF.apply(lambda v: v.abs().mean())
    if ds == "German":
        ROWS.append({"item": "5b P5 batch", "dataset": ds, "cell": "200 vs full", "quantity": "not computable: German test split = 200 rows (200-row batch is the full split)", "family": "none"})
    else:
        d = (a - f).dropna()
        add("5b P5 batch", ds, "200 vs full", "FMG MAE(200) − MAE(full)", d, d > 0, "P5b (4 datasets)", fav_desc="200 worse", mae200=a.mean(), maefull=f.mean())
    c25 = x[x.cal_frac == 0.25].groupby("seed").eF.apply(lambda v: v.abs().mean()); c100 = x[x.cal_frac == 1.0].groupby("seed").eF.apply(lambda v: v.abs().mean())
    d = c25 - c100
    add("5c P5 calibration", ds, "cal 25% vs 100%", "FMG MAE(25%) − MAE(100%)", d, d > 0, "P5c (5 datasets)", fav_desc="25% worse", mae25=c25.mean(), mae100=c100.mean())
del S

# ===== 6. P2 ===============================================================================================
for ds in DS:
    E = load(f"estimator/{ds}/typeaware__*.csv", usecols=["mechanism", "rate", "draw", "dR_g0", "est_dR_g0", "oracle_dR_g0", "AC_dR_g0", "DoC_dR_g0", "ATC_dR_g0"])
    U = E.groupby(["mechanism", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    for mech, x in U.groupby("mechanism"):
        e = (x.est_dR_g0 - x.dR_g0).abs()
        for kk_ in ("AC", "DoC", "ATC", "oracle"):
            s = (e - (x[f"{kk_}_dR_g0"] - x.dR_g0).abs()).groupby(x.seed).mean()
            add("6 P2", ds, mech, f"MAE replay − {kk_}", s, s < 0, f"P2 {ds} (16)", fav_desc="replay better",
                mae_replay=e.mean(), mae_other=(x[f"{kk_}_dR_g0"] - x.dR_g0).abs().mean())
    del E

# ===== 7. held-out =========================================================================================
for ds, sub, blk in (("German", "heldout", "P2e"), ("Taiwan", "heldout", "P2e"), ("Adult", "heldout", "P2f"), ("ACSIncome-3S", "heldout2", "P2g")):
    H = _paired_seeds(load(f"{sub}/{ds}/*.csv"))
    E = H.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    for scen in SCENARIOS:
        x = E[E.scenario == scen]
        if not len(x): continue
        e1 = (x.final_dR_g0 - x.dR_g0).abs()
        for col, nm in (("replay_dR_g0", "plain replay"), ("DoC_dR_g0", "DoC"), ("ATC_dR_g0", "ATC")):
            s = (e1 - (x[col] - x.dR_g0).abs()).groupby(x.seed).mean()
            add(f"7 {blk}", ds, scen, f"MAE v1 − {nm}", s, s < 0, f"{blk} {ds} (27)", fav_desc="v1 better",
                mae_v1=e1.mean(), mae_other=(x[col] - x.dR_g0).abs().mean())
    if ds == "ACSIncome-3S":
        for scen in ("MNAR", "censor", "ushape", "latent"):
            x = E[E.scenario == scen]
            s = x.assign(e1=(x.final_dR_g0 - x.dR_g0).abs(), e2=(x.v2_dR_g0 - x.dR_g0).abs()).groupby("seed")[["e1", "e2"]].mean()
            add("7 P2g v2 vs v1", ds, scen, "MAE v2 − v1", s.e2 - s.e1, s.e2 < s.e1, "P2g v1 vs v2 (4)", fav_desc="v2 better",
                old_p=float(st.wilcoxon(s.e2, s.e1).pvalue), mae_v1=s.e1.mean(), mae_v2=s.e2.mean(),
                sign_p=float(st.binomtest(int((s.e2 < s.e1).sum()), int((s.e2 != s.e1).sum())).pvalue))

D = finish_holm()
D.to_csv(OUT / "stats_pack_rows.csv", index=False, float_format="%.5g")
T["base"] = base
pickle.dump(T, open(OUT / "tables.pkl", "wb"))
print(len(D), D.item.value_counts().to_dict())
