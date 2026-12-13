"""Check 1: recompute every reported seed-level significance test with the Nadeau & Bengio (2003)
corrected resampled t-test (same paired seed-level differences, same Holm families).
Read-only: loads results/full CSVs, writes analysis/soic_revision/diagnostics/out/corrected_tests.csv."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from fmg.stats import holm, nb_ttest
from fmg.v2_posthoc import _paired_seeds
from fmg.heldout import SCENARIOS
F = ROOT / "results" / "full"; OUT = Path(__file__).resolve().parent / "out"
DS = ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S")


def load(pat):
    out = []
    for f in sorted(glob.glob(str(F / pat))):
        d = pd.read_csv(f); p = Path(f).stem.split("__")
        d["arm"], d["model"], d["seed"] = p[0], p[1], int(p[2].replace("seed", "")); out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# actual split sizes (deployment/test vs training) from the stored audit rows
SIZES = {}
for ds in DS:
    a = pd.read_csv(F / "audit" / ds / "typeaware__LR__seed0.csv")
    SIZES[ds] = (int(a.n_test.iloc[0]), int(a.n_train.iloc[0]))
RATIO = {ds: t / n for ds, (t, n) in SIZES.items()}
RATIO["pooled"] = float(np.mean(list(RATIO.values())))


def wil(x):
    x = np.asarray(x, float)
    return np.nan if len(x) < 2 or np.allclose(x, 0) else float(st.wilcoxon(x).pvalue)


ROWS = []


def add(block, ds, comp, d, cur_p, cur_test, family, reported, ratio_key=None):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; J = len(d); r = RATIO[ratio_key or ds]
    t, p = nb_ttest(d, r)
    se = np.sqrt((1 / J + r) * d.var(ddof=1)); h = st.t.ppf(.975, J - 1) * se
    ROWS.append({"block": block, "dataset": ds, "comparison": comp, "J": J, "mean diff": d.mean(), "sd": d.std(ddof=1),
                 "seeds >0": int((d > 0).sum()), "seeds <0": int((d < 0).sum()),
                 "current test": cur_test, "current p": cur_p, "plain paired t p": float(st.ttest_1samp(d, 0).pvalue),
                 "n_test/n_train": round(r, 4), "corrected t": t, "corrected p": p,
                 "corrected CI low": d.mean() - h, "corrected CI high": d.mean() + h,
                 "family": family, "reported in draft": reported})


# ---- P3: per dataset x method, seed-level ΔFMG vs "simple"; Wilcoxon, Holm across 13 methods per dataset
ARMS = ["knn", "iterative", "augment", "augment_indicator", "native_nan", "thr_a_accmax", "thr_b_constrained",
        "thr_c_group_g0", "FARS_eps0.005", "FARS_eps0.01", "FARS_eps0.02", "FARS+T_eps0.01", "accmax_select"]
R = load("recovery/*/typeaware__*.csv"); k = ["model", "seed", "mechanism", "rate"]
for ds in DS:
    x = R[R.dataset == ds]; ms = x.groupby("model").seed.nunique(); x = x[x.model.isin(ms[ms == 10].index)]
    b = x[x.method == "simple"].set_index(k)
    for meth in ARMS:
        a = x[x.method == meth].set_index(k)
        if not len(a): continue
        j = a[["FMG"]].join(b[["FMG"]].add_suffix("_b"), how="inner")
        s = (j.FMG - j.FMG_b).groupby(level="seed").mean()
        add("P3 recovery", ds, f"{meth} − simple: ΔFMG", s, wil(s), "Wilcoxon (exact)", f"P3 {ds} (13 methods)", "yes (draft_update §P3 tables)")
del R

# ---- P6: LightGBM encodings on Adult; Wilcoxon, no Holm in the draft
A6 = pd.concat([load("audit/Adult/typeaware__LGB__seed*.csv"), load("lgb/Adult/*__LGB__seed*.csv")])
A6["arm"] = A6.arm.replace({"typeaware": "one-hot", "native_categorical": "native categorical"})
W = A6.pivot_table(index=["seed", "mechanism", "rate", "draw"], columns="arm", values=["FMG", "clean_acc", "dR_g0"])
for a, b_ in (("ordinal", "one-hot"), ("native categorical", "one-hot"), ("native categorical", "ordinal")):
    for what in ("FMG", "clean_acc", "dR_g0"):
        d = (W[what][a] - W[what][b_]).groupby(level="seed").mean()
        add("P6 encoding", "Adult", f"{a} − {b_}: {what}", d, wil(d), "Wilcoxon (exact)", "none (unadjusted)", "yes (draft_update §P6)")

# ---- P2g: v1 vs v2 on held-out ACSIncome-3S, 4 MNAR-type scenarios, Wilcoxon + Holm(4)
H = _paired_seeds(load("heldout2/ACSIncome-3S/*.csv"))
E = H.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
for scen in ("MNAR", "censor", "ushape", "latent"):
    x = E[E.scenario == scen]
    s = x.assign(e1=(x.final_dR_g0 - x.dR_g0).abs(), e2=(x.v2_dR_g0 - x.dR_g0).abs()).groupby("seed")[["e1", "e2"]].mean()
    add("P2g v1 vs v2", "ACSIncome-3S", f"{scen}: MAE v2 − v1", s.e2 - s.e1, float(st.wilcoxon(s.e2, s.e1).pvalue),
        "Wilcoxon (exact)", "P2g v1 vs v2 (4 scenarios)", "yes (draft_methods_results §3.6 table)")

# ---- held-out estimator comparisons: v1 vs plain replay / guarded / ATC / DoC (MAE only in draft; tests new here)
for ds, sub, blk in (("German", "heldout", "P2e"), ("Taiwan", "heldout", "P2e"), ("Adult", "heldout", "P2f"), ("ACSIncome-3S", "heldout2", "P2g")):
    H = _paired_seeds(load(f"{sub}/{ds}/*.csv"))
    E = H.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    for scen in SCENARIOS:
        x = E[E.scenario == scen]
        if not len(x): continue
        e1 = (x.final_dR_g0 - x.dR_g0).abs()
        for col, nm in (("replay_dR_g0", "plain replay"), ("ATC_dR_g0", "ATC"), ("DoC_dR_g0", "DoC")):
            s = (e1 - (x[col] - x.dR_g0).abs()).groupby(x.seed).mean()
            add(f"{blk} held-out", ds, f"{scen}: MAE v1 − {nm}", s, wil(s), "Wilcoxon (computed here)",
                f"{blk} {ds} (9 scenarios x 3 comparators)", "MAE only (heldout_full table); no test reported")

# ---- P2 (in-sample estimator, 300 units): realistic replay vs AC / DoC / ATC per dataset x mechanism (no test in draft)
for ds in DS:
    E = load(f"estimator/{ds}/typeaware__*.csv")
    U = E.groupby(["mechanism", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    for mech, x in U.groupby("mechanism"):
        e = (x.est_dR_g0 - x.dR_g0).abs()
        for kk in ("AC", "DoC", "ATC", "oracle"):
            s = (e - (x[f"{kk}_dR_g0"] - x.dR_g0).abs()).groupby(x.seed).mean()
            add("P2 estimator", ds, f"{mech}: MAE replay − {kk}", s, wil(s), "Wilcoxon (computed here)",
                f"P2 {ds} (4 mech x 4 comparators)", "MAE only (p2 table); no test reported")
    del E

# ---- P4: legacy − type-aware FMG per dataset x mechanism (draft reports unit counts, e.g. 51/51, 58/60; no p)
for ds in DS:
    T = load(f"audit/{ds}/typeaware__*.csv"); L = load(f"audit/{ds}/legacy__*.csv")
    kk = ["model", "seed", "mechanism", "rate", "draw"]
    J = T[kk + ["FMG"]].merge(L[kk + ["FMG"]], on=kk, suffixes=("_ta", "_leg"))
    for mech, x in J.groupby("mechanism"):
        s = (x.FMG_leg - x.FMG_ta).groupby(x.seed).mean()
        u = x.groupby(["model", "seed"])[["FMG_ta", "FMG_leg"]].mean(); n = len(u); kpos = int((u.FMG_leg > u.FMG_ta).sum())
        add("P4 preprocessing", ds, f"{mech}: FMG legacy − type-aware", s, wil(s), "Wilcoxon over seeds (computed here)",
            "P4 (5 datasets x 4 mechanisms)", f"count only: {kpos}/{n} model x seed units (implied unit-level sign-test p = {st.binomtest(kpos, n).pvalue:.2g})")
    del T, L

# ---- P5: bias of realistic replay (estimate − truth on FMG) at full batch, cal 100%; one-sample per dataset x mechanism
S = load("sensitivity/*/typeaware__*.csv")
NT = {ds: SIZES[ds][0] for ds in DS}
S = S[(S.batch >= S.dataset.map(NT)) & (S.cal_frac == 1.0)]
for ds in DS:
    x = S[S.dataset == ds]
    for mech, y in x.groupby("mechanism"):
        s = (y.est_FMG - y.FMG).groupby(y.seed).mean()
        add("P5 sensitivity", ds, f"{mech}: FMG bias (est − true), full batch, cal 100%", s, wil(s),
            "Wilcoxon over seeds (computed here)", "P5 (5 datasets x 4 mechanisms)", "bias + 'seeds with negative bias' count; no p")
del S

# ---- P1/P4 FMG level vs 0 (figure CIs: 95% t-intervals across 10 seeds)
A = load("audit/*/*__*.csv")
S2 = A.groupby(["arm", "mechanism", "rate", "seed"]).FMG.mean()
for (arm, mech, rate), s in S2.groupby(level=[0, 1, 2]):
    add("P1/P4 FMG level (fig2)", "pooled", f"{arm} {mech} rate {rate}: FMG", s.values, float(st.ttest_1samp(s.values, 0).pvalue),
        "t-interval over seeds (fig2)", "none (CI)", "CI in fig2_fmg_vs_rate_fullgrid", ratio_key="pooled")
P = A[(A.arm == "typeaware") & (A.rate == A.rate.max())].groupby(["dataset", "mechanism", "seed"]).FMG.mean()
for (ds, mech), s in P.groupby(level=[0, 1]):
    add("P1 FMG level (fig1, rate 0.4)", ds, f"typeaware {mech} rate 0.4: FMG", s.values, float(st.ttest_1samp(s.values, 0).pvalue),
        "t-interval over seeds (fig1)", "none (CI)", "CI in fig1_decomposition_fullgrid")

D = pd.DataFrame(ROWS)
D["current Holm p"] = np.nan; D["corrected Holm p"] = np.nan
for fam, idx in D.groupby("family").groups.items():
    if fam.startswith("none"): continue
    D.loc[idx, "current Holm p"] = holm(D.loc[idx, "current p"].to_numpy())
    D.loc[idx, "corrected Holm p"] = holm(D.loc[idx, "corrected p"].to_numpy())
cur = D["current Holm p"].fillna(D["current p"]); cor = D["corrected Holm p"].fillna(D["corrected p"])
cs, ks = cur < .05, cor < .05
D["conclusion changes?"] = np.where(cs & ~ks, "yes: significant -> not", np.where(~cs & ks, "yes: not -> significant", "no"))
cols = ["block", "dataset", "comparison", "J", "mean diff", "sd", "seeds >0", "seeds <0", "current test", "current p", "current Holm p",
        "plain paired t p", "n_test/n_train", "corrected t", "corrected p", "corrected Holm p", "corrected CI low", "corrected CI high",
        "conclusion changes?", "family", "reported in draft"]
D[cols].to_csv(OUT / "corrected_tests.csv", index=False, float_format="%.5g")
print(SIZES); print(D.groupby(["block", "conclusion changes?"]).size())
