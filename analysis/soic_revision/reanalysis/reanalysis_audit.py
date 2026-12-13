"""Review round 2, B1-B4 and B7: re-analyses of the existing P1 audit units (results/full/audit, type-aware arm,
6 models x 10 seeds, rates 0.1-0.4, 5 draws). Read-only; no training. Corrected resampled t-test (Nadeau & Bengio
2003, n_test/n_train = 0.2/0.6, J = 10 seeds, df = 9) on seed-level means, as analysis/soic_revision/stats_pack/stats_pack.py."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "analysis/soic_revision" / "stats_pack"))
from fmg.stats import holm
from fmg import data, protocol
F = ROOT / "results" / "full"; OUT = Path(__file__).resolve().parent / "out"
DS = ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S"); MECHS = ("MCAR", "MAR", "MNAR", "BLOCK")
RATIO = 0.2 / 0.6
from scipy import stats as st


def nb(d):
    d = np.asarray(d, float); J = len(d); se = np.sqrt((1 / J + RATIO) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.nan
    return t, float(2 * st.t.sf(abs(t), J - 1)) if se > 0 else np.nan


cols = ["mechanism", "rate", "draw", "clean_acc", "clean_rec_g0", "clean_rec_g1", "clean_fpr_g0", "clean_fpr_g1",
        "dA", "dR_g0", "dR_g1", "dTPR_all", "dFPR_g0", "FMG", "prevalence_term", "subgroup_excess", "between_group", "n_test"]
A = []
for f in sorted(glob.glob(str(F / "audit/*/typeaware__*.csv"))):
    d = pd.read_csv(f, usecols=cols + ["dataset", "model", "seed"]); A.append(d)
A = pd.concat(A, ignore_index=True)

# ---- test-split counts per (dataset, seed): positives/negatives in g0 and g1 (deterministic split, no model)
C = []
for ds in DS:
    D = data.load_cached(ds)
    for s in range(10):
        _, _, te = protocol.split(D, s); y, g = D.y[te], D.g[te]
        C.append({"dataset": ds, "seed": s, "n": len(te), "P0": int(((g == 0) & (y == 1)).sum()), "N0": int(((g == 0) & (y == 0)).sum()),
                  "P1": int(((g == 1) & (y == 1)).sum()), "N1": int(((g == 1) & (y == 0)).sum())})
    del D
C = pd.DataFrame(C)
A = A.merge(C, on=["dataset", "seed"])
# ΔFPR_g1 is not stored; it follows exactly from accuracy = Σ_g [P_g·R_g + N_g·(1 − FPR_g)] / n:
#   N1·ΔFPR_g1 = n·dA − P0·dR_g0 − P1·dR_g1 − N0·ΔFPR_g0   (dA, dR = clean − masked; ΔFPR = masked − clean)
A["dFPR_g1"] = (A.n * A.dA - A.P0 * A.dR_g0 - A.P1 * A.dR_g1 - A.N0 * A.dFPR_g0) / A.N1
chk = (A.P0 * A.clean_rec_g0 + A.P1 * A.clean_rec_g1 + A.N0 * (1 - A.clean_fpr_g0) + A.N1 * (1 - A.clean_fpr_g1)) / A.n - A.clean_acc
print("identity check on clean rows: max |error| =", float(chk.abs().max()))
A["dEO"] = A.dR_g0 - A.dR_g1  # change in (R_g1 − R_g0): positive = recall gap against g0 widens
A["dPPR_g0"] = (A.P0 * -A.dR_g0 + A.N0 * A.dFPR_g0) / (A.P0 + A.N0)  # change in g0 predicted-positive rate (masked − clean)


def cell_tests(quant, family_desc):
    R = []
    for ds in DS:
        rows = []
        for mech in MECHS:
            s = A[(A.dataset == ds) & (A.mechanism == mech)].groupby("seed")[quant].mean()
            t, p = nb(s)
            rows.append({"quantity": quant, "dataset": ds, "mechanism": mech, "mean": s.mean(), "sd_seeds": s.std(ddof=1),
                         "corrected_t": t, "p": p, "seeds_pos": int((s > 0).sum()), "seeds_neg": int((s < 0).sum()),
                         "seeds_same_sign": int(max((s > 0).sum(), (s < 0).sum()))})
        hp = holm([r["p"] for r in rows])
        for r, h in zip(rows, hp): r["holm_p"] = h; r["family"] = family_desc
        R += rows
    return R


# ---- B1
B1 = pd.DataFrame(cell_tests("subgroup_excess", "Holm within dataset over 4 mechanisms")
                  + cell_tests("prevalence_term", "Holm within dataset over 4 mechanisms")
                  + cell_tests("FMG", "Holm within dataset over 4 mechanisms")
                  + cell_tests("dEO", "Holm within dataset over 4 mechanisms"))
for q in B1.quantity.unique():  # also Holm over all 20 cells
    ix = B1.quantity == q; B1.loc[ix, "holm20_p"] = holm(B1.loc[ix, "p"].to_numpy())
B1.to_csv(OUT / "B1_subgroup_excess_eo.csv", index=False, float_format="%.5g")

# ---- B2: clean performance per dataset (unit-level clean metrics; 6 models), mean ± sd over seeds of the model mean
U = A.drop_duplicates(["dataset", "model", "seed"])
B2m = U.groupby(["dataset", "model"])[["clean_acc", "clean_rec_g0", "clean_rec_g1", "clean_fpr_g0", "clean_fpr_g1"]].agg(["mean", "std"])
B2m.columns = [f"{a}_{b}" for a, b in B2m.columns]; B2m.reset_index().to_csv(OUT / "B2_clean_by_model.csv", index=False, float_format="%.4f")
S = U.groupby(["dataset", "seed"])[["clean_acc", "clean_rec_g0", "clean_rec_g1", "clean_fpr_g0", "clean_fpr_g1"]].mean().reset_index().merge(C, on=["dataset", "seed"])
S["base_rate"] = (S.P0 + S.P1) / S.n; S["base_rate_g0"] = S.P0 / (S.P0 + S.N0); S["base_rate_g1"] = S.P1 / (S.P1 + S.N1)
S["share_g0"] = (S.P0 + S.N0) / S.n
LAB = {"German": ("good credit (class = good)", "favourable"), "COMPAS": ("rearrested (is_recid = 1; not two_year_recid)", "adverse"),
       "Taiwan": ("default next month (default = 1)", "adverse"), "Adult": ("income > 50K", "favourable"),
       "ACSIncome-3S": ("income PINCP > 50,000", "favourable")}
G0 = {"German": "female", "COMPAS": "African-American", "Taiwan": "female", "Adult": "female", "ACSIncome-3S": "female"}
B2 = []
for ds in DS:
    x = S[S.dataset == ds]; r = {"dataset": ds, "g0": G0[ds], "positive label": LAB[ds][0], "positive is": LAB[ds][1], "n_test": int(x.n.iloc[0])}
    for k in ("clean_acc", "base_rate", "base_rate_g0", "base_rate_g1", "share_g0", "clean_rec_g0", "clean_rec_g1", "clean_fpr_g0", "clean_fpr_g1"):
        r[k + "_mean"], r[k + "_sd"] = x[k].mean(), x[k].std(ddof=1)
    r["threshold"] = 0.5
    B2.append(r)
B2 = pd.DataFrame(B2); B2.to_csv(OUT / "B2_baseline.csv", index=False, float_format="%.4f")

# ---- B3: ΔFPR per group (all datasets; adverse-label ones highlighted in the report)
B3 = pd.DataFrame(cell_tests("dFPR_g0", "Holm within dataset over 4 mechanisms") + cell_tests("dFPR_g1", "Holm within dataset over 4 mechanisms")
                  + cell_tests("dR_g0", "Holm within dataset over 4 mechanisms"))
# paired: ΔFPR_g0 − ΔFPR_g1
A["dFPR_diff"] = A.dFPR_g0 - A.dFPR_g1
B3 = pd.concat([B3, pd.DataFrame(cell_tests("dFPR_diff", "Holm within dataset over 4 mechanisms"))])
B3.to_csv(OUT / "B3_dFPR.csv", index=False, float_format="%.5g")

# ---- B4: ACSIncome recall rise diagnostics
a = A[A.dataset == "ACSIncome-3S"]
B4 = a.groupby("mechanism").agg(draws=("dR_g0", "size"), share_recall_g0_up=("dR_g0", lambda v: (v < 0).mean()),
                                share_recall_g1_up=("dR_g1", lambda v: (v < 0).mean()), dR_g0=("dR_g0", "mean"), dR_g1=("dR_g1", "mean"),
                                dFPR_g0=("dFPR_g0", "mean"), dFPR_g1=("dFPR_g1", "mean"), dPPR_g0=("dPPR_g0", "mean"), dA=("dA", "mean")).reset_index()
B4m = a.groupby("model").agg(share_recall_g0_up=("dR_g0", lambda v: (v < 0).mean()), dR_g0=("dR_g0", "mean"), dFPR_g0=("dFPR_g0", "mean"),
                             dFPR_g1=("dFPR_g1", "mean"), dPPR_g0=("dPPR_g0", "mean")).reset_index()
print("ACS overall share of draws with g0 recall up:", (a.dR_g0 < 0).mean(), " g1:", (a.dR_g1 < 0).mean(),
      " g0 PPR up:", (a.dPPR_g0 > 0).mean(), " g0 FPR up:", (a.dFPR_g0 > 0).mean())
B4.to_csv(OUT / "B4_acs_by_mech.csv", index=False, float_format="%.4f"); B4m.to_csv(OUT / "B4_acs_by_model.csv", index=False, float_format="%.4f")
# imputed value (train median / mode, type-aware arm) vs the g0 and g1 distributions (seed 0 split)
D = data.load_cached("ACSIncome-3S"); tr, _, te = protocol.split(D, 0); X = D.X.iloc[tr]; g = D.g[tr]; y = D.y[tr]
imp = []
for c in X.columns:
    num = c in D.numeric
    fill = X[c].median() if num else X[c].mode().iloc[0]
    r = {"feature": c, "type": "numeric" if num else "categorical", "imputed value": fill}
    for gg, nm in ((0, "g0"), (1, "g1")):
        v = X[c][g == gg]
        if num:
            r[f"mean {nm}"] = v.mean(); r[f"share {nm} below imputed"] = (v < fill).mean(); r[f"share {nm} above imputed"] = (v > fill).mean()
        else:
            r[f"share {nm} = imputed"] = (v == fill).mean()
            r[f"pos rate {nm} at imputed"] = y[(g == gg) & (X[c] == fill).to_numpy()].mean()
            r[f"pos rate {nm} overall"] = y[g == gg].mean()
    imp.append(r)
pd.DataFrame(imp).to_csv(OUT / "B4_acs_imputation.csv", index=False, float_format="%.4g")
bc = pd.read_csv(F / "audit/ACSIncome-3S/typeaware__LR__seed0.csv", usecols=["block_cols"]).block_cols.iloc[0]
print("ACS driver:", D.driver, " numeric:", D.numeric, " LR seed0 block cols:", bc)

# ---- B7: accuracy-alarm precision per dataset (draw level, as in §3.2)
B7 = []
for ds in DS:
    x = A[A.dataset == ds]; hit = x.dR_g0 >= 0.05; alarm = x.dA >= 0.05
    B7.append({"dataset": ds, "draws": len(x), "true drops (dR_g0>=0.05)": int(hit.sum()), "alarms (dA>=0.05)": int(alarm.sum()),
               "true alarms": int((hit & alarm).sum()),
               "precision": (hit & alarm).sum() / alarm.sum() if alarm.sum() else np.nan,
               "recall": (hit & alarm).sum() / hit.sum() if hit.sum() else np.nan, "max dA": x.dA.max()})
B7 = pd.DataFrame(B7); B7.to_csv(OUT / "B7_alarm.csv", index=False, float_format="%.4f"); print(B7.to_string())
A[["dataset", "model", "seed", "mechanism", "rate", "draw", "dFPR_g1", "dEO", "dPPR_g0"]].to_csv(OUT / "derived_draw_level.csv.gz", index=False, float_format="%.6g")
print("done")
