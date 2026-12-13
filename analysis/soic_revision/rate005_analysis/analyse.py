"""Rate-0.05 P1/P4 analysis (read-only on frozen code). Same protocol as main grid:
seed-level means over models x draws, Nadeau-Bengio corrected t-test (ratio n_test/n_train), Holm."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from fmg.stats import nb_ttest, holm
R5 = ROOT / "analysis/soic_revision/rate005"; MAIN = ROOT / "results/full/audit"
OUT = Path(__file__).resolve().parent; DS = ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S"); MECH = ("MCAR", "MAR", "BLOCK", "MNAR")

def load(files):
    out = []
    for f in sorted(files):
        d = pd.read_csv(f); p = Path(f).stem.split("__")
        d["arm"], d["model"], d["seed"] = p[0], p[1], int(p[2].replace("seed", "")); d["src"] = str(f); out.append(d)
    return pd.concat(out, ignore_index=True)

def files005(ds, arm):
    fs = glob.glob(str(R5 / f"audit/{ds}/{arm}__*.csv"))
    if ds == "ACSIncome-3S" and arm == "typeaware":
        have = {Path(f).name for f in fs}
        fs += [f for f in glob.glob(str(R5 / "audit_cap20000/ACSIncome-3S/typeaware__HGB__*.csv")) if Path(f).name not in have]
    return fs

p1, p4, pooled = [], [], []
capped = 0
for ds in DS:
    T = load(files005(ds, "typeaware")); L = load(files005(ds, "legacy"))
    capped += T.loc[T.train_cap.notna()].groupby(["model", "seed"]).ngroups + L.loc[L.train_cap.notna()].groupby(["model", "seed"]).ngroups
    r = T.n_test.iloc[0] / T.n_train.iloc[0]
    M = load(glob.glob(str(MAIN / f"{ds}/typeaware__*.csv"))); M = M[np.isclose(M.rate, 0.1)]
    rows = []
    for mech in MECH:
        x = T[T.mechanism == mech]; s = x.groupby("seed").FMG.mean(); t, p = nb_ttest(s, r)
        m = M[M.mechanism == mech]; s1 = m.groupby("seed").FMG.mean(); t1, p1_ = nb_ttest(s1, r)
        rows.append({"dataset": ds, "mechanism": mech, "units": x.groupby(["model", "seed"]).ngroups,
                     "dA": x.dA.mean(), "dR_g0": x.dR_g0.mean(), "FMG": s.mean(), "prevalence term": x.prevalence_term.mean(),
                     "subgroup excess": x.subgroup_excess.mean(), "seeds FMG>0": f"{int((s > 0).sum())}/10",
                     "corrected p": p, "FMG at 0.1": s1.mean(), "corrected p at 0.1": p1_})
    h = holm([q["corrected p"] for q in rows]); h1 = holm([q["corrected p at 0.1"] for q in rows])
    for q, a, b in zip(rows, h, h1): q["Holm p"] = a; q["Holm p at 0.1"] = b
    p1 += rows
    k = ["model", "seed", "mechanism", "rate", "draw"]
    J = T[k + ["FMG", "dR_g0", "dA"]].merge(L[k + ["FMG", "dR_g0", "dA"]], on=k, suffixes=("_ta", "_leg"))
    rows = []
    for mech in MECH:
        x = J[J.mechanism == mech]; s = (x.FMG_leg - x.FMG_ta).groupby(x.seed).mean(); u = x.groupby(["model", "seed"])[["FMG_ta", "FMG_leg"]].mean()
        t, p = nb_ttest(s, r)
        rows.append({"dataset": ds, "mechanism": mech, "rate": 0.05, "paired units": len(u), "seeds": len(s),
                     "FMG type-aware": x.FMG_ta.mean(), "FMG legacy": x.FMG_leg.mean(), "diff (legacy − type-aware)": s.mean(),
                     "dR_g0 diff": (x.dR_g0_leg - x.dR_g0_ta).mean(), "dA diff": (x.dA_leg - x.dA_ta).mean(),
                     "units legacy > type-aware": f"{int((u.FMG_leg > u.FMG_ta).sum())}/{len(u)}",
                     "seeds diff > 0": f"{int((s > 0).sum())}/{len(s)}", "corrected NB p": p})
    for q, a in zip(rows, holm([q["corrected NB p"] for q in rows])): q["Holm p (4 mechanisms)"] = a
    p4 += rows
    s = (J.FMG_leg - J.FMG_ta).groupby(J.seed).mean(); t, p = nb_ttest(s, r)
    pooled.append({"dataset": ds, "pooled diff at 0.05": s.mean(), "seeds > 0": f"{int((s > 0).sum())}/10", "corrected p": p})
for q, a in zip(pooled, holm([q["corrected p"] for q in pooled])): q["Holm p (5 datasets)"] = a

P1 = pd.DataFrame(p1); P4 = pd.DataFrame(p4); PO = pd.DataFrame(pooled)
S2 = pd.read_csv(Path(__file__).resolve().parent / "p4_by_mech_rate_main.csv")
new = P4[S2.columns.tolist()].copy()
out = pd.concat([S2, new], ignore_index=True).sort_values(["dataset", "mechanism", "rate"], key=lambda c: c.map({d: i for i, d in enumerate(DS)}) if c.name == "dataset" else c)
out.to_csv(OUT / "table_S2_with_rate005.csv", index=False, float_format="%.4f")
# monotonicity: diff at 0.05 vs 0.1
d01 = S2[np.isclose(S2.rate, 0.1)].set_index(["dataset", "mechanism"])["diff (legacy − type-aware)"]
P4["diff at 0.1"] = [d01.get((a, b), np.nan) for a, b in zip(P4.dataset, P4.mechanism)]
P1.to_csv(R5.parent / "rate005_analysis/p1_rate005.csv", index=False); P4.to_csv(R5.parent / "rate005_analysis/p4_rate005.csv", index=False)
PO.to_csv(R5.parent / "rate005_analysis/p4_pooled_rate005.csv", index=False)
pd.set_option("display.width", 250)
print(P1.round(4).to_string(index=False)); print(P4.round(4).to_string(index=False)); print(PO.round(4).to_string(index=False)); print("capped units:", capped)
