"""Alternative-group sensitivity analysis: alt group vs main group, matched models.

Inputs:  analysis/soic_revision/altgroup/results/{audit,estimator}/<ds>/typeaware__{LGB,LR}__seed<k>.csv  (alt group)
         results/full/{audit,estimator}/<ds>/typeaware__{LGB,LR}__seed<k>.csv              (main group)
         analysis/soic_revision/stats_pack/out/stats_pack_rows.csv (main 6-model P1 values, for context only)
Tests:   Nadeau-Bengio corrected resampled t-test on seed-level values, ratio n_test/n_train = 0.2/0.6,
         df = 9 (as analysis/soic_revision/stats_pack/stats_pack.py). Holm within dataset:
           FMG: 4 mechanisms; estimator: 4 mechanisms x {AC, ATC, DoC} = 12.
Outputs: out/table_S3_altgroup.csv, out/table_S3_long.csv, out/alarm.csv, out/group_sizes.csv,
         out/decomposition.csv
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np, pandas as pd, scipy.stats as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALTRES, MAINRES = HERE / "results", ROOT / "results" / "full"
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
RATIO = 0.2 / 0.6
DS = ["COMPAS", "Adult", "Taiwan", "ACSIncome-3S"]
MECHS = ["MCAR", "MAR", "BLOCK", "MNAR"]
MODELS = ["LGB", "LR"]
BASE = ["AC", "ATC", "DoC"]
GROUPS = {"COMPAS": ("race: African-American", "sex: male"),
          "Adult": ("sex: female", "race: non-White"),
          "Taiwan": ("sex: female", "marital status: married"),
          "ACSIncome-3S": ("sex: female", "race (RAC1P): Black")}


def nb(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; J = len(d)
    se = np.sqrt((1 / J + RATIO) * d.var(ddof=1))
    t = d.mean() / se
    return d.mean(), t, float(2 * st.t.sf(abs(t), J - 1))


def holm(p):
    p = np.asarray(p, float); n = len(p); adj = np.empty(n); run = 0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, min(1, (n - k) * p[i])); adj[i] = run
    return adj


def load(root, exp, ds, cols):
    fs = [f for f in sorted(glob.glob(str(root / exp / ds / "typeaware__*.csv"))) if Path(f).name.split("__")[1] in MODELS]
    A = pd.concat([pd.read_csv(f, usecols=["seed", "model"] + cols) for f in fs], ignore_index=True)
    return A, len(fs)


rows, alarm, sizes, est = [], [], [], []
for ds in DS:
    for src, root in (("alt", ALTRES), ("main", MAINRES)):
        A, nA = load(root, "audit", ds, ["mechanism", "rate", "draw", "dA", "dR_g0", "FMG", "prevalence_term",
                                         "subgroup_excess", "n_test", "g0_pos_test"])
        sizes.append({"dataset": ds, "definition": src, "group (g0)": GROUPS[ds][src == "alt"], "audit units": nA,
                      "seeds": A.seed.nunique(), "models": "+".join(sorted(A.model.unique())), "n_test": int(A.n_test.iloc[0]),
                      "g0 positives in test (min-max)": f"{A.g0_pos_test.min()}-{A.g0_pos_test.max()}"})
        h = A[A.dR_g0 >= 0.05]
        alarm.append({"dataset": ds, "definition": src, "draws with dR_g0 >= 0.05": len(h),
                      "share abs(dA) < 0.05": (h.dA.abs() < 0.05).mean() if len(h) else np.nan,
                      "share dA < 0.05": (h.dA < 0.05).mean() if len(h) else np.nan})
        for mech, y in A.groupby("mechanism"):
            for q in ("FMG", "prevalence_term", "subgroup_excess", "dA", "dR_g0"):
                s = y.groupby("seed")[q].mean()
                m, t, p = nb(s)
                rows.append({"dataset": ds, "mechanism": mech, "definition": src, "quantity": q, "mean": m, "t": t,
                             "p": p, "seeds_pos": int((s > 0).sum()), "units": nA})
        E, nE = load(root, "estimator", ds, ["mechanism", "rate", "draw", "dR_g0", "est_dR_g0", "oracle_dR_g0"]
                     + [f"{k}_dR_g0" for k in BASE])
        U = E.groupby(["mechanism", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
        for mech, x in U.groupby("mechanism"):
            e = (x.est_dR_g0 - x.dR_g0).abs()
            r = {"dataset": ds, "mechanism": mech, "definition": src, "est_units": nE, "mae_replay": e.mean(),
                 "mae_oracle": (x.oracle_dR_g0 - x.dR_g0).abs().mean()}
            for k in BASE:
                o = (x[f"{k}_dR_g0"] - x.dR_g0).abs()
                m, t, p = nb((e - o).groupby(x.seed).mean())
                r |= {f"mae_{k}": o.mean(), f"diff_{k}": m, f"p_{k}": p}
            est.append(r)

L = pd.DataFrame(rows)
F = L[L.quantity == "FMG"].copy()
for (ds, src), ix in F.groupby(["dataset", "definition"]).groups.items():
    F.loc[ix, "holm_p"] = holm(F.loc[ix, "p"])
E = pd.DataFrame(est)
for (ds, src), ix in E.groupby(["dataset", "definition"]).groups.items():
    ph = holm(E.loc[ix, [f"p_{k}" for k in BASE]].to_numpy().ravel()).reshape(len(ix), len(BASE))
    for j, k in enumerate(BASE):
        E.loc[ix, f"holm_{k}"] = ph[:, j]

# context: main 6-model FMG from the stats pack (Holm over 20 dataset x mechanism cells)
SP = pd.read_csv(ROOT / "analysis/soic_revision" / "stats_pack" / "out" / "stats_pack_rows.csv")
sp1 = SP[SP.item == "8 P1"].set_index(["dataset", "cell"])

out = []
for ds in DS:
    for mech in MECHS:
        fa = F[(F.dataset == ds) & (F.mechanism == mech) & (F.definition == "alt")].iloc[0]
        fm = F[(F.dataset == ds) & (F.mechanism == mech) & (F.definition == "main")].iloc[0]
        ea = E[(E.dataset == ds) & (E.mechanism == mech) & (E.definition == "alt")].iloc[0]
        em = E[(E.dataset == ds) & (E.mechanism == mech) & (E.definition == "main")].iloc[0]
        best = min(BASE, key=lambda k: ea[f"mae_{k}"]); bestm = min(BASE, key=lambda k: em[f"mae_{k}"])
        out.append({
            "dataset": ds, "mechanism": mech, "main_group": GROUPS[ds][0], "alt_group": GROUPS[ds][1],
            "n_units_alt": f"{int(fa.units)} audit + {int(ea.est_units)} estimator", "models": "LGB+LR",
            "FMG_main": fm["mean"], "FMG_main_holm_p": fm.holm_p, "FMG_alt": fa["mean"], "FMG_alt_holm_p": fa.holm_p,
            "FMG_alt_seeds_pos": int(fa.seeds_pos), "sign_agree": bool(np.sign(fm["mean"]) == np.sign(fa["mean"])),
            "sig_main": bool(fm.holm_p < 0.05), "sig_alt": bool(fa.holm_p < 0.05),
            "replay_MAE_alt": ea.mae_replay, "oracle_MAE_alt": ea.mae_oracle,
            "best_baseline_alt": best, "best_baseline_MAE_alt": ea[f"mae_{best}"],
            "replay_minus_best_alt": ea[f"diff_{best}"], "holm_p_replay_vs_best_alt": ea[f"holm_{best}"],
            "replay_MAE_main": em.mae_replay, "best_baseline_main": bestm, "best_baseline_MAE_main": em[f"mae_{bestm}"],
            "holm_p_replay_vs_best_main": em[f"holm_{bestm}"],
            "FMG_main_6models": sp1.loc[(ds, mech), "mean"], "FMG_main_6models_holm_p": sp1.loc[(ds, mech), "corrected Holm p"],
        })
pd.DataFrame(out).to_csv(OUT / "table_S3_altgroup.csv", index=False, float_format="%.4g")
E.to_csv(OUT / "estimator_long.csv", index=False, float_format="%.5g")
L.to_csv(OUT / "audit_long.csv", index=False, float_format="%.5g")
pd.DataFrame(alarm).to_csv(OUT / "alarm.csv", index=False, float_format="%.3f")
pd.DataFrame(sizes).to_csv(OUT / "group_sizes.csv", index=False)
print("done")
