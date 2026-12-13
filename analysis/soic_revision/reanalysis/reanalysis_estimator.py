"""Review round 2, B5 (hidden-driver 'latent' stress) and B6 (P5 batch size / calibration size).
Read-only on results/full; corrected resampled t-test (n_test/n_train = 0.2/0.6, J = 10 seeds) on seed-level
paired differences of absolute errors; Holm families stated in the output."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from fmg.stats import holm
F = ROOT / "results" / "full"; OUT = Path(__file__).resolve().parent / "out"
RATIO = 0.2 / 0.6


def nb(d):
    d = np.asarray(d, float); J = len(d); se = np.sqrt((1 / J + RATIO) * d.var(ddof=1)); t = d.mean() / se
    return t, float(2 * st.t.sf(abs(t), J - 1))


def load(pat):
    out = []
    for f in sorted(glob.glob(str(F / pat))):
        d = pd.read_csv(f); p = Path(f).stem.split("__"); d["model"], d["seed"] = p[1], int(p[2][4:]); out.append(d)
    return pd.concat(out, ignore_index=True)


# ---- B5: 'latent' scenario = missingness driven by an unobserved label-correlated variable (not a feature,
# so the replay propensity model cannot see it). Held-out units (P2e/P2f/P2g: LR+XGB, seeds 10-19) for German,
# Taiwan, Adult, ACSIncome-3S (replay, ATC, DoC); stress units (P2c: 6 models, seeds 0-9) for COMPAS (replay, AC, ATC, DoC).
R = []
src = [(ds, f"heldout/{ds}/*.csv", "replay_dR_g0", ("ATC", "DoC"), "held-out (LR, XGB; seeds 10-19)") for ds in ("German", "Taiwan", "Adult")]
src += [("ACSIncome-3S", "heldout2/ACSIncome-3S/*.csv", "replay_dR_g0", ("ATC", "DoC"), "held-out (LR, XGB; seeds 10-19)"),
        ("COMPAS", "stress/COMPAS/*.csv", "est_dR_g0", ("AC", "ATC", "DoC"), "stress P2c (6 models; seeds 0-9)")]
for ds, pat, rep, bases, units in src:
    x = load(pat)
    x = x[(x.scenario == "latent") & ((x.side == "test") if "side" in x else True)]
    e = (x[rep] - x.dR_g0).abs(); rows = []
    for b in bases:
        o = (x[f"{b}_dR_g0"] - x.dR_g0).abs()
        s = (e - o).groupby(x.seed).mean(); t, p = nb(s)
        rows.append({"dataset": ds, "units": units, "rows": len(x), "true dR_g0 mean": x.dR_g0.mean(), "replay MAE": e.mean(),
                     "replay bias (est - true)": (x[rep] - x.dR_g0).mean(), "baseline": b, "baseline MAE": o.mean(),
                     "replay - baseline MAE": s.mean(), "corrected t": t, "p": p, "seeds replay better": int((s < 0).sum())})
    for r, h in zip(rows, holm([r["p"] for r in rows])): r["holm_p (within dataset over baselines)"] = h
    R += rows
B5 = pd.DataFrame(R); B5.to_csv(OUT / "B5_latent_stress.csv", index=False, float_format="%.5g"); print(B5.round(4).to_string())

# ---- B6: P5 sensitivity units (6 models x 10 seeds x 5 datasets; cal 25/50/100%, batch 200/500/full; 4 mechanisms
# x rates 0.1-0.4 x 3 draws). The estimator output compared is est_FMG vs FMG (and est_dR_g0 vs dR_g0).
S = []
for ds in ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S"):
    x = load(f"sensitivity/{ds}/typeaware__*.csv"); x["dataset"] = ds
    n = pd.read_csv(F / "audit" / ds / "typeaware__LR__seed0.csv", usecols=["n_test"]).n_test.iloc[0]
    x["full"] = x.batch >= n; S.append(x)
S = pd.concat(S, ignore_index=True)
S["eF"] = (S.est_FMG - S.FMG).abs(); S["eR"] = (S.est_dR_g0 - S.dR_g0).abs()
# reproduce the draft's pooled numbers (all mechanisms, batch comparison pooled over calibration fractions)
orig = S.groupby(["dataset", "full"]).eF.mean().unstack(); print("draft-style FMG MAE (all mechs, all cal fracs):\n", orig.round(4))
SUB = {"MCAR/MAR/BLOCK": S.mechanism != "MNAR", "MNAR": S.mechanism == "MNAR"}
rows = []
for q, lab in (("eF", "FMG"), ("eR", "dR_g0")):
    for sub, msk in SUB.items():
        for comp, a_sel, b_sel, fam in (("batch 200 vs full (cal 100%)", (S.batch == 200) & (S.cal_frac == 1.0), S.full & (S.cal_frac == 1.0), "batch"),
                                        ("cal 25% vs 100% (full batch)", (S.cal_frac == 0.25) & S.full, (S.cal_frac == 1.0) & S.full, "cal")):
            for ds in ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S"):
                if fam == "batch" and ds == "German":
                    continue  # German test split = 200 rows: the 200 batch is the full split
                d = S.dataset == ds
                a = S[msk & d & a_sel].groupby("seed")[q].mean(); b = S[msk & d & b_sel].groupby("seed")[q].mean()
                diff = a - b; t, p = nb(diff)
                rows.append({"target": lab, "mechanisms": sub, "comparison": comp, "dataset": ds, "MAE A": a.mean(), "MAE B": b.mean(),
                             "diff (A - B)": diff.mean(), "corrected t": t, "p": p, "seeds A worse": int((diff > 0).sum()),
                             "family": f"{lab} | {sub} | {fam}: Holm over datasets"})
B6 = pd.DataFrame(rows)
for fam, ix in B6.groupby("family").groups.items():
    B6.loc[ix, "holm_p"] = holm(B6.loc[ix, "p"].to_numpy())
B6.to_csv(OUT / "B6_batch_cal.csv", index=False, float_format="%.5g"); print(B6.drop(columns="family").round(4).to_string())
# signed bias at default settings by mechanism group (explains the FMG vs dR_g0 MAE gap)
dflt = S[S.full & (S.cal_frac == 1.0)].assign(grp=lambda v: np.where(v.mechanism == "MNAR", "MNAR", "MCAR/MAR/BLOCK"),
                                              bF=lambda v: v.est_FMG - v.FMG, bR=lambda v: v.est_dR_g0 - v.dR_g0,
                                              bA=lambda v: v.est_dA - v.dA)
T = dflt.groupby(["dataset", "grp"]).agg(MAE_FMG=("eF", "mean"), MAE_dR_g0=("eR", "mean"), bias_FMG=("bF", "mean"), bias_dR_g0=("bR", "mean"),
                                        bias_dA=("bA", "mean")).reset_index()
T.to_csv(OUT / "B6_default_mae_bias.csv", index=False, float_format="%.4f"); print(T.round(4).to_string())
