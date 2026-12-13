"""Supplementary Material: corrected tests (Nadeau-Bengio, ratio 0.2/0.6, J = 10 seeds) + Holm for the
development blocks (P2b MNAR-aware replay, P2c COMPAS stress, P2d guards) and held-out guard behaviour (P2e-g).
Read-only on results/full; writes out/S*.csv."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from fmg.stats import holm
F = ROOT / "results" / "full"; OUT = Path(__file__).resolve().parent / "out"; RATIO = 0.2 / 0.6


def nb(d):
    d = np.asarray(d, float); J = len(d); se = np.sqrt((1 / J + RATIO) * d.var(ddof=1))
    if se == 0: return np.nan, np.nan
    t = d.mean() / se; return t, float(2 * st.t.sf(abs(t), J - 1))


def load(pat):
    out = []
    for f in sorted(glob.glob(str(F / pat))):
        d = pd.read_csv(f); p = Path(f).stem.split("__"); d["model"], d["seed"] = p[1], int(p[2][4:]); out.append(d)
    return pd.concat(out, ignore_index=True)


def comp(x, a, b, truth="dR_g0"):
    # MAE on unit-level means (draws averaged within model x rate x seed), as analysis/soic_revision/stats_pack (P2, held-out)
    x = x.groupby(["model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    ea, eb = (x[a] - x[truth]).abs(), (x[b] - x[truth]).abs()
    s = (ea - eb).groupby(x.seed).mean(); t, p = nb(s)
    return ea.mean(), eb.mean(), s.mean(), p, int((s < 0).sum())


# ---- S2: P2b gated replay-MNAR vs plain replay (development; 6 models, seeds 0-9)
R = []
for ds in ("COMPAS", "German", "Taiwan"):
    x = load(f"estimator_mnar/{ds}/*.csv"); x = x[x.side == "test"]; rows = []
    for mech in ("MCAR", "MAR", "BLOCK", "MNAR"):
        y = x[x.mechanism == mech]
        mp, mg, d, p, k = comp(y, "mnar_dR_g0", "est_dR_g0")
        _, ma, d2, p2, k2 = comp(y, "mnar_dR_g0", "ATC_dR_g0")
        rows.append({"dataset": ds, "mechanism": mech, "true_dR_g0": y.dR_g0.mean(), "MAE plain": mg, "MAE gated": mp, "gated - plain": d, "p": p,
                     "seeds gated better": k, "MAE ATC": ma, "gated - ATC": d2, "p_ATC": p2, "detector fire rate": y.det_fired.mean(),
                     "fire rate at 0.1": y[y.rate == 0.1].det_fired.mean(), "true alerts": (y.dR_g0 >= .05).mean(),
                     "alert recall plain": ((y.est_dR_g0 >= .05) & (y.dR_g0 >= .05)).sum() / max(1, (y.dR_g0 >= .05).sum()),
                     "alert recall gated": ((y.mnar_dR_g0 >= .05) & (y.dR_g0 >= .05)).sum() / max(1, (y.dR_g0 >= .05).sum())})
    hp = holm([r["p"] if not np.isnan(r["p"]) else 1 for r in rows] + [r["p_ATC"] for r in rows])
    for i, r in enumerate(rows): r["holm_p"], r["holm_p_ATC"] = hp[i], hp[i + 4]
    R += rows
pd.DataFrame(R).to_csv(OUT / "S2_p2b_dev.csv", index=False, float_format="%.4g"); print(pd.DataFrame(R).round(4).to_string())

# ---- S3: P2c COMPAS stress (6 models, seeds 0-9)
x = load("stress/COMPAS/*.csv"); x = x[x.side == "test"]; R = []
for sc in ("censor", "ushape", "latent", "covshift"):
    y = x[x.scenario == sc]
    r = {"scenario": sc, "true_dR_g0": y.dR_g0.mean(), "detector fire rate": y.det_fired.mean()}
    u = y.groupby(["model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    for k in ("est", "mnar", "AC", "ATC", "DoC"): r[f"MAE {k}"] = (u[f"{k}_dR_g0"] - u.dR_g0).abs().mean()
    r["bias plain"] = (y.est_dR_g0 - y.dR_g0).mean()
    for a, b, lab in (("mnar_dR_g0", "est_dR_g0", "mnar-plain"), ("DoC_dR_g0", "mnar_dR_g0", "DoC-mnar"), ("AC_dR_g0", "est_dR_g0", "AC-plain"),
                      ("ATC_dR_g0", "est_dR_g0", "ATC-plain"), ("DoC_dR_g0", "est_dR_g0", "DoC-plain")):
        _, _, d, p, k = comp(y, a, b); r[f"{lab} diff"], r[f"{lab} p"], r[f"{lab} seeds neg"] = d, p, k
    R.append(r)
S3 = pd.DataFrame(R)
for lab in ("mnar-plain", "DoC-mnar", "AC-plain", "ATC-plain", "DoC-plain"):
    pass
cols = [c for c in S3 if c.endswith(" p")]
allp = S3[cols].to_numpy().ravel(); ok = ~np.isnan(allp); h = np.full(allp.shape, np.nan); h[ok] = holm(allp[ok])
H = h.reshape(S3[cols].shape)
for j, c in enumerate(cols): S3[c.replace(" p", " holm_p")] = H[:, j]
S3.to_csv(OUT / "S3_p2c_stress.csv", index=False, float_format="%.4g"); print(S3.round(4).T.to_string())

# ---- S4: guards. P2d COMPAS (development) G1 fire rates; held-out flag rates, false flags, fallback vs flag-only
g = load("guard/COMPAS/*.csv")
S4d = g.groupby("scenario").agg(G1_fire=("g1_fired", "mean"), G2_fire=("g2_fired", "mean"), detector=("det_fired", "mean")).reset_index()
S4d.to_csv(OUT / "S4_p2d_guards.csv", index=False, float_format="%.3f"); print(S4d.round(3).to_string())
H = pd.concat([load(f"heldout/{d}/*.csv").assign(dataset=d) for d in ("German", "Taiwan", "Adult")]
              + [load("heldout2/ACSIncome-3S/*.csv").assign(dataset="ACSIncome-3S")], ignore_index=True)
fl = H.groupby(["dataset", "scenario"]).agg(flag_rate=("flagged", "mean"), detector=("detector", "mean")).reset_index()
fl.to_csv(OUT / "S4_heldout_flags.csv", index=False, float_format="%.3f")
nos = H[H.scenario.isin(["MCAR", "MAR", "BLOCK"])]
ff = nos.groupby(["dataset", "seed"]).flagged.mean().groupby("dataset").agg(overall="mean", seeds_zero=lambda v: int((v == 0).sum()), worst="max")
ff["detector overall"] = nos.groupby("dataset").detector.mean()
ff.reset_index().to_csv(OUT / "S4_false_flags.csv", index=False, float_format="%.3f"); print(ff.round(3).to_string())
R = []
for ds in ("German", "Taiwan", "Adult", "ACSIncome-3S"):
    for sc in ("covshift", "covshift_mnar"):
        y = H[(H.dataset == ds) & (H.scenario == sc)]
        a, b, d, p, k = comp(y, "final_dR_g0", "guarded_dR_g0")
        R.append({"dataset": ds, "scenario": sc, "flag rate": y.flagged.mean(), "MAE v1 (fallback)": a, "MAE flag-only": b, "v1 - flag-only": d, "p": p, "seeds v1 better": k})
S4f = pd.DataFrame(R); ok = S4f.p.notna(); S4f.loc[ok, "holm_p"] = holm(S4f.loc[ok, "p"].to_numpy())
S4f.to_csv(OUT / "S4_fallback.csv", index=False, float_format="%.4g"); print(S4f.round(4).to_string())
# post-hoc interval [min(replay, ATC), max(replay, ATC)] on flagged batches
R = []
for ds in ("German", "Taiwan", "Adult", "ACSIncome-3S"):
    y = H[(H.dataset == ds) & (H.flagged == 1)]
    lo, hi = np.minimum(y.replay_dR_g0, y.ATC_dR_g0), np.maximum(y.replay_dR_g0, y.ATC_dR_g0); cov = (y.dR_g0 >= lo) & (y.dR_g0 <= hi)
    R.append({"dataset": ds, "flagged batches": len(y), "coverage": cov.mean(), "median width": (hi - lo).median(),
              "coverage pure covshift": cov[y.scenario == "covshift"].mean()})
pd.DataFrame(R).to_csv(OUT / "S4_interval.csv", index=False, float_format="%.3f"); print(pd.DataFrame(R).round(3).to_string())

# ---- S3b: hidden driver ('latent') on held-out data: plain replay vs ATC and DoC (AC not run there); Holm within dataset (2)
R = []
for ds in ("German", "Taiwan", "Adult", "ACSIncome-3S"):
    y = H[(H.dataset == ds) & (H.scenario == "latent")]; rows = []
    for b in ("ATC", "DoC"):
        a, bb, d, p, k = comp(y, "replay_dR_g0", f"{b}_dR_g0")
        rows.append({"dataset": ds, "true_dR_g0": y.dR_g0.mean(), "replay bias": (y.replay_dR_g0 - y.dR_g0).mean(), "MAE replay": a,
                     "baseline": b, "MAE baseline": bb, "replay - baseline": d, "p": p, "seeds replay better": k})
    for r, h in zip(rows, holm([r["p"] for r in rows])): r["holm_p"] = h
    R += rows
pd.DataFrame(R).to_csv(OUT / "S3_latent_heldout.csv", index=False, float_format="%.4g"); print(pd.DataFrame(R).round(4).to_string())
