"""Build results_summary.md (T1-T7) and figures from the per-seed CSVs in results/."""
from __future__ import annotations

import argparse, glob, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from fmg import stats

RATIO = 0.2 / 0.6  # n_test / n_train for the Nadeau-Bengio correction
f3 = lambda m, lo, hi: f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def ci(x):
    return f3(*stats.t_ci(x))


def md(df):
    return df.to_markdown(index=False) if len(df) else "_(no rows)_"


def load(pattern):
    fs = sorted(glob.glob(str(ROOT / pattern)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def per_seed(df, keys, cols):
    """Average mask draws (and optionally models) within seed: the seed is the unit."""
    return df.groupby(keys + ["seed"], as_index=False)[cols].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="results/audit/*.csv")
    ap.add_argument("--recovery", default="results/recovery/*.csv")
    ap.add_argument("--lgb", default="results/lgb_encoding/*.csv")
    ap.add_argument("--out", default="results_summary.md")
    a = ap.parse_args()
    figdir = ROOT / "figures"; figdir.mkdir(exist_ok=True)
    A = load(a.audit); R = load(a.recovery); L = load(a.lgb)
    out = ["# fmg-v2 results summary", "",
           "All numbers are produced by `scripts/make_report.py` from the per-seed CSVs in `results/`. "
           "Unit of inference = seed (mask draws averaged within seed). Intervals are 95% t-intervals over seeds "
           "unless stated otherwise. Losses are clean minus masked (positive = worse); FMG = dR(g0) - dA.", ""]
    M = ["dA", "dR_g0", "dR_g1", "dTPR_all", "dFPR_g0", "dEO_gap", "FMG", "prevalence_term",
         "subgroup_excess", "between_group"]

    # ---------------- T1 clean performance ----------------
    if len(A):
        out.append(f"Audit: {A.dataset.nunique()} datasets, seeds {sorted(int(v) for v in A.seed.unique())}, "
                   f"models {sorted(A.model.unique())}, mechanisms {sorted(A.mechanism.unique())}, "
                   f"rates {sorted(float(v) for v in A.rate.unique())}, draws/seed {A.draw.nunique()}.\n")
        c = A[(A.draw == 0) & (A.mechanism == A.mechanism.iloc[0]) & (A.rate == A.rate.iloc[0])]
        rows = []
        for (arm, d, m), x in c.groupby(["arm", "dataset", "model"]):
            if arm != "typeaware":
                continue
            rows.append({"dataset": d, "model": m, "n_test": int(x.n_test.iloc[0]),
                         "g0 positives (test)": int(x.g0_pos_test.mean()),
                         "accuracy": ci(x.clean_acc), "recall g0": ci(x.clean_rec_g0),
                         "recall g1": ci(x.clean_rec_g1)})
        out += ["## T1. Clean test performance (primary type-aware arm, t = 0.5)", "", md(pd.DataFrame(rows)), ""]
        leg = c[c.arm == "legacy"].groupby("dataset").clean_acc.mean()
        ta = c[c.arm == "typeaware"].groupby("dataset").clean_acc.mean()
        out += ["Mean clean accuracy over models, type-aware vs legacy: " +
                "; ".join(f"{d}: {ta[d]:.3f} vs {leg.get(d, np.nan):.3f}" for d in ta.index), ""]

        # ---------------- T2 FMG + decomposition ----------------
        P = A[A.arm == "typeaware"]
        S = per_seed(P, ["dataset", "mechanism", "rate"], M)  # averaged over models and draws
        SM = per_seed(P, ["dataset", "model", "mechanism", "rate"], ["FMG", "dA", "dR_g0"])
        rows, pooled = [], []
        for (mech, rate), x in S.groupby(["mechanism", "rate"]):
            b = stats.hier_bootstrap(x, "FMG")
            # MixedLM on model-level rows so the seed-within-dataset component is identifiable
            est, lo, hi, p = stats.mixedlm_intercept(SM[(SM.mechanism == mech) & (SM.rate == rate)], "FMG")
            pooled.append({"mechanism": mech, "rate": rate, "dA": x.dA.mean(), "dR_g0": x.dR_g0.mean(),
                           "FMG (hier. bootstrap)": f3(*b), "FMG MixedLM": f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                           "p": p, "prevalence term": x.prevalence_term.mean(),
                           "subgroup excess": x.subgroup_excess.mean(), "between-group": x.between_group.mean()})
        pooled = pd.DataFrame(pooled); pooled["p_Holm"] = stats.holm(pooled.p)
        for (d, mech, rate), x in S.groupby(["dataset", "mechanism", "rate"]):
            rows.append({"dataset": d, "mechanism": mech, "rate": rate, "dA": ci(x.dA), "dR(g0)": ci(x.dR_g0),
                         "FMG": ci(x.FMG), "prev. term": f"{x.prevalence_term.mean():+.3f}",
                         "subgroup excess": f"{x.subgroup_excess.mean():+.3f}",
                         "between-group": f"{x.between_group.mean():+.3f}", "dEO gap": f"{x.dEO_gap.mean():+.3f}"})
        out += ["## T2. FMG and decomposition (type-aware arm; averaged over models within seed)", "",
                "Pooled over datasets. Hierarchical bootstrap resamples datasets then seeds (B = 2000). "
                "MixedLM (rows = dataset x seed x model): FMG ~ 1 + (1 | dataset) + (1 | seed:dataset). Holm family = all mechanism x rate cells in this table.", "",
                md(pooled.round(4)), "", "Per dataset (FMG = prevalence term + subgroup excess, exactly):", "",
                md(pd.DataFrame(rows)), ""]
        # per model pooled
        pm = SM.groupby(["model", "mechanism", "rate"]).FMG.mean().unstack(["mechanism", "rate"]).round(3)
        pm.columns = [f"{m}@{r}" for m, r in pm.columns]
        out += ["Mean FMG by model (pooled across datasets and seeds, type-aware):", "", pm.reset_index().to_markdown(index=False), ""]

        # ---------------- T3 preprocessing confound ----------------
        if A.arm.nunique() > 1:
            S2 = per_seed(A, ["dataset", "arm", "mechanism", "rate"], ["FMG", "dA", "dR_g0"])
            W = S2.pivot_table(index=["dataset", "mechanism", "rate", "seed"], columns="arm", values="FMG").reset_index()
            W["diff"] = W.legacy - W.typeaware
            rows = []
            for (d, mech, rate), x in W.groupby(["dataset", "mechanism", "rate"]):
                t, p = stats.nb_ttest(x["diff"], RATIO)
                rows.append({"dataset": d, "mechanism": mech, "rate": rate, "FMG legacy": f"{x.legacy.mean():+.3f}",
                             "FMG type-aware": f"{x.typeaware.mean():+.3f}", "legacy - type-aware": ci(x["diff"]),
                             "d_z": round(stats.cohens_dz(x["diff"]), 2), "NB t": round(t, 2), "p": p})
            T3 = pd.DataFrame(rows); T3["p_Holm"] = stats.holm(T3.p)
            pooled3 = []
            for (mech, rate), x in W.groupby(["mechanism", "rate"]):
                pooled3.append({"mechanism": mech, "rate": rate, "FMG legacy": x.legacy.mean(),
                                "FMG type-aware": x.typeaware.mean(),
                                "diff (hier. bootstrap)": f3(*stats.hier_bootstrap(x, "diff"))})
            out += ["## T3. Preprocessing confound: legacy (integer + min-max + scaled-median) vs type-aware", "",
                    "Same models, seeds, splits and masks. Paired per-seed difference in FMG (averaged over models); "
                    "Nadeau-Bengio corrected t (n_test/n_train = 1/3); Holm family = all dataset x mechanism x rate rows.", "",
                    md(pd.DataFrame(pooled3).round(4)), "", md(T3.round(4)), ""]

        # ---------------- T5 estimator ----------------
        E = P.dropna(subset=["est_dR_g0"]).groupby(["dataset", "model", "mechanism", "rate", "seed"], as_index=False)[
            ["dA", "dR_g0", "FMG", "est_dA", "est_dR_g0", "est_FMG"]].mean()
        if len(E):
            rows = []
            for mech, x in list(E.groupby("mechanism")) + [("ALL", E)]:
                truth = x.dR_g0 >= 0.05
                r = {"mechanism": mech, "cells": len(x), "MAE dR(g0)": (x.est_dR_g0 - x.dR_g0).abs().mean(),
                     "Spearman dR(g0)": spearmanr(x.est_dR_g0, x.dR_g0)[0],
                     "MAE FMG": (x.est_FMG - x.FMG).abs().mean(), "Spearman FMG": spearmanr(x.est_FMG, x.FMG)[0],
                     "base rate dR>=0.05": truth.mean()}
                for name, al in [("est dA>=0.05", x.est_dA >= 0.05), ("est dR(g0)>=0.05", x.est_dR_g0 >= 0.05),
                                 ("est FMG>=0.02", x.est_FMG >= 0.02), ("oracle dA>=0.05", x.dA >= 0.05)]:
                    tp = (al & truth).sum()
                    r[f"P [{name}]"] = tp / al.sum() if al.sum() else np.nan
                    r[f"R [{name}]"] = tp / truth.sum() if truth.sum() else np.nan
                rows.append(r)
            out += ["## T5. Label-free estimator of dR(g0) and FMG (type-aware arm)", "",
                    "Unit = dataset x model x mechanism x rate x seed (draws averaged). The estimator sees only the masked, "
                    "unlabeled test batch (per-feature missing rates + logistic fit of missingness on the always-observed driver), "
                    "re-simulates that pattern on the labeled calibration split, and reads off dR(g0)/FMG. "
                    "Alert target: true dR(g0) >= 0.05. 'oracle dA' needs test labels and is shown only as the accuracy-monitoring reference.", "",
                    md(pd.DataFrame(rows).round(3)), ""]

        # ---------------- T7 discordance ----------------
        S7 = per_seed(A, ["dataset", "arm", "model", "mechanism", "rate"], ["dA", "dR_g0"])
        rows = []
        for arm, x in S7.groupby("arm"):
            hiR, hiA = x.dR_g0 >= 0.05, x.dA >= 0.05
            rows.append({"arm": arm, "cells": len(x), "dR(g0)>=0.05": hiR.mean(), "dA>=0.05": hiA.mean(),
                         "dR(g0)>=0.05 & dA<0.05 (missed by accuracy)": (hiR & ~hiA).mean(),
                         "dA>=0.05 & dR(g0)<0.05": (~hiR & hiA).mean(),
                         "share of g0 alarms missed by accuracy": (hiR & ~hiA).sum() / max(hiR.sum(), 1)})
        out += ["## T7. Threshold discordance at 0.05", "",
                "Unit = dataset x model x mechanism x rate x seed (draws averaged).", "", md(pd.DataFrame(rows).round(3)), ""]

        # ---------------- figures ----------------
        fig, axes = plt.subplots(1, S.mechanism.nunique(), figsize=(3.2 * S.mechanism.nunique(), 3.4), sharey=True)
        rmax = S.rate.max()
        for ax, (mech, x) in zip(np.atleast_1d(axes), S[S.rate == rmax].groupby("mechanism")):
            g = x.groupby("dataset")[["prevalence_term", "subgroup_excess", "FMG"]].mean()
            i = np.arange(len(g))
            for j, (col, colr) in enumerate([("prevalence_term", "#4C72B0"), ("subgroup_excess", "#DD8452")]):
                v = g[col].to_numpy(); ax.bar(i + (j - .5) * .38, v, .38, color=colr, label=col.replace("_", " "))
            ax.plot(i, g.FMG, "k_", ms=14, mew=2, label="FMG")
            ax.axhline(0, color="grey", lw=.6); ax.set_xticks(i); ax.set_xticklabels(g.index, rotation=40, ha="right", fontsize=7)
            ax.set_title(f"{mech} @ {rmax}", fontsize=9)
        np.atleast_1d(axes)[0].set_ylabel("FMG components"); np.atleast_1d(axes)[0].legend(fontsize=6)
        fig.tight_layout(); [fig.savefig(figdir / f"fig1_decomposition.{e}") for e in ("pdf", "png")]; plt.close(fig)

        S3 = per_seed(A, ["dataset", "arm", "mechanism", "rate"], ["FMG"])
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
        for ax, (arm, x) in zip(axes, S3.groupby("arm")):
            for mech, y in x.groupby("mechanism"):
                st_ = y.groupby("rate").FMG.agg(["mean", "sem"])
                ax.errorbar(st_.index, st_["mean"], yerr=1.96 * st_["sem"], marker="o", capsize=3, label=mech)
            ax.axhline(0, color="grey", lw=.6); ax.set_title(f"{arm} arm", fontsize=9); ax.set_xlabel("missing rate")
        axes[0].set_ylabel("FMG (mean over datasets, seeds)"); axes[0].legend(fontsize=7)
        fig.tight_layout(); [fig.savefig(figdir / f"fig2_fmg_vs_rate.{e}") for e in ("pdf", "png")]; plt.close(fig)

        if len(E):
            fig, axes = plt.subplots(1, E.mechanism.nunique(), figsize=(3 * E.mechanism.nunique(), 3), sharex=True, sharey=True)
            for ax, (mech, x) in zip(np.atleast_1d(axes), E.groupby("mechanism")):
                ax.scatter(x.est_dR_g0, x.dR_g0, s=5, alpha=.4)
                lim = [min(E.est_dR_g0.min(), E.dR_g0.min()), max(E.est_dR_g0.max(), E.dR_g0.max())]
                ax.plot(lim, lim, "k--", lw=.6); ax.set_title(mech, fontsize=9); ax.set_xlabel("estimated dR(g0)")
            np.atleast_1d(axes)[0].set_ylabel("true dR(g0)")
            fig.tight_layout(); [fig.savefig(figdir / f"fig4_estimator.{e}") for e in ("pdf", "png")]; plt.close(fig)

    # ---------------- T4 recovery / FARS ----------------
    if len(R):
        cols = ["dA", "dR_g0", "FMG", "between_group"]
        Rs = R.groupby(["dataset", "method", "mechanism", "rate", "seed"], as_index=False)[cols].mean()  # avg over models
        out += [f"## T4. Recovery and FARS (models {sorted(R.model.unique())}, rates {sorted(float(v) for v in R.rate.unique())}, "
                f"seeds {sorted(int(v) for v in R.seed.unique())}, {R.dataset.nunique()} datasets)", "",
                "Losses relative to the clean default model (type-aware + simple imputation, t = 0.5). Selection and thresholds "
                "use only the labeled calibration split under simulated masking with the same mechanism and rate; test labels are used "
                "only for this evaluation. thr_c uses the sensitive attribute at inference (upper reference only).", ""]
        tab = Rs.groupby(["method", "mechanism"])[["dA", "dR_g0"]].mean().unstack("mechanism").round(3)
        tab.columns = [f"{m} {mech}" for m, mech in tab.columns]
        allm = Rs.groupby(["method", "dataset", "seed"], as_index=False)[cols].mean()
        bs = {m: stats.hier_bootstrap(x, "dR_g0") for m, x in allm.groupby("method")}
        ba = {m: stats.hier_bootstrap(x, "dA") for m, x in allm.groupby("method")}
        tab["dA all (boot CI)"] = [f3(*ba[m]) for m in tab.index]
        tab["dR(g0) all (boot CI)"] = [f3(*bs[m]) for m in tab.index]
        out += [md(tab.reset_index()), ""]
        # FARS vs comparators: paired per dataset-seed difference (averaged over models, mechanisms)
        comps = [m for m in allm.method.unique() if m != "FARS_eps0.01"]
        Wd = allm.pivot_table(index=["dataset", "seed"], columns="method", values="dR_g0")
        Wa = allm.pivot_table(index=["dataset", "seed"], columns="method", values="dA")
        Rm = R.groupby(["dataset", "model", "method", "seed"], as_index=False)[cols].mean()
        Wm = Rm.pivot_table(index=["dataset", "model", "seed"], columns="method", values="dR_g0")
        rows = []
        for cmp_ in sorted(comps):
            dd = (Wd["FARS_eps0.01"] - Wd[cmp_]).rename("d").reset_index()
            da = (Wa["FARS_eps0.01"] - Wa[cmp_]).rename("d").reset_index()
            dm = (Wm["FARS_eps0.01"] - Wm[cmp_]).rename("d").dropna().reset_index()
            est, lo, hi, p = stats.mixedlm_intercept(dm, "d")
            rows.append({"comparator": cmp_, "d dR(g0) (FARS - comp)": f3(*stats.hier_bootstrap(dd, "d")),
                         "MixedLM p": p, "d_z": round(stats.cohens_dz(dd.d), 2),
                         "d dA (FARS - comp)": f3(*stats.hier_bootstrap(da, "d")),
                         "FARS lower dR(g0) in % dataset-seeds": round(100 * (dd.d < 0).mean(), 1)})
        T4b = pd.DataFrame(rows); T4b["p_Holm"] = stats.holm(T4b["MixedLM p"])
        out += ["FARS (eps = 0.01) vs each comparator. Negative d dR(g0) = FARS protects g0 recall better; "
                "positive d dA = FARS costs accuracy. Holm family = the comparators below.", "", md(T4b.round(4)), "",
                "FARS selections (counts over dataset x model x mechanism x seed):", "",
                md(R[R.method.str.startswith("FARS")].groupby(["method", "selected"]).size().rename("n").reset_index()), ""]
        fig, ax = plt.subplots(figsize=(5.2, 4))
        pts = allm.groupby("method")[["dA", "dR_g0"]].mean()
        for m, r in pts.iterrows():
            ax.scatter(r.dA, r.dR_g0, s=30, marker="*" if m.startswith("FARS") else "o")
            ax.annotate(m, (r.dA, r.dR_g0), fontsize=6)
        ax.set_xlabel("accuracy loss dA"); ax.set_ylabel("g0 recall loss dR(g0)"); ax.axhline(0, color="grey", lw=.6)
        ax.set_title("Recovery methods (pooled)", fontsize=9)
        fig.tight_layout(); [fig.savefig(figdir / f"fig3_recovery_pareto.{e}") for e in ("pdf", "png")]; plt.close(fig)

    # ---------------- T6 LightGBM encoding ----------------
    if len(L):
        rows = []
        for (enc, mech, rate), x in L.groupby(["encoding", "mechanism", "rate"]):
            rows.append({"encoding": enc, "mechanism": mech, "rate": rate, "clean acc": f"{x.clean_acc.mean():.3f}",
                         "dA": ci(x.dA), "dR(g0)": ci(x.dR_g0), "FMG": ci(x.FMG),
                         "seeds FMG<0": f"{(x.FMG < 0).sum()}/{len(x)}"})
        ps = L[(L.mechanism == "MCAR") & (L.rate == L.rate.min())].pivot(index="seed", columns="encoding", values="FMG").round(3)
        out += ["## T6. Controlled LightGBM encoding test (Adult, LGB, identical seeds/splits/masks)", "",
                md(pd.DataFrame(rows)), "", f"Per-seed FMG, MCAR @ {L.rate.min()}:", "", ps.reset_index().to_markdown(index=False), ""]
    Path(ROOT / a.out).write_text("\n".join(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
