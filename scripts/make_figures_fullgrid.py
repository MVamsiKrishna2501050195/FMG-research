"""Figures 1-4 of make_report.py, redrawn from the full 1,900-unit grid (results/full).

python scripts/make_figures_fullgrid.py      -> figures/fullgrid/fig{1..4}_*_fullgrid.{png,pdf}

Same panels as the pilot figures (scripts/make_report.py), with these inputs:
  fig1  P1 audit, type-aware arm, all 5 datasets x 6 models x seeds 0-9, highest masking rate
  fig2  P1 (type-aware) and P4 (legacy) audit, all datasets x models x seeds
  fig3  P3 recovery, all 5 datasets x 6 models x seeds 0-9
  fig4  P2 estimator (realistic replay, estimator b), all 5 datasets x 6 models x seeds 0-9
Error bars: 95% t-intervals across the 10 seeds (seed = unit of inference; draws, models and,
where pooled, datasets are averaged within seed first). Units trained on the 20,000-row cap
(train_cap column) are included and listed in figures/fullgrid/capped_units.txt.
"""
from __future__ import annotations

import glob, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fmg import stats

FULL = ROOT / "results" / "full"
OUT = ROOT / "figures" / "fullgrid"
DS = ["ACSIncome-3S", "Adult", "COMPAS", "German", "Taiwan"]   # alphabetical, as in the pilot figures
MECHS = ["BLOCK", "MAR", "MCAR", "MNAR"]                        # same order (and colours) as the pilot


def load(exp, arm="*"):
    fs = sorted(glob.glob(str(FULL / exp / "*" / f"{arm}__*__seed*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def ci(x):
    """mean and 95% t-interval half-width across seeds"""
    m, lo, hi = stats.t_ci(x)
    return m, (hi - lo) / 2


def save(fig, name):
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"{name}_fullgrid.{e}", dpi=150)
    plt.close(fig)


def capped(df, label):
    c = df[df.train_cap.notna() & (df.train_cap.astype(str) != "")]
    return [f"{label}: {d} {a} {m} seed {s}" for (d, a, m, s) in
            sorted(c[["dataset", "arm", "model", "seed"]].drop_duplicates().itertuples(index=False))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = load("audit")
    E = load("estimator", "typeaware")
    R = load("recovery", "typeaware")
    cap = capped(A, "audit (fig1, fig2)") + capped(E, "estimator (fig4)") + capped(R, "recovery (fig3)")
    iscap = lambda df: df.train_cap.notna() & (df.train_cap.astype(str) != "")
    (OUT / "capped_units.txt").write_text("\n".join(cap) + "\n")

    # fig1: FMG decomposition at the highest rate, per mechanism; bars = prevalence term and subgroup excess
    P = A[A.arm == "typeaware"]
    rmax = P.rate.max()
    S = P[P.rate == rmax].groupby(["dataset", "mechanism", "seed"], as_index=False)[
        ["prevalence_term", "subgroup_excess", "FMG"]].mean()            # averaged over models and draws
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.6), sharey=True)
    for ax, mech in zip(axes, MECHS):
        x = S[S.mechanism == mech]
        i = np.arange(len(DS))
        for j, (col, colr) in enumerate([("prevalence_term", "#4C72B0"), ("subgroup_excess", "#DD8452")]):
            st_ = [ci(x[x.dataset == d][col]) for d in DS]
            ax.bar(i + (j - .5) * .38, [s[0] for s in st_], .38, yerr=[s[1] for s in st_], capsize=2,
                   color=colr, label=col.replace("_", " "), error_kw={"lw": .8})
        f = [ci(x[x.dataset == d].FMG) for d in DS]
        ax.errorbar(i, [s[0] for s in f], yerr=[s[1] for s in f], fmt="k_", ms=14, mew=2, capsize=0, lw=.8, label="FMG")
        ax.axhline(0, color="grey", lw=.6); ax.set_xticks(i); ax.set_xticklabels(DS, rotation=40, ha="right", fontsize=7)
        ax.set_title(f"{mech} @ {rmax}", fontsize=9)
    axes[0].set_ylabel("FMG components (95% CI over 10 seeds)"); axes[0].legend(fontsize=6)
    save(fig, "fig1_decomposition")

    # fig2: FMG vs masking rate, per arm, one line per mechanism (pooled over datasets and models within seed)
    S2 = A.groupby(["arm", "mechanism", "rate", "seed"], as_index=False).FMG.mean()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    for ax, arm in zip(axes, ["legacy", "typeaware"]):
        for mech in MECHS:
            y = S2[(S2.arm == arm) & (S2.mechanism == mech)]
            st_ = [ci(y[y.rate == r].FMG) for r in sorted(y.rate.unique())]
            ax.errorbar(sorted(y.rate.unique()), [s[0] for s in st_], yerr=[s[1] for s in st_], marker="o", capsize=3, label=mech)
        ax.axhline(0, color="grey", lw=.6); ax.set_title(f"{arm} arm", fontsize=9); ax.set_xlabel("missing rate")
    axes[0].set_ylabel("FMG (mean over 5 datasets, 6 models;\n95% CI over 10 seeds)", fontsize=8); axes[0].legend(fontsize=7)
    save(fig, "fig2_fmg_vs_rate")

    # fig2 supplement: the same per dataset (the pooled mean mixes datasets with opposite FMG signs)
    S2d = A.groupby(["dataset", "arm", "mechanism", "rate", "seed"], as_index=False).FMG.mean()
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.6), sharey=True, sharex=True)
    for r_, arm in enumerate(["legacy", "typeaware"]):
        for c_, d in enumerate(DS):
            ax = axes[r_, c_]
            for mech in MECHS:
                y = S2d[(S2d.dataset == d) & (S2d.arm == arm) & (S2d.mechanism == mech)]
                rs = sorted(y.rate.unique()); st_ = [ci(y[y.rate == r].FMG) for r in rs]
                ax.errorbar(rs, [s[0] for s in st_], yerr=[s[1] for s in st_], marker="o", ms=3, capsize=2, lw=1, label=mech)
            ax.axhline(0, color="grey", lw=.6); ax.set_title(f"{d}, {arm}", fontsize=8)
            if r_ == 1: ax.set_xlabel("missing rate")
        axes[r_, 0].set_ylabel("FMG (95% CI over seeds)", fontsize=8)
    axes[0, 0].legend(fontsize=6)
    save(fig, "fig2s_fmg_vs_rate_by_dataset")

    # fig3: recovery Pareto, pooled over datasets/models/mechanisms/rates within seed
    cols = ["dA", "dR_g0"]
    Rs = R.groupby(["method", "dataset", "seed"], as_index=False)[cols].mean()        # avg over models, mechs, rates
    Rp = Rs.groupby(["method", "seed"], as_index=False)[cols].mean()                 # avg over datasets
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for m, x in Rp.groupby("method"):
        (mx, hx), (my, hy) = ci(x.dA), ci(x.dR_g0)
        ax.errorbar(mx, my, xerr=hx, yerr=hy, fmt="*" if m.startswith("FARS") else "o", ms=7 if m.startswith("FARS") else 5,
                    capsize=2, lw=.7)
        ax.annotate(m, (mx, my), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("accuracy loss dA"); ax.set_ylabel("g0 recall loss dR(g0)"); ax.axhline(0, color="grey", lw=.6)
    ax.set_title("Recovery methods (pooled; 95% CI over 10 seeds)", fontsize=9)
    save(fig, "fig3_recovery_pareto")
    # effect of the capped units: the same pooled points without them
    Rx = R[~iscap(R)].groupby(["method", "dataset", "seed"], as_index=False)[cols].mean() \
        .groupby(["method", "seed"], as_index=False)[cols].mean()
    shift = (Rx.groupby("method")[cols].mean() - Rp.groupby("method")[cols].mean()).abs().max()
    Px = A[(A.arm == "typeaware") & (A.rate == rmax) & ~iscap(A)]
    s1 = (Px.groupby(["dataset", "mechanism"]).FMG.mean() - P[P.rate == rmax].groupby(["dataset", "mechanism"]).FMG.mean()).abs().max()
    with open(OUT / "capped_units.txt", "a") as f:
        f.write(f"\nexcluding capped units moves: fig3 points by at most dA {shift.dA:.4f}, dR(g0) {shift.dR_g0:.4f}; "
                f"fig1 FMG ticks by at most {s1:.4f}\n")

    # fig4: estimated vs true dR(g0) per mechanism (unit = dataset x model x mechanism x rate x seed, draws averaged)
    Eg = E.dropna(subset=["est_dR_g0"]).groupby(["dataset", "model", "mechanism", "rate", "seed"], as_index=False)[
        ["est_dR_g0", "dR_g0"]].mean()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharex=True, sharey=True)
    lim = [min(Eg.est_dR_g0.min(), Eg.dR_g0.min()), max(Eg.est_dR_g0.max(), Eg.dR_g0.max())]
    for ax, mech in zip(axes, MECHS):
        x = Eg[Eg.mechanism == mech]
        for d in DS:
            y = x[x.dataset == d]; ax.scatter(y.est_dR_g0, y.dR_g0, s=4, alpha=.4, label=d)
        ax.plot(lim, lim, "k--", lw=.6); ax.set_title(f"{mech} (MAE {np.mean(np.abs(x.est_dR_g0 - x.dR_g0)):.3f})", fontsize=9)
        ax.set_xlabel("estimated dR(g0)")
    axes[0].set_ylabel("true dR(g0)"); axes[0].legend(fontsize=6, markerscale=3)
    save(fig, "fig4_estimator")
    print(f"wrote figures to {OUT}; capped units included: {len(cap)}")


if __name__ == "__main__":
    main()
