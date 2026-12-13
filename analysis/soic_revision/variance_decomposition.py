"""Mask-vs-split variance decomposition of FMG, dR_g0 and dA (type-aware P1 audit units; read-only).

Design per dataset x mechanism: 10 seeds (splits) x 5 mask draws, for each model x rate.
One-way random-effects ANOVA with seed as group and draws within seed:
  MSB, MSW -> sigma2_mask = MSW, sigma2_split = max(0, (MSB - MSW) / K), K = 5 draws.
Two levels are reported:
  unit level  - per model x rate cell (the level of a single audit unit), variance components averaged over the 24 cells;
  seed level  - y[seed, draw] = mean over the 6 models x 4 rates sharing that draw index (the value entering the
                corrected t-test after averaging over draws), then the same ANOVA.
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
DS = ("Adult", "ACSIncome-3S", "COMPAS", "German", "Taiwan"); MECH = ("MCAR", "MAR", "BLOCK", "MNAR"); MET = ("FMG", "dR_g0", "dA")
K = 5

def load(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)

def anova(y):
    """y: array seeds x draws -> (sigma2_split, sigma2_mask)."""
    y = np.asarray(y, float); J, k = y.shape
    gm = y.mean(1); msb = k * gm.var(ddof=1); msw = ((y - gm[:, None]) ** 2).sum() / (J * (k - 1))
    return max(0.0, (msb - msw) / k), msw

A = load(str(ROOT / "results/full/audit/*/typeaware__*.csv"))
A5 = load(str(ROOT / "analysis/soic_revision/rate005/audit/*/typeaware__*.csv"))
# masks are shared across models for the same seed x mechanism x rate x draw?
chk = A.groupby(["dataset", "seed", "mechanism", "rate", "draw"]).cell_missing_rate.agg(lambda s: s.max() - s.min())
print("max spread of realised missing rate across models for same seed/mech/rate/draw:", chk.max())

rows = []
for src, D, rates in (("main", A, (0.1, 0.2, 0.3, 0.4)), ("rate0.05", A5, (0.05,))):
    for ds in DS:
        for mech in MECH:
            x = D[(D.dataset == ds) & (D.mechanism == mech)]
            for met in MET:
                # unit level: per model x rate
                comps = []
                for (m, r), c in x.groupby(["model", "rate"]):
                    w = c.pivot_table(index="seed", columns="draw", values=met)
                    if w.shape == (10, K): comps.append(anova(w.values))
                sb_u, sw_u = np.mean(comps, axis=0)
                # seed level: mean over models x rates per seed x draw
                w = x.groupby(["seed", "draw"])[met].mean().unstack()
                sb_s, sw_s = anova(w.values)
                seed_means = w.values.mean(1)
                for level, sb, sw, n in (("unit (model x rate)", sb_u, sw_u, len(comps)), ("seed (pooled models x rates)", sb_s, sw_s, 1)):
                    tot = sb + sw
                    rows.append(dict(source=src, dataset=ds, mechanism=mech, metric=met, level=level, cells=n,
                                     var_split=sb, var_mask=sw, mask_share_pct=100 * sw / tot if tot > 0 else np.nan,
                                     # variance of a seed-level mean with 1 vs 5 masks per split
                                     var_seedmean_5=sb + sw / K, var_seedmean_1=sb + sw,
                                     var_inflation_1_vs_5=(sb + sw) / (sb + sw / K) if sb + sw / K > 0 else np.nan,
                                     mask_share_of_seedmean_var_pct=100 * (sw / K) / (sb + sw / K) if sb + sw / K > 0 else np.nan,
                                     mean=float(x[met].mean()),
                                     seedmean_sd=float(seed_means.std(ddof=1)) if level.startswith("seed") else np.nan))
R = pd.DataFrame(rows)
R.to_csv(OUT / "variance_decomposition.csv", index=False, float_format="%.6g")
print(R[(R.source == "main")].groupby(["level", "metric"]).mask_share_pct.describe().round(1))
print(R[(R.source == "main")].groupby(["level", "metric"]).var_inflation_1_vs_5.describe().round(2))
