"""(a) native_nan arm vs simple, per model x dataset (P3 recovery CSVs). Read-only on results/."""
import glob, os
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "out")
K = ["model", "seed", "mechanism", "rate"]
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results/full/recovery/*/typeaware__*__seed*.csv"))):
    d = pd.read_csv(f, usecols=["seed", "model", "dataset", "mechanism", "rate", "method", "dA", "dR_g0", "dR_g1", "dFPR_g0", "FMG"])
    d = d[d.method.isin(["simple", "native_nan"])]
    if (d.method == "native_nan").any():
        rows.append(d)
D = pd.concat(rows)
s = D[D.method == "simple"].set_index(["dataset"] + K)
n = D[D.method == "native_nan"].set_index(["dataset"] + K)
s = s.loc[n.index]
P = pd.DataFrame({
    "FMG_native": n.FMG, "FMG_simple": s.FMG,
    "dFMG": n.FMG - s.FMG,
    # metrics.contrast: dR = clean - masked (clean = typeaware base model, same for both arms)
    # => masked-recall difference native - simple = -(dR_nat - dR_simple); positive = native has higher recall
    "d_rec_g0": -(n.dR_g0 - s.dR_g0), "d_rec_g1": -(n.dR_g1 - s.dR_g1),
    "d_acc": -(n.dA - s.dA),  # masked accuracy native - simple
    "d_fpr_g0": n.dFPR_g0 - s.dFPR_g0,  # masked FPR(g0) native - simple
    "dR_g0_native": n.dR_g0, "dA_native": n.dA,
}).reset_index()
S = P.groupby(["model", "dataset", "seed"]).mean(numeric_only=True).drop(columns="rate").reset_index()
g = S.groupby(["model", "dataset"])
T = g.mean(numeric_only=True).drop(columns="seed")
T["n_seeds"] = g.size()
T["seeds_dFMG_lt0"] = g.dFMG.apply(lambda x: int((x < 0).sum()))
T["seeds_FMGnative_gt0"] = g.FMG_native.apply(lambda x: int((x > 0).sum()))
T["seeds_FMGsimple_gt0"] = g.FMG_simple.apply(lambda x: int((x > 0).sum()))
T["dFMG_sd_seeds"] = g.dFMG.std()
T = T.reset_index()
T.to_csv(os.path.join(OUT, "native_by_model.csv"), index=False, float_format="%.5f")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(T[["model", "dataset", "n_seeds", "FMG_native", "FMG_simple", "dFMG", "d_rec_g0", "d_rec_g1", "d_acc", "seeds_dFMG_lt0", "seeds_FMGnative_gt0"]].round(4).to_string(index=False))
# by mechanism (Adult) for context
M = P.groupby(["model", "dataset", "mechanism", "seed"]).mean(numeric_only=True).groupby(["model", "dataset", "mechanism"])[["FMG_native", "dFMG"]].mean().unstack("mechanism")
print(M.round(4).to_string())
