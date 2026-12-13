"""Check 3: P1/P4 coverage and legacy − type-aware FMG by mechanism x rate x dataset (read-only).
Also summarises stored unit timings (results/full/_timings) for the cost estimates of checks 3 and 5."""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from fmg.stats import nb_ttest
F = ROOT / "results" / "full"; OUT = Path(__file__).resolve().parent / "out"
DS = ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S")


def load(pat):
    out = []
    for f in sorted(glob.glob(str(F / pat))):
        d = pd.read_csv(f); p = Path(f).stem.split("__")
        d["arm"], d["model"], d["seed"] = p[0], p[1], int(p[2].replace("seed", "")); out.append(d)
    return pd.concat(out, ignore_index=True)


cov, rows = [], []
for ds in DS:
    T = load(f"audit/{ds}/typeaware__*.csv"); L = load(f"audit/{ds}/legacy__*.csv")
    for nm, X in (("P1 type-aware", T), ("P4 legacy", L)):
        cov.append({"block": nm, "dataset": ds, "units": X.groupby(["model", "seed"]).ngroups,
                    "models": ",".join(sorted(X.model.unique())), "mechanisms": ",".join(sorted(X.mechanism.unique())),
                    "rates": ",".join(map(str, sorted(X.rate.unique()))), "draws per cell": X.draw.nunique(),
                    "rows": len(X)})
    k = ["model", "seed", "mechanism", "rate", "draw"]
    J = T[k + ["FMG", "dR_g0", "dA", "n_test", "n_train"]].merge(L[k + ["FMG", "dR_g0", "dA"]], on=k, suffixes=("_ta", "_leg"))
    r = J.n_test.iloc[0] / J.n_train.iloc[0]
    for (mech, rate), x in J.groupby(["mechanism", "rate"]):
        s = (x.FMG_leg - x.FMG_ta).groupby(x.seed).mean()
        u = x.groupby(["model", "seed"])[["FMG_ta", "FMG_leg"]].mean()
        t, p = nb_ttest(s, r)
        rows.append({"dataset": ds, "mechanism": mech, "rate": rate, "paired units": len(u), "seeds": len(s),
                     "FMG type-aware": x.FMG_ta.mean(), "FMG legacy": x.FMG_leg.mean(), "diff (legacy − type-aware)": s.mean(),
                     "dR_g0 diff": (x.dR_g0_leg - x.dR_g0_ta).mean(), "dA diff": (x.dA_leg - x.dA_ta).mean(),
                     "units legacy > type-aware": f"{int((u.FMG_leg > u.FMG_ta).sum())}/{len(u)}",
                     "seeds diff > 0": f"{int((s > 0).sum())}/{len(s)}", "corrected NB p": p})
D = pd.DataFrame(rows)
D.to_csv(OUT / "p4_by_mech_rate.csv", index=False, float_format="%.4f")
pd.DataFrame(cov).to_csv(OUT / "p1_p4_coverage.csv", index=False)
print(pd.DataFrame(cov).to_string(index=False))
print(D.pivot_table(index=["dataset", "mechanism"], columns="rate", values="diff (legacy − type-aware)").round(3).to_string())
print("sign of diff per dataset:", D.groupby("dataset")["diff (legacy − type-aware)"].agg(lambda v: f"{(v>0).sum()}/{len(v)} cells >0, min {v.min():+.3f} max {v.max():+.3f}").to_dict())

# timings: seconds and peak RSS per experiment x arm x dataset x model
tm = pd.DataFrame([json.loads(Path(f).read_text()) for f in glob.glob(str(F / "_timings" / "*.json"))])
tm.to_csv(OUT / "timings_flat.csv", index=False)
g = tm.groupby(["exp", "arm", "dataset", "model"]).agg(units=("seconds", "size"), mean_s=("seconds", "mean"), max_s=("seconds", "max"),
                                                        max_rss_mb=("maxrss_mb", "max"), capped=("train_cap", lambda v: int(v.notna().sum())),
                                                        status=("status", lambda v: ",".join(sorted(set(v)))))
g.round(1).reset_index().to_csv(OUT / "timings_summary.csv", index=False)
print(g.loc[["audit", "estimator"]].round(1).to_string())
