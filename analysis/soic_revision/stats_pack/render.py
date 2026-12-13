"""Render the markdown tables of the stats pack from stats_pack_rows.csv (writes out/tables_*.md fragments)."""
import pickle
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(__file__).resolve().parent / "out"
D = pd.read_csv(OUT / "stats_pack_rows.csv"); T = pickle.load(open(OUT / "tables.pkl", "rb"))
DS = ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S")


def f(v, nd=3, sign=True):
    return "—" if pd.isna(v) else (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}").replace("-", "−")


def p(v):
    return "—" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")


def fav(r):
    return "—" if pd.isna(r["J"]) else f"{int(r['seeds in favour'])}/{int(r['J'])}"


def label(r, holm_col, base):
    if not (r[holm_col] < 0.05): return "n.s."
    if r["mean"] > 0: return "raises FMG"
    tags = []
    if r.dfpr0 >= 0.02: tags.append("FPR trade-off")
    if r.dacc <= -0.005: tags.append("accuracy cost")
    if base <= 0: return "FMG ↓ below negative baseline" + ("; " + "; ".join(tags) if tags else "")
    if not tags and r.dfpr0 < 0.01 and r.dacc > -0.005: return "clean gain"
    return "; ".join(tags) or "FMG ↓, small FPR rise (0.01–0.02)"


out = {}
P3 = D[D.item == "1 P3"].copy()
for ds in DS:
    x = P3[P3.dataset == ds]; b = T["base"][ds]
    t = pd.DataFrame({"Method": x.cell, "ΔFMG": x["mean"].map(f), "Δacc": x.dacc.map(f), "Δ g0 FPR": x.dfpr0.map(f),
                      "Δ g0 recall": x.drec0.map(f), "Seeds ΔFMG<0": x.apply(fav, axis=1), "corr. t": x["corrected t"].map(lambda v: f(v, 2)),
                      "corr. p": x["corrected p"].map(p), "corr. Holm p": x["corrected Holm p"].map(p),
                      "old Wilcoxon p": x["old p"].map(p), "old Holm p": x["old Holm p"].map(p),
                      "label (corrected)": x.apply(lambda r: label(r, "corrected Holm p", b), axis=1),
                      "label (old)": x.apply(lambda r: label(r, "old Holm p", b), axis=1)})
    out[f"p3_{ds}"] = f"**{ds}** (baseline FMG of `simple` = {f(b)}; models: {x.models.iloc[0]}; native_nan: HGB/XGB/LGB only)\n\n" + t.to_markdown(index=False)
    P3.loc[x.index, "lab_new"] = t["label (corrected)"].values; P3.loc[x.index, "lab_old"] = t["label (old)"].values
P3[["dataset", "cell", "mean", "dacc", "dfpr0", "corrected Holm p", "old Holm p", "lab_new", "lab_old"]].to_csv(OUT / "p3_labels.csv", index=False)


def generic(item, cols=None, extra=()):
    x = D[D.item == item]
    t = pd.DataFrame({"Dataset": x.dataset, "Cell": x.cell, "Quantity": x.quantity, "Mean": x["mean"].map(f),
                      "Seeds in favour": x.apply(fav, axis=1) + " (" + x["favour means"].fillna("") + ")",
                      "corr. t": x["corrected t"].map(lambda v: f(v, 2)), "corr. p": x["corrected p"].map(p),
                      "corr. Holm p": x["corrected Holm p"].map(p), "corr. 95% CI": [f"[{f(a)}, {f(b)}]" for a, b in zip(x["CI low"], x["CI high"])],
                      "old p": x["old p"].map(p), "old Holm p": x["old Holm p"].map(p)})
    for c, lab in extra: t[lab] = x[c].map(f).values
    return t.to_markdown(index=False)


out["p3_native_acc"] = generic("1g P3 native accuracy")
out["native"] = generic("2 native by model", extra=(("fmg_native", "native FMG level"),))
out["p4"] = generic("3 P4")
out["p6"] = generic("4 P6")
out["p5a"] = generic("5a P5 MNAR bias")
out["p5b"] = generic("5b P5 batch", extra=(("mae200", "MAE 200"), ("maefull", "MAE full")))
out["p5c"] = generic("5c P5 calibration", extra=(("mae25", "MAE 25%"), ("mae100", "MAE 100%")))
out["v2"] = generic("7 P2g v2 vs v1", extra=(("mae_v1", "v1 MAE"), ("mae_v2", "v2 MAE"), ("sign_p", "old sign-test p")))
out["p1"] = generic("8 P1"); out["p1r4"] = generic("8 P1 rate 0.4"); out["p1m"] = generic("8 P1 by model")

# P2: wide per dataset x mechanism
x = D[D.item == "6 P2"].copy(); x["cmp"] = x.quantity.str.replace("MAE replay − ", "")
rows = []
for (ds, mech), y in x.groupby(["dataset", "cell"], sort=False):
    r = {"Dataset": ds, "Mech": mech, "replay MAE": f(y.mae_replay.iloc[0], sign=False)}
    allsig = True
    for c in ("AC", "DoC", "ATC", "oracle"):
        z = y[y.cmp == c].iloc[0]
        r[f"−{c}: diff"] = f(z["mean"]); r[f"−{c}: seeds"] = fav(z); r[f"−{c}: corr p (Holm)"] = f"{p(z['corrected p'])} ({p(z['corrected Holm p'])})"
        r[f"−{c}: old Holm"] = p(z["old Holm p"])
        if c != "oracle": allsig &= bool(z["mean"] < 0 and z["corrected Holm p"] < 0.05)
    r["replay < AC, DoC, ATC all supported?"] = "YES" if allsig else "no"
    rows.append(r)
out["p2"] = pd.DataFrame(rows).to_markdown(index=False)

# held-out: wide per dataset x scenario
x = D[D.item.isin(["7 P2e", "7 P2f", "7 P2g"])].copy(); x["cmp"] = x.quantity.str.replace("MAE v1 − ", "")
rows = []
for (ds, sc), y in x.groupby(["dataset", "cell"], sort=False):
    r = {"Block": y.item.iloc[0][2:], "Dataset": ds, "Scenario": sc, "v1 MAE": f(y.mae_v1.iloc[0], sign=False)}
    for c in ("plain replay", "DoC", "ATC"):
        z = y[y.cmp == c].iloc[0]
        r[f"v1−{c}"] = f(z["mean"]); r[f"seeds v1 better ({c})"] = fav(z); r[f"corr p (Holm) {c}"] = f"{p(z['corrected p'])} ({p(z['corrected Holm p'])})"
        r[f"old Holm {c}"] = p(z["old Holm p"])
    rows.append(r)
out["heldout"] = pd.DataFrame(rows).to_markdown(index=False)
out["adult_rec"] = T["adult_reconcile"].round(4).to_markdown(index=False)
for k_, v in out.items(): (OUT / f"frag_{k_}.md").write_text(v)
print(P3.groupby(["dataset"]).apply(lambda g: g[["cell", "lab_new", "lab_old"]].to_dict("records")).to_string()[:100])
