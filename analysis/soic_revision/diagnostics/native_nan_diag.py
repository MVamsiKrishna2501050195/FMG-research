"""(c) Native-NaN routing diagnostic. Adult, seed 0, MCAR rate 0.2, test draw 0 (stream 0).
Reuses the exact P3 native arm (fmg.units.run_recovery: preprocess.native_nan + models.build
fitted on nat.transform(Xtr).astype(float32)); no params are re-specified here."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fmg import masking, models, preprocess
from fmg.units import Ctx, _strat_sub, _f32, F32, RECOVERY_MAX_EVAL

OUT = os.path.join(os.path.dirname(__file__), "out")
DS, SEED, MECH, RATE, DRAW = "Adult", 0, "MCAR", 0.2, 0
c = Ctx(DS, SEED)
num, cat = c.ds.numeric, c.ds.categorical
nat = preprocess.native_nan(num, cat).fit(c.Xtr)                       # units.py run_recovery
it = _strat_sub(c.yte, c.gte, RECOVERY_MAX_EVAL, SEED)
Xte, yte, gte = c.Xte.iloc[it].reset_index(drop=True), c.yte[it], c.gte[it]
M = c.mask(MECH, Xte, RATE, DRAW)                                      # same call as P3 test loop
Xm = masking.apply_mask(Xte, M)
Ztr = _f32(nat.transform(c.Xtr).astype(F32))
Zc, Zn = _f32(nat.transform(Xte)), _f32(nat.transform(Xm))
assert not np.isnan(Ztr).any() and not np.isnan(Zc).any(), "training/clean data contain NaN"
cols = num + cat  # ColumnTransformer output order
stats = {"zero": np.zeros(Ztr.shape[1], F32), "median": np.median(Ztr, 0).astype(F32),
         "min": Ztr.min(0), "max": Ztr.max(0)}
nanm = np.isnan(Zn)
rows_m = nanm.any(1)
single = nanm.sum(1) == 1
print(f"train n={len(Ztr)} NaN in train={int(np.isnan(Ztr).sum())}; test n={len(Zn)}, masked rows={rows_m.sum()}, single-cell rows={single.sum()}")
res, cell, grp, trees = [], [], [], {}
for mdl in ("HGB", "LGB", "XGB"):
    m = models.build(mdl, SEED, n_jobs=2).fit(Ztr, c.ytr)            # == fitm(nat.transform(Xtr).astype(F32), ytr)
    pr = lambda Z: m.predict_proba(Z)[:, 1]
    pn, pc = pr(Zn), pr(Zc)
    subs = {}
    for k, v in stats.items():
        Zs = np.where(nanm, v[None, :], Zn).astype(F32)
        subs[k] = pr(Zs)
    for k in ("neg_inf", "pos_inf"):
        Zs = np.where(nanm, -np.inf if k == "neg_inf" else np.inf, Zn).astype(F32)
        try: subs[k] = pr(Zs)
        except Exception as e: print(mdl, k, "failed", e)
    r = {"model": mdl, "n_masked_rows": int(rows_m.sum())}
    for k, ps in subs.items():
        r[f"eq_exact_{k}"] = float(np.mean(pn[rows_m] == ps[rows_m]))
        r[f"eq_1e-9_{k}"] = float(np.mean(np.abs(pn[rows_m] - ps[rows_m]) < 1e-9))
    r["eq_exact_clean"] = float(np.mean(pn[rows_m] == pc[rows_m]))
    res.append(r)
    for j in np.flatnonzero(nanm[single].any(0)):
        rr = single & nanm[:, j]
        d = {"model": mdl, "column": cols[j], "type": "cat" if cols[j] in cat else "num", "n_rows": int(rr.sum()),
             "train_min": float(stats["min"][j]), "train_median": float(stats["median"][j]), "train_max": float(stats["max"][j])}
        for k, ps in subs.items():
            d[f"eq_1e-9_{k}"] = float(np.mean(np.abs(pn[rr] - ps[rr]) < 1e-9))
        cell.append(d)
    for gv in (0, 1):
        sel = gte == gv
        for lab, s in (("all_rows", sel), ("masked_rows", sel & rows_m)):
            grp.append({"model": mdl, "group": f"g{gv}", "rows": lab, "n": int(s.sum()),
                        "pos_rate_clean": float((pc[s] >= .5).mean()), "pos_rate_nan": float((pn[s] >= .5).mean()),
                        "d_pos_rate_nan_minus_clean": float((pn[s] >= .5).mean() - (pc[s] >= .5).mean()),
                        "d_mean_prob": float(pn[s].mean() - pc[s].mean()),
                        "pos_rate_median_sub": float((subs["median"][s] >= .5).mean())})
    # tree-structure routing for missing values
    if mdl == "LGB":
        dump = m.booster_.dump_model()
        mt, dl = {}, {}
        def walk(n):
            if "split_index" in n:
                mt[n["missing_type"]] = mt.get(n["missing_type"], 0) + 1
                dl[str(n["default_left"])] = dl.get(str(n["default_left"]), 0) + 1
                walk(n["left_child"]); walk(n["right_child"])
        for t in dump["tree_info"]: walk(t["tree_structure"])
        trees[mdl] = {"missing_type": mt, "default_left": dl}
    elif mdl == "XGB":
        df = m.get_booster().trees_to_dataframe(); sp = df[df.Feature != "Leaf"]
        trees[mdl] = {"n_splits": int(len(sp)), "frac_missing_eq_yes(left)": float((sp.Missing == sp.Yes).mean())}
    else:
        frac, tot = 0, 0
        for it_ in m._predictors:
            for p in it_:
                nd = p.nodes[~p.nodes["is_leaf"].astype(bool)]
                tot += len(nd); frac += int(nd["missing_go_to_left"].sum())
                # does missing go to the larger child?
        L = []
        for it_ in m._predictors:
            for p in it_:
                nd = p.nodes
                for i in np.flatnonzero(~nd["is_leaf"].astype(bool)):
                    l, rr_ = nd["left"][i], nd["right"][i]
                    big_left = nd["count"][l] >= nd["count"][rr_]
                    L.append(bool(nd["missing_go_to_left"][i]) == big_left)
        trees[mdl] = {"n_splits": tot, "frac_missing_go_to_left": frac / tot, "frac_missing_to_larger_child": float(np.mean(L))}
    print(mdl, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}))
R = pd.DataFrame(res); C = pd.DataFrame(cell); G = pd.DataFrame(grp)
with open(os.path.join(OUT, "native_nan_diag.csv"), "w") as f:
    f.write("# section=row_equality (masked test rows; fraction where P(y=1|NaN) equals substitution)\n"); R.to_csv(f, index=False, float_format="%.5f")
    f.write("# section=single_cell (rows with exactly one masked cell, by column; |diff|<1e-9)\n"); C.to_csv(f, index=False, float_format="%.5f")
    f.write("# section=group_rates (threshold 0.5; NaN vs clean for the same native model)\n"); G.to_csv(f, index=False, float_format="%.5f")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
txt = [f"Adult seed0 MCAR 0.2 draw0; train rows {len(Ztr)} (NaN cells in training matrix: {int(np.isnan(Ztr).sum())}); "
       f"eval test rows {len(Zn)}, masked rows {int(rows_m.sum())}, single-cell rows {int(single.sum())}",
       "Row equality (masked rows):", R.round(4).T.to_string(), "", "Single-cell by column (|diff|<1e-9):",
       C.drop(columns=[x for x in C.columns if x.startswith("train_")]).round(3).to_string(index=False), "",
       "Group rates:", G.round(4).to_string(index=False), "", "Tree routing:", json.dumps(trees, indent=1)]
open(os.path.join(OUT, "native_nan_diag.txt"), "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
