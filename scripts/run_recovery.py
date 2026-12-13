"""Recovery comparison and FARS (T4).

All candidate fitting uses train; threshold rules and FARS selection use the
calibration split under simulated masking (same mechanism/rate as the test
condition, i.e. the mechanism is assumed known to the operator). Test labels
are only used for final evaluation. Losses are relative to the clean default
model (type-aware + simple imputation, t = 0.5).
"""
from __future__ import annotations

import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, yaml
from fmg import data, masking, preprocess, models, metrics, protocol, recovery


def run_cell(ds, seed, cfg, outdir):
    out = outdir / f"{ds.name}_seed{seed}.csv"
    if out.exists():
        return
    t0 = time.time()
    tr, cal, te = protocol.split(ds, seed)
    X, y, g = ds.X, ds.y, ds.g
    Xtr, Xcal, Xte = (X.iloc[i].reset_index(drop=True) for i in (tr, cal, te))
    ytr, ycal, yte, gcal, gte = y[tr], y[cal], y[te], g[cal], g[te]
    spec = masking.MaskSpec(Xtr, ds.categorical, ds.driver)
    num, cat = ds.numeric, ds.categorical
    prim = preprocess.typeaware(num, cat).fit(Xtr)
    nat = preprocess.native_nan(num, cat).fit(Xtr)
    imps = {k: preprocess.RawImputer(k, num, cat, seed=seed).fit(Xtr) for k in ("knn", "iterative")}
    maskable = spec.maskable
    rows = []
    for rate in cfg["rates"]:
        # train-time MCAR augmentation at the matched rate (clean + masked copy)
        Maug = masking.mask_mcar(Xtr, spec, rate, np.random.RandomState(seed + 7919))
        Xaug_raw = pd.concat([Xtr, masking.apply_mask(Xtr, Maug)], ignore_index=True)
        yaug = np.concatenate([ytr, ytr])
        ind = lambda Xr: Xr.isna().to_numpy()[:, maskable].astype(float)
        # masked frames + their KNN/Iterative imputations, computed once and shared by all models
        frames = {}
        for mech in cfg["mechanisms"]:
            for split_, Xs, nd, stream in (("cal", Xcal, cfg["cal_draws"], 500), ("test", Xte, cfg["test_draws"], 0)):
                for d in range(nd):
                    Xm = masking.apply_mask(Xs, masking.make_mask(mech, Xs, spec, rate,
                                                                  protocol.mask_rng(seed, mech, rate, d, stream=stream)))
                    frames[(mech, split_, d)] = {"raw": Xm, **{k: imp.transform(Xm) for k, imp in imps.items()}}
        lookup = {id(f["raw"]): f for f in frames.values()}
        imputed = lambda Xr, k: lookup[id(Xr)][k] if id(Xr) in lookup else imps[k].transform(Xr)
        for mname in cfg["models"]:
            base = models.build(mname, seed).fit(prim.transform(Xtr), ytr)
            aug = models.build(mname, seed).fit(prim.transform(Xaug_raw), yaug)
            augi = models.build(mname, seed).fit(np.hstack([prim.transform(Xaug_raw), ind(Xaug_raw)]), yaug)
            cands = {
                "simple": lambda Xr: base.predict_proba(prim.transform(Xr))[:, 1],
                "knn": lambda Xr: base.predict_proba(prim.transform(imputed(Xr, "knn")))[:, 1],
                "iterative": lambda Xr: base.predict_proba(prim.transform(imputed(Xr, "iterative")))[:, 1],
                "augment": lambda Xr: aug.predict_proba(prim.transform(Xr))[:, 1],
                "augment_indicator": lambda Xr: augi.predict_proba(np.hstack([prim.transform(Xr), ind(Xr)]))[:, 1],
            }
            if mname in models.NATIVE_NAN:
                natm = models.build(mname, seed).fit(nat.transform(Xtr), ytr)
                cands["native_nan"] = lambda Xr: natm.predict_proba(nat.transform(Xr))[:, 1]
            clean_cal = metrics.point(ycal, gcal, (cands["simple"](Xcal) >= 0.5).astype(int))
            clean_te = metrics.point(yte, gte, (cands["simple"](Xte) >= 0.5).astype(int))
            for mech in cfg["mechanisms"]:
                # ---- calibration (simulated masking, labels of calibration only) ----
                cal_scores = {k: [] for k in cands}
                cal_masks = []
                for d in range(cfg["cal_draws"]):
                    Xm = frames[(mech, "cal", d)]["raw"]
                    for k, f in cands.items():
                        cal_scores[k].append(f(Xm))
                yc = np.tile(ycal, cfg["cal_draws"]); gc = np.tile(gcal, cfg["cal_draws"])
                thr = {}
                calstat = {}
                for k in cands:
                    s = np.concatenate(cal_scores[k])
                    thr[(k, "b")] = recovery.thr_constrained(yc, gc, s, clean_cal["rec_g0"], cfg["thr_eps"])
                    for t_kind, t in (("0.5", 0.5), ("b", thr[(k, "b")])):
                        c = metrics.contrast(clean_cal, metrics.point(yc, gc, (s >= t).astype(int)))
                        calstat[(k, t_kind)] = {"acc": clean_cal["acc"] - c["dA"], "dR_g0": c["dR_g0"]}
                s_simple = np.concatenate(cal_scores["simple"])
                thr_a = recovery.thr_acc_max(yc, gc, s_simple)
                thr_c = recovery.thr_group_g0(yc[gc == 0], gc[gc == 0], s_simple[gc == 0], clean_cal["rec_g0"])
                pipe_cal = {k: calstat[(k, "0.5")] for k in cands}
                pipeT_cal = {f"{k}|{t}": calstat[(k, t)] for k in cands for t in ("0.5", "b")}
                selections = {f"FARS_eps{e}": recovery.fars_select(pipe_cal, e) for e in cfg["fars_eps"]}
                selections["FARS+T_eps0.01"] = recovery.fars_select(pipeT_cal, 0.01)
                selections["accmax_select"] = recovery.acc_select(pipe_cal)
                # ---- test evaluation ----
                acc_rows = {}
                for d in range(cfg["test_draws"]):
                    Xm = frames[(mech, "test", d)]["raw"]
                    sc = {k: f(Xm) for k, f in cands.items()}
                    preds = {k: (v >= 0.5).astype(int) for k, v in sc.items()}
                    preds["thr_a_accmax"] = (sc["simple"] >= thr_a).astype(int)
                    preds["thr_b_constrained"] = (sc["simple"] >= thr[("simple", "b")]).astype(int)
                    preds["thr_c_group_g0"] = np.where(gte == 0, sc["simple"] >= thr_c, sc["simple"] >= 0.5).astype(int)
                    for sel, choice in selections.items():
                        k, t = (choice.split("|") + ["0.5"])[:2]
                        tt = 0.5 if t == "0.5" else thr[(k, "b")]
                        preds[sel] = (sc[k] >= tt).astype(int)
                    for meth, p in preds.items():
                        c = metrics.contrast(clean_te, metrics.point(yte, gte, p))
                        acc_rows.setdefault(meth, []).append(c)
                for meth, cs in acc_rows.items():
                    r = {k: float(np.mean([c[k] for c in cs])) for k in cs[0]}
                    rows.append({"dataset": ds.name, "seed": seed, "model": mname, "mechanism": mech,
                                 "rate": rate, "method": meth, "selected": selections.get(meth, ""),
                                 "thr_a": thr_a, "thr_b": thr[("simple", "b")], "thr_c_g0": thr_c, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, float_format="%.6g")
    print(f"recovery {ds.name} seed={seed} {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/recovery.yaml"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update(cfg.get("quick", {}))
    outdir = ROOT / cfg["outdir"]; outdir.mkdir(parents=True, exist_ok=True)
    dsets = []
    for name in cfg["datasets"]:
        try:
            dsets.append(data.load(name, max_rows=cfg["max_rows"], **cfg.get("dataset_kwargs", {}).get(name, {})))
        except Exception as e:
            print(f"SKIP {name}: {e!r}", flush=True)
    for seed in cfg["seeds"]:
        for ds in dsets:
            run_cell(ds, seed, cfg, outdir)


if __name__ == "__main__":
    main()
