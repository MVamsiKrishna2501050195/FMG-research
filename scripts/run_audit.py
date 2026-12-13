"""Main audit: FMG + decomposition, primary (type-aware) and legacy arms, label-free estimator.

Usage: python scripts/run_audit.py --config configs/audit.yaml [--quick]
Writes one checkpoint CSV per dataset x seed into results/audit/.
"""
from __future__ import annotations

import argparse, sys, time, json, platform, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, yaml
from fmg import data, masking, preprocess, models, metrics, protocol
from fmg.estimator import PatternModel


def run_cell(ds, seed, cfg, outdir):
    out = outdir / f"{ds.name}_seed{seed}.csv"
    if out.exists():
        return
    t0 = time.time()
    tr, cal, te = protocol.split(ds, seed)
    X, y, g = ds.X, ds.y, ds.g
    Xtr, Xcal, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[cal].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, ycal, yte = y[tr], y[cal], y[te]
    gcal, gte = g[cal], g[te]
    spec = masking.MaskSpec(Xtr, ds.categorical, ds.driver)
    prim = preprocess.typeaware(ds.numeric, ds.categorical).fit(Xtr)
    leg = preprocess.LegacyArm().fit(Xtr, ds.categorical)
    arms = {"typeaware": prim, "legacy": leg}
    fitted = {}
    for arm in cfg["arms"]:
        A = arms[arm].transform(Xtr)
        for m in cfg["models"]:
            fitted[(arm, m)] = models.build(m, seed).fit(A, ytr)
    pred = lambda arm, m, Xr: fitted[(arm, m)].predict(arms[arm].transform(Xr))
    clean_te = {k: metrics.point(yte, gte, pred(*k, Xte)) for k in fitted}
    clean_cal = {m: metrics.point(ycal, gcal, pred("typeaware", m, Xcal)) for m in cfg["models"]}
    blocks = {}
    if "BLOCK" in cfg["mechanisms"]:
        for m in cfg["models"]:
            blocks[m] = protocol.block_columns(lambda Z: pred("typeaware", m, Z), Xcal, ycal,
                                               ds.driver, cfg["block_k"], seed)
    zcal = spec.driver_z(Xcal)
    rows = []
    for mech in cfg["mechanisms"]:
        for rate in cfg["rates"]:
            for d in range(cfg["draws"]):
                shared = None if mech == "BLOCK" else masking.make_mask(mech, Xte, spec, rate, protocol.mask_rng(seed, mech, rate, d))
                for m in cfg["models"]:
                    M = shared if shared is not None else masking.make_mask(
                        mech, Xte, spec, rate, protocol.mask_rng(seed, mech, rate, d), blocks[m])
                    Xm = masking.apply_mask(Xte, M)
                    est = {}
                    if cfg.get("estimator", True):
                        pm = PatternModel().fit(M, spec.driver_z(Xte), spec.maskable)
                        Mc = pm.sample(zcal, protocol.mask_rng(seed, mech, rate, d, stream=99))
                        e = metrics.contrast(clean_cal[m], metrics.point(ycal, gcal, pred("typeaware", m, masking.apply_mask(Xcal, Mc))))
                        est = {"est_dA": e["dA"], "est_dR_g0": e["dR_g0"], "est_FMG": e["FMG"]}
                    for arm in cfg["arms"]:
                        c = metrics.contrast(clean_te[(arm, m)], metrics.point(yte, gte, pred(arm, m, Xm)))
                        row = {"dataset": ds.name, "seed": seed, "arm": arm, "model": m, "mechanism": mech,
                               "rate": rate, "draw": d, "cell_missing_rate": float(M[:, spec.maskable].mean()),
                               **{f"clean_{k}": v for k, v in clean_te[(arm, m)].items()}, **c}
                        if arm == "typeaware":
                            row.update(est)
                        rows.append(row)
    df = pd.DataFrame(rows)
    df["n_test"], df["n_train"] = len(te), len(tr)
    df["g0_pos_test"] = int(((gte == 0) & (yte == 1)).sum())
    df["seconds"] = time.time() - t0
    df.to_csv(out, index=False, float_format="%.6g")
    print(f"{ds.name} seed={seed} rows={len(df)} {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/audit.yaml"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg.update(cfg.get("quick", {}))
    outdir = ROOT / cfg["outdir"]
    outdir.mkdir(parents=True, exist_ok=True)
    dsets = []
    for name in cfg["datasets"]:
        try:
            dsets.append(data.load(name, max_rows=cfg["max_rows"], **cfg.get("dataset_kwargs", {}).get(name, {})))
        except Exception as e:  # e.g. folktables download failure
            print(f"SKIP {name}: {e!r}", flush=True)
    data.write_provenance(dsets, outdir / "provenance.json")
    (outdir / "environment.json").write_text(json.dumps({
        "python": platform.python_version(), "platform": platform.platform(), "cpus": os.cpu_count(),
        "config": cfg}, indent=2))
    for seed in cfg["seeds"]:
        for ds in dsets:
            run_cell(ds, seed, cfg, outdir)


if __name__ == "__main__":
    main()
