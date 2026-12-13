"""Controlled LightGBM encoding test (T6): Adult, LGB, identical seeds/splits/masks.

Arms: one-hot (type-aware), ordinal (type-aware imputation + ordinal codes),
native categorical (pandas category dtype; train-mode imputation), legacy
(integer codes + min-max, median imputation in scaled space).
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, yaml
from lightgbm import LGBMClassifier
from fmg import data, masking, preprocess, metrics, protocol


class NativeCat:
    """Mode/median imputation fit on train; categoricals as pandas category with train levels."""
    def __init__(self, num, cat):
        self.num, self.cat = list(num), list(cat)

    def fit(self, X):
        self.med = X[self.num].median()
        self.mode = {c: X[c].mode().iloc[0] for c in self.cat}
        self.levels = {c: sorted(X[c].dropna().unique()) for c in self.cat}
        return self

    def transform(self, X):
        Z = X.copy()
        Z[self.num] = Z[self.num].astype(float).fillna(self.med)
        for c in self.cat:
            Z[c] = pd.Categorical(Z[c].fillna(self.mode[c]), categories=self.levels[c])
        return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/lgb_encoding.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    ds = data.load(cfg["dataset"], max_rows=cfg["max_rows"])
    out = ROOT / cfg["out"]; out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in cfg["seeds"]:
        tr, _, te = protocol.split(ds, seed)
        Xtr, Xte = (ds.X.iloc[i].reset_index(drop=True) for i in (tr, te))
        ytr, yte, gte = ds.y[tr], ds.y[te], ds.g[te]
        spec = masking.MaskSpec(Xtr, ds.categorical, ds.driver)
        arms = {"onehot": preprocess.typeaware(ds.numeric, ds.categorical).fit(Xtr),
                "ordinal": preprocess.ordinal_typeaware(ds.numeric, ds.categorical).fit(Xtr),
                "native_categorical": NativeCat(ds.numeric, ds.categorical).fit(Xtr),
                "legacy": preprocess.LegacyArm().fit(Xtr, ds.categorical)}
        fitted = {k: LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=2, verbosity=-1)
                  .fit(p.transform(Xtr), ytr) for k, p in arms.items()}
        pred = lambda k, Xr: fitted[k].predict(arms[k].transform(Xr))
        clean = {k: metrics.point(yte, gte, pred(k, Xte)) for k in arms}
        for mech in cfg["mechanisms"]:
            for rate in cfg["rates"]:
                acc = {k: [] for k in arms}
                for d in range(cfg["draws"]):
                    Xm = masking.apply_mask(Xte, masking.make_mask(mech, Xte, spec, rate,
                                                                   protocol.mask_rng(seed, mech, rate, d)))
                    for k in arms:
                        acc[k].append(metrics.contrast(clean[k], metrics.point(yte, gte, pred(k, Xm))))
                for k, cs in acc.items():
                    rows.append({"dataset": ds.name, "seed": seed, "encoding": k, "mechanism": mech, "rate": rate,
                                 "clean_acc": clean[k]["acc"],
                                 **{m: float(np.mean([c[m] for c in cs])) for m in cs[0]}})
        print(f"lgb-encoding seed={seed}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
