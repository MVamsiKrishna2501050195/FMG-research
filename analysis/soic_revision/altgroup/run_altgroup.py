"""Alternative-group sensitivity run: LightGBM + logistic regression.

Re-runs the frozen P1 audit (units.run_audit) and P2 estimator (units.run_estimator) with a
second group definition per dataset. No frozen file is modified. Two monkeypatches only:
  1. units.data.load_cached -> the cached Dataset with g replaced by the alternative group
     (g = 0 marks the tracked group g0) and the defining attribute dropped from X and from
     `categorical` (as the main design drops the main sensitive attribute); renamed "<name>-altgroup".
  2. units.FULL -> analysis/soic_revision/altgroup/results, so the block-column cache is separate from the main grid.
Split, masking (MCAR/MAR/MNAR/BLOCK), rates (0.1-0.4), 5 draws, seeds 0-9, models and estimators
are the frozen code. Groups and the German skip are documented in summary_groups.md.

Crash safety: one CSV per unit, written atomically (tmp + rename); finished units are skipped.
A unit being computed holds results/_locks/<unit> containing the worker PID; locks whose PID is
no longer alive are reclaimed. LGB units from the earlier attempt (run_altgroup_v0_lgb_xgb.py,
identical group code) are reused as-is; its XGB units are not used.

Usage: python run_altgroup.py [--train-cap N] [--datasets A,B] [--models LGB,LR] [--list]
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from fmg import data, units

OUT = Path(__file__).resolve().parent / "results"
LOCKS = OUT / "_locks"

# dataset -> (column, g0 values, description). German skipped (foreign_worker == "no": 33 positives
# in 1,000 rows, 6-7 per test split; no other non-age demographic attribute).
ALT = {
    "COMPAS": ("sex", {"Male"}, "sex; g0 = male"),
    "Adult": ("race", {"Amer-Indian-Eskimo", "Asian-Pac-Islander", "Black", "Other"}, "race; g0 = non-White"),
    "Taiwan": ("marriage", {"1"}, "marital status; g0 = married (code 1)"),
    "ACSIncome-3S": ("RAC1P", {"2"}, "RAC1P; g0 = Black alone (code 2)"),
}
MODELS = ("LGB", "LR")
SEEDS = range(10)
EXPS = ("audit", "estimator")

_orig_load = data.load_cached


def load_alt(name):
    base = name.replace("-altgroup", "")
    ds = _orig_load(base)
    col, g0vals, _ = ALT[base]
    ds.g = np.where(ds.X[col].astype(str).isin(g0vals), 0, 1).astype(ds.g.dtype)
    ds.X = ds.X.drop(columns=[col])
    ds.categorical = [c for c in ds.categorical if c != col]
    ds.name = base + "-altgroup"
    return ds


units.data.load_cached = load_alt
units.FULL = OUT


def unit_list(dsets=tuple(ALT), models=MODELS):
    # cheap datasets first so a partial run still covers most cells
    return [(e, d, m, s) for d in dsets for m in models for s in SEEDS for e in EXPS]


def out_path(exp, d, m, s):
    return OUT / exp / d / f"typeaware__{m}__seed{s}.csv"


def _alive(pid):
    try:
        os.kill(pid, 0); return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def take_lock(name):
    LOCKS.mkdir(parents=True, exist_ok=True)
    lk = LOCKS / name
    for _ in range(2):
        try:
            lk.mkdir()
            (lk / "pid").write_text(str(os.getpid()))
            return lk
        except FileExistsError:
            try:
                pid = int((lk / "pid").read_text())
            except (FileNotFoundError, ValueError):
                pid = -1  # lock from the earlier scheme (no pid) or torn write
            if pid > 0 and _alive(pid):
                return None
            for f in lk.iterdir(): f.unlink()
            lk.rmdir()  # stale: reclaim and retry once
    return None


def main(dsets, models, cap):
    if cap:
        units.TRAIN_CAP = cap
    todo = [u for u in unit_list(dsets, models) if not out_path(*u).exists()]
    print(f"[{time.strftime('%H:%M:%S')}] pid {os.getpid()}: {len(todo)} units to run "
          f"(models {','.join(models)}, train cap {cap})", flush=True)
    for exp, d, m, s in todo:
        f = out_path(exp, d, m, s)
        if f.exists():
            continue
        lk = take_lock(f"{exp}__{d}__{m}__{s}")
        if lk is None:
            continue
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            fn = units.run_audit if exp == "audit" else units.run_estimator
            df = fn(d + "-altgroup", "typeaware", m, s)
            sec = time.time() - t0
            df.insert(0, "seed", s); df.insert(1, "model", m); df.insert(2, "arm", "typeaware")
            df.insert(3, "dataset", d); df.insert(4, "experiment", exp)
            df["unit_seconds"] = sec; df["train_cap"] = cap or ""
            tmp = f.with_suffix(".tmp"); df.to_csv(tmp, index=False); tmp.rename(f)
            print(f"[{time.strftime('%H:%M:%S')}] done {exp} {d} {m} seed{s} {sec:.1f}s", flush=True)
        except Exception as e:  # log and continue; the unit stays missing and is retried on rerun
            print(f"[{time.strftime('%H:%M:%S')}] FAILED {exp} {d} {m} seed{s}: {e!r}", flush=True)
        finally:
            for x in lk.iterdir(): x.unlink()
            lk.rmdir()
    left = [u for u in unit_list(dsets, models) if not out_path(*u).exists()]
    print(f"[{time.strftime('%H:%M:%S')}] finished; {len(left)} units missing", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cap", type=int, default=None)
    ap.add_argument("--datasets", default=",".join(ALT))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--list", action="store_true", help="print done/total and exit")
    a = ap.parse_args()
    dsets, models = tuple(a.datasets.split(",")), tuple(a.models.split(","))
    if a.list:
        for d in dsets:
            for m in models:
                n = sum(out_path(e, d, m, s).exists() for e in EXPS for s in SEEDS)
                print(f"{d:13s} {m:4s} {n:2d}/20")
        u = unit_list(dsets, models); print(f"total {sum(out_path(*x).exists() for x in u)}/{len(u)}")
    else:
        main(dsets, models, a.train_cap)
