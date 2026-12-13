"""Run ONE work unit in this process and write its CSV atomically (tmp file + rename).

python scripts/run_unit.py --exp audit --dataset Adult --arm typeaware --model LR --seed 0
"""
from __future__ import annotations

import argparse, json, os, resource, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
import warnings; warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    for k in ("exp", "dataset", "arm", "model"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--train-cap", type=int, default=None)
    a = ap.parse_args()
    from fmg import grid, units
    u = grid.Unit("", a.exp, a.dataset, a.arm, a.model, a.seed)
    if u.done and not a.force:
        print(f"skip {u.uid} (exists)"); return
    units.TRAIN_CAP = a.train_cap
    if a.exp == "stress":  # P2c (src/fmg/stress.py imports units, so it is registered lazily here)
        from fmg.stress import run_stress
        units.RUNNERS["stress"] = run_stress
    if a.exp == "heldout":  # P2e (src/fmg/heldout.py)
        from fmg.heldout import run_heldout
        units.RUNNERS["heldout"] = run_heldout
    if a.exp == "heldout2":  # P2g: v1 + v2 on ACSIncome-3S
        from fmg.heldout import run_heldout
        units.RUNNERS["heldout2"] = lambda *x: run_heldout(*x, v2=True)
    if a.exp == "guard":  # P2d (src/fmg/guards.py)
        from fmg.guards import run_guard
        units.RUNNERS["guard"] = run_guard
    t0 = time.time()
    df = units.RUNNERS[a.exp](a.dataset, a.arm, a.model, a.seed)
    for k, v in (("experiment", a.exp), ("dataset", a.dataset), ("arm", a.arm), ("model", a.model), ("seed", a.seed)):
        df.insert(0, k, v)
    secs = time.time() - t0
    df["unit_seconds"] = secs
    df["train_cap"] = a.train_cap if a.train_cap else ""
    u.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = u.path.with_name(u.path.name + ".tmp")
    df.to_csv(tmp, index=False, float_format="%.6g")
    tmp.replace(u.path)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    rec = {"uid": u.uid, "exp": a.exp, "dataset": a.dataset, "arm": a.arm, "model": a.model, "seed": a.seed,
           "seconds": round(secs, 2), "maxrss_mb": round(rss, 1), "status": "ok", "rows": len(df),
           "train_cap": a.train_cap,
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    units._atomic_text(grid.FULL / "_timings" / f"{u.uid}.json", json.dumps(rec))
    print(f"done {u.uid} {secs:.1f}s rss={rss:.0f}MB", flush=True)


if __name__ == "__main__":
    main()
