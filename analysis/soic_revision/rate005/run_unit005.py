"""Rate-0.05 extension of P1 (type-aware) and P4 (legacy) audit units.

Runs the frozen units.run_audit with exactly the P1/P4 protocol (same split, models, mechanisms,
5 mask draws, block columns) but RATES = (0.05,). No frozen file is modified; two monkeypatches:
units.RATES -> (0.05,) and units.FULL -> analysis/soic_revision/rate005 (block-column cache copied from
results/full/blockcols, so every unit masks the same block as the main grid).
One unit per process; CSV written atomically; existing outputs are skipped.

python run_unit005.py --dataset Adult --arm typeaware --model LR --seed 0
"""
import argparse, json, os, resource, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "2")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
import warnings; warnings.filterwarnings("ignore")
from fmg import units

units.RATES = (0.05,)
units.FULL = HERE

ap = argparse.ArgumentParser()
for k in ("dataset", "arm", "model"): ap.add_argument(f"--{k}", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--train-cap", type=int, default=None, help="OOM fallback; output goes to audit_cap<N>/")
a = ap.parse_args()
units.TRAIN_CAP = a.train_cap
sub = f"audit_cap{a.train_cap}" if a.train_cap else "audit"
out = HERE / sub / a.dataset / f"{a.arm}__{a.model}__seed{a.seed}.csv"
if out.exists():
    sys.exit(0)
t0 = time.time()
df = units.run_audit(a.dataset, a.arm, a.model, a.seed)
for k, v in (("experiment", "audit"), ("dataset", a.dataset), ("arm", a.arm), ("model", a.model), ("seed", a.seed)):
    df.insert(0, k, v)
secs = time.time() - t0
df["unit_seconds"] = secs; df["train_cap"] = a.train_cap or ""
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(out.name + ".tmp"); df.to_csv(tmp, index=False, float_format="%.6g"); tmp.replace(out)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
units._atomic_text(HERE / "_timings" / f"{sub}__{a.dataset}__{a.arm}__{a.model}__seed{a.seed}.json",
                   json.dumps({"seconds": round(secs, 2), "maxrss_mb": round(rss, 1)}))
print(f"[{time.strftime('%H:%M:%S')}] done {sub} {a.dataset} {a.arm} {a.model} seed{a.seed} {secs:.1f}s rss={rss:.0f}MB", flush=True)
