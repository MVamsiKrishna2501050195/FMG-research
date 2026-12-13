"""Build the processed dataset cache, one dataset per call (run under a memory cap)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fmg import data
ds = data.load_cached(sys.argv[1])
print(ds.name, ds.X.shape, round(float(ds.y.mean()), 3), round(float((ds.g == 0).mean()), 3), ds.provenance.get("states"), ds.provenance.get("failed_states"))
