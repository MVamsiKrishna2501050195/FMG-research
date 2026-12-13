"""Dataset loaders with on-disk caching, source URL and SHA-256 provenance.

Every loader returns a Dataset with raw (unencoded) features, a binary label
(1 = positive class), and a group vector g (0 = focus group g0, 1 = g1).
The sensitive attribute is never included in the feature matrix.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / "data_cache"


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    g: np.ndarray
    categorical: list[str]
    driver: str
    provenance: dict = field(default_factory=dict)

    @property
    def numeric(self) -> list[str]:
        return [c for c in self.X.columns if c not in self.categorical]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch(url: str, fname: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / fname
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "fmg-v2/2.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    return path


def _cap(ds: Dataset, max_rows: int | None, seed: int = 2026) -> Dataset:
    """Stratified (label x group) subsample to at most max_rows rows."""
    n = len(ds.y)
    if not max_rows or n <= max_rows:
        return ds
    strata = ds.y * 2 + ds.g
    rng = np.random.RandomState(seed)
    keep = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        k = int(round(len(idx) * max_rows / n))
        keep.append(rng.choice(idx, size=k, replace=False))
    keep = np.sort(np.concatenate(keep))
    ds.provenance["subsampled_from"] = n
    return Dataset(ds.name, ds.X.iloc[keep].reset_index(drop=True), ds.y[keep], ds.g[keep],
                   ds.categorical, ds.driver, ds.provenance)


def load_adult(full: bool = False) -> Dataset:
    """full=False: adult.data only (30,162 complete rows); full=True: adult.data + adult.test (45,222)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    p = _fetch(url, "adult.data")
    cols = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
            "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
            "hours-per-week", "native-country", "income"]
    df = pd.read_csv(p, header=None, names=cols, na_values=["?"], skipinitialspace=True)
    if full:
        url_t = url.replace("adult.data", "adult.test")
        pt = _fetch(url_t, "adult.test")
        dt = pd.read_csv(pt, header=None, names=cols, na_values=["?"], skipinitialspace=True, skiprows=1)
        df = pd.concat([df, dt], ignore_index=True)
        url = f"{url} + {url_t}"
    raw = len(df)
    df = df.dropna().reset_index(drop=True)  # complete-case rule of the original paper
    y = (df["income"].str.replace(".", "", regex=False) == ">50K").to_numpy(int)
    g = (df["sex"] == "Male").to_numpy(int)  # female = g0
    X = df.drop(columns=["income", "sex"])
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return Dataset("Adult", X, y, g, cat, "age",
                   {"url": url, "sha256": _sha(p), "raw_rows": raw, "rows": len(df),
                    "positive": ">50K", "g0": "female"})


def load_compas() -> Dataset:
    url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
    p = _fetch(url, "compas-scores-two-years.csv")
    df = pd.read_csv(p)
    # Filters and label mirror the original repository loader (label = is_recid).
    df = df[df["days_b_screening_arrest"].between(-30, 30) & (df["is_recid"] != -1)
            & (df["c_charge_degree"] != "O") & (df["score_text"] != "N/A")]
    keep = ["age", "c_charge_degree", "race", "sex", "priors_count", "days_b_screening_arrest",
            "juv_fel_count", "juv_misd_count", "juv_other_count", "c_days_from_compas", "is_recid"]
    df = df[keep].dropna()
    df = df[df["race"].isin(["African-American", "Caucasian"])].reset_index(drop=True)
    y = df["is_recid"].to_numpy(int)
    g = (df["race"] != "African-American").to_numpy(int)  # African-American = g0
    X = df.drop(columns=["is_recid", "race"])
    return Dataset("COMPAS", X, y, g, ["c_charge_degree", "sex"], "age",
                   {"url": url, "sha256": _sha(p), "rows": len(df), "positive": "is_recid=1",
                    "g0": "African-American", "note": "label=is_recid as in original repo"})


def load_german() -> Dataset:
    url = "https://www.openml.org/data/download/31/dataset_31_credit-g.arff"
    p = _fetch(url, "credit-g.arff")
    from scipy.io import arff
    data, _ = arff.loadarff(io.StringIO(p.read_text()))
    df = pd.DataFrame(data)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
    y = (df["class"] == "good").to_numpy(int)  # positive = good credit, as in original repo
    g = (~df["personal_status"].str.startswith("female")).to_numpy(int)  # female = g0
    X = df.drop(columns=["class", "personal_status"])
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return Dataset("German", X, y, g, cat, "age",
                   {"url": url, "sha256": _sha(p), "rows": len(df), "positive": "class=good",
                    "g0": "female (personal_status female*)"})


def load_taiwan() -> Dataset:
    url = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
    p = _fetch(url, "taiwan_credit.zip")
    with zipfile.ZipFile(p) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".xls"))
        df = pd.read_excel(io.BytesIO(zf.read(name)), header=1)
    df.columns = [c.strip().lower() for c in df.columns]
    # OpenML 42477 names columns x1..x23 and y; x2 = SEX (1 male, 2 female), x5 = AGE.
    rename = {"x1": "limit_bal", "x2": "sex", "x3": "education", "x4": "marriage", "x5": "age"}
    for i, n in enumerate(["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]):
        rename[f"x{6 + i}"] = n
    for i in range(6):
        rename[f"x{12 + i}"] = f"bill_amt{i + 1}"
        rename[f"x{18 + i}"] = f"pay_amt{i + 1}"
    df = df.rename(columns=rename)
    df = df.rename(columns={c: c.replace(" ", "_") for c in df.columns})
    target = [c for c in df if "default" in c][0]
    df = df.dropna().reset_index(drop=True)
    y = df[target].astype(int).to_numpy()
    g = (df["sex"].astype(int) == 1).to_numpy(int)  # female = g0
    X = df.drop(columns=[target, "sex"] + [c for c in ["id"] if c in df])
    cat = ["education", "marriage"] + [c for c in X if c.startswith("pay_") and not c.startswith("pay_amt")]
    for c in cat:
        X[c] = X[c].astype(int).astype(str)
    return Dataset("Taiwan", X, y, g, cat, "age",
                   {"url": url, "sha256": _sha(p), "rows": len(df), "positive": "default=1",
                    "g0": "female"})


def load_acsincome(state: str = "CA", year: str = "2018") -> Dataset:
    from folktables import ACSDataSource, ACSIncome
    src = ACSDataSource(survey_year=year, horizon="1-Year", survey="person",
                        root_dir=str(CACHE / "folktables"))
    raw = src.get_data(states=[state], download=True)
    feats, label, _ = ACSIncome.df_to_pandas(raw)
    df = feats.copy()
    y = label.iloc[:, 0].astype(int).to_numpy()
    g = (df["SEX"] != 2).to_numpy(int)  # female (SEX==2) = g0
    X = df.drop(columns=["SEX"])
    cat = ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "RAC1P"]
    for c in cat:
        X[c] = X[c].astype(int).astype(str)
    files = sorted((CACHE / "folktables").rglob("*.csv"))
    return Dataset(f"ACSIncome-{state}", X.reset_index(drop=True), y, g, cat, "AGEP",
                   {"url": f"folktables ACS {year} 1-Year person {state}",
                    "sha256": _sha(files[0]) if files else None, "rows": len(df),
                    "positive": "PINCP>50000", "g0": "female"})


ACS_FEATS = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]


def load_acsincome_lean(state: str = "CA", year: str = "2018", max_rows: int = 50_000,
                        seed: int = 2026) -> Dataset:
    """Memory-lean ACSIncome: stream the Census PUMS zip in chunks, keep only the needed
    columns as float32, apply the folktables ACSIncome filters (AGEP>16, PINCP>100, WKHP>0,
    PWGTP>=1), then stratified (label x sex) subsample to max_rows."""
    url = (f"https://www2.census.gov/programs-surveys/acs/data/pums/{year}/1-Year/"
           f"csv_p{state.lower()}.zip")
    (CACHE / "acs_lean").mkdir(parents=True, exist_ok=True)
    p = _fetch(url, f"acs_lean/csv_p{state.lower()}_{year}.zip")
    use = ACS_FEATS + ["PINCP", "PWGTP"]
    parts, raw = [], 0
    with zipfile.ZipFile(p) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            for ch in pd.read_csv(f, usecols=use, dtype="float32", chunksize=50_000):
                raw += len(ch)
                ch = ch[(ch.AGEP > 16) & (ch.PINCP > 100) & (ch.WKHP > 0) & (ch.PWGTP >= 1)]
                parts.append(ch)
    df = pd.concat(parts, ignore_index=True); del parts
    filtered = len(df)
    y = (df["PINCP"] > 50_000).to_numpy(int)
    g = (df["SEX"] != 2).to_numpy(int)
    X = df[ACS_FEATS].drop(columns=["SEX"]).fillna(-1)
    cat = ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "RAC1P"]
    for c in cat:
        X[c] = X[c].astype(int).astype(str)
    ds = Dataset(f"ACSIncome-{state}", X.reset_index(drop=True), y, g, cat, "AGEP",
                 {"url": url, "sha256": _sha(p), "raw_rows": raw, "rows_after_filters": filtered,
                  "positive": "PINCP>50000", "g0": "female"})
    ds = _cap(ds, max_rows, seed)
    ds.provenance.update(rows=len(ds.y), subsample=f"stratified label x sex to {max_rows}, seed {seed}")
    return ds


def load_acsincome_multi(states=("OR", "WA", "GA"), year: str = "2018", per_state: int = 15_000) -> Dataset:
    """ACSIncome from several smaller states, each streamed with only the needed columns
    (float32), filtered as in folktables, subsampled to <= per_state rows (stratified label x sex),
    then concatenated. States are loaded one at a time; a state that fails is dropped and recorded."""
    parts, prov, failed = [], {}, {}
    for st in states:
        try:
            d = load_acsincome_lean(st, year, max_rows=per_state)
            parts.append(d); prov[st] = d.provenance
        except Exception as e:  # documented, not silent
            failed[st] = repr(e)[:300]
    if not parts:
        raise RuntimeError(f"no ACS state could be loaded: {failed}")
    X = pd.concat([d.X for d in parts], ignore_index=True)
    X.insert(len(X.columns), "STATE", np.concatenate([[d.name.split("-")[1]] * len(d.y) for d in parts]))
    y = np.concatenate([d.y for d in parts]); g = np.concatenate([d.g for d in parts])
    cat = parts[0].categorical + ["STATE"]
    return Dataset("ACSIncome-3S", X, y, g, cat, "AGEP",
                   {"states": list(prov), "failed_states": failed, "per_state": prov, "rows": len(y),
                    "positive": "PINCP>50000", "g0": "female"})


LOADERS = {"ACSIncomeMulti": load_acsincome_multi, "ACSIncomeLean": load_acsincome_lean, "Adult": load_adult, "COMPAS": load_compas, "German": load_german,
           "Taiwan": load_taiwan, "ACSIncome": load_acsincome}


def load(name: str, max_rows: int | None = None, **kw) -> Dataset:
    ds = LOADERS[name](**kw)
    ds = _cap(ds, max_rows)
    for c in ds.categorical:
        ds.X[c] = ds.X[c].astype(object)
    for c in ds.numeric:
        ds.X[c] = pd.to_numeric(ds.X[c]).astype(float)
    return ds


def write_provenance(datasets: list[Dataset], path: Path) -> None:
    path.write_text(json.dumps({d.name: d.provenance for d in datasets}, indent=2, default=str))


FULL_DATASETS = {  # name -> (loader key, kwargs) for the full grid
    "Adult": ("Adult", {"full": True}),
    "COMPAS": ("COMPAS", {}),
    "German": ("German", {}),
    "Taiwan": ("Taiwan", {}),
    "ACSIncome-3S": ("ACSIncomeMulti", {"states": ("OR", "WA", "GA"), "year": "2018", "per_state": 15_000}),
}


def load_cached(name: str) -> Dataset:
    """Load a full-grid dataset through a processed pickle cache (fast, low-memory in workers)."""
    import pickle
    path = CACHE / "processed" / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    key, kw = FULL_DATASETS[name]
    ds = load(key, **kw)
    ds.name = name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(ds)); tmp.replace(path)
    return ds
