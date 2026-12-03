from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None


ROOT = Path("D:/")
INPUTS = {
    "Adult Income": ROOT / "Adult_Income_rows.csv",
    "COMPAS": ROOT / "COMPAS_rows.csv",
    "Taiwan Credit": ROOT / "Taiwan_Credit_rows.csv",
}
OUT = ROOT / "fars_streaming_outputs"
OUT.mkdir(parents=True, exist_ok=True)

CAL_SEEDS = {1, 7, 55, 123, 456}
EVAL_SEEDS = {13, 21, 37, 42, 99}
ROUTE_FRACTIONS = (0.05, 0.10, 0.20)
TAU_ACCURACY = 0.02
BASE_METHOD = "median_imputation"
RECOVERY_METHOD = "masked_autoencoder"


def metric(y, subgroup, clean_pred, pred):
    y = np.asarray(y, dtype=int)
    subgroup = np.asarray(subgroup, dtype=int)
    clean_pred = np.asarray(clean_pred, dtype=int)
    pred = np.asarray(pred, dtype=int)
    focus_pos = (subgroup == 0) & (y == 1)
    accuracy_loss = float(np.mean(y == clean_pred) - np.mean(y == pred))
    recall_loss = (
        float(np.mean(clean_pred[focus_pos] == 1) - np.mean(pred[focus_pos] == 1))
        if focus_pos.any()
        else np.nan
    )
    harmful = int(np.sum(focus_pos & (clean_pred == 1) & (pred == 0)))
    recovered = int(np.sum(focus_pos & (clean_pred == 0) & (pred == 1)))
    return {
        "accuracy_loss": accuracy_loss,
        "focus_recall_loss": recall_loss,
        "FMG": recall_loss - accuracy_loss,
        "harmful_transitions": harmful,
        "recovery_transitions": recovered,
        "net_recovery": recovered - harmful,
        "focus_positive_n": int(focus_pos.sum()),
        "n": int(len(y)),
    }


def parse_group(rows):
    """Convert one dataset/model/seed/mask group into compact arrays."""
    methods = defaultdict(list)
    y = []
    subgroup = []
    clean_pred = []
    clean_score = []
    row_ids = []

    for row in rows:
        rid = row["row_id"]
        row_ids.append(rid)
        y.append(int(row["y"]))
        subgroup.append(int(row["subgroup"]))
        clean_pred.append(int(row["clean_pred"]))
        clean_score.append(float(row["clean_score"]))
        methods[row["method"]].append(
            (rid, int(row["pred"]), float(row["score"]))
        )

    out = {
        "row_ids": np.asarray(row_ids, dtype=object),
        "y": np.asarray(y, dtype=int),
        "subgroup": np.asarray(subgroup, dtype=int),
        "clean_pred": np.asarray(clean_pred, dtype=int),
        "clean_score": np.asarray(clean_score, dtype=float),
    }
    for method, vals in methods.items():
        by_id = {rid: (pred, score) for rid, pred, score in vals}
        if set(by_id) != set(row_ids):
            raise ValueError(f"Unpaired method rows in group; method={method}")
        out[method] = {
            "pred": np.asarray([by_id[r][0] for r in row_ids], dtype=int),
            "score": np.asarray([by_id[r][1] for r in row_ids], dtype=float),
        }
    return out


def iter_groups(path, include_seeds=None):
    """Stream rows and yield one compact group at a time."""
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        idx = {name: header.index(name) for name in [
            "dataset", "model", "seed", "mask_id", "row_id", "y",
            "subgroup", "clean_pred", "clean_score", "method", "pred", "score"
        ]}
        current_key = None
        rows = []
        for values in reader:
            row = {
                name: values[position]
                for name, position in idx.items()
            }
            key = (
                row["dataset"],
                row["model"],
                int(row["seed"]),
                int(row["mask_id"]),
            )
            if include_seeds is not None and key[2] not in include_seeds:
                if current_key is not None:
                    yield current_key, parse_group(rows)
                    current_key = None
                    rows = []
                continue
            if current_key is not None and key != current_key:
                yield current_key, parse_group(rows)
                rows = []
            current_key = key
            rows.append(row)
        if current_key is not None:
            yield current_key, parse_group(rows)


def collect_metrics():
    records = []
    for dataset, path in INPUTS.items():
        if not path.exists():
            raise FileNotFoundError(path)
        count = 0
        for (ds, model, seed, mask_id), group in iter_groups(path):
            if ds != dataset:
                raise ValueError(f"Dataset mismatch: {path} contains {ds}")
            if BASE_METHOD not in group or RECOVERY_METHOD not in group:
                raise ValueError(f"Missing candidate method in {(ds, model, seed, mask_id)}")
            for method in (BASE_METHOD, RECOVERY_METHOD):
                z = metric(
                    group["y"], group["subgroup"], group["clean_pred"], group[method]["pred"]
                )
                z.update(dataset=ds, model=model, seed=seed, mask_id=mask_id, method=method)
                records.append(z)
            count += 1
        print(f"metrics complete: {dataset}: {count} cells", flush=True)
    metrics = pd.DataFrame(records)
    metrics.to_csv(OUT / "fars_streaming_per_cell_method.csv", index=False)
    return metrics


def choose_method(calibration):
    means = calibration.groupby("method")[["accuracy_loss", "focus_recall_loss", "FMG"]].mean()
    feasible = means[means.accuracy_loss <= means.accuracy_loss.min() + TAU_ACCURACY]
    return feasible.focus_recall_loss.idxmin()


def choose_methods(metrics):
    rows = []
    for (dataset, model), group in metrics.groupby(["dataset", "model"], sort=True):
        cal = group[group.seed.isin(CAL_SEEDS)]
        means = cal.groupby("method")[["accuracy_loss", "focus_recall_loss", "FMG"]].mean()
        feasible = means[means.accuracy_loss <= means.accuracy_loss.min() + TAU_ACCURACY]
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "accuracy_only": means.accuracy_loss.idxmin(),
                "recall_priority": means.focus_recall_loss.idxmin(),
                "fmg_priority": means.FMG.idxmin(),
                "constrained_recall": feasible.focus_recall_loss.idxmin(),
            }
        )
    selected = pd.DataFrame(rows)
    selected.to_csv(OUT / "fars_streaming_selected_methods.csv", index=False)
    return selected


def route_metric(group, pred):
    return metric(group["y"], group["subgroup"], group["clean_pred"], pred)


def run_routing(selected):
    results = []
    for dataset, path in INPUTS.items():
        count = 0
        sel_index = selected.set_index(["dataset", "model"])
        for (ds, model, seed, mask_id), group in iter_groups(path, include_seeds=EVAL_SEEDS):
            if seed not in EVAL_SEEDS:
                continue
            base = group[BASE_METHOD]["pred"]
            candidate = group[RECOVERY_METHOD]["pred"]
            clean_score = group["clean_score"]
            base_score = group[BASE_METHOD]["score"]
            recovery_score = group[RECOVERY_METHOD]["score"]
            risk = np.maximum(
                np.abs(base_score - clean_score),
                np.abs(recovery_score - clean_score),
            ) + 0.25 * (1.0 - 2.0 * np.abs(clean_score - 0.5))
            order = np.argsort(-risk, kind="stable")
            key = (ds, model)
            selected_method = str(sel_index.loc[key, "constrained_recall"])
            chosen_candidate = (
                group[selected_method]["pred"]
                if selected_method in group
                else candidate
            )
            for fraction in ROUTE_FRACTIONS:
                k = max(1, int(np.ceil(fraction * len(base))))
                for policy in ("none", "random", "fars", "all_record"):
                    if policy == "none":
                        route = np.zeros(len(base), dtype=bool)
                    elif policy == "all_record":
                        route = np.ones(len(base), dtype=bool)
                    elif policy == "fars":
                        route = np.zeros(len(base), dtype=bool)
                        route[order[:k]] = True
                    else:
                        route = np.zeros(len(base), dtype=bool)
                        rng = np.random.RandomState(seed + mask_id + int(fraction * 1000))
                        route[rng.choice(len(base), size=k, replace=False)] = True
                    pred = base.copy()
                    pred[route] = chosen_candidate[route]
                    z = route_metric(group, pred)
                    z.update(
                        dataset=ds,
                        model=model,
                        seed=seed,
                        mask_id=mask_id,
                        route_fraction=fraction,
                        policy=policy,
                        selected_method=selected_method,
                        routed_n=int(route.sum()),
                    )
                    results.append(z)
            count += 1
        print(f"routing complete: {dataset}: {count} evaluation cells", flush=True)
    routing = pd.DataFrame(results)
    routing.to_csv(OUT / "fars_streaming_routing_per_cell.csv", index=False)
    return routing


def paired_statistics(routing):
    rows = []
    keys = ["dataset", "model", "seed", "mask_id", "route_fraction"]
    for fraction in ROUTE_FRACTIONS:
        a = routing[(routing.route_fraction == fraction) & (routing.policy == "fars")]
        b = routing[(routing.route_fraction == fraction) & (routing.policy == "random")]
        merged = a.merge(b, on=keys, suffixes=("_fars", "_random"))
        for name in ["FMG", "focus_recall_loss", "harmful_transitions", "recovery_transitions", "net_recovery"]:
            delta = merged[f"{name}_fars"] - merged[f"{name}_random"]
            p = 1.0
            if wilcoxon is not None and len(delta) and np.any(delta.to_numpy() != 0):
                p = float(wilcoxon(delta).pvalue)
            rows.append(
                {
                    "route_fraction": fraction,
                    "metric": name,
                    "n": int(len(delta)),
                    "mean_fars_minus_random": float(delta.mean()) if len(delta) else np.nan,
                    "p_wilcoxon": p,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fars_streaming_paired_statistics.csv", index=False)
    return out


def main():
    metrics_path = OUT / "fars_streaming_per_cell_method.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        print(f"reusing validated metrics: {len(metrics)} rows", flush=True)
    else:
        metrics = collect_metrics()
    selected = choose_methods(metrics)
    routing = run_routing(selected)
    summary = (
        routing.groupby(["route_fraction", "policy"])[
            ["accuracy_loss", "focus_recall_loss", "FMG", "harmful_transitions", "recovery_transitions", "net_recovery", "routed_n"]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = ["_".join(str(x) for x in c if str(x) != "") for c in summary.columns]
    summary.to_csv(OUT / "fars_streaming_routing_summary.csv", index=False)
    paired = paired_statistics(routing)
    manifest = {
        "algorithm": "FARS streaming multi-mask selective recovery",
        "input_files": {k: str(v) for k, v in INPUTS.items()},
        "calibration_seeds": sorted(CAL_SEEDS),
        "evaluation_seeds": sorted(EVAL_SEEDS),
        "mask_count": 50,
        "methods": [BASE_METHOD, RECOVERY_METHOD],
        "accuracy_tolerance": TAU_ACCURACY,
        "memory_strategy": "stream one dataset-model-seed-mask group at a time",
        "status": "complete",
        "warning": "Two candidate methods only; this is not a broad superiority claim.",
    }
    (OUT / "fars_streaming_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print("Outputs:", OUT)


if __name__ == "__main__":
    main()
