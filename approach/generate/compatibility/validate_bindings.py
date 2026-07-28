#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "approach/generate/configs"
DATASET_IDS = ("anomaly_shapenet_pcd", "anomaly_shapenet_new_pcd", "real3d_ad")

def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def resolve(relative_path):
    return (ROOT / relative_path).resolve()

def threshold_keys(data):
    if not isinstance(data, dict):
        return set()
    for key in ("thresholds", "classwise_thresholds"):
        if isinstance(data.get(key), dict):
            return set(map(str, data[key].keys()))
    return set(map(str, data.keys()))

def validate_one(dataset_id):
    errors = []
    config_path = CONFIG_DIR / f"{dataset_id}.json"
    if not config_path.is_file():
        return {"dataset_id": dataset_id, "errors": [f"missing config: {config_path}"]}
    config = load_json(config_path)
    if config.get("dataset_id") != dataset_id:
        errors.append("dataset_id mismatch")
    if config.get("strict_isolation") is not True:
        errors.append("strict_isolation is not true")

    runtime_path = resolve(config["runtime_config"])
    runtime = load_json(runtime_path)
    if runtime.get("physical_gpus") != [0, 1, 2, 3, 4]:
        errors.append(f"unexpected physical_gpus: {runtime.get('physical_gpus')}")
    if runtime.get("workers_per_gpu") != 1:
        errors.append("workers_per_gpu must be 1")

    plan_cfg = config["plan"]
    plan_path = resolve(plan_cfg["path"])
    with plan_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != int(plan_cfg["expected_rows"]):
        errors.append(f"plan row mismatch: {len(rows)}")
    datasets = {row["dataset"] for row in rows}
    subsets = {row["subset"] for row in rows}
    rounds = {int(row["generation_rounds"]) for row in rows}
    statuses = {row["plan_status"] for row in rows}
    classes = {row["class_name"] for row in rows}
    if datasets != {plan_cfg["expected_dataset"]}:
        errors.append(f"plan dataset mismatch: {sorted(datasets)}")
    if subsets != {plan_cfg["expected_subset"]}:
        errors.append(f"plan subset mismatch: {sorted(subsets)}")
    if rounds != {int(plan_cfg["expected_generation_rounds"])}:
        errors.append(f"plan rounds mismatch: {sorted(rounds)}")
    if statuses != {"ready"}:
        errors.append(f"plan status mismatch: {sorted(statuses)}")

    resources = config["resources"]
    for resource_name in ("candidate_checkpoint", "normality_checkpoint"):
        contract = resources[resource_name]
        path = resolve(contract["path"])
        if not path.is_file():
            errors.append(f"missing {resource_name}: {path}")
        elif sha256_file(path) != contract["sha256"]:
            errors.append(f"{resource_name} sha256 mismatch")

    bank_root = resolve(resources["feature_bank_root"])
    bank_dir = resolve(resources["feature_bank_directory"])
    bank_config = load_json(bank_root / "config.json")
    bank_summary = load_json(bank_root / "summary.json")
    bank_manifest = load_json(bank_root / "launch_manifest.json")
    if bank_config.get("dataset_name") != dataset_id:
        errors.append("feature bank config dataset mismatch")
    if bank_summary.get("dataset") != dataset_id:
        errors.append("feature bank summary dataset mismatch")
    if bank_manifest.get("dataset") != dataset_id:
        errors.append("feature bank manifest dataset mismatch")
    if set(map(str, bank_config.get("classes", []))) != classes:
        errors.append("feature bank class set mismatch")
    missing_banks = sorted(name for name in classes if not (bank_dir / f"bank_{name}.npy").is_file())
    if missing_banks:
        errors.append(f"missing class banks: {missing_banks}")

    thresholds = load_json(resolve(resources["thresholds"]))
    if threshold_keys(thresholds) != classes:
        errors.append("threshold class set mismatch")
    if not resolve(resources["distance_summary"]).is_file():
        errors.append("distance summary missing")
    if not resolve(resources["feature_bank_metadata"]).is_file():
        errors.append("feature bank metadata missing")

    workspace = config["workspace"]
    workspace_values = list(map(str, workspace.values()))
    if len(workspace_values) != len(set(workspace_values)):
        errors.append("duplicate workspace paths inside config")
    for key, value in workspace.items():
        if dataset_id not in value:
            errors.append(f"workspace path lacks dataset_id: {key}")

    return {
        "dataset_id": dataset_id,
        "plan_rows": len(rows),
        "class_count": len(classes),
        "candidate_sha256": resources["candidate_checkpoint"]["sha256"],
        "normality_sha256": resources["normality_checkpoint"]["sha256"],
        "workspace_root": workspace["root"],
        "errors": errors,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASET_IDS)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    selected = DATASET_IDS if args.all else (args.dataset,)
    if selected == (None,):
        parser.error("use --dataset or --all")
    reports = [validate_one(dataset_id) for dataset_id in selected]
    roots = [report.get("workspace_root") for report in reports]
    if len(roots) != len(set(roots)):
        for report in reports:
            report["errors"].append("workspace root overlaps another dataset")
    print(json.dumps(reports, indent=2, ensure_ascii=False))
    failures = sum(bool(report["errors"]) for report in reports)
    if failures:
        raise SystemExit(1)
    print("BINDING_VALIDATION_OK")

if __name__ == "__main__":
    main()
