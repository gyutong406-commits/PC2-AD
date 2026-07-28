#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[3]


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise RuntimeError(f"JSON root must be an object: {path}")
    return data


def resolve(value: str) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_generation_config(config_path: Path) -> Dict[str, Any]:
    config_path = Path(config_path).expanduser()
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    else:
        config_path = config_path.resolve()

    config = load_json(config_path)
    dataset_id = str(config.get("dataset_id", "")).strip()
    if not dataset_id:
        raise RuntimeError("dataset_id is missing")
    if config.get("strict_isolation") is not True:
        raise RuntimeError("strict_isolation must be true")

    runtime_path = resolve(config["runtime_config"])
    runtime = load_json(runtime_path)
    gpus = [int(value) for value in runtime["physical_gpus"]]
    affinities = [str(value) for value in runtime["cpu_affinity"]]
    if gpus != [0, 1, 2, 3, 4]:
        raise RuntimeError(f"Unexpected physical GPUs: {gpus}")
    if int(runtime["workers_per_gpu"]) != 1:
        raise RuntimeError("workers_per_gpu must be 1")
    if len(affinities) != len(gpus):
        raise RuntimeError("CPU affinity count does not match GPU count")

    resources_cfg = config["resources"]
    resources = {
        "candidate_checkpoint": resolve(resources_cfg["candidate_checkpoint"]["path"]),
        "normality_checkpoint": resolve(resources_cfg["normality_checkpoint"]["path"]),
        "feature_bank_root": resolve(resources_cfg["feature_bank_root"]),
        "feature_bank_directory": resolve(resources_cfg["feature_bank_directory"]),
        "feature_bank_metadata": resolve(resources_cfg["feature_bank_metadata"]),
        "thresholds": resolve(resources_cfg["thresholds"]),
        "distance_summary": resolve(resources_cfg["distance_summary"]),
    }

    plan_path = resolve(config["plan"]["path"])
    module_paths = {
        "pipeline": ROOT / "approach/generate/common/pipeline.py",
        "candidate_generator": ROOT / "approach/generate/common/candidate_generator.py",
        "geometry_normality": ROOT / "approach/generate/common/geometry_normality.py",
    }

    for label, path in {
        "plan": plan_path,
        **resources,
        **module_paths,
    }.items():
        if label in {"feature_bank_root", "feature_bank_directory"}:
            valid = path.is_dir()
        else:
            valid = path.is_file()
        if not valid:
            raise FileNotFoundError(f"{label} not found: {path}")

    workspace = {
        key: resolve(value)
        for key, value in config["workspace"].items()
    }
    for key, path in workspace.items():
        if dataset_id not in str(path):
            raise RuntimeError(f"Workspace path lacks dataset_id: {key}={path}")

    candidate = runtime["candidate_generation"]
    normality = runtime["normality"]
    replacement = runtime["replacement"]
    scheduler = runtime["scheduler"]

    return {
        "dataset_id": dataset_id,
        "config_path": config_path,
        "runtime_config_path": runtime_path,
        "plan_csv": plan_path,
        "resources": resources,
        "workspace": workspace,
        "modules": module_paths,
        "seed": int(runtime["seed"]),
        "gpus": gpus,
        "gpus_csv": ",".join(map(str, gpus)),
        "cpu_affinity": affinities,
        "cpu_affinity_csv": ";".join(affinities),
        "candidate_generation": candidate,
        "geometry": runtime["geometry"],
        "normality": normality,
        "replacement": replacement,
        "verification": runtime["verification"],
        "scheduler": scheduler,
        "progress_mode": str(runtime["progress_mode"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    loaded = load_generation_config(args.config)
    report = {
        "dataset_id": loaded["dataset_id"],
        "plan_csv": str(loaded["plan_csv"]),
        "gpus": loaded["gpus"],
        "cpu_affinity": loaded["cpu_affinity"],
        "candidate_checkpoint": str(loaded["resources"]["candidate_checkpoint"]),
        "normality_checkpoint": str(loaded["resources"]["normality_checkpoint"]),
        "feature_bank_directory": str(loaded["resources"]["feature_bank_directory"]),
        "scheduler_db": str(loaded["workspace"]["queue_db"]),
        "log_root": str(loaded["workspace"]["log_root"]),
        "summary_root": str(loaded["workspace"]["summary_root"]),
        "scheduler": loaded["scheduler"],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
