#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def resolve_path(value):
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

def relative_path(path):
    return str(path.resolve().relative_to(ROOT))

def replace_directory(path, source, target):
    parts = list(path.parts)
    matches = [i for i, value in enumerate(parts) if value == source]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {source} component: {path}")
    parts[matches[0]] = target
    return Path(*parts)

def adapt_plan(config_path):
    config = load_json(config_path)
    plan_cfg = config["plan"]
    plan_path = resolve_path(plan_cfg["path"])
    source = pd.read_csv(plan_path, encoding="utf-8-sig")

    runtime_required = {
        "dataset_id", "class_name", "sample_name", "sample_stem",
        "input_path", "relative_path", "original_points", "target_points",
        "delta_points", "target_original_ratio", "processing_mode",
        "planned_rounds", "round_input_counts", "round_targets",
        "round_add_counts", "output_pcd_relative_path",
        "output_pcd_absolute_path", "mask_relative_path",
        "mask_absolute_path", "round_relative_path", "round_absolute_path",
        "source_index_relative_path", "source_index_absolute_path",
        "meta_relative_path", "meta_absolute_path",
    }
    if runtime_required.issubset(source.columns):
        if len(source) != int(plan_cfg["expected_rows"]):
            raise RuntimeError("Unexpected runtime plan row count")
        if set(source["dataset_id"].astype(str)) != {str(config["dataset_id"])}:
            raise RuntimeError("Runtime plan dataset_id mismatch")
        rounds = source["planned_rounds"].astype(int)
        if set(rounds.tolist()) != {int(plan_cfg["expected_generation_rounds"])}:
            raise RuntimeError("Runtime plan generation-round mismatch")
        if set(source["processing_mode"].astype(str)) != {"resolution_alignment"}:
            raise RuntimeError("Runtime plan processing-mode mismatch")
        if not all(Path(str(value)).is_file() for value in source["input_path"]):
            raise RuntimeError("One or more runtime-plan inputs are missing")
        for field in (
            "output_pcd_absolute_path", "mask_absolute_path",
            "round_absolute_path", "source_index_absolute_path",
            "meta_absolute_path",
        ):
            values = source[field].astype(str).tolist()
            if len(values) != len(set(values)):
                raise RuntimeError(f"Duplicate runtime-plan output path: {field}")
            if not all(Path(value).is_absolute() for value in values):
                raise RuntimeError(f"Runtime-plan output path is not absolute: {field}")
        return config, source

    if len(source) != int(plan_cfg["expected_rows"]):
        raise RuntimeError("Unexpected plan row count")
    if set(source["dataset"].astype(str)) != {plan_cfg["expected_dataset"]}:
        raise RuntimeError("Plan dataset mismatch")
    if set(source["subset"].astype(str)) != {plan_cfg["expected_subset"]}:
        raise RuntimeError("Plan subset mismatch")
    if set(source["plan_status"].astype(str)) != {"ready"}:
        raise RuntimeError("Plan contains non-ready rows")

    input_counts = source["input_points"].astype(int)
    targets = source["output_target_points"].astype(int)
    rounds = source["generation_rounds"].astype(int)
    if not (rounds == 1).all():
        raise RuntimeError("Only one-round public plans are supported")
    if not (input_counts < targets).all():
        raise RuntimeError("Every public plan row must require alignment")

    input_paths = [resolve_path(value) for value in source["test_input_path"]]
    output_paths = [
        replace_directory(path, "test_input", "test_output")
        for path in input_paths
    ]
    if len(set(map(str, output_paths))) != len(output_paths):
        raise RuntimeError("Duplicate derived test_output paths")

    result = pd.DataFrame(index=source.index)
    result["dataset_id"] = config["dataset_id"]
    result["class_name"] = source["class_name"].astype(str)
    result["sample_name"] = source["sample_name"].astype(str)
    result["sample_stem"] = source["sample_stem"].astype(str)
    result["input_path"] = list(map(str, input_paths))
    result["relative_path"] = result["class_name"] + "/" + result["sample_name"]
    result["original_points"] = input_counts
    result["target_points"] = targets
    result["delta_points"] = targets - input_counts
    result["target_original_ratio"] = targets / input_counts
    result["processing_mode"] = "resolution_alignment"
    result["planned_rounds"] = rounds
    result["round_input_counts"] = [[int(value)] for value in input_counts]
    result["round_targets"] = [[int(value)] for value in targets]
    result["round_add_counts"] = [[int(t - i)] for i, t in zip(input_counts, targets)]

    result["output_pcd_absolute_path"] = list(map(str, output_paths))
    result["output_pcd_relative_path"] = [relative_path(path) for path in output_paths]

    mappings = (
        ("is_input_point_path", "mask"),
        ("round_id_path", "round"),
        ("source_index_path", "source_index"),
        ("metadata_path", "meta"),
    )
    for public_field, core_field in mappings:
        paths = [resolve_path(value) for value in source[public_field]]
        result[f"{core_field}_absolute_path"] = list(map(str, paths))
        result[f"{core_field}_relative_path"] = [relative_path(path) for path in paths]

    if not all(path.is_file() for path in input_paths):
        raise RuntimeError("One or more test_input files are missing")
    return config, result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config, plan = adapt_plan(args.config.resolve())
    report = {
        "dataset_id": config["dataset_id"],
        "rows": len(plan),
        "classes": int(plan["class_name"].nunique()),
        "input_range": [int(plan["original_points"].min()), int(plan["original_points"].max())],
        "target_range": [int(plan["target_points"].min()), int(plan["target_points"].max())],
        "rounds": sorted(plan["planned_rounds"].unique().tolist()),
        "first_rows": plan.head(2).to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
