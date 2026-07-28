"""Formal plan schema and locked resolution protocols."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

FROZEN_SOURCES = {
    "S1": "6272b06dd2be096cab469c32ab77d921ff93dfa53d225122e548cf9f0e4a36d0",
    "S2": "b6ee4c33f6ff69864c176a0a5ae80c254dec83a98a0592d310b3067c09d36f31",
    "S6": "044619ad68b7dd87634b7d688d0d72326b1959222d03c8c11e7aa57effd5ae50",
}

PLAN_VERSION = "1"
PUBLIC_OUTPUT_FIELDS = (
    "test_input",
    "gt_projected",
    "fps_indices",
    "source_index",
    "is_input_point",
    "round_id",
    "metadata",
)

PLAN_COLUMNS = (
    "plan_version",
    "dataset",
    "subset",
    "class_name",
    "sample_name",
    "sample_stem",
    "sample_type",
    "source_test_path",
    "source_gt_path",
    "original_points",
    "gt_required",
    "gt_format",
    "train_sample_count",
    "train_point_counts",
    "train_point_sum",
    "train_mean_points",
    "input_points",
    "input_rule",
    "output_target_points",
    "output_rule",
    "generation_rounds",
    "fps_method",
    "fps_seed",
    "fps_block_size",
    "fps_batch_size",
    "morton_bits",
    "gt_match_tolerance",
    "require_bijective_match",
    "require_unique_indices",
    "require_complete_coverage",
    "test_input_path",
    "gt_projected_path",
    "fps_indices_path",
    "source_index_path",
    "is_input_point_path",
    "round_id_path",
    "metadata_path",
    "plan_status",
    "plan_error",
    "note",
)

OUTPUT_PATH_COLUMNS = (
    "test_input_path",
    "gt_projected_path",
    "fps_indices_path",
    "source_index_path",
    "is_input_point_path",
    "round_id_path",
    "metadata_path",
)

_FORBIDDEN_PUBLIC_TOKENS = (
    "v" + "22",
    "g" + "2.5",
    "g" + "25",
    "g" + "5",
    "v" + "2p",
    "d" + "1-safe",
    "test" + "0",
    "test" + "1",
    "mask" + "1",
)


def anomaly_shapenet_resolution(
    train_point_counts: Sequence[int],
) -> Dict[str, Any]:
    counts = [int(value) for value in train_point_counts]
    if not counts or any(value <= 0 for value in counts):
        raise ValueError(f"Invalid training point counts: {counts}")
    total = int(sum(counts))
    mean = total / float(len(counts))
    input_points = int(math.floor(mean / 4.0))
    if input_points <= 0:
        raise ValueError("Computed input point count is not positive")
    return {
        "train_sample_count": len(counts),
        "train_point_counts": counts,
        "train_point_sum": total,
        "train_mean_points": mean,
        "input_points": input_points,
        "input_rule": "floor(train_mean/4)",
        "output_target_points": 4 * input_points,
        "output_rule": "4*floor(train_mean/4)",
        "generation_rounds": 1,
    }


def real3d_ad_resolution(original_points: int) -> Dict[str, Any]:
    original = int(original_points)
    if original < 4:
        raise ValueError(f"Original point count is too small: {original}")
    return {
        "input_points": original // 4,
        "input_rule": "floor(original_points/4)",
        "output_target_points": original,
        "output_rule": "original_points",
        "generation_rounds": 1,
    }


def contains_forbidden_public_token(value: str) -> bool:
    lower = str(value).lower()
    return any(token in lower for token in _FORBIDDEN_PUBLIC_TOKENS)


def _require_absolute_path(row: Mapping[str, Any], field: str) -> Path:
    value = str(row.get(field, "")).strip()
    if not value:
        raise ValueError(f"Blank path: {field}")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"Path must be absolute: {field}={path}")
    if contains_forbidden_public_token(str(path)):
        raise ValueError(f"Forbidden public token in path: {field}={path}")
    return path


def validate_plan_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    require_source_files: bool = False,
) -> List[Dict[str, Any]]:
    normalized = [dict(row) for row in rows]
    if not normalized:
        raise ValueError("Plan contains no rows")

    keys = set()
    output_paths = set()

    for index, row in enumerate(normalized):
        missing = [column for column in PLAN_COLUMNS if column not in row]
        if missing:
            raise ValueError(f"Row {index} missing columns: {missing}")

        key = (
            str(row["dataset"]),
            str(row["subset"]),
            str(row["class_name"]),
            str(row["sample_name"]),
        )
        if key in keys:
            raise ValueError(f"Duplicate plan key: {key}")
        keys.add(key)

        if str(row["plan_version"]) != PLAN_VERSION:
            raise ValueError(f"Unsupported plan version: {row['plan_version']}")
        if row["dataset"] not in {"anomaly_shapenet", "real3d_ad"}:
            raise ValueError(f"Invalid dataset: {row['dataset']}")
        if row["subset"] not in {"pcd", "new_pcd", "full"}:
            raise ValueError(f"Invalid subset: {row['subset']}")
        if row["sample_type"] not in {"normal", "anomalous"}:
            raise ValueError(f"Invalid sample_type: {row['sample_type']}")

        original = int(row["original_points"])
        input_points = int(row["input_points"])
        target = int(row["output_target_points"])
        rounds = int(row["generation_rounds"])
        if not (0 < input_points < original):
            raise ValueError(
                f"Invalid input/original points: {input_points}/{original}"
            )
        if rounds != 1:
            raise ValueError("generation_rounds must equal 1")

        if row["dataset"] == "anomaly_shapenet":
            counts = [
                int(value)
                for value in str(row["train_point_counts"]).split(";")
                if str(value).strip()
            ]
            protocol = anomaly_shapenet_resolution(counts)
        else:
            protocol = real3d_ad_resolution(original)

        for field in (
            "input_points",
            "input_rule",
            "output_target_points",
            "output_rule",
            "generation_rounds",
        ):
            if str(row[field]) != str(protocol[field]):
                raise ValueError(
                    f"Protocol mismatch in {field}: "
                    f"row={row[field]}, expected={protocol[field]}"
                )

        source_test = _require_absolute_path(row, "source_test_path")
        source_gt_value = str(row["source_gt_path"]).strip()
        if require_source_files and not source_test.is_file():
            raise FileNotFoundError(source_test)
        if int(row["gt_required"]):
            if not source_gt_value:
                raise ValueError("An anomalous row requires source_gt_path")
            source_gt = Path(source_gt_value)
            if not source_gt.is_absolute():
                raise ValueError(f"GT path must be absolute: {source_gt}")
            if require_source_files and not source_gt.is_file():
                raise FileNotFoundError(source_gt)

        for field in OUTPUT_PATH_COLUMNS:
            path = _require_absolute_path(row, field)
            value = str(path)
            if value in output_paths:
                raise ValueError(f"Duplicate output path: {value}")
            output_paths.add(value)

    return normalized


def write_plan_csv(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    validated = validate_plan_rows(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=PLAN_COLUMNS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(validated)


def read_plan_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return validate_plan_rows(rows)
