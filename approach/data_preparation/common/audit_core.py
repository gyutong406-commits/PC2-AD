"""Shared structural and semantic audit functions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .gt_alignment import build_aligned_gt
from .output_writer import validate_output_arrays
from .pcd_io import read_pcd_points

FROZEN_SOURCES = {
    "S8": "028428c7189083a70bbff96bd3f69589c4eca56f5e73f1b7220412e8caa7c7cf",
    "S9": "10a17f9d537df51ce21625d32ed58fc1b609404086fb9ba14167c537ae41337a",
}


def load_metadata(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise RuntimeError(f"Metadata root must be an object: {path}")
    return data


def _load_original_and_gt(row: Mapping[str, Any]):
    if str(row["dataset"]) == "real3d_ad":
        from ..real3d_ad.canonical import load_canonical_sample

        (
            original,
            aligned_gt,
            report,
            _,
            _,
        ) = load_canonical_sample(row)

        return original, aligned_gt, report

    original = read_pcd_points(
        Path(str(row["source_test_path"]))
    )

    normal = str(row["sample_type"]) == "normal"
    gt_path_value = str(row["source_gt_path"]).strip()

    aligned_gt, report = build_aligned_gt(
        original,
        normal=normal,
        gt_path=Path(gt_path_value) if gt_path_value else None,
        delimiter=(
            ","
            if row["gt_format"] == "comma_xyz_label"
            else None
        ),
        tolerance=float(row["gt_match_tolerance"]),
        n_jobs=1,
    )

    return original, aligned_gt, report


def audit_sample(
    row: Mapping[str, Any],
    *,
    recomputed_fps_indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    paths = {
        "test_input": Path(str(row["test_input_path"])),
        "gt_projected": Path(str(row["gt_projected_path"])),
        "fps_indices": Path(str(row["fps_indices_path"])),
        "source_index": Path(str(row["source_index_path"])),
        "is_input_point": Path(str(row["is_input_point_path"])),
        "round_id": Path(str(row["round_id_path"])),
        "metadata": Path(str(row["metadata_path"])),
    }

    exists = {key: path.is_file() for key, path in paths.items()}
    if not any(exists.values()):
        return {"scan_status": "missing", "error": "all outputs missing"}
    if not all(exists.values()):
        missing = [key for key, value in exists.items() if not value]
        return {
            "scan_status": "partial",
            "error": f"missing outputs: {missing}",
        }

    try:
        original, aligned_gt, report = _load_original_and_gt(row)

        indices = np.load(paths["fps_indices"], allow_pickle=False)
        sparse = read_pcd_points(paths["test_input"])
        projected = np.load(paths["gt_projected"], allow_pickle=False)
        source = np.load(paths["source_index"], allow_pickle=False)
        input_flags = np.load(paths["is_input_point"], allow_pickle=False)
        rounds = np.load(paths["round_id"], allow_pickle=False)

        validate_output_arrays(
            original,
            aligned_gt,
            indices,
            sparse,
            projected,
            source,
            input_flags,
            rounds,
        )

        if len(indices) != int(row["input_points"]):
            raise RuntimeError("Saved FPS count does not match the plan")
        if recomputed_fps_indices is not None and not np.array_equal(
            indices, np.asarray(recomputed_fps_indices, dtype=np.int64)
        ):
            raise RuntimeError("Saved FPS indices are not reproducible")

        metadata = load_metadata(paths["metadata"])
        identity_fields = (
            "dataset",
            "subset",
            "class_name",
            "sample_name",
            "original_points",
            "input_points",
            "output_target_points",
            "generation_rounds",
        )
        for field in identity_fields:
            if str(metadata.get(field)) != str(row[field]):
                raise RuntimeError(
                    f"Metadata mismatch in {field}: "
                    f"{metadata.get(field)} != {row[field]}"
                )

        if int(metadata.get("gt_positive_count", -1)) != int(projected.sum()):
            raise RuntimeError("Metadata positive-count mismatch")
        if not report.bijective:
            raise RuntimeError("GT alignment report is not bijective")

        return {
            "scan_status": "complete",
            "error": "",
            "input_points": len(indices),
            "gt_positive_count": int(projected.sum()),
        }
    except Exception as exc:
        return {
            "scan_status": "invalid",
            "error": f"{type(exc).__name__}: {exc}",
        }
