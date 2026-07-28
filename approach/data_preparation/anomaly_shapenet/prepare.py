"""Prepare Anomaly-ShapeNet sparse inputs from a reviewed formal plan."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import numpy as np

from ..common.fps_sampling import (
    GradPUFPSBackend,
    hierarchical_spatial_fps_indices,
)
from ..common.gt_alignment import build_aligned_gt
from ..common.output_writer import write_sample_outputs
from ..common.pcd_io import read_pcd_points
from ..common.plan_schema import read_plan_csv


def row_output_paths(row: Mapping[str, Any]):
    return {
        "test_input": Path(str(row["test_input_path"])),
        "gt_projected": Path(str(row["gt_projected_path"])),
        "fps_indices": Path(str(row["fps_indices_path"])),
        "source_index": Path(str(row["source_index_path"])),
        "is_input_point": Path(str(row["is_input_point_path"])),
        "round_id": Path(str(row["round_id_path"])),
        "metadata": Path(str(row["metadata_path"])),
    }


def prepare_row(
    row: Mapping[str, Any],
    *,
    backend,
    gt_jobs: int = 1,
    verify_atol: float = 1e-6,
) -> Dict[str, Any]:
    original = read_pcd_points(Path(str(row["source_test_path"])))
    if len(original) != int(row["original_points"]):
        raise RuntimeError("Original PCD point count differs from the plan")

    normal = str(row["sample_type"]) == "normal"
    gt_value = str(row["source_gt_path"]).strip()
    aligned_gt, gt_report = build_aligned_gt(
        original,
        normal=normal,
        gt_path=Path(gt_value) if gt_value else None,
        delimiter="," if row["gt_format"] == "comma_xyz_label" else None,
        tolerance=float(row["gt_match_tolerance"]),
        n_jobs=gt_jobs,
    )

    indices, fps_stats = hierarchical_spatial_fps_indices(
        original,
        int(row["input_points"]),
        backend,
        int(row["fps_block_size"]),
        int(row["fps_batch_size"]),
        int(row["morton_bits"]),
    )

    projected = aligned_gt[indices]
    metadata = {
        "plan_version": str(row["plan_version"]),
        "dataset": str(row["dataset"]),
        "subset": str(row["subset"]),
        "class_name": str(row["class_name"]),
        "sample_name": str(row["sample_name"]),
        "sample_type": str(row["sample_type"]),
        "source_test_path": str(row["source_test_path"]),
        "source_gt_path": str(row["source_gt_path"]),
        "original_points": int(row["original_points"]),
        "input_points": int(row["input_points"]),
        "input_rule": str(row["input_rule"]),
        "output_target_points": int(row["output_target_points"]),
        "output_rule": str(row["output_rule"]),
        "generation_rounds": int(row["generation_rounds"]),
        "gt_match_tolerance": float(row["gt_match_tolerance"]),
        "gt_alignment": gt_report.to_dict(),
        "gt_positive_count": int(projected.sum()),
        "fps": fps_stats,
    }

    write_sample_outputs(
        original_xyz=original,
        aligned_gt=aligned_gt,
        fps_indices=indices,
        paths=row_output_paths(row),
        metadata=metadata,
        verify_atol=verify_atol,
    )
    return metadata


def run_plan(
    plan_csv: Path,
    *,
    gradpu_root: Path,
    gpu_id: int,
    gt_jobs: int = 1,
    only_class: str = "",
    only_sample: str = "",
) -> int:
    rows = read_plan_csv(plan_csv)
    backend = GradPUFPSBackend(gradpu_root, gpu_id, seed=42)
    selected = [
        row for row in rows
        if (not only_class or row["class_name"] == only_class)
        and (not only_sample or row["sample_name"] == only_sample)
    ]
    for index, row in enumerate(selected, start=1):
        prepare_row(row, backend=backend, gt_jobs=gt_jobs)
        print(
            f"PREPARED={index}/{len(selected)} "
            f"{row['class_name']}/{row['sample_name']}",
            flush=True,
        )
    return len(selected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan_csv", required=True, type=Path)
    parser.add_argument("--gradpu_root", required=True, type=Path)
    parser.add_argument("--gpu_id", required=True, type=int)
    parser.add_argument("--gt_jobs", type=int, default=1)
    parser.add_argument("--only_class", default="")
    parser.add_argument("--only_sample", default="")
    args = parser.parse_args()
    count = run_plan(
        args.plan_csv,
        gradpu_root=args.gradpu_root,
        gpu_id=args.gpu_id,
        gt_jobs=args.gt_jobs,
        only_class=args.only_class,
        only_sample=args.only_sample,
    )
    print(f"PREPARED_TOTAL={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
