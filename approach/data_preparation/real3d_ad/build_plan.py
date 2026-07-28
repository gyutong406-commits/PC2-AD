"""Build a formal Real3D-AD per-sample quarter-resolution plan."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

from ..common.pcd_io import read_pcd_point_count
from .canonical import read_gt_point_count
from ..common.plan_schema import (
    PLAN_VERSION,
    real3d_ad_resolution,
    validate_plan_rows,
    write_plan_csv,
)

FROZEN_SOURCES = {
    "S2": "b6ee4c33f6ff69864c176a0a5ae80c254dec83a98a0592d310b3067c09d36f31",
    "S6": "044619ad68b7dd87634b7d688d0d72326b1959222d03c8c11e7aa57effd5ae50",
}


def is_normal_sample(name: str) -> bool:
    stem = Path(name).stem.lower()
    return re.search(r"(^|_)good(?:_|$)", stem) is not None


def output_paths(output_root: Path, class_name: str, stem: str):
    base = Path(output_root) / "real3d_ad" / class_name
    return {
        "test_input_path": str((base / "test_input" / f"{stem}.pcd").resolve()),
        "gt_projected_path": str((base / "gt_projected" / f"{stem}.npy").resolve()),
        "fps_indices_path": str((base / "fps_indices" / f"{stem}.npy").resolve()),
        "source_index_path": str((base / "source_index" / f"{stem}.npy").resolve()),
        "is_input_point_path": str((base / "is_input_point" / f"{stem}.npy").resolve()),
        "round_id_path": str((base / "round_id" / f"{stem}.npy").resolve()),
        "metadata_path": str((base / "metadata" / f"{stem}.json").resolve()),
    }


def build_plan_rows(
    dataset_root: Path,
    output_root: Path,
    *,
    fps_seed: int = 42,
    fps_block_size: int = 4096,
    fps_batch_size: int = 16,
    morton_bits: int = 21,
    gt_match_tolerance: float = 1e-6,
) -> List[Dict[str, object]]:
    dataset_root = Path(dataset_root).resolve()
    rows: List[Dict[str, object]] = []

    class_dirs = sorted(
        path for path in dataset_root.iterdir()
        if path.is_dir() and (path / "train").is_dir() and (path / "test").is_dir()
    )
    for class_dir in class_dirs:
        train_files = sorted((class_dir / "train").glob("*.pcd"))
        train_counts = [read_pcd_point_count(path) for path in train_files]

        for test_path in sorted((class_dir / "test").glob("*.pcd")):
            normal = is_normal_sample(test_path.name)
            gt_path = class_dir / "gt" / f"{test_path.stem}.txt"
            if not normal and not gt_path.is_file():
                raise FileNotFoundError(gt_path)

            original_points = (
                read_pcd_point_count(test_path)
                if normal
                else read_gt_point_count(gt_path)
            )
            protocol = real3d_ad_resolution(original_points)
            row: Dict[str, object] = {
                "plan_version": PLAN_VERSION,
                "dataset": "real3d_ad",
                "subset": "full",
                "class_name": class_dir.name,
                "sample_name": test_path.name,
                "sample_stem": test_path.stem,
                "sample_type": "normal" if normal else "anomalous",
                "source_test_path": str(test_path.resolve()),
                "source_gt_path": "" if normal else str(gt_path.resolve()),
                "original_points": original_points,
                "gt_required": 0 if normal else 1,
                "gt_format": "whitespace_xyz_label",
                "train_sample_count": len(train_counts),
                "train_point_counts": ";".join(map(str, train_counts)),
                "train_point_sum": sum(train_counts),
                "train_mean_points": (
                    sum(train_counts) / len(train_counts) if train_counts else ""
                ),
                "input_points": protocol["input_points"],
                "input_rule": protocol["input_rule"],
                "output_target_points": protocol["output_target_points"],
                "output_rule": protocol["output_rule"],
                "generation_rounds": protocol["generation_rounds"],
                "fps_method": "hierarchical_spatial_fps",
                "fps_seed": fps_seed,
                "fps_block_size": fps_block_size,
                "fps_batch_size": fps_batch_size,
                "morton_bits": morton_bits,
                "gt_match_tolerance": gt_match_tolerance,
                "require_bijective_match": 1,
                "require_unique_indices": 1,
                "require_complete_coverage": 1,
                "plan_status": "ready",
                "plan_error": "",
                "note": "",
            }
            row.update(output_paths(output_root, class_dir.name, test_path.stem))
            rows.append(row)

    return validate_plan_rows(rows, require_source_files=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True, type=Path)
    parser.add_argument("--output_root", required=True, type=Path)
    parser.add_argument("--plan_csv", required=True, type=Path)
    args = parser.parse_args()
    rows = build_plan_rows(args.dataset_root, args.output_root)
    write_plan_csv(rows, args.plan_csv)
    print(f"PLAN_ROWS={len(rows)}")
    print(f"PLAN_CSV={args.plan_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
