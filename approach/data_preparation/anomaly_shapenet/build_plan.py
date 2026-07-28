"""Build a formal Anomaly-ShapeNet plan without modifying source data."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

from ..common.pcd_io import read_pcd_point_count
from ..common.plan_schema import (
    PLAN_VERSION,
    anomaly_shapenet_resolution,
    validate_plan_rows,
    write_plan_csv,
)

FROZEN_SOURCES = {
    "S1": "6272b06dd2be096cab469c32ab77d921ff93dfa53d225122e548cf9f0e4a36d0",
    "S3": "f83381198ea9574f8c59b2d2a91c9b2c64049af879c5f4a5df329267a3096a1d",
    "S4": "c26331ebf6e73fa3d2bb7ab3ebeb5cba84bdc2313a324b344dec1478efecf489",
    "S5": "196b59628cd71b7d9cf0c7bf3b315bff55be4cd86cbb8f16d8ac6743be1fda62",
}


def is_normal_sample(name: str) -> bool:
    lower = name.lower()
    return "positive" in lower or re.search(r"(^|_)good(?:_|$)", lower) is not None


def output_paths(output_root: Path, subset: str, class_name: str, stem: str):
    base = Path(output_root) / "anomaly_shapenet" / subset / class_name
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
    subset: str,
    fps_seed: int = 42,
    fps_block_size: int = 4096,
    fps_batch_size: int = 16,
    morton_bits: int = 21,
    gt_match_tolerance: float = 1e-6,
) -> List[Dict[str, object]]:
    if subset not in {"pcd", "new_pcd"}:
        raise ValueError(f"Invalid subset: {subset}")
    dataset_root = Path(dataset_root).resolve()
    rows: List[Dict[str, object]] = []

    class_dirs = sorted(
        path for path in dataset_root.iterdir()
        if path.is_dir() and (path / "train").is_dir() and (path / "test").is_dir()
    )
    for class_dir in class_dirs:
        train_files = sorted((class_dir / "train").glob("*.pcd"))
        if not train_files:
            raise RuntimeError(f"No train PCD files: {class_dir}")
        train_counts = [read_pcd_point_count(path) for path in train_files]
        protocol = anomaly_shapenet_resolution(train_counts)

        for test_path in sorted((class_dir / "test").glob("*.pcd")):
            normal = is_normal_sample(test_path.name)
            gt_path = class_dir / "GT" / f"{test_path.stem}.txt"
            if not normal and not gt_path.is_file():
                raise FileNotFoundError(gt_path)
            original_points = read_pcd_point_count(test_path)
            row: Dict[str, object] = {
                "plan_version": PLAN_VERSION,
                "dataset": "anomaly_shapenet",
                "subset": subset,
                "class_name": class_dir.name,
                "sample_name": test_path.name,
                "sample_stem": test_path.stem,
                "sample_type": "normal" if normal else "anomalous",
                "source_test_path": str(test_path.resolve()),
                "source_gt_path": "" if normal else str(gt_path.resolve()),
                "original_points": original_points,
                "gt_required": 0 if normal else 1,
                "gt_format": "comma_xyz_label",
                "train_sample_count": protocol["train_sample_count"],
                "train_point_counts": ";".join(map(str, train_counts)),
                "train_point_sum": protocol["train_point_sum"],
                "train_mean_points": protocol["train_mean_points"],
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
            row.update(output_paths(output_root, subset, class_dir.name, test_path.stem))
            rows.append(row)

    return validate_plan_rows(rows, require_source_files=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True, type=Path)
    parser.add_argument("--output_root", required=True, type=Path)
    parser.add_argument("--subset", required=True, choices=["pcd", "new_pcd"])
    parser.add_argument("--plan_csv", required=True, type=Path)
    args = parser.parse_args()
    rows = build_plan_rows(args.dataset_root, args.output_root, subset=args.subset)
    write_plan_csv(rows, args.plan_csv)
    print(f"PLAN_ROWS={len(rows)}")
    print(f"PLAN_CSV={args.plan_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
