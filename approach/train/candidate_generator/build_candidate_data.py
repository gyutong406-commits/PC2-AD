from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

import h5py
import numpy as np
import open3d as o3d
import torch
import yaml
from einops import rearrange
from tqdm import tqdm

from approach.train.datasets.registry import build_dataset_registry


INPUT_KEY = "candidate_1024"
TARGET_KEY = "gt_1024"
TRAIN_H5_NAME = "train_candidate_data.h5"
VALIDATION_H5_NAME = "validation_candidate_data.h5"


class CandidateDataError(RuntimeError):
    pass


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build shared candidate-generator refinement data."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max_patches_per_cloud",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
    )
    return parser.parse_args(argv)


def load_config(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)

    if not isinstance(value, dict):
        raise CandidateDataError(
            f"configuration must be a mapping: {path}"
        )

    return value


def resolve_repository_path(
    root: Path,
    value: str,
) -> Path:
    path = (root / value).resolve()

    if path != root and root not in path.parents:
        raise CandidateDataError(
            f"path escapes repository: {value}"
        )

    return path


def selected_class_names(
    value: str,
) -> Optional[List[str]]:
    names = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]
    return names or None


def generator_arguments() -> SimpleNamespace:
    return SimpleNamespace(
        num_points=256,
        up_rate=4,
        patch_rate=3,
    )


def filter_samples(
    registry: Any,
    selected_classes: Optional[Sequence[str]],
) -> List[Any]:
    samples = list(registry.samples)

    if selected_classes is None:
        return samples

    available = {
        sample.class_name
        for sample in samples
    }
    requested = list(selected_classes)
    unknown = sorted(set(requested) - available)

    if unknown:
        raise CandidateDataError(
            f"unknown classes: {unknown}"
        )

    requested_set = set(requested)

    return [
        sample
        for sample in samples
        if sample.class_name in requested_set
    ]


def group_samples(
    samples: Sequence[Any],
) -> Dict[str, List[Any]]:
    grouped: Dict[str, List[Any]] = {}

    for sample in samples:
        grouped.setdefault(
            sample.class_name,
            [],
        ).append(sample)

    return grouped


def split_samples_by_class(
    grouped: Mapping[str, Sequence[Any]],
    validation_ratio: float,
    seed: int,
) -> Dict[Path, str]:
    rng = random.Random(seed)
    split_map: Dict[Path, str] = {}

    for class_name in grouped:
        samples = list(grouped[class_name])
        rng.shuffle(samples)

        validation_count = 0

        if validation_ratio > 0 and len(samples) > 1:
            validation_count = int(
                round(len(samples) * validation_ratio)
            )
            validation_count = max(
                1,
                min(validation_count, len(samples) - 1),
            )

        validation_paths = {
            sample.absolute_path
            for sample in samples[:validation_count]
        }

        for sample in samples:
            split_map[sample.absolute_path] = (
                "validation"
                if sample.absolute_path in validation_paths
                else "train"
            )

    return split_map


def validate_stage(
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    stages = config.get("stages")

    if not isinstance(stages, dict):
        raise CandidateDataError(
            "missing configuration section: stages"
        )

    stage = stages.get("candidate_data")

    if not isinstance(stage, dict):
        raise CandidateDataError(
            "missing configuration section: "
            "stages.candidate_data"
        )

    expected = {
        "implementation": "shared",
        "input_key": INPUT_KEY,
        "target_key": TARGET_KEY,
        "points": 1024,
        "overwrite": False,
    }

    for key, expected_value in expected.items():
        actual = stage.get(key)

        if actual != expected_value:
            raise CandidateDataError(
                f"candidate_data.{key}: "
                f"expected {expected_value!r}, "
                f"received {actual!r}"
            )

    ratio = float(stage.get("validation_ratio", -1))

    if ratio < 0 or ratio >= 1:
        raise CandidateDataError(
            "validation_ratio must be in [0, 1)"
        )

    return stage


def validate_device(value: str) -> torch.device:
    device = torch.device(value)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise CandidateDataError(
            "CUDA was requested but is unavailable"
        )

    return device


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = sorted(
        {
            str(key)
            for row in rows
            for key in row
        }
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def read_pcd_points(path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Bad pcd shape: {path}, shape={pts.shape}")
    if pts.shape[0] == 0:
        raise ValueError(f"Empty pcd: {path}")
    return pts.astype(np.float32)

def fps_select(points_np: np.ndarray, target: int, device: torch.device) -> np.ndarray:
    from approach.train.candidate_generator.vendor.gradpu.models.utils import FPS
    if target <= 0:
        raise ValueError(f"target must be positive, got {target}")
    if points_np.shape[0] < target:
        raise ValueError(f"target {target} > point count {points_np.shape[0]}")
    if points_np.shape[0] == target:
        return points_np.astype(np.float32)
    with torch.no_grad():
        pts = torch.from_numpy(points_np).float().to(device)
        pts = rearrange(pts, "n c -> 1 c n").contiguous()
        sampled = FPS(pts, target)
        sampled = rearrange(sampled.squeeze(0), "c n -> n c").contiguous()
    return sampled.detach().cpu().numpy().astype(np.float32)

def build_candidate_pairs_for_cloud(
    raw_points: np.ndarray,
    generator_args,
    device: torch.device,
    gt_center_mode: str = "seed",
    debug_max_patches_per_cloud: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Return candidate and GT patches as [B,1024,3].

    FPS, interpolation, both KNN stages, gathering and normalization remain
    on the selected CUDA device. Only final arrays are copied to CPU.
    """
    from approach.train.candidate_generator.vendor.gradpu.models.utils import (
        FPS,
        extract_knn_patch,
        midpoint_interpolate,
        normalize_point_cloud,
    )

    a_points = int(raw_points.shape[0])
    c_points = a_points // 4
    patch_pts_num = int(generator_args.num_points * 4)

    if c_points < 1:
        raise ValueError(
            f"A//4 is invalid: A={a_points}, C={c_points}"
        )

    if c_points < int(generator_args.num_points):
        raise ValueError(
            "C=A//4 too small for stable Grad-PU input: "
            f"A={a_points}, C={c_points}"
        )

    if a_points < patch_pts_num:
        raise ValueError(
            f"raw point count A={a_points} "
            f"< patch_pts_num={patch_pts_num}"
        )

    with torch.inference_mode():
        raw_t = torch.from_numpy(
            np.ascontiguousarray(
                raw_points,
                dtype=np.float32,
            )
        ).to(
            device=device,
            dtype=torch.float32,
            non_blocking=False,
        )

        raw_t = rearrange(
            raw_t,
            "n c -> 1 c n",
        ).contiguous()

        sparse_input = FPS(
            raw_t,
            c_points,
        )

        input_norm, input_centroid, input_furthest = (
            normalize_point_cloud(
                sparse_input
            )
        )

        interpolated_norm = midpoint_interpolate(
            generator_args,
            input_norm,
        )

        candidate_total = int(
            interpolated_norm.shape[-1]
        )

        if candidate_total < patch_pts_num:
            raise ValueError(
                f"candidate_total={candidate_total} "
                f"< patch_pts_num={patch_pts_num}; "
                f"A={a_points}, C={c_points}"
            )

        sample_num = int(
            candidate_total
            / patch_pts_num
            * int(generator_args.patch_rate)
        )

        if sample_num <= 0:
            sample_num = 1

        if debug_max_patches_per_cloud > 0:
            sample_num = min(
                sample_num,
                int(debug_max_patches_per_cloud),
            )

        seed = FPS(
            interpolated_norm,
            sample_num,
        )

        candidate_patches_global = extract_knn_patch(
            patch_pts_num,
            interpolated_norm,
            seed,
        )

        (
            candidate_patches_norm,
            patch_centroid,
            patch_furthest,
        ) = normalize_point_cloud(
            candidate_patches_global
        )

        raw_norm = (
            raw_t - input_centroid
        ) / torch.clamp(
            input_furthest,
            min=1e-12,
        )

        if gt_center_mode == "seed":
            gt_query_centers = seed
        elif gt_center_mode == "patch_centroid":
            gt_query_centers = rearrange(
                patch_centroid.squeeze(-1),
                "b c -> 1 c b",
            ).contiguous()
        else:
            raise ValueError(
                "Unsupported gt_center_mode: "
                f"{gt_center_mode}"
            )

        gt_global = extract_knn_patch(
            patch_pts_num,
            raw_norm,
            gt_query_centers,
        )

        gt_norm = (
            gt_global - patch_centroid
        ) / torch.clamp(
            patch_furthest,
            min=1e-12,
        )

        candidate_np = rearrange(
            candidate_patches_norm,
            "b c n -> b n c",
        ).contiguous().cpu().numpy().astype(
            np.float32,
            copy=False,
        )

        gt_np = rearrange(
            gt_norm,
            "b c n -> b n c",
        ).contiguous().cpu().numpy().astype(
            np.float32,
            copy=False,
        )

    if candidate_np.shape != gt_np.shape:
        raise ValueError(
            "candidate/gt shape mismatch: "
            f"{candidate_np.shape} vs {gt_np.shape}"
        )

    if not np.isfinite(candidate_np).all():
        raise ValueError(
            "candidate patches contain NaN/Inf"
        )

    if not np.isfinite(gt_np).all():
        raise ValueError(
            "GT patches contain NaN/Inf"
        )

    statistics = {
        "raw_points": a_points,
        "sparse_input_C": c_points,
        "candidate_total_points": candidate_total,
        "patch_pts_num": patch_pts_num,
        "sample_num": int(sample_num),
        "patch_pairs": int(candidate_np.shape[0]),
        "patch_input_points": int(
            generator_args.num_points
        ),
        "upsampling_rate": int(
            generator_args.up_rate
        ),
        "patch_rate": int(
            generator_args.patch_rate
        ),
        "knn_backend": (
            "gradpu_extract_knn_patch_cuda"
        ),
    }

    return candidate_np, gt_np, statistics

def write_h5(path: Path, candidate: np.ndarray, gt: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refuse to overwrite existing file: {path}")
    if candidate.shape != gt.shape:
        raise ValueError(f"candidate/gt shape mismatch: {candidate.shape} vs {gt.shape}")
    with h5py.File(path, "w") as f:
        f.create_dataset("candidate_1024", data=candidate.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("gt_1024", data=gt.astype(np.float32), compression="gzip", compression_opts=4)


def build_candidate_data(
    config_path: Path,
    classes: Optional[Sequence[str]] = None,
    device_name: str = "cuda:0",
    max_samples: int = 0,
    max_patches_per_cloud: int = 0,
    overwrite: bool = False,
    validate_only: bool = False,
) -> Dict[str, Any]:
    root = repository_root()
    config_path = config_path.resolve()
    config = load_config(config_path)
    stage = validate_stage(config)

    registry = build_dataset_registry(
        config_path,
        repository_root=root,
    )

    samples = filter_samples(
        registry,
        classes,
    )

    if max_samples > 0:
        samples = samples[:max_samples]

    grouped = group_samples(samples)
    validation_ratio = float(
        stage["validation_ratio"]
    )
    seed = int(stage["seed"])

    split_map = split_samples_by_class(
        grouped,
        validation_ratio,
        seed,
    )

    output_value = stage.get("output_root")

    if not isinstance(output_value, str):
        raise CandidateDataError(
            "candidate_data.output_root must be a string"
        )

    output_root = resolve_repository_path(
        root,
        output_value,
    )

    summary: Dict[str, Any] = {
        "dataset": registry.dataset_name,
        "class_count": len(grouped),
        "sample_count": len(samples),
        "registry_sample_count": registry.sample_count,
        "output_root": str(output_root.relative_to(root)),
        "input_key": INPUT_KEY,
        "target_key": TARGET_KEY,
        "train_h5": TRAIN_H5_NAME,
        "validation_h5": VALIDATION_H5_NAME,
        "validation_ratio": validation_ratio,
        "seed": seed,
        "patch_points": 1024,
        "generator_arguments": {
            "num_points": 256,
            "up_rate": 4,
            "patch_rate": 3,
        },
        "validate_only": validate_only,
    }

    if validate_only:
        return summary

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"output already exists: {output_root}"
            )

        shutil.rmtree(output_root)

    output_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = validate_device(device_name)
    generator_args = generator_arguments()

    split_inputs: Dict[str, List[np.ndarray]] = {
        "train": [],
        "validation": [],
    }
    split_targets: Dict[str, List[np.ndarray]] = {
        "train": [],
        "validation": [],
    }

    sample_rows: List[Dict[str, Any]] = []
    patch_rows: List[Dict[str, Any]] = []
    failed_rows: List[Dict[str, Any]] = []

    for sample in tqdm(
        samples,
        desc=f"candidate-data:{registry.dataset_name}",
    ):
        split = split_map[sample.absolute_path]

        try:
            raw_points = read_pcd_points(
                sample.absolute_path
            )

            candidate, target, statistics = (
                build_candidate_pairs_for_cloud(
                    raw_points=raw_points,
                    generator_args=generator_args,
                    device=device,
                    gt_center_mode="seed",
                    debug_max_patches_per_cloud=(
                        max_patches_per_cloud
                    ),
                )
            )

            split_inputs[split].append(candidate)
            split_targets[split].append(target)

            row: Dict[str, Any] = {
                "dataset": registry.dataset_name,
                "class_name": sample.class_name,
                "sample_name": sample.sample_name,
                "sample_path": sample.relative_path,
                "split": split,
                "status": "ok",
            }
            row.update(statistics)
            sample_rows.append(row)

            for patch_index in range(
                int(candidate.shape[0])
            ):
                patch_rows.append(
                    {
                        "dataset": registry.dataset_name,
                        "class_name": sample.class_name,
                        "sample_name": sample.sample_name,
                        "sample_path": sample.relative_path,
                        "split": split,
                        "patch_index": patch_index,
                    }
                )

        except Exception as error:
            failed_rows.append(
                {
                    "dataset": registry.dataset_name,
                    "class_name": sample.class_name,
                    "sample_name": sample.sample_name,
                    "sample_path": sample.relative_path,
                    "split": split,
                    "status": "error",
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )

    shapes: Dict[str, Dict[str, List[int]]] = {}

    for split in ("train", "validation"):
        if split_inputs[split]:
            input_array = np.concatenate(
                split_inputs[split],
                axis=0,
            ).astype(np.float32)

            target_array = np.concatenate(
                split_targets[split],
                axis=0,
            ).astype(np.float32)
        else:
            input_array = np.zeros(
                (0, 1024, 3),
                dtype=np.float32,
            )
            target_array = np.zeros(
                (0, 1024, 3),
                dtype=np.float32,
            )

        filename = (
            TRAIN_H5_NAME
            if split == "train"
            else VALIDATION_H5_NAME
        )

        write_h5(
            output_root / filename,
            input_array,
            target_array,
        )

        shapes[split] = {
            INPUT_KEY: list(input_array.shape),
            TARGET_KEY: list(target_array.shape),
        }

    write_csv(
        output_root / "sample_manifest.csv",
        sample_rows,
    )
    write_csv(
        output_root / "patch_manifest.csv",
        patch_rows,
    )
    write_csv(
        output_root / "failed_samples.csv",
        failed_rows,
    )

    summary.update(
        {
            "successful_sample_count": len(sample_rows),
            "failed_sample_count": len(failed_rows),
            "patch_count": len(patch_rows),
            "shapes": shapes,
        }
    )

    (
        output_root / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    if failed_rows:
        raise CandidateDataError(
            f"{len(failed_rows)} samples failed"
        )

    return summary


def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    args = parse_args(argv)

    summary = build_candidate_data(
        config_path=Path(args.config),
        classes=selected_class_names(args.classes),
        device_name=args.device,
        max_samples=args.max_samples,
        max_patches_per_cloud=args.max_patches_per_cloud,
        overwrite=args.overwrite,
        validate_only=args.validate_only,
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
