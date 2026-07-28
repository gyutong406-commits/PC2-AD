from __future__ import annotations

import argparse
import csv
import hashlib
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
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from approach.train.candidate_generator.backend import (
    multi_gpu_gradpu_upsample_once,
    start_patch_workers,
    stop_patch_workers,
)
from approach.train.datasets.registry import (
    build_dataset_registry,
)


PATCH_KEY = "patch_1024"
TRAIN_H5_NAME = "train_normality_patches.h5"
VALIDATION_H5_NAME = "validation_normality_patches.h5"
GENERATOR_DATASET = "pu1k"
UPSAMPLING_RATE = 4
PATCH_POINTS = 1024
PATCH_RATE = 3


class NormalityDataError(RuntimeError):
    pass


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build shared normality patch data from normal "
            "training point clouds."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--candidate_checkpoint",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="",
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


def load_config(
    path: Path,
) -> Mapping[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        value = yaml.safe_load(handle)

    if not isinstance(value, dict):
        raise NormalityDataError(
            f"configuration must be a mapping: {path}"
        )

    return value


def resolve_repository_path(
    root: Path,
    value: str,
) -> Path:
    path = (root / value).resolve()

    if path != root and root not in path.parents:
        raise NormalityDataError(
            f"path escapes repository: {value}"
        )

    return path


def parse_gpu_ids(value: str) -> List[int]:
    values = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]

    gpu_ids = [
        int(item)
        for item in values
    ]

    if len(gpu_ids) != len(set(gpu_ids)):
        raise NormalityDataError(
            "duplicate GPU identifiers are not allowed"
        )

    if any(gpu_id < 0 for gpu_id in gpu_ids):
        raise NormalityDataError(
            "GPU identifiers must be non-negative"
        )

    return gpu_ids


def parse_classes(
    value: str,
) -> Optional[List[str]]:
    classes = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]
    return classes or None


def filter_samples(
    samples: Sequence[Any],
    selected_classes: Optional[Sequence[str]],
) -> List[Any]:
    result = list(samples)

    if selected_classes is None:
        return result

    available = {
        sample.class_name
        for sample in result
    }
    requested = set(selected_classes)
    unknown = sorted(
        requested - available
    )

    if unknown:
        raise NormalityDataError(
            f"unknown classes: {unknown}"
        )

    return [
        sample
        for sample in result
        if sample.class_name in requested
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
                round(
                    len(samples)
                    * validation_ratio
                )
            )
            validation_count = max(
                1,
                min(
                    validation_count,
                    len(samples) - 1,
                ),
            )

        validation_paths = {
            sample.absolute_path
            for sample in samples[
                :validation_count
            ]
        }

        for sample in samples:
            split_map[sample.absolute_path] = (
                "val"
                if sample.absolute_path
                in validation_paths
                else "train"
            )

    return split_map


def generator_arguments() -> SimpleNamespace:
    return SimpleNamespace(
        num_points=256,
        up_rate=UPSAMPLING_RATE,
        patch_rate=PATCH_RATE,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(
                4 * 1024 * 1024
            ),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def validate_stage(
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    stages = config.get("stages")

    if not isinstance(stages, dict):
        raise NormalityDataError(
            "missing configuration section: stages"
        )

    stage = stages.get("normality_data")

    if not isinstance(stage, dict):
        raise NormalityDataError(
            "missing configuration section: "
            "stages.normality_data"
        )

    expected = {
        "implementation": "shared",
        "patch_key": PATCH_KEY,
        "patch_points": PATCH_POINTS,
        "validation_ratio": 0.2,
        "seed": 42,
        "overwrite": False,
    }

    for key, expected_value in expected.items():
        actual = stage.get(key)

        if actual != expected_value:
            raise NormalityDataError(
                f"normality_data.{key}: "
                f"expected {expected_value!r}, "
                f"received {actual!r}"
            )

    return stage


def validate_candidate_checkpoint_path(
    config: Mapping[str, Any],
    checkpoint: Path,
    require_exists: bool,
) -> Dict[str, Any]:
    root = repository_root()
    checkpoint = checkpoint.resolve()

    if checkpoint != root and root not in checkpoint.parents:
        raise NormalityDataError(
            "candidate checkpoint is outside repository"
        )

    candidate_stage = config["stages"][
        "candidate_generator"
    ]
    output_root_value = candidate_stage.get(
        "output_root"
    )

    if not isinstance(output_root_value, str):
        raise NormalityDataError(
            "candidate_generator.output_root "
            "must be a string"
        )

    candidate_output_root = resolve_repository_path(
        root,
        output_root_value,
    )

    inside_output_root = (
        checkpoint != candidate_output_root
        and candidate_output_root in checkpoint.parents
    )

    relative_parts: List[str] = []

    if inside_output_root:
        relative_parts = list(
            checkpoint.relative_to(
                candidate_output_root
            ).parts
        )

    expected_layout = (
        inside_output_root
        and len(relative_parts) == 3
        and relative_parts[1] == "checkpoints"
        and relative_parts[2] == "best.pth"
    )

    if require_exists and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    if require_exists and not expected_layout:
        raise NormalityDataError(
            "candidate checkpoint must follow "
            "<output_root>/<run_id>/checkpoints/best.pth"
        )

    return {
        "path": str(checkpoint.relative_to(root)),
        "exists": checkpoint.is_file(),
        "inside_candidate_output_root": inside_output_root,
        "expected_layout": expected_layout,
        "filename": checkpoint.name,
        "sha256": (
            sha256_file(checkpoint)
            if checkpoint.is_file()
            else None
        ),
    }


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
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

def fps_select(points_np: np.ndarray, target: int, device: str) -> np.ndarray:
    from approach.train.candidate_generator.vendor.gradpu.models.utils import FPS

    if target <= 0:
        raise ValueError(f"target must be positive, got {target}")
    if points_np.shape[0] < target:
        raise ValueError(f"target {target} > point count {points_np.shape[0]}")
    if points_np.shape[0] == target:
        return points_np.astype(np.float32).copy()

    with torch.no_grad():
        pts = torch.from_numpy(points_np).float().to(device)
        pts = rearrange(pts, "n c -> 1 c n").contiguous()
        sampled = FPS(pts, target)
        sampled = rearrange(sampled.squeeze(0), "c n -> n c").contiguous()

    return sampled.detach().cpu().numpy().astype(np.float32)

def normalize_patches(patches_global: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize each patch by its own centroid and furthest distance.

    Args:
      patches_global: [B, K, 3]

    Returns:
      patches_norm:    [B, K, 3]
      patch_centroid:  [B, 3]
      patch_furthest:  [B]
    """
    if patches_global.ndim != 3 or patches_global.shape[-1] != 3:
        raise ValueError(f"Bad patches_global shape: {patches_global.shape}")

    patch_centroid = patches_global.mean(axis=1).astype(np.float32)
    centered = patches_global - patch_centroid[:, None, :]
    dist = np.linalg.norm(centered, axis=2)
    patch_furthest = np.maximum(dist.max(axis=1), 1e-12).astype(np.float32)
    patches_norm = centered / patch_furthest[:, None, None]

    return patches_norm.astype(np.float32), patch_centroid.astype(np.float32), patch_furthest.astype(np.float32)

def extract_normality_patches_from_refined_cloud(
    refined_cloud: np.ndarray,
    generator_args,
    device: str,
    patch_size: int = 1024,
    debug_max_patches_per_cloud: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Extract normality normal patch_1024 from one frozen-candidate generator refined full4x cloud.

    Returns:
      patch_norm      [B, 1024, 3]
      seed_xyz        [B, 3]
      patch_centroid  [B, 3]
      patch_furthest  [B]
      stats           dict
    """
    refined_cloud = np.asarray(refined_cloud, dtype=np.float32)

    if refined_cloud.ndim != 2 or refined_cloud.shape[1] != 3:
        raise ValueError(f"Bad refined_cloud shape: {refined_cloud.shape}")
    if refined_cloud.shape[0] < int(patch_size):
        raise ValueError(f"refined_cloud points {refined_cloud.shape[0]} < patch_size {patch_size}")

    candidate_total = int(refined_cloud.shape[0])
    patch_pts_num = int(patch_size)

    patch_rate = int(getattr(generator_args, "patch_rate", 1))
    sample_num = int(candidate_total / patch_pts_num * patch_rate)
    if sample_num <= 0:
        sample_num = 1

    if debug_max_patches_per_cloud > 0:
        sample_num = min(sample_num, int(debug_max_patches_per_cloud))

    sample_num = min(sample_num, candidate_total)

    seed_xyz = fps_select(refined_cloud, sample_num, device=device).astype(np.float32)

    nn = NearestNeighbors(n_neighbors=patch_pts_num, algorithm="auto")
    nn.fit(refined_cloud)
    patch_idx = nn.kneighbors(seed_xyz, return_distance=False)
    patches_global = refined_cloud[patch_idx].astype(np.float32)

    patch_norm, patch_centroid, patch_furthest = normalize_patches(patches_global)

    stats = {
        "refined_points": int(candidate_total),
        "patch_pts_num": int(patch_pts_num),
        "sample_num": int(sample_num),
        "num_patches": int(patch_norm.shape[0]),
        "patch_rate": int(patch_rate),
    }
    return patch_norm, seed_xyz, patch_centroid, patch_furthest, stats

def build_normality_patches_for_one_cloud(
    raw_points: np.ndarray,
    generator_args,
    generator_dataset: str,
    worker_pool: Dict,
    fps_device: str,
    sample_tag: str,
    patch_size: int = 1024,
    up_rate: int = 4,
    debug_max_patches_per_cloud: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """
    raw normal train cloud
      -> sparse_input by FPS to A//4
      -> frozen Current candidate generator refined full4x cloud
      -> normality patch_1024 samples
    """
    raw_points = np.asarray(raw_points, dtype=np.float32)

    a_points = int(raw_points.shape[0])
    c_points = a_points // int(up_rate)

    if c_points < 1:
        raise ValueError(f"A//{up_rate} is invalid: A={a_points}, C={c_points}")
    if c_points < int(generator_args.num_points):
        raise ValueError(
            f"C=A//{up_rate} too small for stable Grad-PU input: A={a_points}, C={c_points}, "
            f"num_points={int(generator_args.num_points)}"
        )
    if a_points < int(patch_size):
        raise ValueError(f"raw point count A={a_points} < patch_size={patch_size}")

    sparse_input = fps_select(raw_points, c_points, device=fps_device).astype(np.float32)

    refined_cloud = multi_gpu_gradpu_upsample_once(
        points_np=sparse_input,
        up_rate=int(up_rate),
        dataset_name=generator_dataset,
        worker_pool=worker_pool,
        sample_tag=sample_tag,
    ).astype(np.float32)

    patch_norm, seed_xyz, patch_centroid, patch_furthest, patch_stats = extract_normality_patches_from_refined_cloud(
        refined_cloud=refined_cloud,
        generator_args=generator_args,
        device=fps_device,
        patch_size=patch_size,
        debug_max_patches_per_cloud=debug_max_patches_per_cloud,
    )

    stats = {
        "raw_points": int(a_points),
        "sparse_input_C": int(c_points),
        "up_rate": int(up_rate),
        **patch_stats,
    }

    return patch_norm, seed_xyz, patch_centroid, patch_furthest, stats

def init_split_buffers() -> Dict[str, Dict[str, list]]:
    return {
        "train": {
            "patch_1024": [],
            "seed_xyz": [],
            "patch_centroid": [],
            "patch_furthest": [],
            "class_name": [],
            "sample_name": [],
            "patch_idx": [],
        },
        "val": {
            "patch_1024": [],
            "seed_xyz": [],
            "patch_centroid": [],
            "patch_furthest": [],
            "class_name": [],
            "sample_name": [],
            "patch_idx": [],
        },
    }

def append_to_split_buffer(
    split_buffers: Dict[str, Dict[str, list]],
    split: str,
    patch_1024: np.ndarray,
    seed_xyz: np.ndarray,
    patch_centroid: np.ndarray,
    patch_furthest: np.ndarray,
    class_name: str,
    sample_name: str,
) -> None:
    n = int(patch_1024.shape[0])

    split_buffers[split]["patch_1024"].append(patch_1024.astype(np.float32))
    split_buffers[split]["seed_xyz"].append(seed_xyz.astype(np.float32))
    split_buffers[split]["patch_centroid"].append(patch_centroid.astype(np.float32))
    split_buffers[split]["patch_furthest"].append(patch_furthest.astype(np.float32))

    split_buffers[split]["class_name"].extend([class_name] * n)
    split_buffers[split]["sample_name"].extend([sample_name] * n)
    split_buffers[split]["patch_idx"].extend(list(range(n)))

def materialize_split_buffer(buf: Dict[str, list], patch_size: int) -> Dict[str, np.ndarray | List[str]]:
    if buf["patch_1024"]:
        patch_1024 = np.concatenate(buf["patch_1024"], axis=0).astype(np.float32)
        seed_xyz = np.concatenate(buf["seed_xyz"], axis=0).astype(np.float32)
        patch_centroid = np.concatenate(buf["patch_centroid"], axis=0).astype(np.float32)
        patch_furthest = np.concatenate(buf["patch_furthest"], axis=0).astype(np.float32)
    else:
        patch_1024 = np.zeros((0, patch_size, 3), dtype=np.float32)
        seed_xyz = np.zeros((0, 3), dtype=np.float32)
        patch_centroid = np.zeros((0, 3), dtype=np.float32)
        patch_furthest = np.zeros((0,), dtype=np.float32)

    return {
        "patch_1024": patch_1024,
        "seed_xyz": seed_xyz,
        "patch_centroid": patch_centroid,
        "patch_furthest": patch_furthest,
        "class_name": list(buf["class_name"]),
        "sample_name": list(buf["sample_name"]),
        "patch_idx": np.asarray(buf["patch_idx"], dtype=np.int64),
    }

def write_normality_h5(path: Path, data: Dict[str, np.ndarray | List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refuse to overwrite existing H5: {path}")

    patch_1024 = data["patch_1024"]
    seed_xyz = data["seed_xyz"]
    patch_centroid = data["patch_centroid"]
    patch_furthest = data["patch_furthest"]
    class_name = data["class_name"]
    sample_name = data["sample_name"]
    patch_idx = data["patch_idx"]

    n = int(patch_1024.shape[0])
    if seed_xyz.shape[0] != n or patch_centroid.shape[0] != n or patch_furthest.shape[0] != n:
        raise ValueError(
            f"H5 data length mismatch: patch={patch_1024.shape}, seed={seed_xyz.shape}, "
            f"centroid={patch_centroid.shape}, furthest={patch_furthest.shape}"
        )
    if len(class_name) != n or len(sample_name) != n or patch_idx.shape[0] != n:
        raise ValueError(
            f"H5 metadata length mismatch: n={n}, class={len(class_name)}, sample={len(sample_name)}, idx={patch_idx.shape}"
        )

    string_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(path, "w") as f:
        f.create_dataset("patch_1024", data=patch_1024.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("seed_xyz", data=seed_xyz.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("patch_centroid", data=patch_centroid.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("patch_furthest", data=patch_furthest.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("patch_idx", data=patch_idx.astype(np.int64), compression="gzip", compression_opts=4)
        f.create_dataset("class_name", data=np.asarray(class_name, dtype=object), dtype=string_dtype)
        f.create_dataset("sample_name", data=np.asarray(sample_name, dtype=object), dtype=string_dtype)


def build_normality_data(
    config_path: Path,
    candidate_checkpoint: Path,
    gpu_ids: Sequence[int],
    classes: Optional[Sequence[str]] = None,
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
        registry.samples,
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

    output_root_value = stage.get(
        "output_root"
    )

    if not isinstance(output_root_value, str):
        raise NormalityDataError(
            "normality_data.output_root must be a string"
        )

    output_root = resolve_repository_path(
        root,
        output_root_value,
    )

    checkpoint_record = validate_candidate_checkpoint_path(
        config=config,
        checkpoint=candidate_checkpoint,
        require_exists=not validate_only,
    )

    summary: Dict[str, Any] = {
        "dataset": registry.dataset_name,
        "class_count": len(grouped),
        "sample_count": len(samples),
        "registry_sample_count": registry.sample_count,
        "candidate_checkpoint": checkpoint_record,
        "output_root": str(
            output_root.relative_to(root)
        ),
        "patch_key": PATCH_KEY,
        "patch_points": PATCH_POINTS,
        "patch_rate": PATCH_RATE,
        "upsampling_rate": UPSAMPLING_RATE,
        "generator_dataset": GENERATOR_DATASET,
        "validation_ratio": validation_ratio,
        "seed": seed,
        "gpu_ids": list(gpu_ids),
        "train_h5": TRAIN_H5_NAME,
        "validation_h5": VALIDATION_H5_NAME,
        "validate_only": validate_only,
    }

    if validate_only:
        return summary

    if not gpu_ids:
        raise NormalityDataError(
            "at least one GPU identifier is required"
        )

    if not torch.cuda.is_available():
        raise NormalityDataError(
            "CUDA is required"
        )

    visible_count = torch.cuda.device_count()

    for gpu_id in gpu_ids:
        if gpu_id >= visible_count:
            raise NormalityDataError(
                f"GPU {gpu_id} is not visible; "
                f"visible count is {visible_count}"
            )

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

    generator_args = generator_arguments()
    fps_device = f"cuda:{gpu_ids[0]}"

    split_buffers = init_split_buffers()
    sample_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []

    worker_pool = None

    try:
        worker_pool = start_patch_workers(
            ckpt_path=candidate_checkpoint,
            dataset_name=GENERATOR_DATASET,
            gpu_ids=list(gpu_ids),
        )

        for sample in tqdm(
            samples,
            desc=f"normality-data:{registry.dataset_name}",
        ):
            split = split_map[
                sample.absolute_path
            ]
            sample_tag = (
                f"{sample.class_name}/"
                f"{Path(sample.sample_name).stem}"
            )

            try:
                raw_points = read_pcd_points(
                    sample.absolute_path
                )

                (
                    patch_1024,
                    seed_xyz,
                    patch_centroid,
                    patch_furthest,
                    statistics,
                ) = build_normality_patches_for_one_cloud(
                    raw_points=raw_points,
                    generator_args=generator_args,
                    generator_dataset=GENERATOR_DATASET,
                    worker_pool=worker_pool,
                    fps_device=fps_device,
                    sample_tag=sample_tag,
                    patch_size=PATCH_POINTS,
                    up_rate=UPSAMPLING_RATE,
                    debug_max_patches_per_cloud=(
                        max_patches_per_cloud
                    ),
                )

                append_to_split_buffer(
                    split_buffers=split_buffers,
                    split=split,
                    patch_1024=patch_1024,
                    seed_xyz=seed_xyz,
                    patch_centroid=patch_centroid,
                    patch_furthest=patch_furthest,
                    class_name=sample.class_name,
                    sample_name=sample.sample_name,
                )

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

            except Exception as error:
                failure_rows.append(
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

    finally:
        if worker_pool is not None:
            stop_patch_workers(
                worker_pool
            )

    shapes: Dict[str, Any] = {}

    for split in ("train", "val"):
        data = materialize_split_buffer(
            split_buffers[split],
            patch_size=PATCH_POINTS,
        )

        filename = (
            TRAIN_H5_NAME
            if split == "train"
            else VALIDATION_H5_NAME
        )

        write_normality_h5(
            output_root / filename,
            data,
        )

        shapes[split] = {
            key: list(value.shape)
            for key, value in data.items()
            if isinstance(value, np.ndarray)
        }

    write_csv(
        output_root / "sample_manifest.csv",
        sample_rows,
    )
    write_csv(
        output_root / "failed_samples.csv",
        failure_rows,
    )

    summary.update(
        {
            "successful_sample_count": len(sample_rows),
            "failed_sample_count": len(failure_rows),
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

    if failure_rows:
        raise NormalityDataError(
            f"{len(failure_rows)} samples failed; "
            "see failed_samples.csv"
        )

    return summary


def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    args = parse_args(argv)

    summary = build_normality_data(
        config_path=Path(args.config),
        candidate_checkpoint=Path(
            args.candidate_checkpoint
        ),
        gpu_ids=parse_gpu_ids(args.gpus),
        classes=parse_classes(args.classes),
        max_samples=args.max_samples,
        max_patches_per_cloud=(
            args.max_patches_per_cloud
        ),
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
