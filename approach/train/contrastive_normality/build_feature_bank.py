#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import socket
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.nn import functional as F

try:
    from .contrastive_core import (
        SharedContrastiveModel,
    )
except ImportError:
    from contrastive_core import (
        SharedContrastiveModel,
    )


EXPECTED_FEATURE_SPACE = "normalized_projection"
EXPECTED_FEATURE_DIMENSION = 128
EXPECTED_ENCODER_DIMENSION = 512
EXPECTED_PROJECTION_HIDDEN_DIMENSION = 256
EXPECTED_DISTANCE = "cosine"
EXPECTED_NEAREST_NEIGHBORS = 2
EXPECTED_THRESHOLD_PERCENTILE = 95.0


class FeatureBankError(RuntimeError):
    pass


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Build classwise normal feature banks and distance statistics."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--run_id",
        default="",
        type=str,
    )
    parser.add_argument(
        "--gpus",
        default="",
        type=str,
    )
    parser.add_argument(
        "--feature_batch_size",
        default=512,
        type=int,
    )
    parser.add_argument(
        "--query_batch_size",
        default=512,
        type=int,
    )
    parser.add_argument(
        "--max_samples_per_class",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--max_cross_samples_per_class",
        default=512,
        type=int,
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def decode_h5_string(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")

    return str(value)


def atomic_json(path: Path, data: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise FeatureBankError(
            f"Configuration must be a mapping: {path}"
        )

    return loaded


def resolve_repository_path(
    root: Path,
    value: str,
) -> Path:
    path = Path(value)

    if path.is_absolute():
        return path.resolve()

    return (root / path).resolve()


def parse_gpu_list(
    requested: str,
    configured: Sequence[Any],
) -> List[int]:
    if requested.strip():
        values = [
            item.strip()
            for item in requested.split(",")
            if item.strip()
        ]
    else:
        values = [str(item) for item in configured]

    if not values:
        raise FeatureBankError(
            "At least one GPU must be selected."
        )

    gpus = [int(value) for value in values]

    if len(gpus) != len(set(gpus)):
        raise FeatureBankError(
            f"Duplicate GPU identifiers: {gpus}"
        )

    if any(value < 0 for value in gpus):
        raise FeatureBankError(
            f"Invalid GPU identifiers: {gpus}"
        )

    return gpus


def validate_stage_contract(
    stage: Mapping[str, Any],
) -> None:
    expected = {
        "implementation": "shared",
        "feature_space": EXPECTED_FEATURE_SPACE,
        "feature_dimension": EXPECTED_FEATURE_DIMENSION,
        "distance": EXPECTED_DISTANCE,
        "nearest_neighbors":
            EXPECTED_NEAREST_NEIGHBORS,
        "exclude_self_for_train": True,
        "threshold_percentile":
            EXPECTED_THRESHOLD_PERCENTILE,
        "build_centers": True,
        "build_feature_banks": True,
        "build_distance_statistics": True,
        "build_thresholds": True,
        "build_metadata": True,
    }

    failed = {
        key: {
            "expected": value,
            "actual": stage.get(key),
        }
        for key, value in expected.items()
        if stage.get(key) != value
    }

    if failed:
        raise FeatureBankError(
            "Feature-bank configuration mismatch: "
            + json.dumps(failed, sort_keys=True)
        )


def read_h5_contract(
    path: Path,
    expected_classes: Sequence[str],
) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as handle:
        for key in ["patch_1024", "class_name"]:
            if key not in handle:
                raise FeatureBankError(
                    f"Missing H5 key {key}: {path}"
                )

        patch_shape = tuple(
            handle["patch_1024"].shape
        )
        class_shape = tuple(
            handle["class_name"].shape
        )
        class_values = [
            decode_h5_string(value)
            for value in handle["class_name"][:]
        ]

    if (
        len(patch_shape) != 3
        or patch_shape[1:] != (1024, 3)
    ):
        raise FeatureBankError(
            f"Invalid patch shape {patch_shape}: {path}"
        )

    if class_shape != (patch_shape[0],):
        raise FeatureBankError(
            f"Class shape mismatch {class_shape}: {path}"
        )

    actual_classes = sorted(set(class_values))
    expected_sorted = sorted(expected_classes)

    if actual_classes != expected_sorted:
        raise FeatureBankError(
            "H5 class set mismatch: "
            f"expected={expected_sorted}, "
            f"actual={actual_classes}"
        )

    counts = Counter(class_values)

    if any(counts[name] < 2 for name in expected_classes):
        raise FeatureBankError(
            f"Every class requires at least two patches: {counts}"
        )

    return {
        "path": str(path),
        "patch_shape": list(patch_shape),
        "class_shape": list(class_shape),
        "sample_count": int(patch_shape[0]),
        "class_counts": {
            name: int(counts[name])
            for name in expected_classes
        },
    }


def validate_checkpoint(
    checkpoint_path: Path,
) -> Dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if not isinstance(checkpoint, dict):
        raise FeatureBankError(
            "Checkpoint must contain a dictionary."
        )

    expected_metadata = {
        "feature_type": "z",
        "encoder_dim":
            EXPECTED_ENCODER_DIMENSION,
        "proj_hidden_dim":
            EXPECTED_PROJECTION_HIDDEN_DIMENSION,
        "proj_dim":
            EXPECTED_FEATURE_DIMENSION,
    }

    failed = {
        key: {
            "expected": expected,
            "actual": checkpoint.get(key),
        }
        for key, expected
        in expected_metadata.items()
        if checkpoint.get(key) != expected
    }

    if failed:
        raise FeatureBankError(
            "Checkpoint metadata mismatch: "
            + json.dumps(failed, sort_keys=True)
        )

    model = SharedContrastiveModel(
        encoder_dim=EXPECTED_ENCODER_DIMENSION,
        proj_hidden_dim=(
            EXPECTED_PROJECTION_HIDDEN_DIMENSION
        ),
        proj_dim=EXPECTED_FEATURE_DIMENSION,
    )

    state = checkpoint.get("model_state_dict")

    if not isinstance(state, dict):
        raise FeatureBankError(
            "Checkpoint is missing model_state_dict."
        )

    model.load_state_dict(state, strict=True)

    return {
        "path": str(checkpoint_path),
        "sha256": sha256_file(checkpoint_path),
        "size_bytes": checkpoint_path.stat().st_size,
        "epoch": int(checkpoint.get("epoch", 0)),
        "best_epoch": int(
            checkpoint.get("best_epoch", 0)
        ),
        "best_validation_loss": float(
            checkpoint.get(
                "best_validation_loss",
                checkpoint.get("best_val_loss"),
            )
        ),
        "model_key_count": len(state),
    }


def resolve_configuration(
    arguments: argparse.Namespace,
) -> Dict[str, Any]:
    root = repository_root()
    config_path = resolve_repository_path(
        root,
        arguments.config,
    )
    checkpoint_path = resolve_repository_path(
        root,
        arguments.checkpoint,
    )

    config = load_yaml(config_path)
    dataset = config.get("dataset", {})
    stages = config.get("stages", {})
    execution = config.get("execution", {})
    safety = config.get("safety", {})

    if not isinstance(dataset, dict):
        raise FeatureBankError(
            "dataset configuration must be a mapping."
        )

    if not isinstance(stages, dict):
        raise FeatureBankError(
            "stages configuration must be a mapping."
        )

    normality_data = stages.get(
        "normality_data",
        {},
    )
    feature_bank = stages.get(
        "feature_bank",
        {},
    )

    if not isinstance(normality_data, dict):
        raise FeatureBankError(
            "normality_data stage must be a mapping."
        )

    if not isinstance(feature_bank, dict):
        raise FeatureBankError(
            "feature_bank stage must be a mapping."
        )

    validate_stage_contract(feature_bank)

    classes = dataset.get("classes")

    if (
        not isinstance(classes, list)
        or not classes
        or not all(
            isinstance(value, str) and value
            for value in classes
        )
    ):
        raise FeatureBankError(
            "dataset.classes must be a non-empty list."
        )

    if len(classes) != len(set(classes)):
        raise FeatureBankError(
            "dataset.classes contains duplicates."
        )

    dataset_name = str(dataset.get("name", ""))

    if not dataset_name:
        raise FeatureBankError(
            "dataset.name is required."
        )

    normality_root = resolve_repository_path(
        root,
        str(normality_data["output_root"]),
    )
    train_h5 = (
        normality_root
        / "train_normality_patches.h5"
    )
    validation_h5 = (
        normality_root
        / "validation_normality_patches.h5"
    )

    output_base = resolve_repository_path(
        root,
        str(feature_bank["output_root"]),
    )

    run_id = arguments.run_id.strip()

    if not run_id and not arguments.validate_only:
        raise FeatureBankError(
            "--run_id is required for generation."
        )

    run_root = (
        output_base / run_id
        if run_id
        else output_base / "__validate_only__"
    )

    configured_gpus = execution.get("gpus", [])
    gpus = parse_gpu_list(
        arguments.gpus,
        configured_gpus,
    )

    if safety.get(
        "allow_frozen_checkpoint_write"
    ) is not False:
        raise FeatureBankError(
            "Frozen checkpoint writes must be disabled."
        )

    if safety.get(
        "allow_existing_output_overwrite"
    ) is not False:
        raise FeatureBankError(
            "Existing output overwrite must be disabled."
        )

    if arguments.feature_batch_size < 1:
        raise FeatureBankError(
            "feature_batch_size must be positive."
        )

    if arguments.query_batch_size < 1:
        raise FeatureBankError(
            "query_batch_size must be positive."
        )

    if arguments.max_samples_per_class < 0:
        raise FeatureBankError(
            "max_samples_per_class cannot be negative."
        )

    if arguments.max_cross_samples_per_class < 0:
        raise FeatureBankError(
            "max_cross_samples_per_class cannot be negative."
        )

    train_contract = read_h5_contract(
        train_h5,
        classes,
    )
    validation_contract = read_h5_contract(
        validation_h5,
        classes,
    )
    checkpoint_contract = validate_checkpoint(
        checkpoint_path
    )

    return {
        "repository_root": str(root),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "dataset_name": dataset_name,
        "classes": list(classes),
        "train_h5": str(train_h5),
        "validation_h5": str(validation_h5),
        "output_base": str(output_base),
        "run_id": run_id,
        "run_root": str(run_root),
        "checkpoint": str(checkpoint_path),
        "checkpoint_contract":
            checkpoint_contract,
        "train_contract": train_contract,
        "validation_contract":
            validation_contract,
        "gpus": gpus,
        "world_size": len(gpus),
        "feature_batch_size":
            int(arguments.feature_batch_size),
        "query_batch_size":
            int(arguments.query_batch_size),
        "max_samples_per_class":
            int(arguments.max_samples_per_class),
        "max_cross_samples_per_class":
            int(
                arguments.max_cross_samples_per_class
            ),
        "seed": int(feature_bank.get("seed", 42)),
        "feature_space":
            EXPECTED_FEATURE_SPACE,
        "feature_dimension":
            EXPECTED_FEATURE_DIMENSION,
        "distance": EXPECTED_DISTANCE,
        "nearest_neighbors":
            EXPECTED_NEAREST_NEIGHBORS,
        "exclude_self_for_train": True,
        "threshold_percentile":
            EXPECTED_THRESHOLD_PERCENTILE,
        "execution_mode":
            str(execution.get("mode", "")),
        "distributed_backend":
            str(
                execution.get(
                    "distributed_backend",
                    "",
                )
            ),
    }


def read_class_names(
    handle: h5py.File,
) -> List[str]:
    return [
        decode_h5_string(value)
        for value in handle["class_name"][:]
    ]


def read_optional_strings(
    handle: h5py.File,
    key: str,
    total: int,
) -> List[str]:
    if key not in handle:
        return [
            f"sample_{index:06d}"
            for index in range(total)
        ]

    return [
        decode_h5_string(value)
        for value in handle[key][:]
    ]


def read_optional_indices(
    handle: h5py.File,
    key: str,
    total: int,
) -> np.ndarray:
    if key not in handle:
        return np.arange(
            total,
            dtype=np.int64,
        )

    return handle[key][:].astype(
        np.int64,
        copy=False,
    )


def build_class_index(
    class_names: Sequence[str],
    expected_classes: Sequence[str],
    maximum_per_class: int,
) -> Dict[str, np.ndarray]:
    values = np.asarray(
        class_names,
        dtype=object,
    )
    result = {}

    for class_name in expected_classes:
        indices = np.flatnonzero(
            values == class_name
        ).astype(np.int64)

        if maximum_per_class > 0:
            indices = indices[
                :maximum_per_class
            ]

        if len(indices) < 2:
            raise FeatureBankError(
                f"Class {class_name} has fewer than "
                "two selected training patches."
            )

        result[class_name] = indices

    return result


@torch.no_grad()
def extract_projection_features(
    model: SharedContrastiveModel,
    points_numpy: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> Tuple[torch.Tensor, np.ndarray]:
    points = torch.from_numpy(
        np.ascontiguousarray(points_numpy)
    ).to(
        device=device,
        dtype=torch.float32,
        non_blocking=False,
    )

    normalized_features = []
    raw_norms = []

    for start in range(
        0,
        int(points.shape[0]),
        batch_size,
    ):
        stop = min(
            start + batch_size,
            int(points.shape[0]),
        )
        _, raw_projection = model(
            points[start:stop]
        )
        normalized = F.normalize(
            raw_projection,
            dim=1,
        )

        normalized_features.append(
            normalized
        )
        raw_norms.append(
            raw_projection.norm(dim=1)
        )

    features = torch.cat(
        normalized_features,
        dim=0,
    ).contiguous()
    norms = torch.cat(
        raw_norms,
        dim=0,
    ).detach().cpu().numpy().astype(
        np.float32
    )

    del points

    return features, norms


@torch.no_grad()
def cosine_neighbor_distance(
    query: torch.Tensor,
    bank: torch.Tensor,
    nearest_neighbors: int,
    query_batch_size: int,
    self_indices: torch.Tensor | None,
) -> Tuple[np.ndarray, np.ndarray]:
    if query.ndim != 2 or bank.ndim != 2:
        raise FeatureBankError(
            "Query and bank must be matrices."
        )

    if query.shape[1] != bank.shape[1]:
        raise FeatureBankError(
            "Query and bank dimensions differ."
        )

    available = int(bank.shape[0])

    if self_indices is not None:
        available -= 1

    actual_neighbors = min(
        int(nearest_neighbors),
        available,
    )

    if actual_neighbors < 1:
        raise FeatureBankError(
            "No valid neighbors are available."
        )

    distances = []
    neighbor_indices = []

    for start in range(
        0,
        int(query.shape[0]),
        query_batch_size,
    ):
        stop = min(
            start + query_batch_size,
            int(query.shape[0]),
        )
        query_chunk = query[start:stop]
        similarity = torch.matmul(
            query_chunk,
            bank.transpose(0, 1),
        )

        if self_indices is not None:
            local_rows = torch.arange(
                stop - start,
                device=query.device,
            )
            excluded = self_indices[
                start:stop
            ]
            similarity[
                local_rows,
                excluded,
            ] = -torch.inf

        selected_similarity, selected_index = (
            torch.topk(
                similarity,
                k=actual_neighbors,
                dim=1,
                largest=True,
                sorted=True,
            )
        )

        distance = (
            1.0 - selected_similarity
        ).sum(dim=1)

        distances.append(
            distance.detach().cpu()
        )
        neighbor_indices.append(
            selected_index.detach().cpu()
        )

    return (
        torch.cat(distances)
        .numpy()
        .astype(np.float32),
        torch.cat(neighbor_indices)
        .numpy()
        .astype(np.int64),
    )


def distance_dataframe(
    split_name: str,
    selected_indices: np.ndarray,
    class_name: str,
    sample_names: Sequence[str],
    patch_indices: np.ndarray,
    raw_norms: np.ndarray,
    distances: np.ndarray,
    neighbor_indices: np.ndarray,
    nearest_neighbors: int,
) -> pd.DataFrame:
    rows = []

    for local_index, global_index in enumerate(
        selected_indices
    ):
        rows.append(
            {
                "split": split_name,
                "row_index":
                    int(global_index),
                "dataset_idx":
                    int(global_index),
                "class_name":
                    class_name,
                "sample_name":
                    str(
                        sample_names[
                            int(global_index)
                        ]
                    ),
                "patch_idx":
                    int(
                        patch_indices[
                            int(global_index)
                        ]
                    ),
                "normality_distance":
                    float(
                        distances[
                            local_index
                        ]
                    ),
                "nearest_neighbors":
                    int(nearest_neighbors),
                "neighbor_indices":
                    ";".join(
                        str(int(value))
                        for value
                        in neighbor_indices[
                            local_index
                        ]
                    ),
                "raw_projection_norm":
                    float(
                        raw_norms[
                            local_index
                        ]
                    ),
            }
        )

    return pd.DataFrame(rows)


def metadata_dataframe(
    selected_indices: np.ndarray,
    class_name: str,
    sample_names: Sequence[str],
    patch_indices: np.ndarray,
    raw_norms: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for local_index, global_index in enumerate(
        selected_indices
    ):
        rows.append(
            {
                "training_row_index":
                    int(global_index),
                "dataset_idx":
                    int(global_index),
                "class_name":
                    class_name,
                "sample_name":
                    str(
                        sample_names[
                            int(global_index)
                        ]
                    ),
                "patch_idx":
                    int(
                        patch_indices[
                            int(global_index)
                        ]
                    ),
                "raw_projection_norm":
                    float(
                        raw_norms[
                            local_index
                        ]
                    ),
            }
        )

    return pd.DataFrame(rows)


def save_numpy(
    path: Path,
    array: np.ndarray,
) -> None:
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open("wb") as handle:
        np.save(handle, array)

    os.replace(temporary, path)


def save_csv(
    path: Path,
    dataframe: pd.DataFrame,
) -> None:
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )
    dataframe.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig",
    )
    os.replace(temporary, path)


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> SharedContrastiveModel:
    model = SharedContrastiveModel(
        encoder_dim=EXPECTED_ENCODER_DIMENSION,
        proj_hidden_dim=(
            EXPECTED_PROJECTION_HIDDEN_DIMENSION
        ),
        proj_dim=EXPECTED_FEATURE_DIMENSION,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    return model


def class_selection_map(
    class_counts: Mapping[str, int],
    classes: Sequence[str],
    maximum: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    selected = {}

    for class_name in sorted(classes):
        count = int(class_counts[class_name])
        indices = np.arange(
            count,
            dtype=np.int64,
        )

        if maximum > 0 and count > maximum:
            indices = rng.choice(
                indices,
                size=maximum,
                replace=False,
            ).astype(np.int64)

        selected[class_name] = indices

    return selected


def find_free_port() -> int:
    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    ) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def initialize_distributed(
    rank: int,
    world_size: int,
    port: int,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
    )


def summarize_distances(
    combined: pd.DataFrame,
    percentile: float,
) -> pd.DataFrame:
    rows = []

    for (
        split_name,
        class_name,
    ), group in combined.groupby(
        ["split", "class_name"]
    ):
        values = group[
            "normality_distance"
        ].to_numpy(
            dtype=np.float64
        )

        rows.append(
            {
                "split": split_name,
                "class_name": class_name,
                "count": int(len(values)),
                "distance_mean":
                    float(np.mean(values)),
                "distance_std":
                    float(np.std(values)),
                "distance_min":
                    float(np.min(values)),
                "distance_p50":
                    float(
                        np.percentile(
                            values,
                            50,
                        )
                    ),
                "distance_p90":
                    float(
                        np.percentile(
                            values,
                            90,
                        )
                    ),
                "distance_p95":
                    float(
                        np.percentile(
                            values,
                            95,
                        )
                    ),
                "distance_p99":
                    float(
                        np.percentile(
                            values,
                            99,
                        )
                    ),
                "distance_max":
                    float(np.max(values)),
                "threshold_percentile":
                    float(percentile),
                "threshold_value":
                    float(
                        np.percentile(
                            values,
                            percentile,
                        )
                    ),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["split", "class_name"]
    ).reset_index(drop=True)


def aggregate_outputs(
    config: Mapping[str, Any],
) -> None:
    run_root = Path(config["run_root"])
    bank_directory = (
        run_root / "feature_banks"
    )
    distance_directory = (
        run_root / "distance_statistics"
    )
    work_directory = run_root / ".work"
    classes = list(config["classes"])

    metadata_frames = []
    bank_stat_rows = []
    training_frames = []
    validation_frames = []
    same_cross_rows = []
    training_raw_norms = []
    validation_raw_norms = []
    validation_feature_norms = []

    for class_name in classes:
        bank_path = (
            bank_directory
            / f"bank_{class_name}.npy"
        )
        metadata_path = (
            bank_directory
            / f"bank_{class_name}_meta.csv"
        )
        train_distance_path = (
            work_directory
            / f"training_distance_{class_name}.csv"
        )
        validation_distance_path = (
            work_directory
            / f"validation_distance_{class_name}.csv"
        )
        class_stats_path = (
            work_directory
            / f"class_stats_{class_name}.json"
        )
        same_cross_path = (
            work_directory
            / f"same_cross_{class_name}.json"
        )

        required = [
            bank_path,
            metadata_path,
            train_distance_path,
            validation_distance_path,
            class_stats_path,
            same_cross_path,
        ]

        for path in required:
            if not path.is_file():
                raise FeatureBankError(
                    f"Missing generated file: {path}"
                )

        bank = np.load(
            bank_path,
            allow_pickle=False,
        )

        if (
            bank.ndim != 2
            or bank.shape[1]
            != EXPECTED_FEATURE_DIMENSION
            or not np.isfinite(bank).all()
        ):
            raise FeatureBankError(
                f"Invalid feature bank: {bank_path}"
            )

        norms = np.linalg.norm(
            bank,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            rtol=1e-5,
            atol=1e-5,
        ):
            raise FeatureBankError(
                f"Feature bank is not normalized: "
                f"{bank_path}"
            )

        metadata = pd.read_csv(
            metadata_path
        )

        if len(metadata) != bank.shape[0]:
            raise FeatureBankError(
                f"Metadata count mismatch: {class_name}"
            )

        metadata_frames.append(metadata)
        training_frames.append(
            pd.read_csv(train_distance_path)
        )
        validation_frames.append(
            pd.read_csv(
                validation_distance_path
            )
        )

        class_stats = json.loads(
            class_stats_path.read_text(
                encoding="utf-8"
            )
        )
        same_cross = json.loads(
            same_cross_path.read_text(
                encoding="utf-8"
            )
        )

        bank_stat_rows.append(
            class_stats["bank_statistics"]
        )
        same_cross_rows.append(
            same_cross
        )
        training_raw_norms.append(
            np.load(
                work_directory
                / f"training_raw_norm_{class_name}.npy",
                allow_pickle=False,
            )
        )
        validation_raw_norms.append(
            np.load(
                work_directory
                / f"validation_raw_norm_{class_name}.npy",
                allow_pickle=False,
            )
        )
        validation_feature_norms.append(
            np.load(
                work_directory
                / f"validation_feature_norm_{class_name}.npy",
                allow_pickle=False,
            )
        )

    all_metadata = pd.concat(
        metadata_frames,
        ignore_index=True,
    )
    training_distance = pd.concat(
        training_frames,
        ignore_index=True,
    )
    validation_distance = pd.concat(
        validation_frames,
        ignore_index=True,
    )
    combined_distance = pd.concat(
        [
            training_distance,
            validation_distance,
        ],
        ignore_index=True,
    )
    bank_statistics = pd.DataFrame(
        bank_stat_rows
    ).sort_values(
        "class_name"
    ).reset_index(drop=True)
    same_cross = pd.DataFrame(
        same_cross_rows
    ).sort_values(
        "class_name"
    ).reset_index(drop=True)

    distance_summary = summarize_distances(
        combined_distance,
        config["threshold_percentile"],
    )

    training_summary = distance_summary[
        distance_summary["split"] == "train"
    ].copy()

    thresholds = {
        str(row["class_name"]):
            float(row["threshold_value"])
        for _, row in training_summary.iterrows()
    }

    threshold_table = pd.DataFrame(
        [
            {
                "class_name": class_name,
                "threshold_percentile":
                    float(
                        config[
                            "threshold_percentile"
                        ]
                    ),
                "classwise_threshold":
                    float(thresholds[class_name]),
                "source":
                    "training_normal_distance",
            }
            for class_name in classes
        ]
    )

    training_raw = np.concatenate(
        training_raw_norms
    )
    validation_raw = np.concatenate(
        validation_raw_norms
    )
    training_feature = np.concatenate(
        [
            np.linalg.norm(
                np.load(
                    bank_directory
                    / f"bank_{class_name}.npy",
                    allow_pickle=False,
                ),
                axis=1,
            )
            for class_name in classes
        ]
    )
    validation_feature = np.concatenate(
        validation_feature_norms
    )

    feature_statistics = pd.DataFrame(
        [
            {
                "split": "train",
                "count":
                    int(len(training_feature)),
                "feature_dimension":
                    EXPECTED_FEATURE_DIMENSION,
                "normalized_feature_norm_mean":
                    float(
                        training_feature.mean()
                    ),
                "normalized_feature_norm_std":
                    float(
                        training_feature.std()
                    ),
                "raw_projection_norm_mean":
                    float(training_raw.mean()),
                "raw_projection_norm_std":
                    float(training_raw.std()),
                "raw_projection_norm_min":
                    float(training_raw.min()),
                "raw_projection_norm_max":
                    float(training_raw.max()),
            },
            {
                "split": "validation",
                "count":
                    int(len(validation_feature)),
                "feature_dimension":
                    EXPECTED_FEATURE_DIMENSION,
                "normalized_feature_norm_mean":
                    float(
                        validation_feature.mean()
                    ),
                "normalized_feature_norm_std":
                    float(
                        validation_feature.std()
                    ),
                "raw_projection_norm_mean":
                    float(validation_raw.mean()),
                "raw_projection_norm_std":
                    float(validation_raw.std()),
                "raw_projection_norm_min":
                    float(validation_raw.min()),
                "raw_projection_norm_max":
                    float(validation_raw.max()),
            },
        ]
    )

    for frame_name, frame in [
        ("training_distance", training_distance),
        ("validation_distance", validation_distance),
        ("distance_summary", distance_summary),
        ("same_cross", same_cross),
        ("feature_statistics", feature_statistics),
        ("threshold_table", threshold_table),
    ]:
        numeric = frame.select_dtypes(
            include=[np.number]
        )

        if not np.isfinite(
            numeric.to_numpy()
        ).all():
            raise FeatureBankError(
                f"Non-finite output: {frame_name}"
            )

    expected_training_total = sum(
        min(
            int(
                config["train_contract"]
                ["class_counts"][class_name]
            ),
            int(
                config["max_samples_per_class"]
            ),
        )
        if int(
            config["max_samples_per_class"]
        ) > 0
        else int(
            config["train_contract"]
            ["class_counts"][class_name]
        )
        for class_name in classes
    )
    expected_validation_total = sum(
        min(
            int(
                config["validation_contract"]
                ["class_counts"][class_name]
            ),
            int(
                config["max_samples_per_class"]
            ),
        )
        if int(
            config["max_samples_per_class"]
        ) > 0
        else int(
            config["validation_contract"]
            ["class_counts"][class_name]
        )
        for class_name in classes
    )

    if len(all_metadata) != expected_training_total:
        raise FeatureBankError(
            "Complete feature-bank count mismatch."
        )

    if len(training_distance) != expected_training_total:
        raise FeatureBankError(
            "Training distance count mismatch."
        )

    if len(validation_distance) != expected_validation_total:
        raise FeatureBankError(
            "Validation distance count mismatch."
        )

    save_csv(
        bank_directory / "bank_all_meta.csv",
        all_metadata,
    )
    save_csv(
        bank_directory / "bank_stats.csv",
        bank_statistics,
    )
    save_csv(
        distance_directory
        / "training_distance_by_patch.csv",
        training_distance,
    )
    save_csv(
        distance_directory
        / "validation_distance_by_patch.csv",
        validation_distance,
    )
    save_csv(
        distance_directory
        / "distance_summary.csv",
        distance_summary,
    )
    save_csv(
        distance_directory
        / "same_cross_summary.csv",
        same_cross,
    )
    save_csv(
        distance_directory
        / "feature_statistics.csv",
        feature_statistics,
    )
    save_csv(
        distance_directory
        / "classwise_thresholds.csv",
        threshold_table,
    )
    atomic_json(
        distance_directory
        / "classwise_thresholds.json",
        thresholds,
    )

    positive_margins = int(
        (
            same_cross[
                "margin_cross_min_minus_same"
            ] > 0
        ).sum()
    )

    output_config = {
        **dict(config),
        "protocol": {
            "feature_source":
                "normality_checkpoint",
            "feature_space":
                EXPECTED_FEATURE_SPACE,
            "feature_dimension":
                EXPECTED_FEATURE_DIMENSION,
            "bank_scope":
                "classwise_training_normal",
            "distance":
                "sum_one_minus_cosine",
            "nearest_neighbors":
                EXPECTED_NEAREST_NEIGHBORS,
            "training_self_match":
                "excluded",
            "threshold_source":
                "training_normal_classwise_percentile",
            "threshold_percentile":
                EXPECTED_THRESHOLD_PERCENTILE,
            "calculation_backend":
                "gpu_torch",
            "parallelization":
                "classwise_multi_gpu",
            "tensor_precision":
                "float32",
            "tf32":
                False,
        },
    }

    summary = {
        "dataset": config["dataset_name"],
        "run_id": config["run_id"],
        "checkpoint":
            config["checkpoint_contract"],
        "class_count": len(classes),
        "training_feature_count":
            int(len(all_metadata)),
        "validation_feature_count":
            int(len(validation_distance)),
        "feature_dimension":
            EXPECTED_FEATURE_DIMENSION,
        "nearest_neighbors":
            EXPECTED_NEAREST_NEIGHBORS,
        "threshold_percentile":
            EXPECTED_THRESHOLD_PERCENTILE,
        "classes_with_positive_cross_min_margin":
            positive_margins,
        "all_cross_min_margins_positive":
            bool(
                positive_margins
                == len(classes)
            ),
        "thresholds": thresholds,
        "outputs": {
            "feature_bank_directory":
                str(bank_directory),
            "distance_statistics_directory":
                str(distance_directory),
            "bank_metadata":
                str(
                    bank_directory
                    / "bank_all_meta.csv"
                ),
            "bank_statistics":
                str(
                    bank_directory
                    / "bank_stats.csv"
                ),
            "distance_summary":
                str(
                    distance_directory
                    / "distance_summary.csv"
                ),
            "same_cross_summary":
                str(
                    distance_directory
                    / "same_cross_summary.csv"
                ),
            "feature_statistics":
                str(
                    distance_directory
                    / "feature_statistics.csv"
                ),
            "classwise_thresholds":
                str(
                    distance_directory
                    / "classwise_thresholds.json"
                ),
        },
    }

    atomic_json(
        run_root / "config.json",
        output_config,
    )
    atomic_json(
        run_root / "summary.json",
        summary,
    )

    shutil.rmtree(
        work_directory,
        ignore_errors=False,
    )

    print(
        "FEATURE_BANK_AGGREGATION=PASS",
        flush=True,
    )
    print(
        f"TRAINING_FEATURE_COUNT={len(all_metadata)}",
        flush=True,
    )
    print(
        f"VALIDATION_FEATURE_COUNT={len(validation_distance)}",
        flush=True,
    )
    print(
        f"CLASS_COUNT={len(classes)}",
        flush=True,
    )
    print(
        "POSITIVE_CROSS_MIN_MARGIN_CLASS_COUNT="
        f"{positive_margins}",
        flush=True,
    )


def worker(
    rank: int,
    world_size: int,
    port: int,
    config: Dict[str, Any],
) -> None:
    initialize_distributed(
        rank,
        world_size,
        port,
    )

    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    seed = int(config["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)

    device = torch.device(
        f"cuda:{rank}"
    )
    model = load_model(
        Path(config["checkpoint"]),
        device,
    )

    run_root = Path(config["run_root"])
    bank_directory = (
        run_root / "feature_banks"
    )
    distance_directory = (
        run_root / "distance_statistics"
    )
    work_directory = run_root / ".work"
    classes = list(config["classes"])
    assigned_classes = classes[
        rank::world_size
    ]

    train_path = Path(config["train_h5"])
    validation_path = Path(
        config["validation_h5"]
    )

    with h5py.File(
        train_path,
        "r",
    ) as train_handle, h5py.File(
        validation_path,
        "r",
    ) as validation_handle:
        train_class_names = read_class_names(
            train_handle
        )
        validation_class_names = read_class_names(
            validation_handle
        )
        train_total = len(train_class_names)
        validation_total = len(
            validation_class_names
        )
        train_sample_names = read_optional_strings(
            train_handle,
            "sample_name",
            train_total,
        )
        validation_sample_names = read_optional_strings(
            validation_handle,
            "sample_name",
            validation_total,
        )
        train_patch_indices = read_optional_indices(
            train_handle,
            "patch_idx",
            train_total,
        )
        validation_patch_indices = (
            read_optional_indices(
                validation_handle,
                "patch_idx",
                validation_total,
            )
        )
        train_class_index = build_class_index(
            train_class_names,
            classes,
            int(
                config[
                    "max_samples_per_class"
                ]
            ),
        )
        validation_class_index = (
            build_class_index(
                validation_class_names,
                classes,
                int(
                    config[
                        "max_samples_per_class"
                    ]
                ),
            )
        )

        for class_name in assigned_classes:
            train_indices = train_class_index[
                class_name
            ]
            validation_indices = (
                validation_class_index[
                    class_name
                ]
            )

            train_points = train_handle[
                "patch_1024"
            ][train_indices].astype(
                np.float32,
                copy=False,
            )
            validation_points = validation_handle[
                "patch_1024"
            ][validation_indices].astype(
                np.float32,
                copy=False,
            )

            train_features, train_raw_norms = (
                extract_projection_features(
                    model,
                    train_points,
                    device,
                    int(
                        config[
                            "feature_batch_size"
                        ]
                    ),
                )
            )
            validation_features, validation_raw_norms = (
                extract_projection_features(
                    model,
                    validation_points,
                    device,
                    int(
                        config[
                            "feature_batch_size"
                        ]
                    ),
                )
            )

            self_indices = torch.arange(
                train_features.shape[0],
                device=device,
                dtype=torch.long,
            )

            (
                train_distances,
                train_neighbors,
            ) = cosine_neighbor_distance(
                query=train_features,
                bank=train_features,
                nearest_neighbors=int(
                    config[
                        "nearest_neighbors"
                    ]
                ),
                query_batch_size=int(
                    config[
                        "query_batch_size"
                    ]
                ),
                self_indices=self_indices,
            )

            (
                validation_distances,
                validation_neighbors,
            ) = cosine_neighbor_distance(
                query=validation_features,
                bank=train_features,
                nearest_neighbors=int(
                    config[
                        "nearest_neighbors"
                    ]
                ),
                query_batch_size=int(
                    config[
                        "query_batch_size"
                    ]
                ),
                self_indices=None,
            )

            train_numpy = (
                train_features.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            validation_numpy = (
                validation_features.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            save_numpy(
                bank_directory
                / f"bank_{class_name}.npy",
                train_numpy,
            )
            save_numpy(
                work_directory
                / f"validation_feature_{class_name}.npy",
                validation_numpy,
            )
            save_numpy(
                work_directory
                / f"training_raw_norm_{class_name}.npy",
                train_raw_norms,
            )
            save_numpy(
                work_directory
                / f"validation_raw_norm_{class_name}.npy",
                validation_raw_norms,
            )
            save_numpy(
                work_directory
                / f"validation_feature_norm_{class_name}.npy",
                np.linalg.norm(
                    validation_numpy,
                    axis=1,
                ).astype(np.float32),
            )

            metadata = metadata_dataframe(
                train_indices,
                class_name,
                train_sample_names,
                train_patch_indices,
                train_raw_norms,
            )
            save_csv(
                bank_directory
                / f"bank_{class_name}_meta.csv",
                metadata,
            )

            train_frame = distance_dataframe(
                "train",
                train_indices,
                class_name,
                train_sample_names,
                train_patch_indices,
                train_raw_norms,
                train_distances,
                train_neighbors,
                int(
                    config[
                        "nearest_neighbors"
                    ]
                ),
            )
            validation_frame = distance_dataframe(
                "validation",
                validation_indices,
                class_name,
                validation_sample_names,
                validation_patch_indices,
                validation_raw_norms,
                validation_distances,
                validation_neighbors,
                int(
                    config[
                        "nearest_neighbors"
                    ]
                ),
            )
            save_csv(
                work_directory
                / f"training_distance_{class_name}.csv",
                train_frame,
            )
            save_csv(
                work_directory
                / f"validation_distance_{class_name}.csv",
                validation_frame,
            )

            train_norms = np.linalg.norm(
                train_numpy,
                axis=1,
            )

            atomic_json(
                work_directory
                / f"class_stats_{class_name}.json",
                {
                    "bank_statistics": {
                        "class_name":
                            class_name,
                        "bank_size":
                            int(
                                train_numpy.shape[0]
                            ),
                        "feature_dimension":
                            int(
                                train_numpy.shape[1]
                            ),
                        "normalized_feature_norm_mean":
                            float(
                                train_norms.mean()
                            ),
                        "normalized_feature_norm_std":
                            float(
                                train_norms.std()
                            ),
                    }
                },
            )

            print(
                f"[rank={rank}] "
                f"class={class_name} "
                f"train={len(train_indices)} "
                f"validation={len(validation_indices)}",
                flush=True,
            )

            del train_features
            del validation_features
            del train_points
            del validation_points

    dist.barrier()

    all_banks = {
        class_name: torch.from_numpy(
            np.load(
                bank_directory
                / f"bank_{class_name}.npy",
                allow_pickle=False,
            )
        ).to(
            device=device,
            dtype=torch.float32,
        )
        for class_name in classes
    }

    selected_validation_counts = {
        class_name: min(
            int(
                config[
                    "validation_contract"
                ]["class_counts"][class_name]
            ),
            int(
                config[
                    "max_samples_per_class"
                ]
            ),
        )
        if int(
            config[
                "max_samples_per_class"
            ]
        ) > 0
        else int(
            config[
                "validation_contract"
            ]["class_counts"][class_name]
        )
        for class_name in classes
    }
    cross_selection = class_selection_map(
        selected_validation_counts,
        classes,
        int(
            config[
                "max_cross_samples_per_class"
            ]
        ),
        seed,
    )

    for class_name in assigned_classes:
        validation_features = torch.from_numpy(
            np.load(
                work_directory
                / f"validation_feature_{class_name}.npy",
                allow_pickle=False,
            )
        ).to(
            device=device,
            dtype=torch.float32,
        )

        selection = torch.from_numpy(
            cross_selection[class_name]
        ).to(
            device=device,
            dtype=torch.long,
        )
        query = validation_features[
            selection
        ]

        same_distance, _ = (
            cosine_neighbor_distance(
                query=query,
                bank=all_banks[class_name],
                nearest_neighbors=int(
                    config[
                        "nearest_neighbors"
                    ]
                ),
                query_batch_size=int(
                    config[
                        "query_batch_size"
                    ]
                ),
                self_indices=None,
            )
        )

        cross_distance_values = []

        for other_class in classes:
            if other_class == class_name:
                continue

            cross_distance, _ = (
                cosine_neighbor_distance(
                    query=query,
                    bank=all_banks[other_class],
                    nearest_neighbors=int(
                        config[
                            "nearest_neighbors"
                        ]
                    ),
                    query_batch_size=int(
                        config[
                            "query_batch_size"
                        ]
                    ),
                    self_indices=None,
                )
            )
            cross_distance_values.append(
                cross_distance
            )

        cross_stack = np.stack(
            cross_distance_values,
            axis=1,
        )
        cross_minimum = cross_stack.min(
            axis=1
        )
        cross_mean = cross_stack.mean(
            axis=1
        )

        atomic_json(
            work_directory
            / f"same_cross_{class_name}.json",
            {
                "class_name": class_name,
                "query_count":
                    int(len(same_distance)),
                "same_distance_mean":
                    float(
                        same_distance.mean()
                    ),
                "same_distance_p50":
                    float(
                        np.percentile(
                            same_distance,
                            50,
                        )
                    ),
                "same_distance_p95":
                    float(
                        np.percentile(
                            same_distance,
                            95,
                        )
                    ),
                "cross_min_distance_mean":
                    float(
                        cross_minimum.mean()
                    ),
                "cross_min_distance_p50":
                    float(
                        np.percentile(
                            cross_minimum,
                            50,
                        )
                    ),
                "cross_mean_distance_mean":
                    float(
                        cross_mean.mean()
                    ),
                "cross_mean_distance_p50":
                    float(
                        np.percentile(
                            cross_mean,
                            50,
                        )
                    ),
                "margin_cross_min_minus_same":
                    float(
                        cross_minimum.mean()
                        - same_distance.mean()
                    ),
                "margin_cross_mean_minus_same":
                    float(
                        cross_mean.mean()
                        - same_distance.mean()
                    ),
            },
        )

    dist.barrier()

    if rank == 0:
        aggregate_outputs(config)

    dist.barrier()
    dist.destroy_process_group()


def prepare_run_directory(
    run_root: Path,
) -> None:
    if run_root.exists():
        raise FeatureBankError(
            f"Output already exists: {run_root}"
        )

    (run_root / "feature_banks").mkdir(
        parents=True,
        exist_ok=False,
    )
    (
        run_root / "distance_statistics"
    ).mkdir(
        parents=True,
        exist_ok=False,
    )
    (run_root / ".work").mkdir(
        parents=True,
        exist_ok=False,
    )


def print_validation(
    config: Mapping[str, Any],
) -> None:
    print("VALIDATION_ONLY=PASS")
    print(
        f"DATASET={config['dataset_name']}"
    )
    print(
        "CLASS_COUNT="
        f"{len(config['classes'])}"
    )
    print(
        "TRAIN_SAMPLE_COUNT="
        f"{config['train_contract']['sample_count']}"
    )
    print(
        "VALIDATION_SAMPLE_COUNT="
        f"{config['validation_contract']['sample_count']}"
    )
    print(
        "CHECKPOINT_EPOCH="
        f"{config['checkpoint_contract']['epoch']}"
    )
    print(
        "CHECKPOINT_SHA256="
        f"{config['checkpoint_contract']['sha256']}"
    )
    print(
        "GPU_LIST="
        + ",".join(
            str(value)
            for value in config["gpus"]
        )
    )
    print(
        "FEATURE_SPACE="
        f"{config['feature_space']}"
    )
    print(
        "FEATURE_DIMENSION="
        f"{config['feature_dimension']}"
    )
    print(
        "NEAREST_NEIGHBORS="
        f"{config['nearest_neighbors']}"
    )
    print(
        "THRESHOLD_PERCENTILE="
        f"{config['threshold_percentile']}"
    )


def main() -> None:
    arguments = parse_arguments()
    config = resolve_configuration(arguments)

    if arguments.validate_only:
        print_validation(config)
        return

    gpus = list(config["gpus"])
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        ",".join(str(value) for value in gpus)
    )

    if not torch.cuda.is_available():
        raise FeatureBankError(
            "CUDA is required for generation."
        )

    if torch.cuda.device_count() != len(gpus):
        raise FeatureBankError(
            "Visible CUDA device count does not match "
            f"requested GPUs: visible="
            f"{torch.cuda.device_count()}, requested={gpus}"
        )

    run_root = Path(config["run_root"])
    prepare_run_directory(run_root)

    atomic_json(
        run_root / "launch_manifest.json",
        {
            "dataset":
                config["dataset_name"],
            "run_id":
                config["run_id"],
            "source":
                str(Path(__file__).resolve()),
            "source_sha256":
                sha256_file(
                    Path(__file__).resolve()
                ),
            "config_path":
                config["config_path"],
            "config_sha256":
                config["config_sha256"],
            "checkpoint":
                config["checkpoint_contract"],
            "gpus": gpus,
            "world_size": len(gpus),
        },
    )

    port = find_free_port()

    mp.spawn(
        worker,
        args=(
            len(gpus),
            port,
            config,
        ),
        nprocs=len(gpus),
        join=True,
    )

    print("FEATURE_BANK_BUILD=PASS")
    print(f"RUN_ROOT={run_root}")


if __name__ == "__main__":
    main()
