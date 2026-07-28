#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared Mean-Shifted Contrastive training for PC²-AD.

Protocol
--------
1. Load the formal contrastive-pretraining checkpoint from epoch 50.
2. Compute one fixed classwise center from the complete training H5:
       z0 = normalize(phi_0(patch))
       c_cls = mean(z0 for all normal training patches in class cls)
   Center computation uses no augmentation. Centers are not normalized again.
3. Fine-tune for 50 epochs with Mean-Shifted Contrastive 2B NT-Xent:
       z = normalize(phi(view))
       u = normalize(z - c_cls)
4. Training and validation use the same random augmentation family.
5. Validation-loss plateau decay: patience 2, factor 0.5, minimum LR 1e-6.
6. The best checkpoint is selected by minimum validation MSC loss.

Runtime design
--------------
- One process per visible CUDA device, NCCL DistributedDataParallel.
- The complete training tensor and class-index tensor are copied to each GPU once.
- The complete validation tensors are copied to rank 0 once.
- Permutations, indexing, augmentation, centers, forward/backward, and metrics stay
  on GPU. Metrics are reduced once per epoch.
- Global batch size remains 64. Uneven per-rank slices are gradient-weighted so
  the DDP update equals a global sample mean.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import yaml
from torch.nn.parallel import DistributedDataParallel


INITIALIZATION_REQUIRED_EPOCH = 50
EXPECTED_FEATURE_TYPE = "z"
EXPECTED_ENCODER_DIM = 512
EXPECTED_PROJECTION_HIDDEN_DIM = 256
EXPECTED_PROJECTION_DIM = 128
EXPECTED_PATCH_SHAPE = (1024, 3)

METRIC_NAMES: Tuple[str, ...] = (
    "loss",
    "positive_similarity",
    "negative_similarity",
    "positive_negative_gap",
    "feature_norm",
    "center_norm",
    "shifted_norm",
    "feature_center_cosine",
)


class PointNetEncoder(nn.Module):
    def __init__(self, output_dimension: int = EXPECTED_ENCODER_DIM):
        super().__init__()
        self.output_dimension = int(output_dimension)
        self.net = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                256,
                self.output_dimension,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm1d(self.output_dimension),
            nn.ReLU(inplace=True),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or int(points.shape[-1]) != 3:
            raise ValueError(
                f"Expected points with shape [B,N,3], got {tuple(points.shape)}"
            )
        features = self.net(points.transpose(1, 2).contiguous())
        return torch.max(features, dim=2).values


class ProjectionHead(nn.Module):
    def __init__(
        self,
        input_dimension: int = EXPECTED_ENCODER_DIM,
        hidden_dimension: int = EXPECTED_PROJECTION_HIDDEN_DIM,
        output_dimension: int = EXPECTED_PROJECTION_DIM,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(
                int(input_dimension),
                int(hidden_dimension),
                bias=False,
            ),
            nn.BatchNorm1d(int(hidden_dimension)),
            nn.ReLU(inplace=True),
            nn.Linear(
                int(hidden_dimension),
                int(output_dimension),
                bias=True,
            ),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ContrastiveModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = PointNetEncoder()
        self.projector = ProjectionHead()

    def forward(
        self,
        points: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoder_features = self.encoder(points)
        projection_features = self.projector(encoder_features)
        return encoder_features, projection_features


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Shared GPU-resident Mean-Shifted Contrastive trainer"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--init_checkpoint", required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--train_h5", default="")
    parser.add_argument("--validation_h5", default="")
    parser.add_argument("--output_root", default="")
    parser.add_argument("--world_size", type=int, default=0)
    parser.add_argument("--center_batch_size", type=int, default=256)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_validation_batches", type=int, default=0)
    parser.add_argument("--validate_only", action="store_true")
    return parser.parse_args()


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def decode_string(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise RuntimeError(f"Configuration must be a mapping: {path}")
    return data


def infer_dataset_name(config_path: Path, config: Mapping[str, Any]) -> str:
    candidates: List[Any] = [
        config.get("dataset_name"),
        config.get("name"),
    ]
    dataset_section = config.get("dataset")
    if isinstance(dataset_section, Mapping):
        candidates.extend(
            [
                dataset_section.get("name"),
                dataset_section.get("dataset_name"),
                dataset_section.get("id"),
            ]
        )
    for value in candidates:
        if value is not None and str(value).strip():
            return str(value).strip()
    return config_path.stem


def absolute_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def resolve_configuration(arguments: argparse.Namespace) -> Dict[str, Any]:
    root = repository_root()
    config_path = absolute_path(root, arguments.config)
    config = load_yaml(config_path)
    dataset_name = infer_dataset_name(config_path, config)

    stages = config.get("stages")
    if not isinstance(stages, Mapping):
        raise KeyError("Configuration lacks stages mapping")
    stage = stages.get("contrastive_msc")
    if not isinstance(stage, Mapping):
        raise KeyError("Configuration lacks stages.contrastive_msc mapping")

    default_data_root = (
        root
        / "training_artifacts"
        / dataset_name
        / "normality_data"
    )
    train_h5 = absolute_path(
        root,
        arguments.train_h5
        or str(default_data_root / "train_normality_patches.h5"),
    )
    validation_h5 = absolute_path(
        root,
        arguments.validation_h5
        or str(default_data_root / "validation_normality_patches.h5"),
    )
    init_checkpoint = absolute_path(root, arguments.init_checkpoint)
    output_root = absolute_path(
        root,
        arguments.output_root
        or str(stage.get("output_root", "")),
    )
    if not str(stage.get("output_root", "")).strip() and not arguments.output_root:
        raise ValueError(
            "Output root is missing from stages.contrastive_msc.output_root"
        )

    scheduler = stage.get("scheduler")
    if not isinstance(scheduler, Mapping):
        raise KeyError("stages.contrastive_msc.scheduler must be a mapping")

    resolved: Dict[str, Any] = {
        "dataset": dataset_name,
        "config_path": str(config_path),
        "train_h5": str(train_h5),
        "validation_h5": str(validation_h5),
        "init_checkpoint": str(init_checkpoint),
        "output_root": str(output_root),
        "run_id": str(arguments.run_id),
        "run_root": str(output_root / str(arguments.run_id)),
        "temperature": float(stage.get("temperature")),
        "optimizer": str(stage.get("optimizer")),
        "weight_decay": float(stage.get("weight_decay")),
        "momentum": float(stage.get("momentum")),
        "global_batch_size": int(stage.get("batch_size")),
        "epochs": int(stage.get("epochs")),
        "learning_rate": float(stage.get("learning_rate")),
        "scheduler_name": str(scheduler.get("name")),
        "scheduler_patience": int(scheduler.get("patience")),
        "scheduler_factor": float(scheduler.get("factor")),
        "minimum_learning_rate": float(
            scheduler.get("minimum_learning_rate")
        ),
        "seed": int(stage.get("seed")),
        "center_scope": str(stage.get("center_scope")),
        "center_normalization": bool(
            stage.get("center_normalization")
        ),
        "feature_space": str(stage.get("feature_space")),
        "loss_name": str(stage.get("loss")),
        "initialization_stage": str(
            stage.get("initialization_stage")
        ),
        "initialization_checkpoint_name": str(
            stage.get("initialization_checkpoint")
        ),
        "center_batch_size": int(arguments.center_batch_size),
        "max_train_batches": int(arguments.max_train_batches),
        "max_validation_batches": int(
            arguments.max_validation_batches
        ),
        "residency": {
            "training": "gpu_full_training_replica",
            "validation": "gpu_primary_full_validation",
            "centers": "gpu_classwise_center_matrix",
        },
    }
    validate_resolved_configuration(resolved)
    validate_h5_contract(
        train_h5,
        validation_h5,
    )
    validate_initialization_checkpoint(init_checkpoint)
    return resolved


def validate_resolved_configuration(config: Mapping[str, Any]) -> None:
    expected = {
        "temperature": 0.25,
        "optimizer": "sgd",
        "weight_decay": 5e-5,
        "momentum": 0.0,
        "global_batch_size": 64,
        "epochs": 50,
        "learning_rate": 1e-3,
        "scheduler_name": "plateau",
        "scheduler_patience": 2,
        "scheduler_factor": 0.5,
        "minimum_learning_rate": 1e-6,
        "seed": 42,
        "center_scope": "classwise",
        "center_normalization": False,
        "feature_space": "normalized_projection",
        "loss_name": "mean_shifted_contrastive",
        "initialization_stage": "contrastive_pretrain",
        "initialization_checkpoint_name": "epoch_0050.pth",
    }
    for key, expected_value in expected.items():
        actual_value = config.get(key)
        if actual_value != expected_value:
            raise ValueError(
                f"Protocol mismatch for {key}: "
                f"expected {expected_value!r}, got {actual_value!r}"
            )
    if int(config["center_batch_size"]) < 2:
        raise ValueError("--center_batch_size must be >= 2")
    if int(config["max_train_batches"]) < 0:
        raise ValueError("--max_train_batches must be >= 0")
    if int(config["max_validation_batches"]) < 0:
        raise ValueError("--max_validation_batches must be >= 0")


def read_h5_metadata(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"H5 not found: {path}")
    with h5py.File(str(path), "r") as handle:
        required = {"patch_1024", "class_name"}
        missing = sorted(required.difference(handle.keys()))
        if missing:
            raise KeyError(f"Missing H5 datasets in {path}: {missing}")
        patch_shape = tuple(handle["patch_1024"].shape)
        class_shape = tuple(handle["class_name"].shape)
        class_names = [
            decode_string(value)
            for value in handle["class_name"][:]
        ]
        attributes = {
            str(key): decode_string(value)
            for key, value in handle.attrs.items()
        }
    if len(patch_shape) != 3 or tuple(patch_shape[1:]) != EXPECTED_PATCH_SHAPE:
        raise ValueError(
            f"Bad patch_1024 shape in {path}: {patch_shape}"
        )
    if class_shape != (patch_shape[0],):
        raise ValueError(
            f"class_name shape mismatch in {path}: {class_shape}"
        )
    if any(not name for name in class_names):
        raise RuntimeError(f"Empty class_name in {path}")
    return {
        "sample_count": int(patch_shape[0]),
        "patch_shape": list(patch_shape),
        "class_names": class_names,
        "attributes": attributes,
    }


def validate_h5_contract(
    train_h5: Path,
    validation_h5: Path,
) -> None:
    train_metadata = read_h5_metadata(train_h5)
    validation_metadata = read_h5_metadata(validation_h5)
    train_classes = set(train_metadata["class_names"])
    validation_classes = set(validation_metadata["class_names"])
    if train_classes != validation_classes:
        raise RuntimeError(
            "Train/validation class sets differ: "
            f"train_only={sorted(train_classes - validation_classes)}, "
            f"validation_only={sorted(validation_classes - train_classes)}"
        )
    if len(train_classes) < 1:
        raise RuntimeError("No classes found in training H5")


def torch_load_compatible(path: Path, map_location: Any) -> Any:
    try:
        return torch.load(
            str(path),
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def validate_initialization_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Initialization checkpoint not found: {path}"
        )
    if path.name != "epoch_0050.pth":
        raise RuntimeError(
            "MSC initialization must explicitly use epoch_0050.pth, "
            f"got {path.name}"
        )
    checkpoint = torch_load_compatible(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Initialization checkpoint must be a mapping")
    checks = {
        "epoch": checkpoint.get("epoch") == INITIALIZATION_REQUIRED_EPOCH,
        "feature_type":
            checkpoint.get("feature_type") == EXPECTED_FEATURE_TYPE,
        "encoder_dim":
            checkpoint.get("encoder_dim") == EXPECTED_ENCODER_DIM,
        "proj_dim":
            checkpoint.get("proj_dim") == EXPECTED_PROJECTION_DIM,
        "model_state":
            bool(checkpoint.get("model_state_dict")),
        "encoder_state":
            bool(checkpoint.get("encoder_state_dict")),
        "projector_state":
            bool(checkpoint.get("projector_state_dict")),
    }
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"Initialization checkpoint validation failed: {failed}"
        )
    return {
        "sha256": sha256_file(path),
        "epoch": int(checkpoint["epoch"]),
        "feature_type": str(checkpoint["feature_type"]),
        "encoder_dim": int(checkpoint["encoder_dim"]),
        "projection_dim": int(checkpoint["proj_dim"]),
    }


def read_h5_arrays(
    path: Path,
    class_to_index: Optional[Mapping[str, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with h5py.File(str(path), "r") as handle:
        patches = handle["patch_1024"][:].astype(
            np.float32,
            copy=False,
        )
        names = [
            decode_string(value)
            for value in handle["class_name"][:]
        ]
    patches = np.ascontiguousarray(patches, dtype=np.float32)
    if not np.isfinite(patches).all():
        raise RuntimeError(f"NaN/Inf in {path}")
    if class_to_index is None:
        classes = sorted(set(names))
        class_to_index = {
            class_name: index
            for index, class_name in enumerate(classes)
        }
    else:
        classes = [
            class_name
            for class_name, _ in sorted(
                class_to_index.items(),
                key=lambda item: item[1],
            )
        ]
    unknown = sorted(set(names).difference(class_to_index))
    if unknown:
        raise RuntimeError(
            f"Unknown classes in {path}: {unknown}"
        )
    class_indices = np.fromiter(
        (int(class_to_index[name]) for name in names),
        dtype=np.int64,
        count=len(names),
    )
    return patches, class_indices, classes


def set_seed(seed: int, rank: int) -> None:
    combined = int(seed) + int(rank) * 100003
    random.seed(combined)
    np.random.seed(combined % (2**32))
    torch.manual_seed(combined)
    torch.cuda.manual_seed_all(combined)


def load_initialization_weights(
    model: ContrastiveModel,
    checkpoint_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    checkpoint = torch_load_compatible(
        checkpoint_path,
        map_location=device,
    )
    if "model_state_dict" in checkpoint:
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
    else:
        model.encoder.load_state_dict(
            checkpoint["encoder_state_dict"],
            strict=True,
        )
        model.projector.load_state_dict(
            checkpoint["projector_state_dict"],
            strict=True,
        )
    return checkpoint


def augment_batch(points: torch.Tensor) -> torch.Tensor:
    output = points.clone()
    batch_size, point_count, _ = output.shape
    device = output.device

    theta = torch.rand(
        batch_size,
        device=device,
    ) * (2.0 * math.pi)
    cosine = torch.cos(theta)
    sine = torch.sin(theta)
    original_x = output[:, :, 0].clone()
    original_y = output[:, :, 1].clone()
    output[:, :, 0] = (
        cosine[:, None] * original_x
        - sine[:, None] * original_y
    )
    output[:, :, 1] = (
        sine[:, None] * original_x
        + cosine[:, None] * original_y
    )

    scale = torch.empty(
        batch_size,
        1,
        1,
        device=device,
    ).uniform_(0.9, 1.1)
    output = output * scale

    noise = torch.randn_like(output) * 0.002
    noise = noise.clamp(min=-0.01, max=0.01)
    output = output + noise

    dropout_ratio = torch.rand(
        batch_size,
        1,
        device=device,
    ) * 0.1
    dropout_mask = (
        torch.rand(
            batch_size,
            point_count,
            device=device,
        )
        < dropout_ratio
    )
    all_dropped = dropout_mask.all(dim=1)
    random_keep = torch.randint(
        0,
        point_count,
        (batch_size,),
        device=device,
    )
    rows = torch.arange(batch_size, device=device)
    dropout_mask[
        rows[all_dropped],
        random_keep[all_dropped],
    ] = False
    first_kept = (
        (~dropout_mask)
        .to(torch.int64)
        .argmax(dim=1)
    )
    replacement = output[
        rows,
        first_kept,
    ][:, None, :]
    output = torch.where(
        dropout_mask[:, :, None],
        replacement,
        output,
    )
    return output


def msc_loss_and_metric_tensors(
    first_raw: torch.Tensor,
    second_raw: torch.Tensor,
    centers: torch.Tensor,
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if first_raw.shape != second_raw.shape:
        raise ValueError("Projection feature shapes differ")
    if centers.shape != first_raw.shape:
        raise ValueError("Center tensor shape differs from projections")
    batch_size = int(first_raw.shape[0])
    if batch_size < 2:
        raise ValueError("MSC NT-Xent requires batch size >= 2")

    first = F.normalize(first_raw, dim=1)
    second = F.normalize(second_raw, dim=1)
    first_shifted = first - centers
    second_shifted = second - centers
    first_shifted_norm = first_shifted.norm(dim=1)
    second_shifted_norm = second_shifted.norm(dim=1)
    if torch.any(first_shifted_norm <= 1e-12):
        raise RuntimeError("Degenerate first mean-shifted feature")
    if torch.any(second_shifted_norm <= 1e-12):
        raise RuntimeError("Degenerate second mean-shifted feature")

    first_unit = F.normalize(first_shifted, dim=1)
    second_unit = F.normalize(second_shifted, dim=1)
    features = torch.cat([first_unit, second_unit], dim=0)

    total = 2 * batch_size
    similarity = torch.matmul(features, features.t())
    logits = similarity / float(temperature)
    self_mask = torch.eye(
        total,
        dtype=torch.bool,
        device=logits.device,
    )
    logits = logits.masked_fill(self_mask, -1e9)

    labels = torch.arange(
        total,
        dtype=torch.long,
        device=logits.device,
    )
    labels[:batch_size] += batch_size
    labels[batch_size:] -= batch_size
    loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite MSC loss")

    with torch.no_grad():
        row_indices = torch.arange(
            total,
            device=similarity.device,
        )
        positive_similarity = similarity[
            row_indices,
            labels,
        ].mean()
        negative_mask = ~self_mask
        negative_mask[row_indices, labels] = False
        negative_similarity = similarity[
            negative_mask
        ].mean()
        feature_norm = 0.5 * (
            first_raw.norm(dim=1).mean()
            + second_raw.norm(dim=1).mean()
        )
        center_norm = centers.norm(dim=1).mean()
        shifted_norm = 0.5 * (
            first_shifted_norm.mean()
            + second_shifted_norm.mean()
        )
        feature_center_cosine = 0.5 * (
            F.cosine_similarity(
                first,
                centers,
                dim=1,
                eps=1e-8,
            ).mean()
            + F.cosine_similarity(
                second,
                centers,
                dim=1,
                eps=1e-8,
            ).mean()
        )
        metric_tensor = torch.stack(
            [
                loss.detach(),
                positive_similarity,
                negative_similarity,
                positive_similarity - negative_similarity,
                feature_norm,
                center_norm,
                shifted_norm,
                feature_center_cosine,
            ]
        )
    if not torch.isfinite(metric_tensor).all():
        raise RuntimeError("Non-finite MSC metrics")
    return loss, metric_tensor


@torch.no_grad()
def compute_classwise_centers(
    model: ContrastiveModel,
    training_points: torch.Tensor,
    training_class_indices: torch.Tensor,
    class_count: int,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    device = training_points.device
    center_sums = torch.zeros(
        class_count,
        EXPECTED_PROJECTION_DIM,
        dtype=torch.float64,
        device=device,
    )
    center_counts = torch.zeros(
        class_count,
        dtype=torch.float64,
        device=device,
    )
    for start in range(0, int(training_points.shape[0]), int(batch_size)):
        end = min(
            start + int(batch_size),
            int(training_points.shape[0]),
        )
        points = training_points[start:end]
        class_indices = training_class_indices[start:end]
        _, raw_projection = model(points)
        normalized_projection = F.normalize(
            raw_projection,
            dim=1,
        ).to(torch.float64)
        center_sums.index_add_(
            0,
            class_indices,
            normalized_projection,
        )
        center_counts.index_add_(
            0,
            class_indices,
            torch.ones(
                end - start,
                dtype=torch.float64,
                device=device,
            ),
        )
    if torch.any(center_counts <= 0):
        raise RuntimeError("At least one class has no center samples")
    center_matrix = center_sums / center_counts[:, None]
    center_norms = center_matrix.norm(dim=1)
    if torch.any(center_norms <= 0):
        raise RuntimeError("At least one center has zero norm")
    if torch.any(center_norms > 1.0 + 1e-5):
        raise RuntimeError("A classwise center norm exceeds one")
    return center_matrix.to(torch.float32), center_counts


def create_optimizer(
    model: nn.Module,
    config: Mapping[str, Any],
) -> torch.optim.Optimizer:
    return torch.optim.SGD(
        model.parameters(),
        lr=float(config["learning_rate"]),
        momentum=float(config["momentum"]),
        weight_decay=float(config["weight_decay"]),
    )


def global_batch_indices(
    sample_count: int,
    global_batch_size: int,
    device: torch.device,
    rank: int,
    world_size: int,
    epoch: int,
    seed: int,
) -> List[torch.Tensor]:
    if rank == 0:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed) + int(epoch))
        permutation = torch.randperm(
            sample_count,
            generator=generator,
            device=device,
        )
    else:
        permutation = torch.empty(
            sample_count,
            dtype=torch.long,
            device=device,
        )
    dist.broadcast(permutation, src=0)
    usable = (
        sample_count // int(global_batch_size)
    ) * int(global_batch_size)
    if usable < int(global_batch_size):
        raise RuntimeError(
            "Training set is smaller than one global batch"
        )
    batches: List[torch.Tensor] = []
    for start in range(0, usable, int(global_batch_size)):
        global_indices = permutation[
            start:start + int(global_batch_size)
        ]
        local_indices = global_indices[
            rank::world_size
        ]
        if int(local_indices.numel()) < 2:
            raise RuntimeError(
                "Per-rank local batch is smaller than two"
            )
        batches.append(local_indices)
    return batches


def run_training_epoch(
    model: DistributedDataParallel,
    optimizer: torch.optim.Optimizer,
    training_points: torch.Tensor,
    training_class_indices: torch.Tensor,
    center_matrix: torch.Tensor,
    config: Mapping[str, Any],
    rank: int,
    world_size: int,
    epoch: int,
) -> torch.Tensor:
    model.train()
    metric_sums = torch.zeros(
        len(METRIC_NAMES) + 1,
        dtype=torch.float64,
        device=training_points.device,
    )
    batches = global_batch_indices(
        sample_count=int(training_points.shape[0]),
        global_batch_size=int(config["global_batch_size"]),
        device=training_points.device,
        rank=rank,
        world_size=world_size,
        epoch=epoch,
        seed=int(config["seed"]),
    )
    maximum_batches = int(config["max_train_batches"])
    if maximum_batches > 0:
        batches = batches[:maximum_batches]

    for local_indices in batches:
        points = training_points.index_select(
            0,
            local_indices,
        )
        class_indices = training_class_indices.index_select(
            0,
            local_indices,
        )
        centers = center_matrix.index_select(
            0,
            class_indices,
        )
        first_view = augment_batch(points)
        second_view = augment_batch(points)
        _, first_raw = model(first_view)
        _, second_raw = model(second_view)
        loss, metric_tensor = msc_loss_and_metric_tensors(
            first_raw,
            second_raw,
            centers,
            float(config["temperature"]),
        )
        local_batch_size = int(points.shape[0])
        gradient_scale = (
            float(local_batch_size)
            * float(world_size)
            / float(config["global_batch_size"])
        )
        optimizer.zero_grad(set_to_none=True)
        (loss * gradient_scale).backward()
        optimizer.step()

        weight = float(local_batch_size)
        metric_sums[:-1] += (
            metric_tensor.to(torch.float64) * weight
        )
        metric_sums[-1] += weight

    dist.all_reduce(metric_sums, op=dist.ReduceOp.SUM)
    if metric_sums[-1] <= 0:
        raise RuntimeError("No training samples were processed")
    return metric_sums


@torch.no_grad()
def run_validation_epoch(
    model: nn.Module,
    validation_points: torch.Tensor,
    validation_class_indices: torch.Tensor,
    center_matrix: torch.Tensor,
    config: Mapping[str, Any],
) -> torch.Tensor:
    model.eval()
    metric_sums = torch.zeros(
        len(METRIC_NAMES) + 1,
        dtype=torch.float64,
        device=validation_points.device,
    )
    global_batch_size = int(config["global_batch_size"])
    maximum_batches = int(config["max_validation_batches"])
    used_batches = 0
    for start in range(
        0,
        int(validation_points.shape[0]),
        global_batch_size,
    ):
        if maximum_batches > 0 and used_batches >= maximum_batches:
            break
        end = min(
            start + global_batch_size,
            int(validation_points.shape[0]),
        )
        if end - start < 2:
            continue
        points = validation_points[start:end]
        class_indices = validation_class_indices[start:end]
        centers = center_matrix.index_select(
            0,
            class_indices,
        )
        first_view = augment_batch(points)
        second_view = augment_batch(points)
        _, first_raw = model(first_view)
        _, second_raw = model(second_view)
        _, metric_tensor = msc_loss_and_metric_tensors(
            first_raw,
            second_raw,
            centers,
            float(config["temperature"]),
        )
        weight = float(end - start)
        metric_sums[:-1] += (
            metric_tensor.to(torch.float64) * weight
        )
        metric_sums[-1] += weight
        used_batches += 1
    if metric_sums[-1] <= 0:
        raise RuntimeError("No validation samples were processed")
    return metric_sums


def metric_dictionary(metric_sums: torch.Tensor) -> Dict[str, float]:
    denominator = float(metric_sums[-1].item())
    values = (
        metric_sums[:-1] / metric_sums[-1]
    ).detach().cpu().tolist()
    result = {
        name: float(value)
        for name, value in zip(METRIC_NAMES, values)
    }
    result["sample_count"] = denominator
    return result


def current_learning_rate(
    optimizer: torch.optim.Optimizer,
) -> float:
    return float(optimizer.param_groups[0]["lr"])


def update_plateau_learning_rate(
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
    epochs_without_improvement: int,
) -> Tuple[bool, float, float, int]:
    old_learning_rate = current_learning_rate(optimizer)
    if epochs_without_improvement < int(
        config["scheduler_patience"]
    ):
        return (
            False,
            old_learning_rate,
            old_learning_rate,
            epochs_without_improvement,
        )
    new_learning_rate = max(
        old_learning_rate * float(config["scheduler_factor"]),
        float(config["minimum_learning_rate"]),
    )
    changed = new_learning_rate < old_learning_rate - 1e-15
    if changed:
        for group in optimizer.param_groups:
            group["lr"] = new_learning_rate
        epochs_without_improvement = 0
    return (
        changed,
        old_learning_rate,
        new_learning_rate,
        epochs_without_improvement,
    )


def atomic_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp-{os.getpid()}"
    )
    try:
        temporary.write_text(
            json.dumps(
                dict(data),
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        os.replace(str(temporary), str(path))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp-{os.getpid()}"
    )
    try:
        with temporary.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(fieldnames),
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))
        os.replace(str(temporary), str(path))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_torch_save(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp-{os.getpid()}"
    )
    try:
        torch.save(dict(data), str(temporary))
        os.replace(str(temporary), str(path))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def unwrap_model(
    model: DistributedDataParallel,
) -> ContrastiveModel:
    return model.module


def checkpoint_payload(
    model: DistributedDataParallel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_epoch: int,
    best_validation_loss: float,
    center_matrix: torch.Tensor,
    class_names: Sequence[str],
    center_counts: torch.Tensor,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    unwrapped = unwrap_model(model)
    centers_cpu = center_matrix.detach().cpu().numpy()
    center_dictionary = {
        class_name: centers_cpu[index].copy()
        for index, class_name in enumerate(class_names)
    }
    return {
        "encoder_state_dict": unwrapped.encoder.state_dict(),
        "projector_state_dict": unwrapped.projector.state_dict(),
        "model_state_dict": unwrapped.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_validation_loss),
        "best_val_loss": float(best_validation_loss),
        "centers": center_dictionary,
        "center_matrix": centers_cpu,
        "center_counts": center_counts.detach().cpu().numpy(),
        "class_names": list(class_names),
        "config": dict(config),
        "feature_type": EXPECTED_FEATURE_TYPE,
        "loss": "mean_shifted_contrastive_nt_xent",
        "center_mode": "classwise",
        "center_normalization": False,
        "encoder_dim": EXPECTED_ENCODER_DIM,
        "proj_hidden_dim": EXPECTED_PROJECTION_HIDDEN_DIM,
        "proj_dim": EXPECTED_PROJECTION_DIM,
    }


def save_center_outputs(
    run_root: Path,
    center_matrix: torch.Tensor,
    center_counts: torch.Tensor,
    class_names: Sequence[str],
) -> None:
    centers_directory = run_root / "centers"
    centers_directory.mkdir(parents=True, exist_ok=True)
    matrix = center_matrix.detach().cpu().numpy()
    counts = center_counts.detach().cpu().numpy()
    np.save(
        str(centers_directory / "classwise_centers.npy"),
        {
            class_name: matrix[index].copy()
            for index, class_name in enumerate(class_names)
        },
        allow_pickle=True,
    )
    np.save(
        str(centers_directory / "center_matrix.npy"),
        matrix,
        allow_pickle=False,
    )
    rows: List[Dict[str, Any]] = []
    for index, class_name in enumerate(class_names):
        center = matrix[index]
        rows.append(
            {
                "class_name": class_name,
                "count": int(counts[index]),
                "center_dimension": int(center.shape[0]),
                "center_norm": float(np.linalg.norm(center)),
                "center_mean": float(center.mean()),
                "center_std": float(center.std()),
                "center_min": float(center.min()),
                "center_max": float(center.max()),
            }
        )
    write_csv(
        centers_directory / "classwise_center_stats.csv",
        [
            "class_name",
            "count",
            "center_dimension",
            "center_norm",
            "center_mean",
            "center_std",
            "center_min",
            "center_max",
        ],
        rows,
    )


def class_count_rows(
    class_names: Sequence[str],
    training_class_indices: np.ndarray,
    validation_class_indices: np.ndarray,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for index, class_name in enumerate(class_names):
        rows.append(
            {
                "class_name": class_name,
                "training_count": int(
                    np.count_nonzero(
                        training_class_indices == index
                    )
                ),
                "validation_count": int(
                    np.count_nonzero(
                        validation_class_indices == index
                    )
                ),
            }
        )
    return rows


def prepare_run_directory(run_root: Path) -> None:
    if run_root.exists():
        raise FileExistsError(
            f"Run directory already exists: {run_root}"
        )
    (run_root / "checkpoints").mkdir(
        parents=True,
        exist_ok=False,
    )
    (run_root / "centers").mkdir(
        parents=True,
        exist_ok=True,
    )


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
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank)


def train_worker(
    rank: int,
    world_size: int,
    port: int,
    config: Mapping[str, Any],
) -> None:
    initialize_distributed(rank, world_size, port)
    device = torch.device("cuda", rank)
    set_seed(int(config["seed"]), rank)

    train_h5 = Path(str(config["train_h5"]))
    validation_h5 = Path(str(config["validation_h5"]))
    init_checkpoint = Path(str(config["init_checkpoint"]))
    run_root = Path(str(config["run_root"]))

    training_numpy, training_classes_numpy, class_names = (
        read_h5_arrays(train_h5)
    )
    class_to_index = {
        class_name: index
        for index, class_name in enumerate(class_names)
    }
    if rank == 0:
        validation_numpy, validation_classes_numpy, _ = (
            read_h5_arrays(
                validation_h5,
                class_to_index=class_to_index,
            )
        )
    else:
        validation_numpy = None
        validation_classes_numpy = None

    training_points = torch.from_numpy(
        training_numpy
    ).to(device=device, non_blocking=False)
    training_class_indices = torch.from_numpy(
        training_classes_numpy
    ).to(device=device, non_blocking=False)

    if rank == 0:
        validation_points = torch.from_numpy(
            validation_numpy
        ).to(device=device, non_blocking=False)
        validation_class_indices = torch.from_numpy(
            validation_classes_numpy
        ).to(device=device, non_blocking=False)
    else:
        validation_points = None
        validation_class_indices = None

    del training_numpy
    if rank == 0:
        del validation_numpy

    model = ContrastiveModel().to(device)
    load_initialization_weights(
        model,
        init_checkpoint,
        device,
    )

    class_count = len(class_names)
    if rank == 0:
        center_matrix, center_counts = compute_classwise_centers(
            model=model,
            training_points=training_points,
            training_class_indices=training_class_indices,
            class_count=class_count,
            batch_size=int(config["center_batch_size"]),
        )
    else:
        center_matrix = torch.empty(
            class_count,
            EXPECTED_PROJECTION_DIM,
            dtype=torch.float32,
            device=device,
        )
        center_counts = torch.empty(
            class_count,
            dtype=torch.float64,
            device=device,
        )

    dist.broadcast(center_matrix, src=0)
    dist.broadcast(center_counts, src=0)
    dist.barrier()

    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    distributed_model = DistributedDataParallel(
        model,
        device_ids=[rank],
        output_device=rank,
        broadcast_buffers=False,
    )
    optimizer = create_optimizer(
        distributed_model,
        config,
    )

    training_rows: List[Dict[str, Any]] = []
    validation_rows: List[Dict[str, Any]] = []
    learning_rate_rows: List[Dict[str, Any]] = []

    best_epoch = 0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    training_started = time.time()

    if rank == 0:
        save_center_outputs(
            run_root,
            center_matrix,
            center_counts,
            class_names,
        )
        counts_rows = class_count_rows(
            class_names,
            training_classes_numpy,
            validation_classes_numpy,
        )
        write_csv(
            run_root / "class_counts.csv",
            [
                "class_name",
                "training_count",
                "validation_count",
            ],
            counts_rows,
        )

    for epoch in range(1, int(config["epochs"]) + 1):
        epoch_started = time.time()
        train_sums = run_training_epoch(
            model=distributed_model,
            optimizer=optimizer,
            training_points=training_points,
            training_class_indices=training_class_indices,
            center_matrix=center_matrix,
            config=config,
            rank=rank,
            world_size=world_size,
            epoch=epoch,
        )

        dist.barrier()
        if rank == 0:
            validation_sums = run_validation_epoch(
                model=unwrap_model(distributed_model),
                validation_points=validation_points,
                validation_class_indices=validation_class_indices,
                center_matrix=center_matrix,
                config=config,
            )
            validation_loss_tensor = validation_sums[0] / validation_sums[-1]
        else:
            validation_sums = torch.empty(
                len(METRIC_NAMES) + 1,
                dtype=torch.float64,
                device=device,
            )
            validation_loss_tensor = torch.empty(
                (),
                dtype=torch.float64,
                device=device,
            )

        dist.broadcast(validation_sums, src=0)
        dist.broadcast(validation_loss_tensor, src=0)

        if rank == 0:
            training_metrics = metric_dictionary(train_sums)
            validation_metrics = metric_dictionary(
                validation_sums
            )
            validation_loss = float(
                validation_loss_tensor.item()
            )

            improved = validation_loss < best_validation_loss
            if improved:
                best_validation_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            (
                learning_rate_changed,
                old_learning_rate,
                new_learning_rate,
                epochs_without_improvement,
            ) = update_plateau_learning_rate(
                optimizer,
                config,
                epochs_without_improvement,
            )

            scheduler_state = torch.tensor(
                [
                    float(new_learning_rate),
                    float(epochs_without_improvement),
                    float(best_validation_loss),
                    float(best_epoch),
                ],
                dtype=torch.float64,
                device=device,
            )
        else:
            improved = False
            learning_rate_changed = False
            old_learning_rate = 0.0
            new_learning_rate = 0.0
            scheduler_state = torch.empty(
                4,
                dtype=torch.float64,
                device=device,
            )

        dist.broadcast(scheduler_state, src=0)
        synchronized_learning_rate = float(
            scheduler_state[0].item()
        )
        epochs_without_improvement = int(
            scheduler_state[1].item()
        )
        best_validation_loss = float(
            scheduler_state[2].item()
        )
        best_epoch = int(
            scheduler_state[3].item()
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = synchronized_learning_rate

        if rank == 0:
            epoch_seconds = time.time() - epoch_started
            training_row = {
                "epoch": epoch,
                **training_metrics,
                "learning_rate": synchronized_learning_rate,
                "epoch_seconds": epoch_seconds,
            }
            validation_row = {
                "epoch": epoch,
                **validation_metrics,
                "learning_rate": synchronized_learning_rate,
                "epoch_seconds": epoch_seconds,
            }
            training_rows.append(training_row)
            validation_rows.append(validation_row)
            learning_rate_rows.append(
                {
                    "epoch": epoch,
                    "old_learning_rate": old_learning_rate,
                    "new_learning_rate": new_learning_rate,
                    "changed": int(learning_rate_changed),
                    "epochs_without_improvement":
                        epochs_without_improvement,
                    "best_epoch": best_epoch,
                    "best_validation_loss":
                        best_validation_loss,
                }
            )

            payload = checkpoint_payload(
                model=distributed_model,
                optimizer=optimizer,
                epoch=epoch,
                best_epoch=best_epoch,
                best_validation_loss=best_validation_loss,
                center_matrix=center_matrix,
                class_names=class_names,
                center_counts=center_counts,
                config=config,
            )
            epoch_path = (
                run_root
                / "checkpoints"
                / f"epoch_{epoch:04d}.pth"
            )
            atomic_torch_save(payload, epoch_path)
            atomic_torch_save(
                payload,
                run_root / "checkpoints" / "last.pth",
            )
            if improved:
                atomic_torch_save(
                    payload,
                    run_root / "checkpoints" / "best.pth",
                )

            write_csv(
                run_root / "train_log.csv",
                list(training_rows[0].keys()),
                training_rows,
            )
            write_csv(
                run_root / "validation_log.csv",
                list(validation_rows[0].keys()),
                validation_rows,
            )
            write_csv(
                run_root / "learning_rate_log.csv",
                list(learning_rate_rows[0].keys()),
                learning_rate_rows,
            )

            print(
                f"[Epoch {epoch:03d}/{int(config['epochs']):03d}] "
                f"train_loss={training_metrics['loss']:.6f}, "
                f"validation_loss={validation_metrics['loss']:.6f}, "
                f"train_pos={training_metrics['positive_similarity']:.4f}, "
                f"train_neg={training_metrics['negative_similarity']:.4f}, "
                f"validation_pos="
                f"{validation_metrics['positive_similarity']:.4f}, "
                f"validation_neg="
                f"{validation_metrics['negative_similarity']:.4f}, "
                f"lr={synchronized_learning_rate:.8f}, "
                f"best_epoch={best_epoch}, "
                f"best_validation_loss={best_validation_loss:.6f}",
                flush=True,
            )

        dist.barrier()

    if rank == 0:
        elapsed = time.time() - training_started
        summary = {
            "dataset": str(config["dataset"]),
            "run_id": str(config["run_id"]),
            "world_size": int(world_size),
            "epochs": int(config["epochs"]),
            "training_size": int(training_points.shape[0]),
            "validation_size": int(validation_points.shape[0]),
            "class_count": len(class_names),
            "classes": list(class_names),
            "best_epoch": int(best_epoch),
            "best_validation_loss": float(
                best_validation_loss
            ),
            "total_runtime_seconds": float(elapsed),
            "initialization_checkpoint":
                str(config["init_checkpoint"]),
            "initialization_checkpoint_sha256":
                sha256_file(init_checkpoint),
            "best_checkpoint":
                str(run_root / "checkpoints" / "best.pth"),
            "last_checkpoint":
                str(run_root / "checkpoints" / "last.pth"),
            "protocol": {
                "center_source": "complete_training_h5",
                "center_scope": "classwise",
                "center_normalization": False,
                "feature_space": "normalized_projection",
                "loss": "mean_shifted_contrastive_nt_xent",
                "validation_augmentation": "random_same_as_training",
                "global_batch_size":
                    int(config["global_batch_size"]),
                "gpu_residency": dict(config["residency"]),
            },
        }
        atomic_json(run_root / "summary.json", summary)

    dist.barrier()
    dist.destroy_process_group()


def print_validation_summary(config: Mapping[str, Any]) -> None:
    train_metadata = read_h5_metadata(
        Path(str(config["train_h5"]))
    )
    validation_metadata = read_h5_metadata(
        Path(str(config["validation_h5"]))
    )
    checkpoint_metadata = validate_initialization_checkpoint(
        Path(str(config["init_checkpoint"]))
    )
    classes = sorted(set(train_metadata["class_names"]))
    print("VALIDATE_ONLY=PASS")
    print(f"DATASET={config['dataset']}")
    print(f"TRAIN_H5={config['train_h5']}")
    print(f"VALIDATION_H5={config['validation_h5']}")
    print(f"TRAIN_SIZE={train_metadata['sample_count']}")
    print(
        f"VALIDATION_SIZE="
        f"{validation_metadata['sample_count']}"
    )
    print(f"CLASS_COUNT={len(classes)}")
    print(f"CLASSES={','.join(classes)}")
    print(
        f"INIT_CHECKPOINT={config['init_checkpoint']}"
    )
    print(
        "INIT_CHECKPOINT_SHA256="
        f"{checkpoint_metadata['sha256']}"
    )
    print(f"RUN_ROOT={config['run_root']}")


def main() -> None:
    arguments = parse_arguments()
    config = resolve_configuration(arguments)
    if arguments.validate_only:
        print_validation_summary(config)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MSC training")
    visible_device_count = int(torch.cuda.device_count())
    requested_world_size = int(arguments.world_size)
    world_size = (
        visible_device_count
        if requested_world_size <= 0
        else requested_world_size
    )
    if world_size < 1 or world_size > visible_device_count:
        raise ValueError(
            f"Invalid world size {world_size}; "
            f"visible CUDA devices={visible_device_count}"
        )
    if int(config["global_batch_size"]) < 2 * world_size:
        raise ValueError(
            "Global batch size must provide at least two samples per rank"
        )

    run_root = Path(str(config["run_root"]))
    prepare_run_directory(run_root)
    atomic_json(run_root / "config.json", config)

    port = find_free_port()
    mp.spawn(
        train_worker,
        args=(world_size, port, config),
        nprocs=world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
