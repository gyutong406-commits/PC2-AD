from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import socket
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.nn.parallel import DistributedDataParallel

from approach.train.contrastive_normality.contrastive_core import (
    ENCODER_DIMENSION,
    PATCH_KEY,
    PROJECTION_DIMENSION,
    PROJECTION_HIDDEN_DIMENSION,
    NormalityPatchDataset,
    SharedContrastiveModel,
    augment_normality_patch,
    set_random_seed,
    symmetric_infonce_loss_and_metrics,
    contrastive_loss_and_metric_tensors,
)


TRAIN_H5_NAME = "train_normality_patches.h5"
VALIDATION_H5_NAME = "validation_normality_patches.h5"
CHECKPOINT_DIRECTORY = "checkpoints"
BEST_CHECKPOINT_NAME = "best.pth"
LAST_CHECKPOINT_NAME = "last.pth"
MSC_INITIALIZATION_CHECKPOINT_NAME = "epoch_0050.pth"


class ContrastivePretrainError(RuntimeError):
    pass


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the shared contrastive "
            "normality pretraining stage."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default="",
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max_validation_samples",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max_validation_batches",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite",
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
        raise ContrastivePretrainError(
            f"configuration must be a mapping: {path}"
        )

    return value


def resolve_repository_path(
    root: Path,
    value: str,
) -> Path:
    path = (root / value).resolve()

    if path != root and root not in path.parents:
        raise ContrastivePretrainError(
            f"path escapes repository: {value}"
        )

    return path


def resolve_input_path(
    root: Path,
    value: str,
) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def display_path(path: Path) -> str:
    resolved = Path(path).resolve()
    root = repository_root().resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)




def validate_stage(
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    stages = config.get("stages")

    if not isinstance(stages, dict):
        raise ContrastivePretrainError(
            "missing configuration section: stages"
        )

    stage = stages.get(
        "contrastive_pretrain"
    )

    if not isinstance(stage, dict):
        raise ContrastivePretrainError(
            "missing configuration section: "
            "stages.contrastive_pretrain"
        )

    expected = {
        "implementation": "shared",
        "encoder": "PointNetEncoder",
        "encoder_dimension": 512,
        "projection_head": "ProjectionHead",
        "projection_dimension": 128,
        "loss": "symmetric_infonce",
        "temperature": 0.25,
        "optimizer": "sgd",
        "learning_rate": 0.001,
        "weight_decay": 5e-5,
        "momentum": 0.0,
        "batch_size": 64,
        "scheduler": "none",
        "seed": 42,
        "save_each_epoch": True,
        "msc_initialization_epoch": 50,
    }

    for key, expected_value in expected.items():
        actual = stage.get(key)

        if actual != expected_value:
            raise ContrastivePretrainError(
                f"contrastive_pretrain.{key}: "
                f"expected {expected_value!r}, "
                f"received {actual!r}"
            )

    epochs = int(stage.get("epochs", 0))
    initialization_epoch = int(
        stage.get("msc_initialization_epoch", 0)
    )

    if epochs <= 0:
        raise ContrastivePretrainError(
            "contrastive_pretrain.epochs must be positive"
        )

    if epochs < initialization_epoch:
        raise ContrastivePretrainError(
            "contrastive_pretrain.epochs must be greater than "
            "or equal to msc_initialization_epoch"
        )

    return stage


def build_run_id(
    requested: str,
) -> str:
    value = requested.strip()

    if value:
        return value

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


def discover_execution_mode() -> Dict[str, Any]:
    world_size = int(
        os.environ.get(
            "WORLD_SIZE",
            "1",
        )
    )
    rank = int(
        os.environ.get(
            "RANK",
            "0",
        )
    )
    local_rank = int(
        os.environ.get(
            "LOCAL_RANK",
            "0",
        )
    )

    visible_gpu_count = (
        torch.cuda.device_count()
        if torch.cuda.is_available()
        else 0
    )

    if world_size > 1:
        mode = "torchrun_ddp"
    elif visible_gpu_count > 1:
        mode = "ddp_spawn"
    else:
        mode = "single_gpu"

    return {
        "mode": mode,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "visible_gpu_count": visible_gpu_count,
    }


def resolve_paths(
    config: Mapping[str, Any],
    run_id: str,
) -> Dict[str, Path]:
    root = repository_root()
    stages = config["stages"]
    normality_stage = stages["normality_data"]
    pretrain_stage = stages["contrastive_pretrain"]

    normality_root_value = normality_stage.get(
        "output_root",
        "",
    )
    output_parent_value = pretrain_stage.get(
        "output_root"
    )

    if not isinstance(output_parent_value, str):
        raise ContrastivePretrainError(
            "contrastive_pretrain.output_root "
            "must be a string"
        )

    output_parent = resolve_repository_path(
        root,
        output_parent_value,
    )

    train_value = normality_stage.get("train_h5")
    validation_value = normality_stage.get(
        "validation_h5"
    )

    if train_value is None or validation_value is None:
        if not isinstance(normality_root_value, str):
            raise ContrastivePretrainError(
                "normality_data.output_root must be "
                "a string when explicit H5 paths "
                "are not supplied"
            )
        normality_root = resolve_input_path(
            root,
            normality_root_value,
        )
        train_h5 = (
            normality_root / TRAIN_H5_NAME
        )
        validation_h5 = (
            normality_root / VALIDATION_H5_NAME
        )
    else:
        if not isinstance(train_value, str):
            raise ContrastivePretrainError(
                "normality_data.train_h5 must be "
                "a string"
            )
        if not isinstance(validation_value, str):
            raise ContrastivePretrainError(
                "normality_data.validation_h5 must "
                "be a string"
            )
        train_h5 = resolve_input_path(
            root,
            train_value,
        )
        validation_h5 = resolve_input_path(
            root,
            validation_value,
        )

    return {
        "train_h5": train_h5.resolve(),
        "validation_h5": validation_h5.resolve(),
        "output_parent": output_parent,
        "run_root": output_parent / run_id,
    }




def augmentation_arguments() -> argparse.Namespace:
    return argparse.Namespace(
        rotate_z=True,
        scale_min=0.9,
        scale_max=1.1,
        jitter_std=0.002,
        jitter_clip=0.01,
        dropout_max=0.1,
    )


def create_optimizer(
    model: torch.nn.Module,
    stage: Mapping[str, Any],
) -> torch.optim.Optimizer:
    if str(stage["optimizer"]).lower() != "sgd":
        raise ContrastivePretrainError(
            "only the locked SGD optimizer is allowed"
        )

    return torch.optim.SGD(
        model.parameters(),
        lr=float(
            stage["learning_rate"]
        ),
        momentum=float(
            stage["momentum"]
        ),
        weight_decay=float(
            stage["weight_decay"]
        ),
    )


def unwrap_model(
    model: torch.nn.Module,
) -> SharedContrastiveModel:
    if isinstance(
        model,
        DistributedDataParallel,
    ):
        return model.module

    return model




class WeightedMeter:
    def __init__(self):
        self.sums: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def update(self, metrics: Dict[str, float], weight: int) -> None:
        for k, v in metrics.items():
            if not np.isfinite(v):
                continue
            self.sums[k] = self.sums.get(k, 0.0) + float(v) * int(weight)
            self.counts[k] = self.counts.get(k, 0) + int(weight)

    def mean(self, key: str, default: float = float("nan")) -> float:
        if key not in self.sums or self.counts.get(key, 0) == 0:
            return default
        return self.sums[key] / self.counts[key]

    def to_dict(self) -> Dict[str, float]:
        return {k: self.mean(k) for k in sorted(self.sums.keys())}


def worker_init_fn(worker_id: int):
    # Make data loading reproducible enough across workers.
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def save_checkpoint(
    path: Path,
    model: SharedContrastiveModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "encoder_state_dict": model.encoder.state_dict(),
        "projector_state_dict": model.projector.state_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "config": config,
        "feature_type": "z",
        "encoder_dim": int(config["encoder_dimension"]),
        "proj_dim": int(config["projection_dimension"]),
    }
    torch.save(ckpt, path)


def prepare_out_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"out_dir exists and is not empty; use --overwrite to replace: {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)




def reduce_training_metrics(
    meter: WeightedMeter,
    device: torch.device,
    distributed: bool,
) -> Dict[str, float]:
    keys = [
        "loss",
        "pos_sim",
        "neg_sim",
        "feature_norm_mean",
    ]

    values = torch.tensor(
        [
            float(
                meter.sums.get(
                    key,
                    0.0,
                )
            )
            for key in keys
        ]
        + [float(meter.count)],
        dtype=torch.float64,
        device=device,
    )

    if distributed:
        dist.all_reduce(
            values,
            op=dist.ReduceOp.SUM,
        )

    count = max(
        float(values[-1].item()),
        1.0,
    )

    return {
        key: float(
            values[index].item()
            / count
        )
        for index, key in enumerate(keys)
    }


def run_epoch_shared(
    model: torch.nn.Module,
    loader: Iterable[torch.Tensor],
    optimizer: Optional[
        torch.optim.Optimizer
    ],
    device: torch.device,
    augmentation_args: argparse.Namespace,
    temperature: float,
    train: bool,
    max_batches: int,
    reduce_across_ranks: bool,
) -> Dict[str, float]:
    if train:
        model.train()
    else:
        model.eval()

    metric_keys = (
        "loss",
        "pos_sim",
        "neg_sim",
        "feature_norm_mean",
    )
    accumulator = torch.zeros(
        len(metric_keys) * 2,
        dtype=torch.float64,
        device=device,
    )
    processed_batches = 0

    context = (
        torch.enable_grad()
        if train
        else torch.no_grad()
    )

    with context:
        for batch_index, patch in enumerate(
            loader
        ):
            if (
                max_batches > 0
                and batch_index >= max_batches
            ):
                break

            if (
                patch.device != device
                or patch.dtype != torch.float32
            ):
                patch = patch.to(
                    device=device,
                    dtype=torch.float32,
                    non_blocking=True,
                )

            first_view = augment_normality_patch(
                patch,
                augmentation_args,
            )
            second_view = augment_normality_patch(
                patch,
                augmentation_args,
            )

            _, first_projection = model(
                first_view
            )
            _, second_projection = model(
                second_view
            )

            loss, metric_tensors = (
                contrastive_loss_and_metric_tensors(
                    first_projection,
                    second_projection,
                    temperature,
                )
            )

            if train:
                if optimizer is None:
                    raise ContrastivePretrainError(
                        "optimizer is required "
                        "for training"
                    )

                optimizer.zero_grad(
                    set_to_none=True
                )
                loss.backward()
                optimizer.step()

            weight = float(patch.shape[0])
            for index, key in enumerate(metric_keys):
                accumulator[index].add_(
                    metric_tensors[key].to(
                        dtype=torch.float64
                    ) * weight
                )
                accumulator[
                    len(metric_keys) + index
                ].add_(weight)

            processed_batches += 1

    if processed_batches == 0:
        raise ContrastivePretrainError(
            "no usable batches were processed"
        )

    if reduce_across_ranks:
        dist.all_reduce(
            accumulator,
            op=dist.ReduceOp.SUM,
        )

    sums = accumulator[:len(metric_keys)]
    counts = accumulator[len(metric_keys):]

    return {
        key: float(
            (
                sums[index]
                / counts[index].clamp_min(1.0)
            ).item()
        )
        for index, key in enumerate(metric_keys)
    }


def initialize_distributed(
    local_rank: int,
    rank: int,
    world_size: int,
) -> Tuple[torch.device, bool]:
    distributed = world_size > 1

    if not torch.cuda.is_available():
        raise ContrastivePretrainError(
            "CUDA is required"
        )

    visible_gpu_count = (
        torch.cuda.device_count()
    )

    if local_rank >= visible_gpu_count:
        raise ContrastivePretrainError(
            f"local rank {local_rank} exceeds "
            f"visible GPU count {visible_gpu_count}"
        )

    torch.cuda.set_device(local_rank)
    device = torch.device(
        f"cuda:{local_rank}"
    )

    if distributed and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )

    return device, distributed


def materialize_dataset_on_gpu(
    dataset: NormalityPatchDataset,
    device: torch.device,
) -> torch.Tensor:
    tensor = torch.from_numpy(
        dataset.patches
    ).to(
        device=device,
        dtype=torch.float32,
        non_blocking=False,
    )

    if not tensor.is_contiguous():
        tensor = tensor.contiguous()

    return tensor


def build_gpu_train_indices(
    sample_count: int,
    batch_size: int,
    epoch: int,
    seed: int,
    rank: int,
    world_size: int,
    device: torch.device,
    distributed: bool,
) -> torch.Tensor:
    global_batch_size = (
        int(batch_size) * int(world_size)
    )
    usable_count = (
        int(sample_count)
        // global_batch_size
        * global_batch_size
    )

    if usable_count < global_batch_size:
        raise ContrastivePretrainError(
            "training set is too small for "
            "one complete global batch"
        )

    if rank == 0:
        generator = torch.Generator(
            device=device
        )
        generator.manual_seed(
            int(seed) + int(epoch)
        )
        permutation = torch.randperm(
            int(sample_count),
            generator=generator,
            device=device,
            dtype=torch.int64,
        )
    else:
        permutation = torch.empty(
            int(sample_count),
            device=device,
            dtype=torch.int64,
        )

    if distributed:
        dist.broadcast(
            permutation,
            src=0,
        )

    permutation = permutation[:usable_count]

    local_indices = permutation[
        int(rank)::int(world_size)
    ]

    expected_local_count = (
        usable_count // int(world_size)
    )
    if int(local_indices.numel()) != (
        expected_local_count
    ):
        raise ContrastivePretrainError(
            "rank-local index count mismatch"
        )

    return local_indices.contiguous()


def iter_gpu_batches(
    data: torch.Tensor,
    indices: torch.Tensor,
    batch_size: int,
    drop_last: bool,
) -> Iterable[torch.Tensor]:
    sample_count = int(indices.numel())

    for start in range(
        0,
        sample_count,
        int(batch_size),
    ):
        end = min(
            start + int(batch_size),
            sample_count,
        )

        if (
            bool(drop_last)
            and end - start < int(batch_size)
        ):
            break

        yield data.index_select(
            0,
            indices[start:end],
        )


def build_gpu_validation_indices(
    sample_count: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.arange(
        int(sample_count),
        device=device,
        dtype=torch.int64,
    )


def train_worker(
    local_rank: int,
    world_size: int,
    config_path_value: str,
    run_id: str,
    options: Mapping[str, Any],
) -> None:
    config_path = Path(
        config_path_value
    ).resolve()
    config = load_config(
        config_path
    )
    stage = validate_stage(config)
    paths = resolve_paths(
        config,
        run_id,
    )

    external_torchrun = (
        int(
            os.environ.get(
                "WORLD_SIZE",
                "1",
            )
        )
        > 1
    )

    if external_torchrun:
        local_rank = int(
            os.environ["LOCAL_RANK"]
        )
        rank = int(
            os.environ["RANK"]
        )
        world_size = int(
            os.environ["WORLD_SIZE"]
        )
    else:
        rank = local_rank

    device, distributed = (
        initialize_distributed(
            local_rank=local_rank,
            rank=rank,
            world_size=world_size,
        )
    )

    is_primary = rank == 0

    seed = int(stage["seed"])
    set_random_seed(
        seed + rank,
        bool(options["deterministic"]),
    )

    run_root = paths["run_root"]

    if is_primary:
        prepare_out_dir(
            run_root,
            bool(options["overwrite"]),
        )

    if distributed:
        dist.barrier()

    train_h5 = paths["train_h5"]
    validation_h5 = paths[
        "validation_h5"
    ]

    if not train_h5.is_file():
        raise FileNotFoundError(train_h5)

    if not validation_h5.is_file():
        raise FileNotFoundError(
            validation_h5
        )

    normality_stage = config["stages"][
        "normality_data"
    ]
    patch_key = str(
        normality_stage.get(
            "patch_key",
            PATCH_KEY,
        )
    )
    class_key = str(
        normality_stage.get(
            "class_key",
            "class_name",
        )
    )
    patch_points = int(
        normality_stage.get(
            "patch_points",
            1024,
        )
    )
    require_normalized = bool(
        normality_stage.get(
            "require_normalized",
            False,
        )
    )
    expected_normalize_mode = str(
        normality_stage.get(
            "expected_normalize_mode",
            "",
        )
    )

    train_set = NormalityPatchDataset(
        train_h5,
        max_samples=int(
            options["max_train_samples"]
        ),
        patch_key=patch_key,
        class_key=class_key,
        expected_points=patch_points,
        require_normalized=require_normalized,
        expected_normalize_mode=(
            expected_normalize_mode
        ),
    )

    validation_set = (
        NormalityPatchDataset(
            validation_h5,
            max_samples=int(
                options[
                    "max_validation_samples"
                ]
            ),
            patch_key=patch_key,
            class_key=class_key,
            expected_points=patch_points,
            require_normalized=require_normalized,
            expected_normalize_mode=(
                expected_normalize_mode
            ),
        )
        if is_primary
        else None
    )

    train_size = int(len(train_set))
    train_class_counts = (
        train_set.class_counts()
    )
    train_host_bytes = int(
        train_set.estimated_bytes
    )

    if train_size < 2:
        raise ContrastivePretrainError(
            f"train set too small: "
            f"{train_size}"
        )

    validation_size = 0
    validation_class_counts = {}
    validation_host_bytes = 0

    if is_primary:
        if validation_set is None:
            raise ContrastivePretrainError(
                "primary validation dataset "
                "is missing"
            )

        validation_size = int(
            len(validation_set)
        )
        validation_class_counts = (
            validation_set.class_counts()
        )
        validation_host_bytes = int(
            validation_set.estimated_bytes
        )

        if validation_size < 2:
            raise ContrastivePretrainError(
                f"validation set too small: "
                f"{validation_size}"
            )

    train_tensor = materialize_dataset_on_gpu(
        train_set,
        device,
    )

    validation_tensor = None
    validation_indices = None

    if is_primary:
        validation_tensor = (
            materialize_dataset_on_gpu(
                validation_set,
                device,
            )
        )
        validation_indices = (
            build_gpu_validation_indices(
                validation_size,
                device,
            )
        )

    del train_set
    del validation_set

    if distributed:
        dist.barrier()

    model = SharedContrastiveModel(
        encoder_dim=int(
            stage["encoder_dimension"]
        ),
        proj_hidden_dim=(
            PROJECTION_HIDDEN_DIMENSION
        ),
        proj_dim=int(
            stage["projection_dimension"]
        ),
    ).to(device)

    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

    optimizer = create_optimizer(
        model,
        stage,
    )
    augmentation_args = (
        augmentation_arguments()
    )

    configuration_record = {
        "dataset": config["dataset"][
            "name"
        ],
        "run_id": run_id,
        "config_path": str(
            config_path.relative_to(
                repository_root()
            )
        ),
        "train_h5": display_path(train_h5),
        "validation_h5": display_path(validation_h5),
        "train_size": train_size,
        "validation_size": validation_size,
        "train_class_counts": (
            train_class_counts
        ),
        "validation_class_counts": (
            validation_class_counts
        ),
        "encoder": "PointNetEncoder",
        "encoder_dimension": (
            ENCODER_DIMENSION
        ),
        "projection_hidden_dimension": (
            PROJECTION_HIDDEN_DIMENSION
        ),
        "projection_dimension": (
            PROJECTION_DIMENSION
        ),
        "feature_type": "z",
        "input_field": patch_key,
        "augmentation": {
            "rotate_z": True,
            "scale_min": 0.9,
            "scale_max": 1.1,
            "jitter_std": 0.002,
            "jitter_clip": 0.01,
            "dropout_max": 0.1,
        },
        "loss": (
            "symmetric InfoNCE on "
            "L2-normalized projection"
        ),
        "temperature": float(
            stage["temperature"]
        ),
        "optimizer": "sgd",
        "learning_rate": float(
            stage["learning_rate"]
        ),
        "weight_decay": float(
            stage["weight_decay"]
        ),
        "momentum": float(
            stage["momentum"]
        ),
        "scheduler": "none",
        "batch_size_per_rank": int(
            stage["batch_size"]
        ),
        "epochs": int(
            stage["epochs"]
        ),
        "seed": seed,
        "world_size": world_size,
        "execution_mode": (
            "ddp"
            if distributed
            else "single_gpu"
        ),
        "validation_policy": (
            "primary_rank_only"
        ),
        "checkpoint_policy": {
            "best": (
                "checkpoints/best.pth "
                "by lowest validation loss"
            ),
            "last": (
                "checkpoints/last.pth "
                "overwritten each epoch"
            ),
            "every_epoch": True,
            "epoch_pattern": (
                "checkpoints/"
                "epoch_XXXX.pth"
            ),
            "msc_initialization": (
                "checkpoints/"
                "epoch_0050.pth"
            ),
        },
    }

    if is_primary:
        save_json(
            run_root / "config.json",
            configuration_record,
        )

        class_rows = [
            {
                "split": "train",
                "class_name": key,
                "count": value,
            }
            for key, value
            in train_class_counts.items()
        ] + [
            {
                "split": "validation",
                "class_name": key,
                "count": value,
            }
            for key, value
            in validation_class_counts.items()
        ]

        pd.DataFrame(
            class_rows
        ).to_csv(
            run_root / "class_counts.csv",
            index=False,
            encoding="utf-8-sig",
        )

    train_rows: List[
        Dict[str, float]
    ] = []
    validation_rows: List[
        Dict[str, float]
    ] = []

    best_validation_loss = float(
        "inf"
    )
    best_epoch = 0

    for epoch in range(
        1,
        int(stage["epochs"]) + 1,
    ):
        train_indices = (
            build_gpu_train_indices(
                sample_count=train_size,
                batch_size=int(
                    stage["batch_size"]
                ),
                epoch=epoch,
                seed=seed,
                rank=rank,
                world_size=world_size,
                device=device,
                distributed=distributed,
            )
        )

        train_batches = iter_gpu_batches(
            data=train_tensor,
            indices=train_indices,
            batch_size=int(
                stage["batch_size"]
            ),
            drop_last=True,
        )

        train_metrics = run_epoch_shared(
            model=model,
            loader=train_batches,
            optimizer=optimizer,
            device=device,
            augmentation_args=(
                augmentation_args
            ),
            temperature=float(
                stage["temperature"]
            ),
            train=True,
            max_batches=int(
                options[
                    "max_train_batches"
                ]
            ),
            reduce_across_ranks=(
                distributed
            ),
        )

        validation_metrics = None

        if is_primary:
            if (
                validation_tensor is None
                or validation_indices is None
            ):
                raise ContrastivePretrainError(
                    "primary validation GPU "
                    "data is missing"
                )

            validation_batches = (
                iter_gpu_batches(
                    data=validation_tensor,
                    indices=validation_indices,
                    batch_size=int(
                        stage["batch_size"]
                    ),
                    drop_last=False,
                )
            )

            validation_metrics = run_epoch_shared(
                model=unwrap_model(model),
                loader=validation_batches,
                optimizer=None,
                device=device,
                augmentation_args=(
                    augmentation_args
                ),
                temperature=float(
                    stage["temperature"]
                ),
                train=False,
                max_batches=int(
                    options[
                        "max_validation_batches"
                    ]
                ),
                reduce_across_ranks=False,
            )

        if distributed:
            dist.barrier()

        if not is_primary:
            continue

        if validation_metrics is None:
            raise ContrastivePretrainError(
                "validation metrics are missing"
            )

        validation_loss = float(
            validation_metrics.get(
                "loss",
                float("inf"),
            )
        )

        learning_rate = float(
            optimizer.param_groups[0]["lr"]
        )

        train_rows.append(
            {
                "epoch": epoch,
                "lr": learning_rate,
                **{
                    key: float(value)
                    for key, value
                    in train_metrics.items()
                },
            }
        )

        validation_rows.append(
            {
                "epoch": epoch,
                "lr": learning_rate,
                **{
                    key: float(value)
                    for key, value
                    in validation_metrics.items()
                },
            }
        )

        pd.DataFrame(
            train_rows
        ).to_csv(
            run_root / "train_log.csv",
            index=False,
            encoding="utf-8-sig",
        )

        pd.DataFrame(
            validation_rows
        ).to_csv(
            run_root
            / "validation_log.csv",
            index=False,
            encoding="utf-8-sig",
        )

        base_model = unwrap_model(
            model
        )

        if (
            np.isfinite(
                validation_loss
            )
            and validation_loss
            < best_validation_loss
        ):
            best_validation_loss = (
                validation_loss
            )
            best_epoch = epoch

            save_checkpoint(
                run_root
                / CHECKPOINT_DIRECTORY
                / BEST_CHECKPOINT_NAME,
                base_model,
                optimizer,
                epoch,
                best_validation_loss,
                configuration_record,
            )

        save_checkpoint(
            run_root
            / CHECKPOINT_DIRECTORY
            / LAST_CHECKPOINT_NAME,
            base_model,
            optimizer,
            epoch,
            best_validation_loss,
            configuration_record,
        )

        save_checkpoint(
            run_root
            / CHECKPOINT_DIRECTORY
            / f"epoch_{epoch:04d}.pth",
            base_model,
            optimizer,
            epoch,
            best_validation_loss,
            configuration_record,
        )

        print(
            f"[Epoch {epoch:03d}/"
            f"{int(stage['epochs']):03d}] "
            f"train_loss="
            f"{train_metrics['loss']:.6f}, "
            f"validation_loss="
            f"{validation_metrics['loss']:.6f}, "
            f"train_pos="
            f"{train_metrics['pos_sim']:.4f}, "
            f"train_neg="
            f"{train_metrics['neg_sim']:.4f}, "
            f"validation_pos="
            f"{validation_metrics['pos_sim']:.4f}, "
            f"validation_neg="
            f"{validation_metrics['neg_sim']:.4f}, "
            f"best_epoch={best_epoch}, "
            f"best_validation_loss="
            f"{best_validation_loss:.6f}",
            flush=True,
        )

    if is_primary:
        required_msc_checkpoint = (
            run_root
            / CHECKPOINT_DIRECTORY
            / MSC_INITIALIZATION_CHECKPOINT_NAME
        )

        if not required_msc_checkpoint.is_file():
            raise ContrastivePretrainError(
                "required MSC initialization "
                "checkpoint is missing: "
                f"{required_msc_checkpoint}"
            )

        summary = {
            "dataset": config["dataset"][
                "name"
            ],
            "run_id": run_id,
            "best_epoch": int(
                best_epoch
            ),
            "best_validation_loss": float(
                best_validation_loss
            ),
            "epochs": int(
                stage["epochs"]
            ),
            "best_checkpoint": str(
                (
                    run_root
                    / CHECKPOINT_DIRECTORY
                    / BEST_CHECKPOINT_NAME
                ).relative_to(
                    repository_root()
                )
            ),
            "last_checkpoint": str(
                (
                    run_root
                    / CHECKPOINT_DIRECTORY
                    / LAST_CHECKPOINT_NAME
                ).relative_to(
                    repository_root()
                )
            ),
            "msc_initialization_checkpoint": str(
                required_msc_checkpoint.relative_to(
                    repository_root()
                )
            ),
            "world_size": world_size,
            "validation_policy": (
                "primary_rank_only"
            ),
        }

        save_json(
            run_root / "summary.json",
            summary,
        )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def validate_only_summary(
    config_path: Path,
    run_id: str,
) -> Dict[str, Any]:
    config = load_config(
        config_path
    )
    stage = validate_stage(config)
    paths = resolve_paths(
        config,
        run_id,
    )
    execution = discover_execution_mode()

    return {
        "dataset": config["dataset"][
            "name"
        ],
        "run_id": run_id,
        "train_h5": display_path(paths["train_h5"]),
        "train_h5_exists": (
            paths["train_h5"].is_file()
        ),
        "validation_h5": display_path(paths["validation_h5"]),
        "validation_h5_exists": (
            paths[
                "validation_h5"
            ].is_file()
        ),
        "output_parent": str(
            paths[
                "output_parent"
            ].relative_to(
                repository_root()
            )
        ),
        "run_root": str(
            paths["run_root"].relative_to(
                repository_root()
            )
        ),
        "encoder": stage["encoder"],
        "encoder_dimension": (
            stage[
                "encoder_dimension"
            ]
        ),
        "projection_head": (
            stage["projection_head"]
        ),
        "projection_hidden_dimension": (
            PROJECTION_HIDDEN_DIMENSION
        ),
        "projection_dimension": (
            stage[
                "projection_dimension"
            ]
        ),
        "loss": stage["loss"],
        "temperature": (
            stage["temperature"]
        ),
        "optimizer": (
            stage["optimizer"]
        ),
        "learning_rate": (
            stage["learning_rate"]
        ),
        "weight_decay": (
            stage["weight_decay"]
        ),
        "momentum": (
            stage["momentum"]
        ),
        "batch_size_per_rank": (
            stage["batch_size"]
        ),
        "epochs": stage["epochs"],
        "scheduler": (
            stage["scheduler"]
        ),
        "save_each_epoch": (
            stage["save_each_epoch"]
        ),
        "msc_initialization_epoch": (
            stage[
                "msc_initialization_epoch"
            ]
        ),
        "required_msc_checkpoint": (
            "checkpoints/"
            "epoch_0050.pth"
        ),
        "execution_mode": (
            execution["mode"]
        ),
        "visible_gpu_count": (
            execution[
                "visible_gpu_count"
            ]
        ),
        "validation_policy": (
            "primary_rank_only"
        ),
        "training_started": False,
    }


def launch_training(
    config_path: Path,
    run_id: str,
    options: Mapping[str, Any],
) -> None:
    execution = discover_execution_mode()

    if not torch.cuda.is_available():
        raise ContrastivePretrainError(
            "CUDA is required"
        )

    if execution["mode"] == "torchrun_ddp":
        train_worker(
            local_rank=int(
                execution["local_rank"]
            ),
            world_size=int(
                execution["world_size"]
            ),
            config_path_value=str(
                config_path
            ),
            run_id=run_id,
            options=options,
        )
        return

    visible_gpu_count = int(
        execution[
            "visible_gpu_count"
        ]
    )

    if visible_gpu_count < 1:
        raise ContrastivePretrainError(
            "no visible CUDA devices"
        )

    if visible_gpu_count == 1:
        train_worker(
            local_rank=0,
            world_size=1,
            config_path_value=str(
                config_path
            ),
            run_id=run_id,
            options=options,
        )
        return

    master_address = "127.0.0.1"

    free_socket = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    )
    free_socket.bind(
        (master_address, 0)
    )
    master_port = int(
        free_socket.getsockname()[1]
    )
    free_socket.close()

    os.environ["MASTER_ADDR"] = (
        master_address
    )
    os.environ["MASTER_PORT"] = str(
        master_port
    )

    mp.spawn(
        train_worker,
        args=(
            visible_gpu_count,
            str(config_path),
            run_id,
            dict(options),
        ),
        nprocs=visible_gpu_count,
        join=True,
    )


def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    args = parse_args(argv)
    config_path = Path(
        args.config
    ).resolve()
    run_id = build_run_id(
        args.run_id
    )

    if args.validate_only:
        summary = validate_only_summary(
            config_path=config_path,
            run_id=run_id,
        )

        print(
            json.dumps(
                summary,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0

    options = {
        "max_train_samples": int(
            args.max_train_samples
        ),
        "max_validation_samples": int(
            args.max_validation_samples
        ),
        "max_train_batches": int(
            args.max_train_batches
        ),
        "max_validation_batches": int(
            args.max_validation_batches
        ),
        "num_workers": int(
            args.num_workers
        ),
        "deterministic": bool(
            args.deterministic
        ),
        "overwrite": bool(
            args.overwrite
        ),
    }

    launch_training(
        config_path=config_path,
        run_id=run_id,
        options=options,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
