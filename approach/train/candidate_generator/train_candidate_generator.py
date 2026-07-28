from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import socket
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
import yaml
from einops import rearrange
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from approach.train.candidate_generator.vendor.gradpu.dataset.utils import (
    random_scale_point_cloud_and_gt,
    rotate_point_cloud_and_gt,
)
from approach.train.candidate_generator.vendor.gradpu.models.P2PNet import (
    P2PNet,
)
from approach.train.candidate_generator.vendor.gradpu.models.utils import (
    get_p2p_loss,
    get_query_points,
    set_seed,
)


INPUT_KEY = "candidate_1024"
TARGET_KEY = "gt_1024"
TRAIN_H5_NAME = "train_candidate_data.h5"
VALIDATION_H5_NAME = "validation_candidate_data.h5"


class CandidateTrainingError(RuntimeError):
    pass


@dataclass(frozen=True)
class RuntimePaths:
    repository_root: Path
    config_path: Path
    candidate_data_root: Path
    initialization_checkpoint: Path
    output_parent: Path
    output_directory: Path


class CandidatePatchDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        h5_path: Path,
        input_key: str = INPUT_KEY,
        target_key: str = TARGET_KEY,
        augment: bool = True,
    ) -> None:
        self.h5_path = str(h5_path)
        self.input_key = input_key
        self.target_key = target_key
        self.augment = bool(augment)

        with h5py.File(self.h5_path, "r") as handle:
            if self.input_key not in handle:
                raise KeyError(
                    f"missing H5 key: {self.input_key}"
                )

            if self.target_key not in handle:
                raise KeyError(
                    f"missing H5 key: {self.target_key}"
                )

            self.input_data = handle[
                self.input_key
            ][:].astype(np.float32)

            self.target_data = handle[
                self.target_key
            ][:].astype(np.float32)

        if self.input_data.shape != self.target_data.shape:
            raise ValueError(
                "input and target shapes differ: "
                f"{self.input_data.shape} != "
                f"{self.target_data.shape}"
            )

        if (
            self.input_data.ndim != 3
            or self.input_data.shape[1:] != (1024, 3)
        ):
            raise ValueError(
                "expected H5 arrays shaped [N,1024,3], "
                f"received {self.input_data.shape}"
            )

    def __len__(self) -> int:
        return int(self.input_data.shape[0])

    def __getitem__(
        self,
        index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_points = self.input_data[index].copy()
        target_points = self.target_data[index].copy()
        radius = np.ones((1,), dtype=np.float32)

        if self.augment:
            input_points, target_points = (
                rotate_point_cloud_and_gt(
                    input_points,
                    target_points,
                )
            )

            input_points, target_points, scale = (
                random_scale_point_cloud_and_gt(
                    input_points,
                    target_points,
                    scale_low=0.8,
                    scale_high=1.2,
                )
            )

            radius = radius * scale

        return (
            torch.from_numpy(
                input_points.astype(np.float32)
            ),
            torch.from_numpy(
                target_points.astype(np.float32)
            ),
            torch.from_numpy(
                radius.astype(np.float32)
            ),
        )


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the shared candidate generator from a "
            "dataset configuration."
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
    return parser.parse_args(argv)


def load_config(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)

    if not isinstance(value, dict):
        raise CandidateTrainingError(
            f"configuration must be a mapping: {path}"
        )

    return value


def resolve_repository_path(
    root: Path,
    value: str,
) -> Path:
    path = (root / value).resolve()

    if path != root and root not in path.parents:
        raise CandidateTrainingError(
            f"path escapes repository: {value}"
        )

    return path


def validate_stage(
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    stages = config.get("stages")

    if not isinstance(stages, dict):
        raise CandidateTrainingError(
            "missing configuration section: stages"
        )

    stage = stages.get("candidate_generator")

    if not isinstance(stage, dict):
        raise CandidateTrainingError(
            "missing configuration section: "
            "stages.candidate_generator"
        )

    expected = {
        "implementation": "shared",
        "input_key": INPUT_KEY,
        "target_key": TARGET_KEY,
        "model": "P2PNet",
        "loss": "get_p2p_loss",
        "trainable_scope": "all",
        "midpoint_interpolation_in_trainer": False,
        "batch_size": 8,
        "epochs": 80,
        "learning_rate": 1e-5,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "learning_rate_decay_step": 20,
        "learning_rate_decay_factor": 0.5,
        "local_sigma": 0.02,
        "num_workers": 4,
        "save_interval": 10,
        "seed": 42,
    }

    for key, expected_value in expected.items():
        actual = stage.get(key)

        if actual != expected_value:
            raise CandidateTrainingError(
                f"candidate_generator.{key}: "
                f"expected {expected_value!r}, "
                f"received {actual!r}"
            )

    return stage


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(4 * 1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def make_model_arguments(
    stage: Mapping[str, Any],
) -> SimpleNamespace:
    return SimpleNamespace(
        dataset="candidate_refinement",
        num_points=256,
        up_rate=4,
        batch_size=int(stage["batch_size"]),
        lr=float(stage["learning_rate"]),
        epochs=int(stage["epochs"]),
        optim=str(stage["optimizer"]),
        weight_decay=float(stage["weight_decay"]),
        lr_decay_step=int(
            stage["learning_rate_decay_step"]
        ),
        gamma=float(
            stage["learning_rate_decay_factor"]
        ),
        local_sigma=float(stage["local_sigma"]),
        use_random_input=False,
        truncate_distance=False,
        max_dist=0.2,
        k=16,
        block_num=3,
        layer_num=3,
        feat_dim=32,
        bn_size=1,
        growth_rate=32,
    )


def build_runtime_paths(
    config_path: Path,
    run_id: str,
) -> Tuple[Mapping[str, Any], Mapping[str, Any], RuntimePaths]:
    root = repository_root()
    config_path = config_path.resolve()
    config = load_config(config_path)
    stage = validate_stage(config)

    dataset = config.get("dataset")

    if not isinstance(dataset, dict):
        raise CandidateTrainingError(
            "missing configuration section: dataset"
        )

    dataset_name = dataset.get("name")

    if not isinstance(dataset_name, str):
        raise CandidateTrainingError(
            "dataset.name must be a string"
        )

    candidate_data_stage = config["stages"].get(
        "candidate_data"
    )

    if not isinstance(candidate_data_stage, dict):
        raise CandidateTrainingError(
            "missing stages.candidate_data"
        )

    candidate_data_value = candidate_data_stage.get(
        "output_root"
    )
    checkpoint_value = stage.get(
        "initialization_checkpoint"
    )
    output_parent_value = stage.get("output_root")

    for label, value in (
        ("candidate_data.output_root", candidate_data_value),
        (
            "candidate_generator.initialization_checkpoint",
            checkpoint_value,
        ),
        ("candidate_generator.output_root", output_parent_value),
    ):
        if not isinstance(value, str):
            raise CandidateTrainingError(
                f"{label} must be a string"
            )

    candidate_data_root = resolve_repository_path(
        root,
        candidate_data_value,
    )
    initialization_checkpoint = resolve_repository_path(
        root,
        checkpoint_value,
    )
    output_parent = resolve_repository_path(
        root,
        output_parent_value,
    )

    resolved_run_id = (
        run_id.strip()
        if run_id.strip()
        else datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    if "/" in resolved_run_id or "\\" in resolved_run_id:
        raise CandidateTrainingError(
            "run_id must be one path component"
        )

    output_directory = (
        output_parent / resolved_run_id
    ).resolve()

    if (
        output_directory == root
        or root not in output_directory.parents
    ):
        raise CandidateTrainingError(
            "output directory escapes repository"
        )

    paths = RuntimePaths(
        repository_root=root,
        config_path=config_path,
        candidate_data_root=candidate_data_root,
        initialization_checkpoint=initialization_checkpoint,
        output_parent=output_parent,
        output_directory=output_directory,
    )

    return config, stage, paths


def visible_gpu_count() -> int:
    return int(torch.cuda.device_count())


def requested_execution_mode() -> str:
    world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    if world_size > 1:
        return "ddp_worker"

    count = visible_gpu_count()

    if count > 1:
        return "ddp_spawn"

    if count == 1:
        return "single_gpu"

    return "unavailable"


def find_free_port() -> int:
    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    ) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def unwrap_model(
    model: torch.nn.Module,
) -> torch.nn.Module:
    if isinstance(
        model,
        DistributedDataParallel,
    ):
        return model.module

    return model


def save_checkpoint(
    model: torch.nn.Module,
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        unwrap_model(model).state_dict(),
        str(path),
    )


def make_optimizer(
    model: torch.nn.Module,
    stage: Mapping[str, Any],
) -> torch.optim.Optimizer:
    name = str(stage["optimizer"]).lower()

    if name == "adam":
        return optim.Adam(
            model.parameters(),
            lr=float(stage["learning_rate"]),
            weight_decay=float(stage["weight_decay"]),
        )

    if name == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=float(stage["learning_rate"]),
            weight_decay=float(stage["weight_decay"]),
        )

    raise CandidateTrainingError(
        f"unsupported optimizer: {name}"
    )


def run_training_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    model_arguments: SimpleNamespace,
    device: torch.device,
    distributed: bool,
) -> float:
    model.train()

    total_loss = 0.0
    total_count = 0

    for candidate_points, target_points, _ in loader:
        candidate_points = rearrange(
            candidate_points,
            "b n c -> b c n",
        ).contiguous().float().to(
            device,
            non_blocking=True,
        )

        target_points = rearrange(
            target_points,
            "b n c -> b c n",
        ).contiguous().float().to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        query_points = get_query_points(
            candidate_points,
            model_arguments,
        )

        prediction = model(
            candidate_points,
            query_points,
        )

        loss = get_p2p_loss(
            model_arguments,
            prediction,
            query_points,
            target_points,
        )

        loss.backward()
        optimizer.step()

        batch_size = int(candidate_points.shape[0])
        total_loss += float(loss.detach().item()) * batch_size
        total_count += batch_size

    totals = torch.tensor(
        [total_loss, float(total_count)],
        dtype=torch.float64,
        device=device,
    )

    if distributed:
        dist.all_reduce(
            totals,
            op=dist.ReduceOp.SUM,
        )

    count = max(float(totals[1].item()), 1.0)
    return float(totals[0].item()) / count


@torch.no_grad()
def run_validation_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    model_arguments: SimpleNamespace,
    device: torch.device,
) -> float:
    model.eval()

    total_loss = 0.0
    total_count = 0

    for candidate_points, target_points, _ in loader:
        candidate_points = rearrange(
            candidate_points,
            "b n c -> b c n",
        ).contiguous().float().to(
            device,
            non_blocking=True,
        )

        target_points = rearrange(
            target_points,
            "b n c -> b c n",
        ).contiguous().float().to(
            device,
            non_blocking=True,
        )

        query_points = get_query_points(
            candidate_points,
            model_arguments,
        )

        prediction = model(
            candidate_points,
            query_points,
        )

        loss = get_p2p_loss(
            model_arguments,
            prediction,
            query_points,
            target_points,
        )

        batch_size = int(candidate_points.shape[0])
        total_loss += float(loss.detach().item()) * batch_size
        total_count += batch_size

    return total_loss / max(total_count, 1)


def write_run_metadata(
    config: Mapping[str, Any],
    stage: Mapping[str, Any],
    paths: RuntimePaths,
    execution_mode: str,
    world_size: int,
) -> None:
    metadata = {
        "config_path": str(
            paths.config_path.relative_to(
                paths.repository_root
            )
        ),
        "dataset": config["dataset"]["name"],
        "candidate_data_root": str(
            paths.candidate_data_root.relative_to(
                paths.repository_root
            )
        ),
        "initialization_checkpoint": str(
            paths.initialization_checkpoint.relative_to(
                paths.repository_root
            )
        ),
        "initialization_checkpoint_sha256": (
            sha256_file(
                paths.initialization_checkpoint
            )
        ),
        "output_directory": str(
            paths.output_directory.relative_to(
                paths.repository_root
            )
        ),
        "execution_mode": execution_mode,
        "world_size": world_size,
        "visible_gpu_count": visible_gpu_count(),
        "cuda_visible_devices": os.environ.get(
            "CUDA_VISIBLE_DEVICES",
            "",
        ),
        "stage": dict(stage),
        "input_key": INPUT_KEY,
        "target_key": TARGET_KEY,
        "model": "P2PNet",
        "loss": "get_p2p_loss",
        "trainable_scope": "all",
    }

    (
        paths.output_directory / "run_config.json"
    ).write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def train_worker(
    rank: int,
    world_size: int,
    config_path_text: str,
    run_id: str,
    master_port: int,
    spawned: bool,
) -> None:
    distributed = world_size > 1

    if spawned:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)

    if distributed:
        local_rank = int(
            os.environ.get("LOCAL_RANK", str(rank))
        )
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
        )
        device = torch.device(
            f"cuda:{local_rank}"
        )
    else:
        local_rank = 0
        device = torch.device("cuda:0")

    config, stage, paths = build_runtime_paths(
        Path(config_path_text),
        run_id,
    )

    try:
        seed = int(stage["seed"])
        set_seed(seed)

        train_h5 = (
            paths.candidate_data_root
            / TRAIN_H5_NAME
        )
        validation_h5 = (
            paths.candidate_data_root
            / VALIDATION_H5_NAME
        )

        for path in (
            train_h5,
            validation_h5,
            paths.initialization_checkpoint,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

        if rank == 0:
            if paths.output_directory.exists():
                raise FileExistsError(
                    paths.output_directory
                )

            paths.output_directory.mkdir(
                parents=True,
                exist_ok=False,
            )

            (
                paths.output_directory / "checkpoints"
            ).mkdir()

            (
                paths.output_directory / "tensorboard"
            ).mkdir()

            write_run_metadata(
                config=config,
                stage=stage,
                paths=paths,
                execution_mode=(
                    "ddp"
                    if distributed
                    else "single_gpu"
                ),
                world_size=world_size,
            )

        if distributed:
            dist.barrier()

        train_dataset = CandidatePatchDataset(
            train_h5,
            input_key=INPUT_KEY,
            target_key=TARGET_KEY,
            augment=True,
        )

        validation_dataset = CandidatePatchDataset(
            validation_h5,
            input_key=INPUT_KEY,
            target_key=TARGET_KEY,
            augment=False,
        )

        train_sampler = (
            DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=seed,
                drop_last=False,
            )
            if distributed
            else None
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=int(stage["batch_size"]),
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=int(stage["num_workers"]),
            pin_memory=True,
            drop_last=False,
        )

        validation_loader = (
            DataLoader(
                validation_dataset,
                batch_size=int(stage["batch_size"]),
                shuffle=False,
                num_workers=int(stage["num_workers"]),
                pin_memory=True,
                drop_last=False,
            )
            if rank == 0
            else None
        )

        model_arguments = make_model_arguments(
            stage
        )

        model = P2PNet(
            model_arguments
        ).to(device)

        state = torch.load(
            paths.initialization_checkpoint,
            map_location=device,
        )

        model.load_state_dict(
            state,
            strict=True,
        )

        if distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
            )

        optimizer = make_optimizer(
            model,
            stage,
        )

        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(
                stage["learning_rate_decay_step"]
            ),
            gamma=float(
                stage[
                    "learning_rate_decay_factor"
                ]
            ),
        )

        writer = (
            SummaryWriter(
                str(
                    paths.output_directory
                    / "tensorboard"
                )
            )
            if rank == 0
            else None
        )

        loss_csv_path = (
            paths.output_directory / "loss.csv"
        )

        if rank == 0:
            with loss_csv_path.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as handle:
                writer_csv = csv.writer(handle)
                writer_csv.writerow(
                    [
                        "epoch",
                        "train_loss",
                        "validation_loss",
                        "learning_rate",
                        "elapsed_seconds",
                    ]
                )

        best_validation_loss = float("inf")
        start_time = time.time()

        for epoch in range(
            1,
            int(stage["epochs"]) + 1,
        ):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            train_loss = run_training_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                model_arguments=model_arguments,
                device=device,
                distributed=distributed,
            )

            if distributed:
                dist.barrier()

            if rank == 0:
                assert validation_loader is not None

                validation_loss = run_validation_epoch(
                    model=unwrap_model(model),
                    loader=validation_loader,
                    model_arguments=model_arguments,
                    device=device,
                )
            else:
                validation_loss = 0.0

            validation_tensor = torch.tensor(
                [validation_loss],
                dtype=torch.float64,
                device=device,
            )

            if distributed:
                dist.broadcast(
                    validation_tensor,
                    src=0,
                )

            validation_loss = float(
                validation_tensor.item()
            )

            scheduler.step()

            if rank == 0:
                learning_rate = float(
                    optimizer.param_groups[0]["lr"]
                )
                elapsed = time.time() - start_time

                with loss_csv_path.open(
                    "a",
                    encoding="utf-8",
                    newline="",
                ) as handle:
                    writer_csv = csv.writer(handle)
                    writer_csv.writerow(
                        [
                            epoch,
                            train_loss,
                            validation_loss,
                            learning_rate,
                            elapsed,
                        ]
                    )

                assert writer is not None
                writer.add_scalar(
                    "loss/train",
                    train_loss,
                    epoch,
                )
                writer.add_scalar(
                    "loss/validation",
                    validation_loss,
                    epoch,
                )
                writer.add_scalar(
                    "learning_rate",
                    learning_rate,
                    epoch,
                )

                checkpoint_root = (
                    paths.output_directory
                    / "checkpoints"
                )

                if (
                    epoch
                    % int(stage["save_interval"])
                    == 0
                ):
                    save_checkpoint(
                        model,
                        checkpoint_root
                        / f"epoch_{epoch:04d}.pth",
                    )

                if (
                    validation_loss
                    < best_validation_loss
                ):
                    best_validation_loss = (
                        validation_loss
                    )
                    save_checkpoint(
                        model,
                        checkpoint_root / "best.pth",
                    )

                save_checkpoint(
                    model,
                    checkpoint_root / "last.pth",
                )

                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "validation_loss": (
                                validation_loss
                            ),
                            "best_validation_loss": (
                                best_validation_loss
                            ),
                            "learning_rate": (
                                learning_rate
                            ),
                            "elapsed_seconds": elapsed,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

            if distributed:
                dist.barrier()

        if writer is not None:
            writer.flush()
            writer.close()

        if rank == 0:
            (
                paths.output_directory
                / "training_complete.json"
            ).write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "best_validation_loss": (
                            best_validation_loss
                        ),
                        "epochs": int(stage["epochs"]),
                        "world_size": world_size,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def validate_configuration(
    config_path: Path,
    run_id: str,
) -> Dict[str, Any]:
    config, stage, paths = build_runtime_paths(
        config_path,
        run_id or "VALIDATION_RUN",
    )

    train_h5 = (
        paths.candidate_data_root
        / TRAIN_H5_NAME
    )
    validation_h5 = (
        paths.candidate_data_root
        / VALIDATION_H5_NAME
    )

    return {
        "dataset": config["dataset"]["name"],
        "input_key": INPUT_KEY,
        "target_key": TARGET_KEY,
        "model": stage["model"],
        "loss": stage["loss"],
        "trainable_scope": stage[
            "trainable_scope"
        ],
        "batch_size": stage["batch_size"],
        "epochs": stage["epochs"],
        "learning_rate": stage[
            "learning_rate"
        ],
        "optimizer": stage["optimizer"],
        "weight_decay": stage[
            "weight_decay"
        ],
        "learning_rate_decay_step": stage[
            "learning_rate_decay_step"
        ],
        "learning_rate_decay_factor": stage[
            "learning_rate_decay_factor"
        ],
        "local_sigma": stage["local_sigma"],
        "num_workers": stage["num_workers"],
        "save_interval": stage[
            "save_interval"
        ],
        "seed": stage["seed"],
        "candidate_data_root": str(
            paths.candidate_data_root.relative_to(
                paths.repository_root
            )
        ),
        "train_h5": str(
            train_h5.relative_to(
                paths.repository_root
            )
        ),
        "validation_h5": str(
            validation_h5.relative_to(
                paths.repository_root
            )
        ),
        "initialization_checkpoint": str(
            paths.initialization_checkpoint.relative_to(
                paths.repository_root
            )
        ),
        "initialization_checkpoint_exists": (
            paths.initialization_checkpoint.is_file()
        ),
        "output_parent": str(
            paths.output_parent.relative_to(
                paths.repository_root
            )
        ),
        "execution_mode": (
            requested_execution_mode()
        ),
        "visible_gpu_count": visible_gpu_count(),
        "training_started": False,
    }


def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)

    if args.validate_only:
        print(
            json.dumps(
                validate_configuration(
                    config_path,
                    args.run_id,
                ),
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0

    if not torch.cuda.is_available():
        raise CandidateTrainingError(
            "candidate-generator training requires CUDA"
        )

    run_id = (
        args.run_id.strip()
        if args.run_id.strip()
        else datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    external_world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    if external_world_size > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(
            os.environ["LOCAL_RANK"]
        )

        train_worker(
            rank=rank,
            world_size=external_world_size,
            config_path_text=str(
                config_path.resolve()
            ),
            run_id=run_id,
            master_port=int(
                os.environ.get(
                    "MASTER_PORT",
                    "29500",
                )
            ),
            spawned=False,
        )
        return 0

    gpu_count = visible_gpu_count()

    if gpu_count < 1:
        raise CandidateTrainingError(
            "no visible CUDA devices"
        )

    if gpu_count == 1:
        train_worker(
            rank=0,
            world_size=1,
            config_path_text=str(
                config_path.resolve()
            ),
            run_id=run_id,
            master_port=0,
            spawned=False,
        )
        return 0

    master_port = find_free_port()

    mp.spawn(
        train_worker,
        args=(
            gpu_count,
            str(config_path.resolve()),
            run_id,
            master_port,
            True,
        ),
        nprocs=gpu_count,
        join=True,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
