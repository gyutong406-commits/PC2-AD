#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from approach.train.candidate_generator.data import (
    build_global_epoch_indices,
    iter_exact_distributed_batches,
    load_full_resident_h5,
    paired_gpu_rotation_and_scale,
)
from approach.train.candidate_generator.runtime import (
    append_metrics_row,
    atomic_torch_save,
    atomic_write_json,
    broadcast_string,
    build_fast_adam,
    capture_rng_state,
    clean_model_state,
    cleanup_distributed,
    configure_fast_cuda,
    extract_model_state,
    gather_peak_memory,
    gather_rng_states,
    is_rank0,
    load_model_checkpoint,
    model_state_to_cpu,
    rank0_checked_action,
    reduce_loss_and_count,
    reduce_max_seconds,
    reduce_nonfinite_flag,
    restore_rng_state,
    set_epoch_seed,
    set_global_seed,
    setup_distributed,
    sha256_file,
    torch_load_compat,
)


METRIC_COLUMNS = [
    "epoch",
    "run_type",
    "train_loss",
    "validation_loss",
    "learning_rate",
    "best_epoch",
    "best_validation_loss",
    "train_samples",
    "validation_samples",
    "train_seconds",
    "validation_seconds",
    "train_samples_per_second",
    "validation_samples_per_second",
    "batch_size_per_gpu",
    "global_batch_capacity",
    "validation_batch_size_per_gpu",
    "amp_enabled",
    "amp_dtype",
    "optimizer_backend",
    "gpu_peak_allocated_mb",
    "gpu_peak_reserved_mb",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Five-GPU DDP training for the PC2-AD candidate generator."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--validation-batch-size",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )
    parser.add_argument(
        "--smoke-epochs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max-validation-steps",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--disable-amp",
        action="store_true",
    )
    parser.add_argument(
        "--disable-static-graph",
        action="store_true",
    )

    return parser.parse_args()


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_path(
    root: Path,
    value: Any,
) -> Path:
    path = Path(str(value)).expanduser()

    if not path.is_absolute():
        path = root / path

    return path.resolve()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        value = yaml.safe_load(handle)

    if not isinstance(value, dict):
        raise RuntimeError(
            f"Expected a YAML mapping: {path}"
        )

    return value


@contextmanager
def isolated_argv():
    previous = sys.argv[:]

    try:
        sys.argv = [previous[0]]
        yield
    finally:
        sys.argv = previous


def validate_stage_contract(
    stage: Mapping[str, Any],
) -> None:
    expected = {
        "implementation": "shared",
        "model": "P2PNet",
        "input_key": "candidate_1024",
        "target_key": "gt_1024",
        "loss": "get_p2p_loss",
        "trainable_scope": "all",
        "midpoint_interpolation_in_trainer": False,
        "normalization_in_trainer": False,
        "source_sparse_points": 256,
        "candidate_points": 1024,
        "up_rate": 4,
        "use_random_input": False,
        "truncate_distance": False,
        "epochs": 90,
        "optimizer": "adam",
        "learning_rate": 1.0e-5,
        "weight_decay": 0.0,
        "learning_rate_decay_step": 20,
        "learning_rate_decay_factor": 0.5,
        "local_sigma": 0.02,
        "selection_metric": "validation_loss",
        "selection_mode": "min",
        "early_stopping": False,
        "data_residency": "gpu_full_dataset_replica",
        "sample_policy": "exact_once_no_padding",
        "global_shuffle": "rank0_gpu_permutation_broadcast",
        "distributed_loss_weighting": "exact_global_sample_mean",
        "gpu_augmentation": True,
        "augmentation_scale_low": 0.8,
        "augmentation_scale_high": 1.2,
    }

    mismatches = {
        key: {
            "expected": expected_value,
            "actual": stage.get(key),
        }
        for key, expected_value in expected.items()
        if stage.get(key) != expected_value
    }

    if mismatches:
        raise RuntimeError(
            "Candidate-generator configuration contract mismatch:\n"
            + json.dumps(
                mismatches,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
        )


def validate_cli_mode(
    cli: argparse.Namespace,
) -> None:
    if cli.smoke_test:
        if int(cli.smoke_epochs) <= 0:
            raise ValueError(
                "--smoke-epochs must be positive."
            )

        if int(cli.max_train_steps) <= 0:
            raise ValueError(
                "Smoke mode requires --max-train-steps > 0."
            )

        if int(cli.max_validation_steps) <= 0:
            raise ValueError(
                "Smoke mode requires --max-validation-steps > 0."
            )

        return

    if int(cli.max_train_steps) != 0:
        raise RuntimeError(
            "Formal training forbids --max-train-steps."
        )

    if int(cli.max_validation_steps) != 0:
        raise RuntimeError(
            "Formal training forbids --max-validation-steps."
        )

    if cli.disable_amp:
        raise RuntimeError(
            "--disable-amp is restricted to smoke tests."
        )


def resolved_amp_dtype(name: str) -> torch.dtype:
    normalized = str(name).strip().lower()

    if normalized in {
        "float16",
        "fp16",
        "half",
    }:
        return torch.float16

    if normalized in {
        "bfloat16",
        "bf16",
    }:
        return torch.bfloat16

    raise ValueError(
        f"Unsupported AMP dtype: {name}"
    )


def build_model_args(
    stage: Mapping[str, Any],
    batch_size: int,
):
    from approach.train.candidate_generator.vendor.gradpu.args.pu1k_args import (
        parse_pu1k_args,
    )

    with isolated_argv():
        model_args = parse_pu1k_args()

    model_args.dataset = "candidate_generator"
    model_args.num_points = int(
        stage["source_sparse_points"]
    )
    model_args.up_rate = int(
        stage["up_rate"]
    )
    model_args.batch_size = int(batch_size)
    model_args.lr = float(
        stage["learning_rate"]
    )
    model_args.epochs = int(
        stage["epochs"]
    )
    model_args.optim = str(
        stage["optimizer"]
    )
    model_args.weight_decay = float(
        stage["weight_decay"]
    )
    model_args.lr_decay_step = int(
        stage["learning_rate_decay_step"]
    )
    model_args.gamma = float(
        stage["learning_rate_decay_factor"]
    )
    model_args.local_sigma = float(
        stage["local_sigma"]
    )
    model_args.use_random_input = bool(
        stage["use_random_input"]
    )
    model_args.truncate_distance = bool(
        stage["truncate_distance"]
    )

    return model_args


def build_model(model_args) -> nn.Module:
    from approach.train.candidate_generator.vendor.gradpu.models.P2PNet import (
        P2PNet,
    )

    return P2PNet(model_args)


def training_functions():
    from approach.train.candidate_generator.vendor.gradpu.models.utils import (
        get_p2p_loss,
        get_query_points,
    )

    return get_query_points, get_p2p_loss


def assert_complete_model_trainable(
    model: nn.Module,
) -> Dict[str, int]:
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    frozen_names = [
        name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    ]

    if frozen_names:
        raise RuntimeError(
            "The complete P2PNet must be trainable. "
            f"Frozen parameters: {frozen_names}"
        )

    if total_parameters != trainable_parameters:
        raise RuntimeError(
            "Trainable parameter count does not equal "
            "the total model parameter count."
        )

    return {
        "total_parameters": int(total_parameters),
        "trainable_parameters": int(
            trainable_parameters
        ),
    }


def resolve_run_directory(
    output_root: Path,
    run_id: str,
    resume: Optional[Path],
    rank: int,
) -> Tuple[Path, str]:
    if resume is not None:
        resume = resume.expanduser().resolve()

        if not resume.is_file():
            raise FileNotFoundError(resume)

        if resume.parent.name != "train_state":
            raise RuntimeError(
                "--resume must point to "
                "<run>/train_state/last_train_state.pth"
            )

        run_directory = resume.parent.parent

        return run_directory, run_directory.name

    if not run_id:
        run_id = (
            datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )
            if is_rank0(rank)
            else ""
        )

    run_id = broadcast_string(
        run_id,
        rank,
    )

    if run_id in {".", ".."}:
        raise ValueError(
            f"Invalid run ID: {run_id!r}"
        )

    if "/" in run_id or "\\" in run_id:
        raise ValueError(
            "The run ID must be one directory name."
        )

    return output_root / run_id, run_id


def prepare_run_paths(
    run_directory: Path,
    resume: Optional[Path],
) -> Dict[str, Path]:
    paths = {
        "checkpoints": (
            run_directory / "checkpoints"
        ),
        "train_state": (
            run_directory / "train_state"
        ),
        "logs": (
            run_directory / "logs"
        ),
        "audit": (
            run_directory / "audit"
        ),
    }

    if resume is None:
        if run_directory.exists():
            raise FileExistsError(
                f"Run directory already exists: "
                f"{run_directory}"
            )

        for path in paths.values():
            path.mkdir(
                parents=True,
                exist_ok=False,
            )

        return paths

    missing = [
        str(path)
        for path in (
            run_directory,
            *paths.values(),
        )
        if not path.is_dir()
    ]

    if missing:
        raise FileNotFoundError(
            f"Incomplete resume run: {missing}"
        )

    return paths


def write_yaml_atomic(
    path: Path,
    value: Mapping[str, Any],
) -> None:
    temporary = path.with_name(
        f".{path.name}.tmp-"
        f"{os.getpid()}-{time.time_ns()}"
    )

    try:
        with temporary.open(
            "w",
            encoding="utf-8",
        ) as handle:
            yaml.safe_dump(
                dict(value),
                handle,
                sort_keys=False,
                allow_unicode=True,
            )

        os.replace(
            temporary,
            path,
        )
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def synchronize_model_buffers(
    model: nn.Module,
) -> None:
    """
    All ranks validate with rank 0's final training BatchNorm buffers.
    """

    for buffer in model.buffers():
        if buffer.numel() > 0:
            dist.broadcast(
                buffer,
                src=0,
            )


def build_resume_contract(
    *,
    dataset_name: str,
    train_h5: Path,
    validation_h5: Path,
    pretrained: Path,
    stage: Mapping[str, Any],
    world_size: int,
    batch_size: int,
    validation_batch_size: int,
    smoke_test: bool,
    max_train_steps: int,
    max_validation_steps: int,
    amp_enabled: bool,
    amp_dtype_name: str,
    static_graph: bool,
) -> Dict[str, Any]:
    return {
        "dataset": str(dataset_name),
        "train_h5": str(
            train_h5.resolve()
        ),
        "validation_h5": str(
            validation_h5.resolve()
        ),
        "pretrained": str(
            pretrained.resolve()
        ),
        "world_size": int(world_size),
        "batch_size_per_gpu": int(
            batch_size
        ),
        "validation_batch_size_per_gpu": int(
            validation_batch_size
        ),
        "formal_epochs": int(
            stage["epochs"]
        ),
        "optimizer": str(
            stage["optimizer"]
        ),
        "learning_rate": float(
            stage["learning_rate"]
        ),
        "weight_decay": float(
            stage["weight_decay"]
        ),
        "scheduler_step": int(
            stage["learning_rate_decay_step"]
        ),
        "scheduler_gamma": float(
            stage["learning_rate_decay_factor"]
        ),
        "local_sigma": float(
            stage["local_sigma"]
        ),
        "augmentation_scale_low": float(
            stage["augmentation_scale_low"]
        ),
        "augmentation_scale_high": float(
            stage["augmentation_scale_high"]
        ),
        "seed": int(stage["seed"]),
        "smoke_test": bool(smoke_test),
        "max_train_steps": int(
            max_train_steps
        ),
        "max_validation_steps": int(
            max_validation_steps
        ),
        "amp_enabled": bool(amp_enabled),
        "amp_dtype": str(
            amp_dtype_name
        ),
        "use_tf32": bool(
            stage["use_tf32"]
        ),
        "ddp_static_graph": bool(
            static_graph
        ),
        "sample_policy": str(
            stage["sample_policy"]
        ),
        "global_shuffle": str(
            stage["global_shuffle"]
        ),
        "distributed_loss_weighting": str(
            stage["distributed_loss_weighting"]
        ),
    }


def validate_resume_contract(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
) -> None:
    differences = []

    for key in sorted(
        set(saved).union(current)
    ):
        if saved.get(key) != current.get(key):
            differences.append(
                f"{key}: "
                f"saved={saved.get(key)!r}, "
                f"current={current.get(key)!r}"
            )

    if differences:
        raise RuntimeError(
            "Resume contract mismatch:\n- "
            + "\n- ".join(differences)
        )


def validate_metrics_resume(
    path: Path,
    completed_epoch: int,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Resume metrics file missing: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:
        rows = list(
            csv.DictReader(handle)
        )

    if not rows:
        raise RuntimeError(
            "Resume metrics file contains no epochs."
        )

    last_epoch = int(rows[-1]["epoch"])

    if last_epoch != int(completed_epoch):
        raise RuntimeError(
            f"Metrics last epoch={last_epoch}, "
            f"training state epoch={completed_epoch}."
        )


def check_model_parameters_finite(
    model: nn.Module,
    device: torch.device,
) -> None:
    local_flag = torch.zeros(
        (),
        device=device,
        dtype=torch.int32,
    )

    for parameter in model.parameters():
        parameter_nonfinite = torch.logical_not(
            torch.isfinite(
                parameter.detach()
            ).all()
        ).to(torch.int32)

        local_flag.copy_(
            torch.maximum(
                local_flag,
                parameter_nonfinite,
            )
        )

    if reduce_nonfinite_flag(local_flag):
        raise RuntimeError(
            "At least one model parameter is non-finite."
        )


def run_training_epoch(
    *,
    ddp_model: DDP,
    dataset,
    optimizer,
    scaler,
    model_args,
    get_query_points,
    get_p2p_loss,
    batch_size: int,
    rank: int,
    world_size: int,
    seed: int,
    epoch: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    scale_low: float,
    scale_high: float,
    max_steps: int,
    device: torch.device,
) -> Tuple[float, int, float]:
    ddp_model.train()

    set_epoch_seed(
        seed=seed,
        epoch=epoch,
        rank=rank,
        phase=1,
    )

    global_indices = build_global_epoch_indices(
        total_count=dataset.count,
        seed=seed,
        epoch=epoch,
        rank=rank,
        device=device,
        shuffle=True,
    )

    torch.cuda.reset_peak_memory_stats(
        device
    )
    torch.cuda.synchronize(device)
    started = time.perf_counter()

    loss_sum = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )
    sample_count = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )
    nonfinite_flag = torch.zeros(
        (),
        device=device,
        dtype=torch.int32,
    )

    for (
        candidate,
        target,
        local_count,
        global_batch_count,
    ) in iter_exact_distributed_batches(
        dataset=dataset,
        global_indices=global_indices,
        per_gpu_batch_size=batch_size,
        rank=rank,
        world_size=world_size,
        max_steps=max_steps,
    ):
        candidate, target = (
            paired_gpu_rotation_and_scale(
                candidate=candidate,
                target=target,
                scale_low=scale_low,
                scale_high=scale_high,
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        model_args.batch_size = int(
            local_count
        )

        with torch.cuda.amp.autocast(
            enabled=amp_enabled,
            dtype=amp_dtype,
        ):
            query_points = get_query_points(
                candidate,
                model_args,
            )

            prediction = ddp_model(
                candidate,
                query_points,
            )

            raw_loss = get_p2p_loss(
                model_args,
                prediction,
                query_points,
                target,
            )

            ddp_weight = (
                float(world_size)
                * float(local_count)
                / float(global_batch_count)
            )

            backward_loss = (
                raw_loss * ddp_weight
            )

        loss_nonfinite = torch.logical_not(
            torch.isfinite(
                raw_loss.detach()
            )
        ).to(torch.int32)

        nonfinite_flag.copy_(
            torch.maximum(
                nonfinite_flag,
                loss_nonfinite,
            )
        )

        scaler.scale(
            backward_loss
        ).backward()

        scaler.step(optimizer)
        scaler.update()

        loss_sum.add_(
            raw_loss.detach().to(
                torch.float64
            )
            * local_count
        )
        sample_count.add_(
            local_count
        )

    if reduce_nonfinite_flag(
        nonfinite_flag
    ):
        raise RuntimeError(
            f"Non-finite training loss "
            f"at epoch {epoch}."
        )

    torch.cuda.synchronize(device)

    elapsed = reduce_max_seconds(
        local_seconds=(
            time.perf_counter() - started
        ),
        device=device,
    )

    global_loss, global_count = (
        reduce_loss_and_count(
            loss_sum=loss_sum,
            sample_count=sample_count,
        )
    )

    return (
        global_loss,
        global_count,
        elapsed,
    )


@torch.no_grad()
def run_validation_epoch(
    *,
    model: nn.Module,
    dataset,
    model_args,
    get_query_points,
    get_p2p_loss,
    batch_size: int,
    rank: int,
    world_size: int,
    seed: int,
    epoch: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    max_steps: int,
    device: torch.device,
) -> Tuple[float, int, float]:
    model.eval()

    set_epoch_seed(
        seed=seed,
        epoch=epoch,
        rank=rank,
        phase=2,
    )

    global_indices = build_global_epoch_indices(
        total_count=dataset.count,
        seed=seed,
        epoch=epoch,
        rank=rank,
        device=device,
        shuffle=False,
    )

    torch.cuda.synchronize(device)
    started = time.perf_counter()

    loss_sum = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )
    sample_count = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )
    nonfinite_flag = torch.zeros(
        (),
        device=device,
        dtype=torch.int32,
    )

    for (
        candidate,
        target,
        local_count,
        _global_batch_count,
    ) in iter_exact_distributed_batches(
        dataset=dataset,
        global_indices=global_indices,
        per_gpu_batch_size=batch_size,
        rank=rank,
        world_size=world_size,
        max_steps=max_steps,
    ):
        model_args.batch_size = int(
            local_count
        )

        with torch.cuda.amp.autocast(
            enabled=amp_enabled,
            dtype=amp_dtype,
        ):
            query_points = get_query_points(
                candidate,
                model_args,
            )

            prediction = model(
                candidate,
                query_points,
            )

            raw_loss = get_p2p_loss(
                model_args,
                prediction,
                query_points,
                target,
            )

        loss_nonfinite = torch.logical_not(
            torch.isfinite(
                raw_loss.detach()
            )
        ).to(torch.int32)

        nonfinite_flag.copy_(
            torch.maximum(
                nonfinite_flag,
                loss_nonfinite,
            )
        )

        loss_sum.add_(
            raw_loss.detach().to(
                torch.float64
            )
            * local_count
        )
        sample_count.add_(
            local_count
        )

    if reduce_nonfinite_flag(
        nonfinite_flag
    ):
        raise RuntimeError(
            f"Non-finite validation loss "
            f"at epoch {epoch}."
        )

    torch.cuda.synchronize(device)

    elapsed = reduce_max_seconds(
        local_seconds=(
            time.perf_counter() - started
        ),
        device=device,
    )

    global_loss, global_count = (
        reduce_loss_and_count(
            loss_sum=loss_sum,
            sample_count=sample_count,
        )
    )

    return (
        global_loss,
        global_count,
        elapsed,
    )


def main() -> None:
    cli = parse_args()
    validate_cli_mode(cli)

    rank = -1

    try:
        (
            rank,
            local_rank,
            world_size,
            device,
        ) = setup_distributed()

        if world_size != 5:
            raise RuntimeError(
                "Candidate training requires exactly "
                f"five DDP ranks, got {world_size}."
            )

        root = repository_root()
        config_path = resolve_path(
            root,
            cli.config,
        )
        config = load_yaml(config_path)

        stage = config["stages"][
            "candidate_generator"
        ]
        data_stage = config["stages"][
            "candidate_data"
        ]

        validate_stage_contract(stage)

        configure_fast_cuda(
            use_tf32=bool(
                stage["use_tf32"]
            )
        )

        seed = int(stage["seed"])
        set_global_seed(seed + rank)

        batch_size = (
            int(cli.batch_size)
            if int(cli.batch_size) > 0
            else int(stage["batch_size"])
        )

        validation_batch_size = (
            int(cli.validation_batch_size)
            if int(
                cli.validation_batch_size
            ) > 0
            else int(
                stage[
                    "validation_batch_size"
                ]
            )
        )

        if batch_size <= 0:
            raise ValueError(
                "Training batch size must be positive."
            )

        if validation_batch_size <= 0:
            raise ValueError(
                "Validation batch size must be positive."
            )

        amp_enabled = (
            bool(stage["use_amp"])
            and not cli.disable_amp
        )

        amp_dtype_name = str(
            stage["amp_dtype"]
        )

        amp_dtype = resolved_amp_dtype(
            amp_dtype_name
        )

        static_graph = bool(
            stage["ddp_static_graph"]
        )

        if cli.disable_static_graph:
            static_graph = False

        data_root = resolve_path(
            root,
            data_stage["output_root"],
        )

        train_h5 = (
            data_root
            / "train_candidate_data.h5"
        )
        validation_h5 = (
            data_root
            / "validation_candidate_data.h5"
        )

        pretrained = resolve_path(
            root,
            stage[
                "initialization_checkpoint"
            ],
        )

        configured_output_root = (
            resolve_path(
                root,
                stage["output_root"],
            )
        )

        if cli.output_root is not None:
            output_root = resolve_path(
                root,
                cli.output_root,
            )
        elif cli.smoke_test:
            output_root = (
                configured_output_root
                / "_smoke"
            )
        else:
            output_root = (
                configured_output_root
            )

        (
            run_directory,
            run_id,
        ) = resolve_run_directory(
            output_root=output_root,
            run_id=cli.run_id,
            resume=cli.resume,
            rank=rank,
        )

        run_paths = rank0_checked_action(
            rank,
            lambda: prepare_run_paths(
                run_directory=run_directory,
                resume=cli.resume,
            ),
        )

        model_args = build_model_args(
            stage=stage,
            batch_size=batch_size,
        )

        model = build_model(
            model_args
        ).to(device)

        load_model_checkpoint(
            model=model,
            path=pretrained,
            strict=True,
        )

        parameter_summary = (
            assert_complete_model_trainable(
                model
            )
        )

        ddp_model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=True,
            find_unused_parameters=False,
            gradient_as_bucket_view=bool(
                stage[
                    "gradient_as_bucket_view"
                ]
            ),
            static_graph=static_graph,
        )

        trainable_parameters = list(
            ddp_model.module.parameters()
        )

        (
            optimizer,
            optimizer_backend,
        ) = build_fast_adam(
            parameters=trainable_parameters,
            learning_rate=float(
                stage["learning_rate"]
            ),
            weight_decay=float(
                stage["weight_decay"]
            ),
        )

        scheduler = (
            torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=int(
                    stage[
                        "learning_rate_decay_step"
                    ]
                ),
                gamma=float(
                    stage[
                        "learning_rate_decay_factor"
                    ]
                ),
            )
        )

        scaler = (
            torch.cuda.amp.GradScaler(
                enabled=(
                    amp_enabled
                    and amp_dtype
                    == torch.float16
                )
            )
        )

        train_data = load_full_resident_h5(
            path=train_h5,
            input_key=str(
                stage["input_key"]
            ),
            target_key=str(
                stage["target_key"]
            ),
            device=device,
        )

        validation_data = (
            load_full_resident_h5(
                path=validation_h5,
                input_key=str(
                    stage["input_key"]
                ),
                target_key=str(
                    stage["target_key"]
                ),
                device=device,
            )
        )

        (
            get_query_points,
            get_p2p_loss,
        ) = training_functions()

        resume_contract = (
            build_resume_contract(
                dataset_name=str(
                    config["dataset"]["name"]
                ),
                train_h5=train_h5,
                validation_h5=validation_h5,
                pretrained=pretrained,
                stage=stage,
                world_size=world_size,
                batch_size=batch_size,
                validation_batch_size=(
                    validation_batch_size
                ),
                smoke_test=bool(
                    cli.smoke_test
                ),
                max_train_steps=int(
                    cli.max_train_steps
                ),
                max_validation_steps=int(
                    cli.max_validation_steps
                ),
                amp_enabled=amp_enabled,
                amp_dtype_name=amp_dtype_name,
                static_graph=static_graph,
            )
        )

        target_epoch = (
            int(cli.smoke_epochs)
            if cli.smoke_test
            else int(stage["epochs"])
        )

        start_epoch = 1
        best_epoch = 0
        best_validation_loss = math.inf

        metrics_path = (
            Path(run_paths["logs"])
            / "metrics.csv"
        )

        if cli.resume is not None:
            resume_path = (
                cli.resume
                .expanduser()
                .resolve()
            )

            resume_state = (
                torch_load_compat(
                    path=resume_path,
                    map_location=device,
                )
            )

            validate_resume_contract(
                saved=resume_state[
                    "resume_contract"
                ],
                current=resume_contract,
            )

            ddp_model.module.load_state_dict(
                clean_model_state(
                    resume_state[
                        "model_state_dict"
                    ]
                ),
                strict=True,
            )

            optimizer.load_state_dict(
                resume_state[
                    "optimizer_state_dict"
                ]
            )

            scheduler.load_state_dict(
                resume_state[
                    "scheduler_state_dict"
                ]
            )

            scaler.load_state_dict(
                resume_state[
                    "scaler_state_dict"
                ]
            )

            completed_epoch = int(
                resume_state["epoch"]
            )

            start_epoch = (
                completed_epoch + 1
            )

            best_epoch = int(
                resume_state["best_epoch"]
            )

            best_validation_loss = float(
                resume_state[
                    "best_validation_loss"
                ]
            )

            rng_states = resume_state[
                "rng_states"
            ]

            if len(rng_states) != world_size:
                raise RuntimeError(
                    "Resume RNG-state count does not "
                    "match world size."
                )

            restore_rng_state(
                rng_states[rank],
                device=device,
            )

            rank0_checked_action(
                rank,
                lambda: validate_metrics_resume(
                    metrics_path,
                    completed_epoch,
                ),
            )

        if start_epoch > target_epoch:
            raise RuntimeError(
                f"Run already completed epoch "
                f"{start_epoch - 1}; "
                f"target epoch is {target_epoch}."
            )

        run_type = (
            "smoke"
            if cli.smoke_test
            else "formal"
        )

        resolved_config = {
            "run_type": run_type,
            "source_config": str(
                config_path
            ),
            "dataset": str(
                config["dataset"]["name"]
            ),
            "run_id": run_id,
            "run_directory": str(
                run_directory
            ),
            "world_size": int(
                world_size
            ),
            "physical_gpus": [
                0,
                1,
                2,
                3,
                4,
            ],
            "batch_size_per_gpu": int(
                batch_size
            ),
            "global_batch_capacity": int(
                batch_size * world_size
            ),
            "validation_batch_size_per_gpu": int(
                validation_batch_size
            ),
            "formal_epochs": int(
                stage["epochs"]
            ),
            "target_epoch_this_run": int(
                target_epoch
            ),
            "start_epoch": int(
                start_epoch
            ),
            "seed": int(seed),
            "input_key": str(
                stage["input_key"]
            ),
            "target_key": str(
                stage["target_key"]
            ),
            "loss": str(
                stage["loss"]
            ),
            "model": str(
                stage["model"]
            ),
            "parameter_summary": (
                parameter_summary
            ),
            "trainable_scope": "all",
            "dynamic_model_batch_size": True,
            "midpoint_interpolation_in_trainer": False,
            "normalization_in_trainer": False,
            "data_residency": (
                "gpu_full_dataset_replica"
            ),
            "sample_policy": (
                "exact_once_no_padding"
            ),
            "global_shuffle": (
                "rank0_gpu_permutation_broadcast"
            ),
            "distributed_loss_weighting": (
                "exact_global_sample_mean"
            ),
            "gpu_augmentation": True,
            "augmentation_scale_low": float(
                stage[
                    "augmentation_scale_low"
                ]
            ),
            "augmentation_scale_high": float(
                stage[
                    "augmentation_scale_high"
                ]
            ),
            "optimizer": "adam",
            "optimizer_backend": (
                optimizer_backend
            ),
            "learning_rate": float(
                stage["learning_rate"]
            ),
            "weight_decay": float(
                stage["weight_decay"]
            ),
            "scheduler": "StepLR",
            "scheduler_step": int(
                stage[
                    "learning_rate_decay_step"
                ]
            ),
            "scheduler_gamma": float(
                stage[
                    "learning_rate_decay_factor"
                ]
            ),
            "local_sigma": float(
                stage["local_sigma"]
            ),
            "amp_enabled": bool(
                amp_enabled
            ),
            "amp_dtype": (
                amp_dtype_name
            ),
            "tf32_enabled": bool(
                stage["use_tf32"]
            ),
            "ddp_static_graph": bool(
                static_graph
            ),
            "gradient_as_bucket_view": bool(
                stage[
                    "gradient_as_bucket_view"
                ]
            ),
            "validation_buffer_sync": (
                "rank0_broadcast_before_validation"
            ),
            "checkpoint_model_transfer": (
                "one_cpu_snapshot_per_epoch"
            ),
            "selection_metric": (
                "validation_loss"
            ),
            "selection_mode": "min",
            "early_stopping": False,
            "pretrained": str(
                pretrained
            ),
            "train_h5": str(
                train_h5
            ),
            "validation_h5": str(
                validation_h5
            ),
            "train_samples_total": int(
                train_data.count
            ),
            "validation_samples_total": int(
                validation_data.count
            ),
            "max_train_steps": int(
                cli.max_train_steps
            ),
            "max_validation_steps": int(
                cli.max_validation_steps
            ),
            "resume_contract": (
                resume_contract
            ),
            "algorithm_source_sha256": (
                "150463f6076e4e7413827ac9c40de538"
                "dd0bb4b8d14fc8259aae926ef9a3510b"
            ),
            "engineering_source_sha256": (
                "3408f7ab97036ec4dfe5c847ce3e390"
                "cef431b3daba329460aec96f52ab6d9a7"
            ),
        }

        rank0_checked_action(
            rank,
            lambda: write_yaml_atomic(
                Path(run_paths["audit"])
                / "resolved_config.yaml",
                resolved_config,
            ),
        )

        checkpoint_root = Path(
            run_paths["checkpoints"]
        )

        train_state_path = (
            Path(run_paths["train_state"])
            / "last_train_state.pth"
        )

        if is_rank0(rank):
            print(
                "TRAINING_SETUP="
                + json.dumps(
                    resolved_config,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )

        for epoch in range(
            start_epoch,
            target_epoch + 1,
        ):
            (
                train_loss,
                train_count,
                train_seconds,
            ) = run_training_epoch(
                ddp_model=ddp_model,
                dataset=train_data,
                optimizer=optimizer,
                scaler=scaler,
                model_args=model_args,
                get_query_points=(
                    get_query_points
                ),
                get_p2p_loss=(
                    get_p2p_loss
                ),
                batch_size=batch_size,
                rank=rank,
                world_size=world_size,
                seed=seed,
                epoch=epoch,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                scale_low=float(
                    stage[
                        "augmentation_scale_low"
                    ]
                ),
                scale_high=float(
                    stage[
                        "augmentation_scale_high"
                    ]
                ),
                max_steps=int(
                    cli.max_train_steps
                ),
                device=device,
            )

            check_model_parameters_finite(
                ddp_model.module,
                device,
            )

            synchronize_model_buffers(
                ddp_model.module
            )

            (
                validation_loss,
                validation_count,
                validation_seconds,
            ) = run_validation_epoch(
                model=ddp_model.module,
                dataset=validation_data,
                model_args=model_args,
                get_query_points=(
                    get_query_points
                ),
                get_p2p_loss=(
                    get_p2p_loss
                ),
                batch_size=(
                    validation_batch_size
                ),
                rank=rank,
                world_size=world_size,
                seed=seed,
                epoch=epoch,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                max_steps=int(
                    cli.max_validation_steps
                ),
                device=device,
            )

            if (
                not cli.smoke_test
                and train_count
                != train_data.count
            ):
                raise RuntimeError(
                    f"Formal training epoch used "
                    f"{train_count}/{train_data.count} "
                    "samples."
                )

            if (
                not cli.smoke_test
                and validation_count
                != validation_data.count
            ):
                raise RuntimeError(
                    f"Formal validation epoch used "
                    f"{validation_count}/"
                    f"{validation_data.count} samples."
                )

            improved = (
                validation_loss
                < best_validation_loss
            )

            if improved:
                best_validation_loss = (
                    validation_loss
                )
                best_epoch = int(epoch)

            scheduler.step()

            current_learning_rate = float(
                optimizer.param_groups[0]["lr"]
            )

            peak_memory = gather_peak_memory(
                device=device,
                world_size=world_size,
            )

            gathered_rng_states = (
                gather_rng_states(
                    local_state=(
                        capture_rng_state(
                            device
                        )
                    ),
                    rank=rank,
                    world_size=world_size,
                )
            )

            def commit_epoch() -> None:
                if gathered_rng_states is None:
                    raise RuntimeError(
                        "Rank-0 RNG states are missing."
                    )

                cpu_model_state = (
                    model_state_to_cpu(
                        ddp_model.module
                    )
                )

                if improved:
                    atomic_torch_save(
                        cpu_model_state,
                        checkpoint_root
                        / "best.pth",
                    )

                atomic_torch_save(
                    cpu_model_state,
                    checkpoint_root
                    / "last.pth",
                )

                save_interval = int(
                    stage["save_interval"]
                )

                if (
                    epoch % save_interval == 0
                    or epoch == target_epoch
                ):
                    atomic_torch_save(
                        cpu_model_state,
                        checkpoint_root
                        / f"epoch_{epoch:04d}.pth",
                    )

                train_state = {
                    "format_version": 1,
                    "run_type": run_type,
                    "epoch": int(epoch),
                    "best_epoch": int(
                        best_epoch
                    ),
                    "best_validation_loss": float(
                        best_validation_loss
                    ),
                    "model_state_dict": (
                        cpu_model_state
                    ),
                    "optimizer_state_dict": (
                        optimizer.state_dict()
                    ),
                    "scheduler_state_dict": (
                        scheduler.state_dict()
                    ),
                    "scaler_state_dict": (
                        scaler.state_dict()
                    ),
                    "rng_states": list(
                        gathered_rng_states
                    ),
                    "resume_contract": (
                        resume_contract
                    ),
                    "resolved_config": (
                        resolved_config
                    ),
                    "run_id": run_id,
                    "saved_at_utc": (
                        datetime.now(
                            timezone.utc
                        ).isoformat()
                    ),
                }

                atomic_torch_save(
                    train_state,
                    train_state_path,
                )

                max_allocated = max(
                    item["allocated_mb"]
                    for item in peak_memory
                )
                max_reserved = max(
                    item["reserved_mb"]
                    for item in peak_memory
                )

                row = {
                    "epoch": int(epoch),
                    "run_type": run_type,
                    "train_loss": float(
                        train_loss
                    ),
                    "validation_loss": float(
                        validation_loss
                    ),
                    "learning_rate": float(
                        current_learning_rate
                    ),
                    "best_epoch": int(
                        best_epoch
                    ),
                    "best_validation_loss": float(
                        best_validation_loss
                    ),
                    "train_samples": int(
                        train_count
                    ),
                    "validation_samples": int(
                        validation_count
                    ),
                    "train_seconds": float(
                        train_seconds
                    ),
                    "validation_seconds": float(
                        validation_seconds
                    ),
                    "train_samples_per_second": (
                        float(train_count)
                        / max(
                            float(train_seconds),
                            1.0e-12,
                        )
                    ),
                    "validation_samples_per_second": (
                        float(
                            validation_count
                        )
                        / max(
                            float(
                                validation_seconds
                            ),
                            1.0e-12,
                        )
                    ),
                    "batch_size_per_gpu": int(
                        batch_size
                    ),
                    "global_batch_capacity": int(
                        batch_size
                        * world_size
                    ),
                    "validation_batch_size_per_gpu": int(
                        validation_batch_size
                    ),
                    "amp_enabled": bool(
                        amp_enabled
                    ),
                    "amp_dtype": (
                        amp_dtype_name
                    ),
                    "optimizer_backend": (
                        optimizer_backend
                    ),
                    "gpu_peak_allocated_mb": float(
                        max_allocated
                    ),
                    "gpu_peak_reserved_mb": float(
                        max_reserved
                    ),
                }

                append_metrics_row(
                    csv_path=metrics_path,
                    row=row,
                    columns=METRIC_COLUMNS,
                )

                print(
                    "EPOCH_RESULT="
                    + json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    flush=True,
                )

            rank0_checked_action(
                rank,
                commit_epoch,
            )

        def finalize_run() -> Dict[str, Any]:
            best_path = (
                checkpoint_root
                / "best.pth"
            )
            last_path = (
                checkpoint_root
                / "last.pth"
            )
            final_path = (
                checkpoint_root
                / f"epoch_{target_epoch:04d}.pth"
            )

            required = (
                best_path,
                last_path,
                final_path,
                train_state_path,
                metrics_path,
            )

            for path in required:
                if not path.is_file():
                    raise FileNotFoundError(
                        path
                    )

            best_checkpoint = (
                torch_load_compat(
                    path=best_path,
                    map_location="cpu",
                )
            )

            best_state = clean_model_state(
                extract_model_state(
                    best_checkpoint
                )
            )

            current_keys = set(
                ddp_model.module.state_dict()
            )
            best_keys = set(
                best_state
            )

            if best_keys != current_keys:
                raise RuntimeError(
                    "best.pth state_dict keys "
                    "do not match P2PNet."
                )

            if not all(
                torch.is_tensor(value)
                for value in best_checkpoint.values()
            ):
                raise RuntimeError(
                    "best.pth is not a pure "
                    "model state_dict."
                )

            with metrics_path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as handle:
                rows = list(
                    csv.DictReader(handle)
                )

            if not rows:
                raise RuntimeError(
                    "metrics.csv contains no rows."
                )

            if int(rows[-1]["epoch"]) != target_epoch:
                raise RuntimeError(
                    "metrics.csv final epoch mismatch."
                )

            summary = {
                "status": "success",
                "run_type": run_type,
                "dataset": str(
                    config["dataset"]["name"]
                ),
                "run_id": run_id,
                "completed_epoch": int(
                    target_epoch
                ),
                "formal_target_epochs": int(
                    stage["epochs"]
                ),
                "best_epoch": int(
                    best_epoch
                ),
                "best_validation_loss": float(
                    best_validation_loss
                ),
                "formal_checkpoint": str(
                    best_path
                ),
                "last_checkpoint": str(
                    last_path
                ),
                "final_epoch_checkpoint": str(
                    final_path
                ),
                "last_train_state": str(
                    train_state_path
                ),
                "best_sha256": sha256_file(
                    best_path
                ),
                "last_sha256": sha256_file(
                    last_path
                ),
                "final_epoch_sha256": (
                    sha256_file(
                        final_path
                    )
                ),
                "pure_state_dict": True,
                "strict_key_match": True,
                "sample_policy": (
                    "exact_once_no_padding"
                ),
                "finished_at_utc": (
                    datetime.now(
                        timezone.utc
                    ).isoformat()
                ),
            }

            audit_root = Path(
                run_paths["audit"]
            )

            summary_path = (
                audit_root
                / "training_summary.json"
            )

            atomic_write_json(
                summary_path,
                summary,
            )

            sha_path = (
                audit_root
                / "sha256.txt"
            )

            with sha_path.open(
                "w",
                encoding="utf-8",
            ) as handle:
                for path in (
                    best_path,
                    last_path,
                    final_path,
                    train_state_path,
                    metrics_path,
                    summary_path,
                ):
                    handle.write(
                        f"{sha256_file(path)}  "
                        f"{path.relative_to(run_directory)}\n"
                    )

            return summary

        summary = rank0_checked_action(
            rank,
            finalize_run,
        )

        if is_rank0(rank):
            print(
                "TRAINING_COMPLETE="
                + json.dumps(
                    summary,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )

    finally:
        if rank >= 0:
            cleanup_distributed()


if __name__ == "__main__":
    main()
