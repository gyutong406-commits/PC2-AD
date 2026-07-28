#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import os
import random
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim


def setup_distributed() -> Tuple[
    int,
    int,
    int,
    torch.device,
]:
    """
    Initialize one NCCL process per visible GPU.

    This function must be called from torchrun.
    """

    required = (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
    )

    missing = [
        key
        for key in required
        if key not in os.environ
    ]

    if missing:
        raise RuntimeError(
            "The trainer must be launched with torchrun. "
            f"Missing environment variables: {missing}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if not dist.is_available():
        raise RuntimeError(
            "torch.distributed is unavailable."
        )

    if not dist.is_nccl_available():
        raise RuntimeError(
            "The NCCL backend is unavailable."
        )

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    visible_device_count = torch.cuda.device_count()

    if local_rank < 0 or local_rank >= visible_device_count:
        raise RuntimeError(
            f"Invalid LOCAL_RANK={local_rank}; "
            f"visible CUDA devices={visible_device_count}"
        )

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
    )

    device = torch.device(
        "cuda",
        local_rank,
    )

    return (
        rank,
        local_rank,
        world_size,
        device,
    )


def cleanup_distributed() -> None:
    """
    Destroy the process group without a final barrier.

    Avoiding a cleanup barrier prevents one failed rank from causing all
    surviving ranks to hang while unwinding an exception.
    """

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_rank0(rank: int) -> bool:
    return int(rank) == 0


def broadcast_string(
    value: str,
    rank: int,
) -> str:
    values = [
        str(value) if is_rank0(rank) else ""
    ]

    dist.broadcast_object_list(
        values,
        src=0,
    )

    return str(values[0])


def rank0_checked_action(
    rank: int,
    action,
):
    """
    Execute a filesystem or reporting action only on rank 0.

    The success result or full traceback is broadcast to every rank so that
    all processes fail consistently instead of entering a distributed hang.
    """

    if is_rank0(rank):
        try:
            result = {
                "ok": True,
                "value": action(),
            }
        except Exception as exc:
            result = {
                "ok": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
    else:
        result = None

    values = [result]

    dist.broadcast_object_list(
        values,
        src=0,
    )

    result = values[0]

    if not isinstance(result, dict):
        raise RuntimeError(
            "Invalid rank-0 action result."
        )

    if not bool(result.get("ok", False)):
        raise RuntimeError(
            "Rank-0 action failed:\n"
            f"{result.get('error', 'unknown error')}\n"
            f"{result.get('traceback', '')}"
        )

    return result.get("value")


def configure_fast_cuda(
    use_tf32: bool,
) -> None:
    """
    Enable fast CUDA execution without modifying the training graph.
    """

    enabled = bool(use_tf32)

    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass


def set_global_seed(seed: int) -> None:
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_epoch_seed(
    seed: int,
    epoch: int,
    rank: int,
    phase: int,
) -> int:
    """
    Resolve a unique deterministic RNG state for one rank and epoch phase.
    """

    resolved = (
        int(seed)
        + int(epoch) * 1_000_003
        + int(rank) * 10_007
        + int(phase) * 97_003
    )

    random.seed(resolved)
    np.random.seed(resolved % (2**32))
    torch.manual_seed(resolved)
    torch.cuda.manual_seed(resolved)

    return resolved


def torch_load_compat(
    path: Path,
    map_location: Any,
) -> Any:
    """
    Load pure model checkpoints and complete training-state files across
    PyTorch versions that differ in the weights_only default.
    """

    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    try:
        return torch.load(
            str(path),
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            str(path),
            map_location=map_location,
        )


def extract_model_state(
    checkpoint: Any,
) -> Mapping[str, torch.Tensor]:
    """
    Accept a pure state_dict or a wrapped checkpoint used for recovery.
    """

    if isinstance(checkpoint, dict):
        for key in (
            "model_state_dict",
            "state_dict",
            "model",
        ):
            candidate = checkpoint.get(key)

            if isinstance(candidate, dict):
                if candidate and all(
                    torch.is_tensor(value)
                    for value in candidate.values()
                ):
                    return candidate

        if checkpoint and all(
            torch.is_tensor(value)
            for value in checkpoint.values()
        ):
            return checkpoint

    raise RuntimeError(
        "Could not locate a tensor model state_dict."
    )


def clean_model_state(
    state: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Remove only a leading DataParallel/DDP module prefix.
    """

    return {
        (
            key[7:]
            if key.startswith("module.")
            else key
        ): value
        for key, value in state.items()
    }


def load_model_checkpoint(
    model: nn.Module,
    path: Path,
    strict: bool = True,
) -> None:
    checkpoint = torch_load_compat(
        path=path,
        map_location="cpu",
    )

    state = clean_model_state(
        extract_model_state(checkpoint)
    )

    model.load_state_dict(
        state,
        strict=bool(strict),
    )


def model_state_to_cpu(
    model: nn.Module,
) -> Dict[str, torch.Tensor]:
    """
    Produce one detached CPU snapshot at an epoch boundary.

    The trainer reuses this same snapshot for best, last, periodic and
    recovery checkpoints, avoiding repeated model GPU-to-CPU transfers.
    """

    return {
        key: value.detach().to(
            device="cpu",
            copy=True,
        )
        for key, value in model.state_dict().items()
    }


def atomic_torch_save(
    value: Any,
    destination: Path,
) -> None:
    """
    Save to a temporary file and atomically replace the destination.
    """

    destination = (
        Path(destination)
        .expanduser()
        .resolve()
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_name(
        f".{destination.name}."
        f"tmp-{os.getpid()}-{time.time_ns()}"
    )

    try:
        torch.save(
            value,
            str(temporary),
        )
        os.replace(
            temporary,
            destination,
        )
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_write_json(
    destination: Path,
    value: Mapping[str, Any],
) -> None:
    destination = (
        Path(destination)
        .expanduser()
        .resolve()
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_name(
        f".{destination.name}."
        f"tmp-{os.getpid()}-{time.time_ns()}"
    )

    try:
        temporary.write_text(
            json.dumps(
                dict(value),
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        os.replace(
            temporary,
            destination,
        )
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def build_fast_adam(
    parameters,
    learning_rate: float,
    weight_decay: float,
):
    """
    Prefer fused Adam, then foreach Adam, then standard Adam.

    These backends implement the same Adam update rule. The selected backend
    is recorded in the resolved training configuration and audit output.
    """

    common = {
        "lr": float(learning_rate),
        "weight_decay": float(weight_decay),
    }

    signature = inspect.signature(optim.Adam)

    if "fused" in signature.parameters:
        try:
            optimizer = optim.Adam(
                parameters,
                fused=True,
                foreach=False,
                **common,
            )
            return optimizer, "fused"
        except Exception:
            pass

    if "foreach" in signature.parameters:
        try:
            optimizer = optim.Adam(
                parameters,
                foreach=True,
                **common,
            )
            return optimizer, "foreach"
        except Exception:
            pass

    optimizer = optim.Adam(
        parameters,
        **common,
    )

    return optimizer, "standard"


def reduce_loss_and_count(
    loss_sum: torch.Tensor,
    sample_count: torch.Tensor,
) -> Tuple[float, int]:
    """
    Compute the exact global sample-weighted mean using one NCCL all-reduce.
    """

    if loss_sum.numel() != 1:
        raise RuntimeError(
            "loss_sum must be a scalar tensor."
        )

    if sample_count.numel() != 1:
        raise RuntimeError(
            "sample_count must be a scalar tensor."
        )

    values = torch.stack(
        (
            loss_sum.to(dtype=torch.float64),
            sample_count.to(dtype=torch.float64),
        )
    )

    dist.all_reduce(
        values,
        op=dist.ReduceOp.SUM,
    )

    count = int(values[1].item())

    if count <= 0:
        raise RuntimeError(
            "Global sample count is zero."
        )

    mean_loss = float(
        values[0].item() / count
    )

    return mean_loss, count


def reduce_max_seconds(
    local_seconds: float,
    device: torch.device,
) -> float:
    """
    Use the slowest rank as the distributed phase duration.
    """

    value = torch.tensor(
        float(local_seconds),
        device=device,
        dtype=torch.float64,
    )

    dist.all_reduce(
        value,
        op=dist.ReduceOp.MAX,
    )

    return float(value.item())


def reduce_nonfinite_flag(
    local_flag: torch.Tensor,
) -> bool:
    """
    Return True if any rank observed a non-finite value.
    """

    if local_flag.numel() != 1:
        raise RuntimeError(
            "local_flag must be a scalar tensor."
        )

    flag = local_flag.to(
        dtype=torch.int32
    )

    dist.all_reduce(
        flag,
        op=dist.ReduceOp.MAX,
    )

    return bool(int(flag.item()) != 0)


def gather_peak_memory(
    device: torch.device,
    world_size: int,
) -> List[Dict[str, float]]:
    """
    Collect per-GPU allocated and reserved memory peaks through NCCL.
    """

    local = torch.tensor(
        (
            torch.cuda.max_memory_allocated(device)
            / 1024**2,
            torch.cuda.max_memory_reserved(device)
            / 1024**2,
        ),
        device=device,
        dtype=torch.float64,
    )

    gathered = [
        torch.zeros_like(local)
        for _ in range(int(world_size))
    ]

    dist.all_gather(
        gathered,
        local,
    )

    return [
        {
            "rank": int(index),
            "allocated_mb": float(
                value[0].item()
            ),
            "reserved_mb": float(
                value[1].item()
            ),
        }
        for index, value in enumerate(gathered)
    ]


def capture_rng_state(
    device: torch.device,
) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(
            device
        ).cpu(),
    }


def restore_rng_state(
    state: Mapping[str, Any],
    device: torch.device,
) -> None:
    required = (
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda",
    )

    missing = [
        key
        for key in required
        if key not in state
    ]

    if missing:
        raise KeyError(
            f"RNG state is missing keys: {missing}"
        )

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])

    torch_cpu_state = state["torch_cpu"]

    if not torch.is_tensor(torch_cpu_state):
        raise TypeError(
            "torch_cpu RNG state must be a tensor."
        )

    torch_cpu_state = (
        torch_cpu_state.detach()
        .to(
            device="cpu",
            dtype=torch.uint8,
        )
        .contiguous()
    )

    torch_cuda_state = state["torch_cuda"]

    if not torch.is_tensor(torch_cuda_state):
        raise TypeError(
            "torch_cuda RNG state must be a tensor."
        )

    torch_cuda_state = (
        torch_cuda_state.detach()
        .to(
            device="cpu",
            dtype=torch.uint8,
        )
        .contiguous()
    )

    torch.set_rng_state(
        torch_cpu_state
    )

    torch.cuda.set_rng_state(
        torch_cuda_state,
        device=device,
    )


def gather_rng_states(
    local_state: Mapping[str, Any],
    rank: int,
    world_size: int,
) -> Optional[List[Mapping[str, Any]]]:
    """
    Gather one recovery RNG state per rank only at the epoch boundary.
    """

    gathered = (
        [None for _ in range(int(world_size))]
        if is_rank0(rank)
        else None
    )

    dist.gather_object(
        dict(local_state),
        object_gather_list=gathered,
        dst=0,
    )

    if not is_rank0(rank):
        return None

    if gathered is None:
        raise RuntimeError(
            "Rank-0 RNG gather returned no values."
        )

    if len(gathered) != int(world_size):
        raise RuntimeError(
            f"Expected {world_size} RNG states, "
            f"got {len(gathered)}."
        )

    if any(value is None for value in gathered):
        raise RuntimeError(
            "At least one rank returned no RNG state."
        )

    return gathered


def append_metrics_row(
    csv_path: Path,
    row: Mapping[str, Any],
    columns: List[str],
) -> None:
    csv_path = (
        Path(csv_path)
        .expanduser()
        .resolve()
    )

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exists = csv_path.is_file()

    with csv_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            extrasaction="raise",
        )

        if not exists:
            writer.writeheader()

        writer.writerow(
            {
                column: row.get(column, "")
                for column in columns
            }
        )


def sha256_file(path: Path) -> str:
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()
