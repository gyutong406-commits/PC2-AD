#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple

import h5py
import numpy as np
import torch
import torch.distributed as dist


@dataclass
class FullResidentDataset:
    """One complete H5 split resident on one GPU."""

    candidate: torch.Tensor
    target: torch.Tensor
    count: int
    source_path: str

    @property
    def device(self) -> torch.device:
        return self.candidate.device


def inspect_h5_contract(
    path: Path,
    input_key: str,
    target_key: str,
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as handle:
        missing = [
            key
            for key in (input_key, target_key)
            if key not in handle
        ]

        if missing:
            raise KeyError(
                f"{path}: missing H5 datasets {missing}"
            )

        candidate = handle[input_key]
        target = handle[target_key]

        if candidate.ndim != 3 or target.ndim != 3:
            raise RuntimeError(
                f"{path}: expected rank-3 arrays, "
                f"got {candidate.shape} and {target.shape}"
            )

        if candidate.shape != target.shape:
            raise RuntimeError(
                f"{path}: candidate/target shape mismatch: "
                f"{candidate.shape} vs {target.shape}"
            )

        if candidate.shape[1:] != (1024, 3):
            raise RuntimeError(
                f"{path}: expected [N,1024,3], "
                f"got {candidate.shape}"
            )

        if candidate.dtype != np.float32:
            raise RuntimeError(
                f"{path}: {input_key} must be float32, "
                f"got {candidate.dtype}"
            )

        if target.dtype != np.float32:
            raise RuntimeError(
                f"{path}: {target_key} must be float32, "
                f"got {target.dtype}"
            )

        count = int(candidate.shape[0])

        if count <= 0:
            raise RuntimeError(f"{path}: empty H5 dataset")

        return (
            count,
            tuple(candidate.shape),
            tuple(target.shape),
        )


def _load_array_to_gpu(
    handle: h5py.File,
    key: str,
    device: torch.device,
) -> torch.Tensor:
    """
    H5 -> contiguous NumPy -> pinned CPU tensor -> one asynchronous GPU copy.

    The resulting tensor is stored as [N,3,1024], which is the model's
    native layout. No per-batch CPU-to-GPU transfer is needed afterwards.
    """

    values = np.asarray(
        handle[key][:],
        dtype=np.float32,
    )

    values = np.ascontiguousarray(
        values.transpose(0, 2, 1),
        dtype=np.float32,
    )

    pinned = torch.from_numpy(values).pin_memory()

    resident = pinned.to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    torch.cuda.synchronize(device)

    del pinned
    del values

    resident = resident.contiguous()

    if resident.ndim != 3:
        raise RuntimeError(
            f"{handle.filename}: invalid GPU rank for {key}: "
            f"{tuple(resident.shape)}"
        )

    if tuple(resident.shape[1:]) != (3, 1024):
        raise RuntimeError(
            f"{handle.filename}: invalid GPU shape for {key}: "
            f"{tuple(resident.shape)}"
        )

    return resident


def load_full_resident_h5(
    path: Path,
    input_key: str,
    target_key: str,
    device: torch.device,
) -> FullResidentDataset:
    """
    Load one complete train or validation split onto the current GPU.

    Every DDP rank receives a complete replica. Training batches are selected
    from a shared global permutation, so samples are not permanently tied to
    one rank and no CPU/GPU batch transfer occurs during the epoch.
    """

    path = Path(path).expanduser().resolve()

    count, _, _ = inspect_h5_contract(
        path=path,
        input_key=input_key,
        target_key=target_key,
    )

    with h5py.File(path, "r") as handle:
        candidate = _load_array_to_gpu(
            handle=handle,
            key=input_key,
            device=device,
        )
        target = _load_array_to_gpu(
            handle=handle,
            key=target_key,
            device=device,
        )

    if candidate.shape != target.shape:
        raise RuntimeError(
            f"{path}: GPU candidate/target mismatch: "
            f"{tuple(candidate.shape)} vs {tuple(target.shape)}"
        )

    if int(candidate.shape[0]) != count:
        raise RuntimeError(
            f"{path}: GPU sample count mismatch: "
            f"{candidate.shape[0]} vs {count}"
        )

    finite_flag = torch.stack(
        (
            torch.isfinite(candidate).all(),
            torch.isfinite(target).all(),
        )
    ).all()

    if not bool(finite_flag.item()):
        raise RuntimeError(
            f"{path}: non-finite GPU-resident values"
        )

    return FullResidentDataset(
        candidate=candidate,
        target=target,
        count=count,
        source_path=str(path),
    )


def exact_global_batch_sizes(
    total_count: int,
    per_gpu_batch_size: int,
    world_size: int,
) -> List[int]:
    """
    Divide one epoch into global batches without dropping or repeating samples.

    Every global batch contains at least one sample per DDP rank. When the
    final remainder is smaller than world_size, samples are moved from the
    preceding full batch into the final batch. The epoch sample set remains
    unchanged.
    """

    if total_count <= 0:
        raise ValueError("total_count must be positive")

    if per_gpu_batch_size <= 0:
        raise ValueError(
            "per_gpu_batch_size must be positive"
        )

    if world_size <= 0:
        raise ValueError("world_size must be positive")

    if total_count < world_size:
        raise RuntimeError(
            f"Dataset count {total_count} is smaller than "
            f"world_size {world_size}"
        )

    global_capacity = (
        int(per_gpu_batch_size) * int(world_size)
    )

    full_steps, remainder = divmod(
        int(total_count),
        global_capacity,
    )

    sizes = [
        global_capacity
        for _ in range(full_steps)
    ]

    if remainder == 0:
        pass
    elif remainder >= world_size:
        sizes.append(remainder)
    else:
        if not sizes:
            raise RuntimeError(
                "Cannot construct a non-empty batch for every rank"
            )

        borrowed = world_size - remainder
        sizes[-1] -= borrowed
        sizes.append(world_size)

    if sum(sizes) != total_count:
        raise RuntimeError(
            "Exact batching changed the epoch sample count"
        )

    for size in sizes:
        if size < world_size:
            raise RuntimeError(
                f"Global batch {size} gives an empty DDP rank"
            )

        if size > global_capacity:
            raise RuntimeError(
                f"Global batch {size} exceeds capacity "
                f"{global_capacity}"
            )

    return sizes


def build_global_epoch_indices(
    total_count: int,
    seed: int,
    epoch: int,
    rank: int,
    device: torch.device,
    shuffle: bool,
) -> torch.Tensor:
    """
    Build one shared global epoch order.

    Training:
      rank 0 creates one GPU permutation and broadcasts it through NCCL.

    Validation:
      every rank uses the same deterministic ordered index vector.
    """

    if total_count <= 0:
        raise ValueError("total_count must be positive")

    if shuffle:
        if rank == 0:
            generator = torch.Generator(device=device)
            generator.manual_seed(
                int(seed)
                + int(epoch) * 1_000_003
            )

            indices = torch.randperm(
                int(total_count),
                generator=generator,
                device=device,
                dtype=torch.int64,
            )
        else:
            indices = torch.empty(
                int(total_count),
                device=device,
                dtype=torch.int64,
            )

        dist.broadcast(indices, src=0)

        return indices

    return torch.arange(
        int(total_count),
        device=device,
        dtype=torch.int64,
    )


def iter_exact_distributed_batches(
    dataset: FullResidentDataset,
    global_indices: torch.Tensor,
    per_gpu_batch_size: int,
    rank: int,
    world_size: int,
    max_steps: int = 0,
) -> Iterator[
    Tuple[torch.Tensor, torch.Tensor, int, int]
]:
    """
    Yield exact non-overlapping local slices of shared global batches.

    Returns:
      candidate:          [local_count,3,1024]
      target:             [local_count,3,1024]
      local_count:        samples processed by this rank
      global_batch_count: samples processed by all ranks in this step
    """

    if global_indices.ndim != 1:
        raise RuntimeError(
            "global_indices must be one-dimensional"
        )

    if int(global_indices.numel()) != dataset.count:
        raise RuntimeError(
            "global_indices length does not match dataset"
        )

    batch_sizes = exact_global_batch_sizes(
        total_count=dataset.count,
        per_gpu_batch_size=per_gpu_batch_size,
        world_size=world_size,
    )

    offset = 0

    for step_index, global_batch_count in enumerate(
        batch_sizes,
        start=1,
    ):
        if max_steps > 0 and step_index > max_steps:
            break

        batch_indices = global_indices[
            offset:offset + global_batch_count
        ]
        offset += global_batch_count

        local_indices = batch_indices[
            int(rank)::int(world_size)
        ]

        local_count = int(local_indices.numel())

        if local_count <= 0:
            raise RuntimeError(
                f"Rank {rank} received an empty local batch"
            )

        if local_count > per_gpu_batch_size:
            raise RuntimeError(
                f"Rank {rank} local batch {local_count} "
                f"exceeds capacity {per_gpu_batch_size}"
            )

        yield (
            dataset.candidate.index_select(
                0,
                local_indices,
            ),
            dataset.target.index_select(
                0,
                local_indices,
            ),
            local_count,
            int(global_batch_count),
        )


def paired_gpu_rotation_and_scale(
    candidate: torch.Tensor,
    target: torch.Tensor,
    scale_low: float,
    scale_high: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    GPU equivalent of the historical paired rotation and scaling.

    The same per-sample rotation and scale are applied to candidate and GT.
    """

    if candidate.ndim != 3 or target.ndim != 3:
        raise RuntimeError(
            "Expected [B,3,N] candidate and target"
        )

    if candidate.shape != target.shape:
        raise RuntimeError(
            "Candidate and target shapes differ"
        )

    if int(candidate.shape[1]) != 3:
        raise RuntimeError(
            "Point coordinate dimension must be 3"
        )

    if not 0.0 < scale_low <= scale_high:
        raise ValueError(
            f"Invalid scale range: "
            f"{scale_low} to {scale_high}"
        )

    batch_size = int(candidate.shape[0])
    device = candidate.device
    dtype = candidate.dtype

    angles = torch.rand(
        (batch_size, 3),
        device=device,
        dtype=dtype,
    ) * (2.0 * torch.pi)

    ax = angles[:, 0]
    ay = angles[:, 1]
    az = angles[:, 2]

    cx, sx = torch.cos(ax), torch.sin(ax)
    cy, sy = torch.cos(ay), torch.sin(ay)
    cz, sz = torch.cos(az), torch.sin(az)

    zeros = torch.zeros_like(cx)
    ones = torch.ones_like(cx)

    rx = torch.stack(
        (
            ones, zeros, zeros,
            zeros, cx, -sx,
            zeros, sx, cx,
        ),
        dim=1,
    ).view(batch_size, 3, 3)

    ry = torch.stack(
        (
            cy, zeros, sy,
            zeros, ones, zeros,
            -sy, zeros, cy,
        ),
        dim=1,
    ).view(batch_size, 3, 3)

    rz = torch.stack(
        (
            cz, -sz, zeros,
            sz, cz, zeros,
            zeros, zeros, ones,
        ),
        dim=1,
    ).view(batch_size, 3, 3)

    rotation = torch.bmm(
        rz,
        torch.bmm(ry, rx),
    )

    rotation_for_columns = (
        rotation.transpose(1, 2).contiguous()
    )

    candidate = torch.bmm(
        rotation_for_columns,
        candidate,
    )
    target = torch.bmm(
        rotation_for_columns,
        target,
    )

    scales = torch.empty(
        (batch_size, 1, 1),
        device=device,
        dtype=dtype,
    ).uniform_(
        float(scale_low),
        float(scale_high),
    )

    return (
        (candidate * scales).contiguous(),
        (target * scales).contiguous(),
    )
