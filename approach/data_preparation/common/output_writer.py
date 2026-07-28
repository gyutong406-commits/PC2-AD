"""Atomic writing and verification of formal per-sample outputs."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .pcd_io import atomic_write_pcd, read_pcd_points

FROZEN_SOURCES = {
    "S7": "8cef0b3d0ce698d7851286dcb8c821a0438782eda9b795f77ffb7dd217e9a87e",
}


def atomic_save_npy(array: np.ndarray, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f".{path.name}.{os.getpid()}.tmp.npy"
    try:
        np.save(temp, array, allow_pickle=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_write_json(data: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temp = Path(name)
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def build_state_arrays(fps_indices: np.ndarray):
    indices = np.asarray(fps_indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("fps_indices must be a non-empty one-dimensional array")
    source_index = indices.copy()
    is_input_point = np.ones(len(indices), dtype=np.uint8)
    round_id = np.zeros(len(indices), dtype=np.int16)
    return source_index, is_input_point, round_id


def validate_output_arrays(
    original_xyz: np.ndarray,
    aligned_gt: np.ndarray,
    fps_indices: np.ndarray,
    test_input: np.ndarray,
    gt_projected: np.ndarray,
    source_index: np.ndarray,
    is_input_point: np.ndarray,
    round_id: np.ndarray,
) -> None:
    original = np.asarray(original_xyz, dtype=np.float32)
    aligned = np.asarray(aligned_gt, dtype=np.uint8)
    indices = np.asarray(fps_indices)
    sparse = np.asarray(test_input, dtype=np.float32)
    projected = np.asarray(gt_projected)
    source = np.asarray(source_index)
    input_flags = np.asarray(is_input_point)
    rounds = np.asarray(round_id)

    if indices.dtype != np.int64 or indices.ndim != 1:
        raise ValueError("fps_indices must be one-dimensional int64")
    if len(indices) == 0 or len(np.unique(indices)) != len(indices):
        raise ValueError("fps_indices must be non-empty and unique")
    if indices.min() < 0 or indices.max() >= len(original):
        raise ValueError("fps_indices are out of range")
    if aligned.shape != (len(original),):
        raise ValueError("aligned_gt length does not match original point count")
    if sparse.shape != (len(indices), 3):
        raise ValueError("test_input shape mismatch")
    if not np.array_equal(sparse, original[indices]):
        raise ValueError("test_input is not original[fps_indices]")
    if projected.dtype != np.uint8 or projected.shape != (len(indices),):
        raise ValueError("gt_projected must be one-dimensional uint8")
    if not np.array_equal(projected, aligned[indices]):
        raise ValueError("gt_projected is not aligned_gt[fps_indices]")
    if source.dtype != np.int64 or not np.array_equal(source, indices):
        raise ValueError("source_index does not equal fps_indices")
    if input_flags.dtype != np.uint8 or not np.all(input_flags == 1):
        raise ValueError("is_input_point must be uint8 and all ones")
    if rounds.dtype != np.int16 or not np.all(rounds == 0):
        raise ValueError("round_id must be int16 and all zeros")


def write_sample_outputs(
    *,
    original_xyz: np.ndarray,
    aligned_gt: np.ndarray,
    fps_indices: np.ndarray,
    paths: Mapping[str, Path],
    metadata: Mapping[str, Any],
    verify_atol: float = 1e-6,
) -> None:
    indices = np.asarray(fps_indices, dtype=np.int64)
    test_input = np.asarray(original_xyz, dtype=np.float32)[indices]
    gt_projected = np.asarray(aligned_gt, dtype=np.uint8)[indices]
    source_index, is_input_point, round_id = build_state_arrays(indices)

    validate_output_arrays(
        original_xyz,
        aligned_gt,
        indices,
        test_input,
        gt_projected,
        source_index,
        is_input_point,
        round_id,
    )

    required = {
        "test_input",
        "gt_projected",
        "fps_indices",
        "source_index",
        "is_input_point",
        "round_id",
        "metadata",
    }
    missing = required - set(paths)
    if missing:
        raise ValueError(f"Missing output paths: {sorted(missing)}")
    existing = [Path(paths[key]) for key in required if Path(paths[key]).exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing sample outputs: "
            + ", ".join(str(path) for path in existing)
        )

    atomic_write_pcd(test_input, Path(paths["test_input"]), verify_atol=verify_atol)
    atomic_save_npy(gt_projected, Path(paths["gt_projected"]))
    atomic_save_npy(indices, Path(paths["fps_indices"]))
    atomic_save_npy(source_index, Path(paths["source_index"]))
    atomic_save_npy(is_input_point, Path(paths["is_input_point"]))
    atomic_save_npy(round_id, Path(paths["round_id"]))

    # Metadata is committed last and acts as the completion marker.
    atomic_write_json(dict(metadata), Path(paths["metadata"]))
