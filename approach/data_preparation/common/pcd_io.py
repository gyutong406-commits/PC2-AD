"""Strict PCD I/O with lazy Open3D loading and atomic writes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

FROZEN_SOURCES = {
    "S3": "f83381198ea9574f8c59b2d2a91c9b2c64049af879c5f4a5df329267a3096a1d",
    "S7": "8cef0b3d0ce698d7851286dcb8c821a0438782eda9b795f77ffb7dd217e9a87e",
}


def validate_xyz(points: np.ndarray, *, name: str = "points") -> np.ndarray:
    array = np.asarray(points)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] <= 0:
        raise ValueError(f"{name} must have shape [N,3] with N>0, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def read_pcd_points(path: Path, *, dtype=np.float32) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for PCD I/O") from exc
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points, dtype=dtype)
    validate_xyz(points, name=str(path))
    return np.ascontiguousarray(points, dtype=dtype)


def read_pcd_point_count(path: Path) -> int:
    """Read POINTS or WIDTH*HEIGHT from the PCD header without decoding the cloud."""
    path = Path(path)
    points: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    with path.open("rb") as handle:
        for _ in range(256):
            raw = handle.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            key = fields[0].upper()
            if key == "POINTS" and len(fields) >= 2:
                points = int(fields[1])
            elif key == "WIDTH" and len(fields) >= 2:
                width = int(fields[1])
            elif key == "HEIGHT" and len(fields) >= 2:
                height = int(fields[1])
            elif key == "DATA":
                break
    if points is not None and points > 0:
        return points
    if width is not None and height is not None and width * height > 0:
        return width * height
    raise RuntimeError(f"Cannot determine PCD point count from header: {path}")


def _write_pcd(points: np.ndarray, path: Path) -> None:
    validate_xyz(points)
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for PCD I/O") from exc
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    ok = o3d.io.write_point_cloud(
        str(path), cloud, write_ascii=False, compressed=True
    )
    if not ok:
        raise RuntimeError(f"Open3D failed to write PCD: {path}")


def atomic_write_pcd(
    points: np.ndarray,
    path: Path,
    *,
    verify_atol: float = 1e-6,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp.pcd", dir=str(path.parent)
    )
    os.close(fd)
    temp = Path(temp_name)
    try:
        _write_pcd(points, temp)
        reloaded = read_pcd_points(temp, dtype=np.float32)
        expected = np.asarray(points, dtype=np.float32)
        if reloaded.shape != expected.shape:
            raise RuntimeError(
                f"PCD write-back shape mismatch: {reloaded.shape} != {expected.shape}"
            )
        if not np.allclose(reloaded, expected, rtol=0.0, atol=verify_atol):
            raise RuntimeError("PCD write-back coordinate mismatch")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
