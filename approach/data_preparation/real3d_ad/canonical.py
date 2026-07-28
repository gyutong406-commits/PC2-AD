"""Canonical Real3D-AD test-sample loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Tuple

import numpy as np

from ..common.gt_alignment import AlignmentReport, load_gt_txt
from ..common.pcd_io import read_pcd_points


def _identity_report(
    labels: np.ndarray,
    *,
    tolerance: float,
) -> AlignmentReport:
    count = int(len(labels))

    return AlignmentReport(
        point_count=count,
        positive_count=int(labels.sum()),
        tolerance=float(tolerance),
        forward_max_distance=0.0,
        forward_mean_distance=0.0,
        reverse_max_distance=0.0,
        bijective=True,
        unique_forward_indices=count,
        unique_reverse_indices=count,
    )


def read_gt_point_count(path: Path) -> int:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    count = 0

    with path.open(
        "r",
        encoding="utf-8",
        errors="strict",
    ) as handle:
        for line in handle:
            if line.strip():
                count += 1

    if count <= 0:
        raise RuntimeError(
            f"GT file contains no point rows: {path}"
        )

    return count


def load_canonical_sample(
    row: Mapping[str, Any],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    AlignmentReport,
    str,
    Path,
]:
    tolerance = float(
        row["gt_match_tolerance"]
    )

    if str(row["sample_type"]) == "normal":
        source_path = Path(
            str(row["source_test_path"])
        ).resolve()

        points = read_pcd_points(
            source_path,
            dtype=np.float32,
        )

        labels = np.zeros(
            len(points),
            dtype=np.uint8,
        )

        return (
            np.ascontiguousarray(
                points,
                dtype=np.float32,
            ),
            labels,
            _identity_report(
                labels,
                tolerance=tolerance,
            ),
            "test_pcd",
            source_path,
        )

    source_path = Path(
        str(row["source_gt_path"])
    ).resolve()

    delimiter = (
        ","
        if str(row["gt_format"]) == "comma_xyz_label"
        else None
    )

    xyz, labels = load_gt_txt(
        source_path,
        delimiter=delimiter,
    )

    points = np.ascontiguousarray(
        xyz,
        dtype=np.float32,
    )

    labels = np.ascontiguousarray(
        labels,
        dtype=np.uint8,
    )

    if int(labels.sum()) <= 0:
        raise RuntimeError(
            f"Anomalous GT contains no positive labels: {source_path}"
        )

    return (
        points,
        labels,
        _identity_report(
            labels,
            tolerance=tolerance,
        ),
        "gt_txt_xyz_label",
        source_path,
    )
