"""Strict GT loading and bijective reordering to original PCD row order."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

FROZEN_SOURCES = {
    "S4": "c26331ebf6e73fa3d2bb7ab3ebeb5cba84bdc2313a324b344dec1478efecf489",
    "S5": "196b59628cd71b7d9cf0c7bf3b315bff55be4cd86cbb8f16d8ac6743be1fda62",
    "S8": "028428c7189083a70bbff96bd3f69589c4eca56f5e73f1b7220412e8caa7c7cf",
}


@dataclass(frozen=True)
class AlignmentReport:
    point_count: int
    positive_count: int
    tolerance: float
    forward_max_distance: float
    forward_mean_distance: float
    reverse_max_distance: float
    bijective: bool
    unique_forward_indices: int
    unique_reverse_indices: int

    def to_dict(self):
        return asdict(self)


def load_gt_txt(
    path: Path,
    *,
    delimiter: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    candidates = [delimiter]
    if delimiter is not None:
        candidates.append(None)

    last_error: Optional[Exception] = None
    for candidate in candidates:
        try:
            data = np.genfromtxt(str(path), delimiter=candidate)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            if data.ndim != 2 or data.shape[1] < 4 or data.shape[0] == 0:
                raise RuntimeError(f"GT must have shape [N,>=4], got {data.shape}")
            if not np.isfinite(data[:, :4]).all():
                raise RuntimeError("GT contains NaN or Inf")
            xyz = np.asarray(data[:, :3], dtype=np.float64)
            labels = (np.asarray(data[:, 3], dtype=np.float64) > 0).astype(
                np.uint8
            )
            return xyz, labels
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Cannot parse GT file {path}: {last_error}")


def _nearest_neighbors(
    reference: np.ndarray,
    query: np.ndarray,
    *,
    n_jobs: int,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is required for strict GT coordinate matching"
        ) from exc

    model = NearestNeighbors(n_neighbors=1, n_jobs=int(n_jobs))
    model.fit(reference)
    distances, indices = model.kneighbors(query, return_distance=True)
    return distances[:, 0].astype(np.float64), indices[:, 0].astype(np.int64)


def check_near_duplicate_label_conflicts(
    xyz: np.ndarray,
    labels: np.ndarray,
    *,
    tolerance: float,
) -> None:
    """Reject duplicate/near-duplicate coordinates that make labels ambiguous."""
    xyz = np.asarray(xyz, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.uint8)
    if len(xyz) <= 1:
        return

    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError("SciPy is required for duplicate GT checks") from exc

    # Two GT points can both be valid candidates for one test point only if
    # their mutual distance is at most 2 * tolerance. Such precision
    # collisions are harmless when all candidate GT points carry the same
    # binary label, but remain invalid when their labels conflict.
    conflict_radius = float(tolerance) * 2.0
    pairs = cKDTree(xyz).query_pairs(
        r=conflict_radius,
        output_type="ndarray",
    )
    if pairs.size == 0:
        return

    conflicts = pairs[
        labels[pairs[:, 0]]
        != labels[pairs[:, 1]]
    ]
    if len(conflicts):
        first = conflicts[0]
        raise RuntimeError(
            "Near-duplicate GT coordinates carry conflicting labels: "
            f"indices={first.tolist()}, "
            f"conflict_radius={conflict_radius:.12g}"
        )

    # Same-label duplicate or near-duplicate coordinates do not make the
    # projected binary label ambiguous.
    return


def align_gt_to_test_order(
    test_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    gt_labels: np.ndarray,
    *,
    tolerance: float = 1e-6,
    n_jobs: int = 1,
    require_positive: bool = True,
) -> Tuple[np.ndarray, AlignmentReport]:
    test = np.asarray(test_xyz, dtype=np.float64)
    gt = np.asarray(gt_xyz, dtype=np.float64)
    labels = np.asarray(gt_labels, dtype=np.uint8)

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if test.ndim != 2 or test.shape[1] != 3 or len(test) == 0:
        raise ValueError(f"Invalid test points: {test.shape}")
    if gt.shape != test.shape:
        raise RuntimeError(
            f"GT/test point counts or shapes differ: gt={gt.shape}, test={test.shape}"
        )
    if labels.shape != (len(gt),):
        raise ValueError(f"GT labels must have shape {(len(gt),)}, got {labels.shape}")
    if not np.isfinite(test).all() or not np.isfinite(gt).all():
        raise RuntimeError("Test or GT coordinates contain NaN or Inf")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("GT labels must be binary")
    if require_positive and int(labels.sum()) <= 0:
        raise RuntimeError("Anomalous GT has no positive labels")

    check_near_duplicate_label_conflicts(gt, labels, tolerance=tolerance)

    forward_dist, forward_idx = _nearest_neighbors(
        gt, test, n_jobs=n_jobs
    )
    reverse_dist, reverse_idx = _nearest_neighbors(
        test, gt, n_jobs=n_jobs
    )

    forward_max = float(np.max(forward_dist))
    reverse_max = float(np.max(reverse_dist))
    if forward_max > tolerance or reverse_max > tolerance:
        raise RuntimeError(
            "Bidirectional GT matching exceeds tolerance: "
            f"forward_max={forward_max:.12g}, "
            f"reverse_max={reverse_max:.12g}, tolerance={tolerance:.12g}"
        )

    n = len(test)
    unique_forward = int(np.unique(forward_idx).size)
    unique_reverse = int(np.unique(reverse_idx).size)

    expected = np.arange(n, dtype=np.int64)
    coordinate_bijective = bool(
        unique_forward == n
        and unique_reverse == n
        and np.array_equal(
            reverse_idx[forward_idx],
            expected,
        )
        and np.array_equal(
            forward_idx[reverse_idx],
            expected,
        )
    )

    # Project labels by nearest GT coordinate. When float32 PCD precision
    # collapses several same-label GT coordinates, coordinate indices are no
    # longer bijective, but the binary label remains uniquely determined by
    # check_near_duplicate_label_conflicts above.
    aligned = labels[forward_idx].astype(np.uint8)

    report = AlignmentReport(
        point_count=n,
        positive_count=int(aligned.sum()),
        tolerance=float(tolerance),
        forward_max_distance=forward_max,
        forward_mean_distance=float(np.mean(forward_dist)),
        reverse_max_distance=reverse_max,
        bijective=coordinate_bijective,
        unique_forward_indices=unique_forward,
        unique_reverse_indices=unique_reverse,
    )
    return aligned, report


def build_aligned_gt(
    test_xyz: np.ndarray,
    *,
    normal: bool,
    gt_path: Optional[Path],
    delimiter: Optional[str],
    tolerance: float = 1e-6,
    n_jobs: int = 1,
) -> Tuple[np.ndarray, AlignmentReport]:
    test = np.asarray(test_xyz, dtype=np.float64)
    if normal:
        labels = np.zeros(len(test), dtype=np.uint8)
        return labels, AlignmentReport(
            point_count=len(test),
            positive_count=0,
            tolerance=float(tolerance),
            forward_max_distance=0.0,
            forward_mean_distance=0.0,
            reverse_max_distance=0.0,
            bijective=True,
            unique_forward_indices=len(test),
            unique_reverse_indices=len(test),
        )
    if gt_path is None:
        raise RuntimeError("An anomalous sample requires a GT file")
    gt_xyz, gt_labels = load_gt_txt(gt_path, delimiter=delimiter)
    return align_gt_to_test_order(
        test,
        gt_xyz,
        gt_labels,
        tolerance=tolerance,
        n_jobs=n_jobs,
        require_positive=True,
    )
