#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified PC2-AD resolution-alignment generation pipeline.

The pipeline loads one dataset-specific plan and its strictly isolated
Candidate Generator, contrastive-normality resources, Feature Bank, distance
statistics, queue, cache, logs, and output workspace.

Each plan row supplies the sparse test input, exact target point count, and
generation-round count. Candidate generation, geometry-aware selection,
contrastive-normality scoring, score-guided one-to-one replacement, provenance,
and exact point-count verification are executed without changing input points.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import __version__ as SCIPY_VERSION
from scipy.spatial import cKDTree


GENERATION_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRADPU_ROOT = (
    GENERATION_ROOT / "vendor" / "gradpu"
).resolve()
DEFAULT_CANDIDATE_MODULE_PATH = Path(__file__).with_name(
    "candidate_generator.py"
).resolve()
DEFAULT_GEOMETRY_MODULE_PATH = Path(__file__).with_name(
    "geometry_normality.py"
).resolve()

PROCESSING_COPY = "copy"
PROCESSING_FPS = "fps_downsample"
PROCESSING_UPSAMPLE = "resolution_alignment"
LOCAL_UP_RATE = 4
ALGORITHM_VERSION = "pc2ad_resolution_alignment_stateful_geometry"

REQUIRED_PLAN_COLUMNS: Tuple[str, ...] = (
    "class_name",
    "sample_name",
    "sample_stem",
    "input_path",
    "relative_path",
    "original_points",
    "target_points",
    "delta_points",
    "processing_mode",
    "planned_rounds",
    "round_input_counts",
    "round_targets",
    "round_add_counts",
    "output_pcd_absolute_path",
    "mask_absolute_path",
    "round_absolute_path",
    "source_index_absolute_path",
    "meta_absolute_path",
)


# -----------------------------------------------------------------------------
# CLI / configuration
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "PC2-AD resolution alignment generation"
    )

    parser.add_argument("--plan_csv", type=str, required=True)
    parser.add_argument("--summary_dir", type=str, required=True)
    parser.add_argument("--classes", type=str, default="all")
    parser.add_argument(
        "--debug_max_samples",
        type=int,
        default=0,
        help="Maximum selected plan rows for this run; 0 means all.",
    )

    parser.add_argument("--gradpu_root", type=str, default=str(DEFAULT_GRADPU_ROOT))
    parser.add_argument(
        "--candidate_module_path", type=str, default=str(DEFAULT_CANDIDATE_MODULE_PATH)
    )
    parser.add_argument(
        "--geometry_module_path", type=str, default=str(DEFAULT_GEOMETRY_MODULE_PATH)
    )
    parser.add_argument("--candidate_checkpoint", type=str, required=True)
    parser.add_argument(
        "--gradpu_dataset",
        type=str,
        default="pu1k",
        choices=["pu1k", "pugan"],
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="CUDA-visible device ids. formal dynamic workers use one visible GPU, normally cuda:0.",
    )
    parser.add_argument(
        "--candidate_scheduler",
        type=str,
        default="dynamic",
        choices=["dynamic", "reference"],
        help=(
            "Candidate Generator patch-refinement scheduling. dynamic splits the original patch "
            "batch into multiple ordered chunks and dispatches the next chunk to "
            "whichever persistent worker becomes free. reference calls the original "
            "fixed one-large-chunk-per-GPU implementation."
        ),
    )
    parser.add_argument(
        "--candidate_chunks_per_gpu",
        type=int,
        default=6,
        help=(
            "Dynamic Candidate Generator refinement chunks per worker GPU. With GPUs 0,1,3, "
            "the default creates 18 ordered chunks. Used only by --candidate_scheduler dynamic."
        ),
    )
    parser.add_argument(
        "--candidate_prepare_backend",
        type=str,
        default="reference",
        choices=["reference", "cpu_parallel"],
        help=(
            "Patch preparation backend for dynamic Candidate Generator. reference uses the original "
            "single helper; cpu_parallel calls the compatible helper in the selected Candidate Generator module "
            "to prepare KNN patches with CPU threads before GPU refinement."
        ),
    )
    parser.add_argument(
        "--candidate_prepare_workers",
        type=int,
        default=10,
        help="CPU workers per generation process for Candidate Generator patch preparation.",
    )
    parser.add_argument(
        "--candidate_prepare_chunk_size",
        type=int,
        default=1024,
        help="Legacy option retained for CLI compatibility; formal direct runtime does not materialize CPU patches.",
    )
    parser.add_argument("--candidate_fps_block_size", type=int, default=4096)
    parser.add_argument("--candidate_fps_batch_blocks", type=int, default=16)
    parser.add_argument("--candidate_morton_bits", type=int, default=10)
    parser.add_argument("--candidate_patch_batch_size", type=int, default=512)
    parser.add_argument("--candidate_knn_jobs", type=int, default=6)
    parser.add_argument("--candidate_knn_query_chunk_size", type=int, default=1024)
    parser.add_argument(
        "--geometry_backend",
        type=str,
        default="stateful",
        choices=["reference", "stateful"],
        help="Geometry refill backend; formal defaults to exact stateful execution.",
    )

    # Original Candidate Generator dual-pool defaults.
    parser.add_argument("--near_alpha", type=float, default=0.30)
    parser.add_argument("--far_alpha", type=float, default=2.50)
    parser.add_argument("--dedup_alpha", type=float, default=0.30)
    parser.add_argument("--region_voxel_alpha", type=float, default=4.00)
    parser.add_argument("--refill_near_alpha", type=float, default=0.15)
    parser.add_argument("--refill_far_alpha", type=float, default=3.00)

    # Contrastive Normality Mean-Shifted Contrastive Fine-Tuning/Normality-Distance Analysis resources.
    parser.add_argument("--normality_checkpoint", type=str, required=True)
    parser.add_argument("--feature_bank_directory", type=str, required=True)
    parser.add_argument(
        "--threshold_json", type=str, required=True
    )
    parser.add_argument(
        "--distance_summary_csv",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--normality_device",
        type=str,
        default="cuda:0",
        help="CUDA device used by MSC scorer; dynamic worker exposes one physical GPU as cuda:0.",
    )
    parser.add_argument("--normality_knn_k", type=int, default=2)
    parser.add_argument("--normality_patch_size", type=int, default=1024)
    parser.add_argument(
        "--normality_query_chunk_size",
        type=int,
        default=2048,
        help="Number of query points whose 1024-NN patches are materialized at once.",
    )
    parser.add_argument(
        "--normality_batch_size",
        type=int,
        default=256,
        help="PointNet inference batch size within each query chunk.",
    )
    parser.add_argument(
        "--normality_knn_jobs",
        type=int,
        default=8,
        help="CPU jobs for sklearn query-patch nearest-neighbor search.",
    )
    parser.set_defaults(normality_double_buffer=True)
    parser.add_argument(
        "--normality_double_buffer",
        action="store_true",
        dest="normality_double_buffer",
        help=(
            "Overlap sklearn KNN/patch preparation for chunk N+1 with GPU PointNet "
            "encoding and bank scoring for chunk N. The KNN implementation, chunk "
            "order, patches, model, and D_msc definition remain unchanged."
        ),
    )
    parser.add_argument(
        "--no_g5_double_buffer",
        action="store_false",
        dest="normality_double_buffer",
        help="Disable MSC double buffering and use the original sequential chunk loop.",
    )

    # Original score-guided replacement defaults.
    parser.add_argument("--min_rank_gap_improve", type=int, default=1)
    parser.add_argument(
        "--max_swap_count_per_sample",
        type=int,
        default=-1,
        help="Kept for reference compatibility; nocap score-guided replacement ignores this cap.",
    )
    parser.add_argument("--safe_candidate_anchor_d_gap", type=float, default=0.025)
    parser.add_argument("--max_candidate_anchor_d_gap", type=float, default=0.030)
    parser.add_argument("--strong_min_rank_gap_improve", type=int, default=5000)
    parser.add_argument("--strong_min_rank_gap_ratio", type=float, default=0.50)
    parser.add_argument("--max_candidate_rank_gap_ratio", type=float, default=0.50)

    parser.add_argument(
        "--replacement_backend",
        type=str,
        default="torch_gpu",
        choices=["torch_gpu", "reference_cpu"],
        help=(
            "score-guided replacement rank post-processing backend. torch_gpu preserves the original "
            "stable D_msc rank and gate rules while accelerating same-anchor rank "
            "neighbor lookup and selected-by-anchor reduction on one GPU."
        ),
    )
    parser.add_argument(
        "--replacement_device",
        type=str,
        default="cuda:0",
        help="CUDA device used by score-guided replacement; dynamic worker exposes one physical GPU as cuda:0.",
    )
    parser.add_argument(
        "--replacement_anchor_chunk_size",
        type=int,
        default=131072,
        help="Number of active anchors per GPU searchsorted chunk.",
    )
    parser.add_argument(
        "--progress_mode",
        type=str,
        default="auto",
        choices=["auto", "tqdm", "plain", "off"],
        help=(
            "Progress display mode. auto uses tqdm on an interactive terminal and "
            "plain periodic lines when output is piped through tee."
        ),
    )
    parser.set_defaults(progress=True)
    parser.add_argument("--progress", action="store_true", dest="progress")
    parser.add_argument("--no_progress", action="store_false", dest="progress")

    parser.set_defaults(pipeline=False)
    parser.add_argument(
        "--pipeline",
        action="store_true",
        dest="pipeline",
        help=(
            "Enable one-sample cross-stage prefetch: while the current sample's "
            "final-round MSC/score-guided replacement runs, Candidate Generator prepares the immediately following "
            "upsample sample's first pending round."
        ),
    )
    parser.add_argument(
        "--no_pipeline",
        action="store_false",
        dest="pipeline",
        help="Disable cross-sample Candidate Generator/MSC pipeline and run strictly sequentially.",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify_atol", type=float, default=1e-5)
    parser.add_argument(
        "--runner_module_path",
        type=str,
        default="",
        help="Optional scheduler module path included in the formal build fingerprint.",
    )
    parser.add_argument(
        "--force_regenerate",
        action="store_true",
        help=(
            "Force selected g5v2p_upsample samples to restart at round 1. "
            "Copy/FPS outputs are still verification-only."
        ),
    )
    parser.add_argument(
        "--keep_round_cache",
        action="store_true",
        help="Keep completed round cache after final output succeeds.",
    )
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        help="Stop at the first failed sample instead of continuing.",
    )
    parser.add_argument(
        "--rebuild_global_pair_csv",
        action="store_true",
        default=True,
        help="Rebuild the global pair CSV from per-round JSONL logs at run end.",
    )
    parser.add_argument(
        "--no_rebuild_global_pair_csv",
        action="store_false",
        dest="rebuild_global_pair_csv",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if int(args.debug_max_samples) < 0:
        raise ValueError("--debug_max_samples must be >= 0")
    if int(args.normality_knn_k) < 1:
        raise ValueError("--normality_knn_k must be >= 1")
    if int(args.normality_patch_size) < 1:
        raise ValueError("--normality_patch_size must be >= 1")
    if int(args.normality_query_chunk_size) < 1:
        raise ValueError("--normality_query_chunk_size must be >= 1")
    if int(args.normality_batch_size) < 1:
        raise ValueError("--normality_batch_size must be >= 1")
    if int(args.normality_knn_jobs) == 0:
        raise ValueError("--normality_knn_jobs cannot be 0")
    if int(args.candidate_chunks_per_gpu) < 1:
        raise ValueError("--candidate_chunks_per_gpu must be >= 1")
    if int(args.candidate_prepare_workers) < 1:
        raise ValueError("--candidate_prepare_workers must be >= 1")
    if int(args.candidate_prepare_chunk_size) < 1:
        raise ValueError("--candidate_prepare_chunk_size must be >= 1")
    if int(args.candidate_fps_block_size) < 2:
        raise ValueError("--candidate_fps_block_size must be >= 2")
    if int(args.candidate_fps_batch_blocks) < 1:
        raise ValueError("--candidate_fps_batch_blocks must be >= 1")
    if not 1 <= int(args.candidate_morton_bits) <= 20:
        raise ValueError("--candidate_morton_bits must be in [1,20]")
    if int(args.candidate_patch_batch_size) < 1:
        raise ValueError("--candidate_patch_batch_size must be >= 1")
    if int(args.candidate_knn_jobs) < 1:
        raise ValueError("--candidate_knn_jobs must be >= 1")
    if int(args.candidate_knn_query_chunk_size) < 1:
        raise ValueError("--candidate_knn_query_chunk_size must be >= 1")
    if str(args.geometry_backend) not in {"reference", "stateful"}:
        raise ValueError("--geometry_backend must be reference or stateful")
    if str(args.candidate_prepare_backend) == "cpu_parallel" and str(args.candidate_scheduler) != "dynamic":
        raise ValueError("--candidate_prepare_backend cpu_parallel currently requires --candidate_scheduler dynamic")
    if float(args.verify_atol) < 0:
        raise ValueError("--verify_atol must be >= 0")
    if not 0 <= float(args.near_alpha) < float(args.far_alpha):
        raise ValueError("Require 0 <= near_alpha < far_alpha")
    if not 0 <= float(args.refill_near_alpha) < float(args.refill_far_alpha):
        raise ValueError("Require 0 <= refill_near_alpha < refill_far_alpha")
    if float(args.dedup_alpha) <= 0:
        raise ValueError("--dedup_alpha must be > 0")
    if float(args.region_voxel_alpha) <= 0:
        raise ValueError("--region_voxel_alpha must be > 0")
    if int(args.replacement_anchor_chunk_size) < 1:
        raise ValueError("--replacement_anchor_chunk_size must be >= 1")
    if int(args.min_rank_gap_improve) < 0:
        raise ValueError("--min_rank_gap_improve must be >= 0")
    if float(args.safe_candidate_anchor_d_gap) < 0:
        raise ValueError("safe D-gap must be >= 0")
    if float(args.max_candidate_anchor_d_gap) < float(
        args.safe_candidate_anchor_d_gap
    ):
        raise ValueError("max D-gap must be >= safe D-gap")
    if int(args.strong_min_rank_gap_improve) < 0:
        raise ValueError("strong rank gap improve must be >= 0")
    if not 0 <= float(args.strong_min_rank_gap_ratio) <= 1:
        raise ValueError("strong rank gap ratio must be in [0,1]")
    if not 0 <= float(args.max_candidate_rank_gap_ratio) <= 1:
        raise ValueError("candidate rank gap ratio must be in [0,1]")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def parse_gpu_ids(raw: str) -> List[int]:
    values = [item.strip() for item in str(raw).split(",") if item.strip()]
    if not values:
        raise ValueError("--gpus did not contain any GPU id")
    try:
        gpu_ids = [int(item) for item in values]
    except ValueError as exc:
        raise ValueError(f"Invalid --gpus value: {raw!r}") from exc
    if any(value < 0 for value in gpu_ids):
        raise ValueError(f"GPU ids must be non-negative: {gpu_ids}")
    if len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError(f"Duplicate GPU ids: {gpu_ids}")
    return gpu_ids


def validate_identity_cuda_visibility():
    """
    Patched for per-process CUDA_VISIBLE_DEVICES remapping.
    Each tmux exposes one physical GPU and the script internally uses cuda:0.
    """
    import os
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print("[WARN] CUDA visibility identity check disabled; CUDA_VISIBLE_DEVICES=" + repr(v), flush=True)
    return

def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value_float = float(value)
        return None if not math.isfinite(value_float) else value_float
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def atomic_temp_path(final_path: Path, token: str) -> Path:
    return final_path.with_name(f".{final_path.stem}.{token}{final_path.suffix}")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"tmp-{os.getpid()}-{time.time_ns()}"
    temp_path = atomic_temp_path(path, token)
    try:
        temp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=json_default),
            encoding="utf-8",
        )
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def atomic_write_csv(path: Path, dataframe: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"tmp-{os.getpid()}-{time.time_ns()}"
    temp_path = atomic_temp_path(path, token)
    try:
        dataframe.to_csv(temp_path, index=False, encoding="utf-8-sig")
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"tmp-{os.getpid()}-{time.time_ns()}"
    temp_path = atomic_temp_path(path, token)
    try:
        with temp_path.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def read_pcd_points(path: Path) -> np.ndarray:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required to read/write PCD files") from exc
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] <= 0:
        raise RuntimeError(f"Invalid or empty PCD: {path}, shape={points.shape}")
    if not np.isfinite(points).all():
        raise RuntimeError(f"PCD contains NaN/Inf: {path}")
    return np.ascontiguousarray(points, dtype=np.float32)


def write_pcd_binary_compressed(points: np.ndarray, path: Path) -> None:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required to read/write PCD files") from exc
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise RuntimeError(f"Invalid points for PCD write: shape={points.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    ok = o3d.io.write_point_cloud(
        str(path), cloud, write_ascii=False, compressed=True
    )
    if not ok:
        raise IOError(f"Failed to write PCD: {path}")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_hash(data: Any) -> str:
    encoded = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_signature(path: Path, include_sha256: bool = False) -> Dict[str, Any]:
    stat = path.stat()
    result: Dict[str, Any] = {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if include_sha256:
        result["sha256"] = sha256_file(path)
    return result


def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


class ProgressTracker:
    """Small tqdm/plain progress wrapper that remains readable through tee."""

    def __init__(
        self,
        total: int,
        desc: str,
        mode: str = "auto",
        unit: str = "item",
        plain_updates: int = 20,
    ) -> None:
        self.total = max(0, int(total))
        self.desc = str(desc)
        self.unit = str(unit)
        self.current = 0
        self.start_time = time.perf_counter()
        self._tqdm = None
        requested = str(mode)
        if requested == "auto":
            requested = "tqdm" if sys.stderr.isatty() else "plain"
        if requested == "tqdm":
            try:
                from tqdm.auto import tqdm

                self._tqdm = tqdm(
                    total=self.total,
                    desc=self.desc,
                    unit=self.unit,
                    dynamic_ncols=True,
                    leave=True,
                )
                self.mode = "tqdm"
            except Exception:
                self.mode = "plain"
        else:
            self.mode = requested
        self._plain_step = max(1, int(math.ceil(max(1, self.total) / max(1, plain_updates))))
        self._last_plain = -1
        if self.mode == "plain":
            self._print_plain(force=True)

    def _print_plain(self, force: bool = False) -> None:
        if self.mode != "plain":
            return
        if not force and self.current != self.total and self.current - self._last_plain < self._plain_step:
            return
        elapsed = max(1e-9, time.perf_counter() - self.start_time)
        rate = self.current / elapsed
        percent = 100.0 if self.total == 0 else 100.0 * self.current / self.total
        print(
            f"[PROGRESS] {self.desc} {self.current}/{self.total} "
            f"({percent:6.2f}%) {rate:.2f} {self.unit}/s",
            flush=True,
        )
        self._last_plain = self.current

    def update(self, amount: int = 1, postfix: Optional[Mapping[str, Any]] = None) -> None:
        amount = int(amount)
        self.current = min(self.total, self.current + amount) if self.total else self.current + amount
        if self._tqdm is not None:
            if postfix:
                self._tqdm.set_postfix(dict(postfix), refresh=False)
            self._tqdm.update(amount)
        else:
            self._print_plain(force=False)

    def close(self) -> None:
        if self._tqdm is not None:
            self._tqdm.close()
        elif self.mode == "plain":
            self._print_plain(force=True)


def effective_progress_mode(args: argparse.Namespace) -> str:
    return "off" if not bool(getattr(args, "progress", True)) else str(args.progress_mode)


def validate_torch_device(device_text: str, require_cuda: bool = False) -> torch.device:
    device = torch.device(str(device_text))
    if require_cuda and device.type != "cuda":
        raise ValueError(f"GPU score-guided replacement backend requires a CUDA device, got {device}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
        index = 0 if device.index is None else int(device.index)
        count = int(torch.cuda.device_count())
        if index < 0 or index >= count:
            raise RuntimeError(f"Requested {device}, but torch sees {count} CUDA device(s)")
    return device


# -----------------------------------------------------------------------------
# Plan loading / validation
# -----------------------------------------------------------------------------


def parse_int_list(value: Any, field_name: str) -> List[int]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {field_name}: {value!r}") from exc
    elif isinstance(value, (list, tuple, np.ndarray)):
        parsed = list(value)
    elif pd.isna(value):
        parsed = []
    else:
        raise ValueError(f"Unsupported {field_name} value: {value!r}")
    if not isinstance(parsed, list):
        raise ValueError(f"{field_name} must decode to a list")
    return [int(item) for item in parsed]


def parse_classes(raw: str, available: Sequence[str]) -> List[str]:
    available_list = list(available)
    if str(raw).strip().lower() == "all":
        return available_list
    requested = [item.strip() for item in str(raw).split(",") if item.strip()]
    if not requested:
        raise ValueError("--classes did not contain a class name")
    if len(requested) != len(set(requested)):
        raise ValueError(f"Duplicate classes in --classes: {requested}")
    unknown = [item for item in requested if item not in available_list]
    if unknown:
        raise ValueError(
            f"Classes not found in plan: {unknown}; available={available_list}"
        )
    return requested


def validate_plan_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = dict(row)
    for key in ("original_points", "target_points", "delta_points", "planned_rounds"):
        normalized[key] = int(normalized[key])
    normalized["class_name"] = str(normalized["class_name"])
    normalized["sample_name"] = str(normalized["sample_name"])
    normalized["sample_stem"] = str(normalized["sample_stem"])
    normalized["processing_mode"] = str(normalized["processing_mode"])
    normalized["input_path"] = str(normalized["input_path"])
    normalized["relative_path"] = str(normalized["relative_path"])

    round_inputs = parse_int_list(normalized["round_input_counts"], "round_input_counts")
    round_targets = parse_int_list(normalized["round_targets"], "round_targets")
    round_adds = parse_int_list(normalized["round_add_counts"], "round_add_counts")
    normalized["round_input_counts_parsed"] = round_inputs
    normalized["round_targets_parsed"] = round_targets
    normalized["round_add_counts_parsed"] = round_adds

    original = int(normalized["original_points"])
    target = int(normalized["target_points"])
    mode = str(normalized["processing_mode"])
    planned = int(normalized["planned_rounds"])

    if original <= 0 or target <= 0:
        raise RuntimeError(f"Non-positive point count: {normalized}")
    if int(normalized["delta_points"]) != target - original:
        raise RuntimeError(f"delta_points mismatch: {normalized}")

    if mode == PROCESSING_COPY:
        if original != target or planned != 0 or round_inputs or round_targets or round_adds:
            raise RuntimeError(f"Invalid copy plan row: {normalized}")
    elif mode == PROCESSING_FPS:
        if original <= target or planned != 0 or round_inputs or round_targets or round_adds:
            raise RuntimeError(f"Invalid FPS plan row: {normalized}")
    elif mode == PROCESSING_UPSAMPLE:
        if original >= target or planned != 1:
            raise RuntimeError(f"Invalid resolution-alignment plan row: {normalized}")
        if not (len(round_inputs) == len(round_targets) == len(round_adds) == 1):
            raise RuntimeError(f"Single-round list mismatch: {normalized}")
        if round_inputs[0] != original:
            raise RuntimeError(f"Round input mismatch: {normalized}")
        if round_targets[0] != target:
            raise RuntimeError(f"Round target mismatch: {normalized}")
        if round_adds[0] != target - original:
            raise RuntimeError(f"Round add mismatch: {normalized}")
    else:
        raise RuntimeError(f"Unknown processing mode: {mode}")

    for field in (
        "input_path",
        "output_pcd_absolute_path",
        "mask_absolute_path",
        "round_absolute_path",
        "source_index_absolute_path",
        "meta_absolute_path",
    ):
        path = Path(str(normalized[field]))
        if not path.is_absolute():
            raise RuntimeError(f"Plan field {field} is not absolute: {path}")
    return normalized


def load_plan(plan_csv: Path, classes_raw: str, debug_max_samples: int) -> List[Dict[str, Any]]:
    if not plan_csv.is_file():
        raise FileNotFoundError(f"Alignment plan not found: {plan_csv}")
    dataframe = pd.read_csv(plan_csv, encoding="utf-8-sig")
    missing = sorted(set(REQUIRED_PLAN_COLUMNS).difference(dataframe.columns))
    if missing:
        raise KeyError(f"Missing plan columns: {missing}")

    available_classes = list(dict.fromkeys(dataframe["class_name"].astype(str).tolist()))
    selected_classes = parse_classes(classes_raw, available_classes)
    dataframe = dataframe[
        dataframe["class_name"].astype(str).isin(selected_classes)
    ].copy()
    dataframe["_class_order"] = dataframe["class_name"].map(
        {name: index for index, name in enumerate(selected_classes)}
    )
    dataframe = dataframe.sort_values(
        ["_class_order", "relative_path"], kind="stable"
    ).drop(columns=["_class_order"])
    if int(debug_max_samples) > 0:
        dataframe = dataframe.iloc[: int(debug_max_samples)].copy()
    if dataframe.empty:
        raise RuntimeError("No plan rows selected")

    rows = [validate_plan_row(row) for row in dataframe.to_dict("records")]
    output_fields = (
        "output_pcd_absolute_path",
        "mask_absolute_path",
        "round_absolute_path",
        "source_index_absolute_path",
        "meta_absolute_path",
    )
    for field in output_fields:
        values = [str(row[field]) for row in rows]
        if len(values) != len(set(values)):
            raise RuntimeError(f"Duplicate selected plan output path in {field}")
    return rows


# -----------------------------------------------------------------------------
# Existing module import / resource validation
# -----------------------------------------------------------------------------


def import_expected_module(module_path: Path):
    module_path = Path(module_path).expanduser().resolve()
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Module file not found: {module_path}"
        )

    module_key = hashlib.sha256(
        str(module_path).encode("utf-8")
    ).hexdigest()[:16]
    module_name = (
        f"pc2ad_runtime_{module_path.stem}_{module_key}"
    )

    existing = sys.modules.get(module_name)
    if existing is not None:
        loaded_path = Path(existing.__file__).resolve()
        if loaded_path != module_path:
            raise RuntimeError(
                f"Runtime module collision: {loaded_path}"
            )
        return existing

    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot create module spec: {module_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    loaded_path = Path(module.__file__).resolve()
    if loaded_path != module_path:
        raise RuntimeError(
            f"Imported wrong module: loaded={loaded_path}, "
            f"expected={module_path}"
        )
    return module


def torch_load_compat(path: Path, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def validate_normality_resources(
    b2_ckpt: Path,
    bank_dir: Path,
    threshold_json: Path,
    distance_summary_csv: Path,
    expected_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not b2_ckpt.is_file():
        raise FileNotFoundError(f"Normality checkpoint not found: {b2_ckpt}")
    if not bank_dir.is_dir():
        raise FileNotFoundError(f"Feature Bank directory not found: {bank_dir}")
    if not threshold_json.is_file():
        raise FileNotFoundError(f"Threshold JSON not found: {threshold_json}")
    if not distance_summary_csv.is_file():
        raise FileNotFoundError(f"Distance summary CSV not found: {distance_summary_csv}")

    checkpoint = torch_load_compat(b2_ckpt, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Normality checkpoint must be a dictionary")
    if str(checkpoint.get("feature_type", "")) != "z":
        raise RuntimeError("Normality checkpoint feature_type must be z")
    if int(checkpoint.get("encoder_dim", -1)) != 512:
        raise RuntimeError("Normality checkpoint encoder_dim mismatch")

    proj_dim = int(checkpoint.get("proj_dim", -1))
    if proj_dim != 128:
        raise RuntimeError(f"Normality checkpoint proj_dim mismatch: {proj_dim}")

    if "best_epoch" in checkpoint and int(checkpoint.get("epoch", -1)) != int(
        checkpoint["best_epoch"]
    ):
        raise RuntimeError("Normality best checkpoint epoch mismatch")

    raw_thresholds = json.loads(threshold_json.read_text(encoding="utf-8"))
    if not isinstance(raw_thresholds, dict):
        raise RuntimeError("Threshold JSON must contain a dictionary")

    if isinstance(raw_thresholds.get("thresholds"), dict):
        thresholds = raw_thresholds["thresholds"]
    elif isinstance(raw_thresholds.get("classwise_thresholds"), dict):
        thresholds = raw_thresholds["classwise_thresholds"]
    else:
        thresholds = raw_thresholds

    if expected_classes is None:
        classes = list(map(str, thresholds.keys()))
    else:
        classes = list(dict.fromkeys(str(name) for name in expected_classes))

    if not classes:
        raise RuntimeError("No expected classes were provided")

    expected_set = set(classes)
    threshold_set = set(map(str, thresholds.keys()))
    if threshold_set != expected_set:
        raise RuntimeError(
            f"Threshold class mismatch: "
            f"missing={sorted(expected_set - threshold_set)}, "
            f"extra={sorted(threshold_set - expected_set)}"
        )

    actual_bank_set = {
        file.stem[len("bank_"):]
        for file in bank_dir.glob("bank_*.npy")
    }
    if actual_bank_set != expected_set:
        raise RuntimeError(
            f"Feature Bank class mismatch: "
            f"missing={sorted(expected_set - actual_bank_set)}, "
            f"extra={sorted(actual_bank_set - expected_set)}"
        )

    bank_signatures: Dict[str, Any] = {}
    bank_shapes: Dict[str, List[int]] = {}

    for class_name in classes:
        bank_path = bank_dir / f"bank_{class_name}.npy"
        bank = np.load(bank_path, mmap_mode="r", allow_pickle=False)

        if (
            bank.ndim != 2
            or int(bank.shape[0]) < 1
            or int(bank.shape[1]) != proj_dim
        ):
            raise RuntimeError(
                f"Bad Feature Bank shape for {class_name}: {bank.shape}"
            )
        if bank.dtype != np.float32:
            raise RuntimeError(
                f"Bad Feature Bank dtype for {class_name}: {bank.dtype}"
            )

        bank_shapes[class_name] = [
            int(bank.shape[0]),
            int(bank.shape[1]),
        ]
        bank_signatures[class_name] = file_signature(
            bank_path,
            include_sha256=True,
        )

    for class_name, value in thresholds.items():
        if not math.isfinite(float(value)) or float(value) < 0:
            raise RuntimeError(
                f"Invalid threshold for {class_name}: {value}"
            )

    return {
        "classes": classes,
        "proj_dim": proj_dim,
        "b2_epoch": int(checkpoint.get("epoch", -1)),
        "b2_best_epoch": int(checkpoint.get("best_epoch", -1)),
        "b2_best_val_loss": float(
            checkpoint.get("best_val_loss", float("nan"))
        ),
        "thresholds": {
            str(key): float(value)
            for key, value in thresholds.items()
        },
        "bank_shapes": bank_shapes,
        "bank_signatures": bank_signatures,
    }


def build_global_fingerprint(
    args: argparse.Namespace,
    plan_csv: Path,
    candidate_module_path: Path,
    geometry_module_path: Path,
    candidate_checkpoint: Path,
    normality_resource_info: Mapping[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    contract = {
        "algorithm_version": ALGORITHM_VERSION,
        "pipeline_module": file_signature(Path(__file__).resolve(), include_sha256=True),
        "runner_module": (
            file_signature(Path(args.runner_module_path).expanduser().resolve(), include_sha256=True)
            if str(getattr(args, "runner_module_path", "")).strip()
            and Path(args.runner_module_path).expanduser().is_file()
            else None
        ),
        "scipy_version": str(SCIPY_VERSION),
        "spatial_knn_backend": "scipy.spatial.cKDTree exact",
        "stage_cache_schema": 1,
        "plan_csv": file_signature(plan_csv, include_sha256=True),
        "candidate_module": file_signature(candidate_module_path, include_sha256=True),
        "geometry_module": file_signature(geometry_module_path, include_sha256=True),
        "candidate_checkpoint": file_signature(candidate_checkpoint, include_sha256=True),
        "normality_checkpoint": file_signature(Path(args.normality_checkpoint), include_sha256=True),
        "threshold_json": file_signature(
            Path(args.threshold_json), include_sha256=True
        ),
        "distance_summary_csv": file_signature(
            Path(args.distance_summary_csv), include_sha256=True
        ),
        "feature_banks": normality_resource_info["bank_signatures"],
        "gradpu_dataset": str(args.gradpu_dataset),
        "local_up_rate": LOCAL_UP_RATE,
        "geometry_selection": {
            "geometry_backend": str(args.geometry_backend),
            "geometry_schema_version": 22,
            "near_alpha": float(args.near_alpha),
            "far_alpha": float(args.far_alpha),
            "dedup_alpha": float(args.dedup_alpha),
            "region_voxel_alpha": float(args.region_voxel_alpha),
            "refill_near_alpha": float(args.refill_near_alpha),
            "refill_far_alpha": float(args.refill_far_alpha),
        },
        "candidate_generation": {
            "backend": "single_process_gpufirst",
            "fps_policy": "deterministic_morton_block_fps",
            "fps_block_size": int(args.candidate_fps_block_size),
            "fps_batch_blocks": int(args.candidate_fps_batch_blocks),
            "morton_bits": int(args.candidate_morton_bits),
            "patch_batch_size": int(args.candidate_patch_batch_size),
            "knn_backend": "exact_scipy_ckdtree_indices_only_gpu_gather",
            "knn_jobs": int(args.candidate_knn_jobs),
            "knn_query_chunk_size": int(args.candidate_knn_query_chunk_size),
        },
        "normality": {
            "knn_k": int(args.normality_knn_k),
            "patch_size": int(args.normality_patch_size),
            "double_buffer": bool(args.normality_double_buffer),
            "patch_materialization": "cpu_exact_indices_only_gpu_gather_normalize",
        },
        "geometry_module": {
            "implementation_version": "torchgpu_rank_lookup_v22_accepted_only",
            "backend": str(args.replacement_backend),
            "min_rank_gap_improve": int(args.min_rank_gap_improve),
            "max_swap_count_per_sample": int(args.max_swap_count_per_sample),
            "safe_candidate_anchor_d_gap": float(args.safe_candidate_anchor_d_gap),
            "max_candidate_anchor_d_gap": float(args.max_candidate_anchor_d_gap),
            "strong_min_rank_gap_improve": int(args.strong_min_rank_gap_improve),
            "strong_min_rank_gap_ratio": float(args.strong_min_rank_gap_ratio),
            "max_candidate_rank_gap_ratio": float(args.max_candidate_rank_gap_ratio),
        },
        "provenance": {
            "mask_original": 1,
            "mask_generated": 0,
            "round_original": 0,
            "source_generated": -1,
        },
    }
    return stable_json_hash(contract), contract


# -----------------------------------------------------------------------------
# Output verification / commit
# -----------------------------------------------------------------------------


def output_paths_from_row(row: Mapping[str, Any]) -> Dict[str, Path]:
    return {
        "pcd": Path(str(row["output_pcd_absolute_path"])),
        "mask": Path(str(row["mask_absolute_path"])),
        "round": Path(str(row["round_absolute_path"])),
        "source": Path(str(row["source_index_absolute_path"])),
        "meta": Path(str(row["meta_absolute_path"])),
    }


def all_output_files_exist(paths: Mapping[str, Path]) -> bool:
    return all(path.is_file() for path in paths.values())


def any_output_file_exists(paths: Mapping[str, Path]) -> bool:
    return any(path.exists() for path in paths.values())


def remove_sample_outputs(paths: Mapping[str, Path]) -> None:
    for path in paths.values():
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        if path.parent.exists():
            for temp_path in path.parent.glob(
                f".{path.stem}.tmp-*{path.suffix}"
            ):
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass


def expected_round_ids(row: Mapping[str, Any], completed_rounds: Optional[int] = None) -> np.ndarray:
    original = int(row["original_points"])
    round_adds = list(row["round_add_counts_parsed"])
    if completed_rounds is not None:
        round_adds = round_adds[: int(completed_rounds)]
    parts = [np.zeros(original, dtype=np.int16)]
    for round_index, count in enumerate(round_adds, start=1):
        parts.append(np.full(int(count), round_index, dtype=np.int16))
    return np.concatenate(parts, axis=0)


def expected_mask(row: Mapping[str, Any], point_count: int) -> np.ndarray:
    original = int(row["original_points"])
    if point_count < original:
        raise RuntimeError("point_count cannot be below original_points")
    return np.concatenate(
        [
            np.ones(original, dtype=np.uint8),
            np.zeros(point_count - original, dtype=np.uint8),
        ]
    )


def expected_source_index(row: Mapping[str, Any], point_count: int) -> np.ndarray:
    original = int(row["original_points"])
    if point_count < original:
        raise RuntimeError("point_count cannot be below original_points")
    return np.concatenate(
        [
            np.arange(original, dtype=np.int64),
            np.full(point_count - original, -1, dtype=np.int64),
        ]
    )


def verify_copy_fps_outputs(
    row: Mapping[str, Any],
    original_points: np.ndarray,
    paths: Mapping[str, Path],
    atol: float,
) -> Dict[str, Any]:
    if not all_output_files_exist(paths):
        missing = [name for name, path in paths.items() if not path.is_file()]
        raise RuntimeError(
            f"resolution-alignment output incomplete for {row['class_name']}/{row['sample_name']}: {missing}"
        )
    target = int(row["target_points"])
    mode = str(row["processing_mode"])
    output = read_pcd_points(paths["pcd"])
    mask = np.load(paths["mask"], allow_pickle=False)
    round_ids = np.load(paths["round"], allow_pickle=False)
    source = np.load(paths["source"], allow_pickle=False)
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))

    if output.shape != (target, 3):
        raise RuntimeError(f"Output shape mismatch: {output.shape} vs {(target, 3)}")
    if mask.shape != (target,) or mask.dtype != np.uint8 or not np.all(mask == 1):
        raise RuntimeError("Copy/FPS mask must be uint8 all ones")
    if (
        round_ids.shape != (target,)
        or round_ids.dtype != np.int16
        or not np.all(round_ids == 0)
    ):
        raise RuntimeError("Copy/FPS round ids must be int16 all zeros")
    if source.shape != (target,) or source.dtype != np.int64:
        raise RuntimeError("Copy/FPS source index shape/dtype mismatch")
    if np.any(source < 0) or np.any(source >= len(original_points)):
        raise RuntimeError("Copy/FPS source indices out of range")
    if len(np.unique(source)) != target:
        raise RuntimeError("Copy/FPS source indices are not unique")
    if not np.allclose(output, original_points[source], rtol=0.0, atol=float(atol)):
        max_error = float(np.max(np.abs(output - original_points[source])))
        raise RuntimeError(f"Copy/FPS point/source mismatch, max_error={max_error}")
    if mode == PROCESSING_COPY:
        if not np.array_equal(source, np.arange(target, dtype=np.int64)):
            raise RuntimeError("Copy source index must be identity")
    elif mode != PROCESSING_FPS:
        raise RuntimeError(f"Unsupported mode for resolution-alignment verification: {mode}")
    if meta.get("status") != "success":
        raise RuntimeError("resolution-alignment metadata status is not success")
    if str(meta.get("processing_mode")) != mode:
        raise RuntimeError("resolution-alignment metadata processing_mode mismatch")
    if int(meta.get("output_points", -1)) != target:
        raise RuntimeError("resolution-alignment metadata output_points mismatch")
    return meta


def verify_upsample_arrays(
    row: Mapping[str, Any],
    original_points: np.ndarray,
    output_points: np.ndarray,
    mask: np.ndarray,
    round_ids: np.ndarray,
    source: np.ndarray,
    completed_rounds: int,
    atol: float,
) -> None:
    planned = int(row["planned_rounds"])
    if not 0 <= int(completed_rounds) <= planned:
        raise RuntimeError(f"Invalid completed_rounds={completed_rounds}")
    if int(completed_rounds) == 0:
        expected_count = int(row["original_points"])
    else:
        expected_count = int(row["round_targets_parsed"][completed_rounds - 1])
    output_points = np.asarray(output_points, dtype=np.float32)
    if output_points.shape != (expected_count, 3):
        raise RuntimeError(
            f"Upsample point shape mismatch: {output_points.shape} vs {(expected_count, 3)}"
        )
    if not np.isfinite(output_points).all():
        raise RuntimeError("Upsample points contain NaN/Inf")
    if mask.shape != (expected_count,) or mask.dtype != np.uint8:
        raise RuntimeError(f"Upsample mask mismatch: {mask.shape}, {mask.dtype}")
    if round_ids.shape != (expected_count,) or round_ids.dtype != np.int16:
        raise RuntimeError(
            f"Upsample round ids mismatch: {round_ids.shape}, {round_ids.dtype}"
        )
    if source.shape != (expected_count,) or source.dtype != np.int64:
        raise RuntimeError(f"Upsample source mismatch: {source.shape}, {source.dtype}")

    expected_mask_array = expected_mask(row, expected_count)
    expected_round_array = expected_round_ids(row, completed_rounds)
    expected_source_array = expected_source_index(row, expected_count)
    if not np.array_equal(mask, expected_mask_array):
        raise RuntimeError("Upsample mask semantics mismatch")
    if not np.array_equal(round_ids, expected_round_array):
        raise RuntimeError("Upsample round_ids semantics mismatch")
    if not np.array_equal(source, expected_source_array):
        raise RuntimeError("Upsample source_index semantics mismatch")
    original_count = int(row["original_points"])
    if not np.allclose(
        output_points[:original_count],
        original_points,
        rtol=0.0,
        atol=float(atol),
    ):
        max_error = float(
            np.max(np.abs(output_points[:original_count] - original_points))
        )
        raise RuntimeError(f"Original prefix changed, max_error={max_error}")


def verify_final_upsample_output(
    row: Mapping[str, Any],
    original_points: np.ndarray,
    paths: Mapping[str, Path],
    global_fingerprint: str,
    atol: float,
) -> Dict[str, Any]:
    if not all_output_files_exist(paths):
        missing = [name for name, path in paths.items() if not path.is_file()]
        raise RuntimeError(f"Final upsample outputs incomplete: {missing}")
    output = read_pcd_points(paths["pcd"])
    mask = np.load(paths["mask"], allow_pickle=False)
    round_ids = np.load(paths["round"], allow_pickle=False)
    source = np.load(paths["source"], allow_pickle=False)
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    verify_upsample_arrays(
        row=row,
        original_points=original_points,
        output_points=output,
        mask=mask,
        round_ids=round_ids,
        source=source,
        completed_rounds=int(row["planned_rounds"]),
        atol=atol,
    )
    if meta.get("status") != "success":
        raise RuntimeError("Final meta status is not success")
    if str(meta.get("processing_mode")) != PROCESSING_UPSAMPLE:
        raise RuntimeError("Final meta processing_mode mismatch")
    if int(meta.get("output_points", -1)) != int(row["target_points"]):
        raise RuntimeError("Final meta output_points mismatch")
    if int(meta.get("actual_rounds", -1)) != int(row["planned_rounds"]):
        raise RuntimeError("Final meta actual_rounds mismatch")
    if str(meta.get("build_fingerprint", "")) != str(global_fingerprint):
        raise RuntimeError("Final meta build_fingerprint mismatch")
    if not str(meta.get("commit_id", "")):
        raise RuntimeError("Final meta commit_id missing")
    expected_hashes = meta.get("output_sha256")
    if not isinstance(expected_hashes, dict):
        raise RuntimeError("Final meta output_sha256 missing")
    for key in ("pcd", "mask", "round", "source"):
        expected = str(expected_hashes.get(key, ""))
        actual = sha256_file(paths[key])
        if not expected or actual != expected:
            raise RuntimeError(f"Final output hash mismatch for {key}")
    return meta



def commit_upsample_outputs(
    row: Mapping[str, Any],
    original_points: np.ndarray,
    output_points: np.ndarray,
    mask: np.ndarray,
    round_ids: np.ndarray,
    source: np.ndarray,
    meta: Mapping[str, Any],
    global_fingerprint: str,
    atol: float,
) -> None:
    paths = output_paths_from_row(row)
    token = f"tmp-{os.getpid()}-{time.time_ns()}"
    commit_id = hashlib.sha256(
        f"{global_fingerprint}|{row['input_path']}|{token}".encode("utf-8")
    ).hexdigest()
    temp_paths = {name: atomic_temp_path(path, token) for name, path in paths.items()}
    for path in temp_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_pcd_binary_compressed(output_points, temp_paths["pcd"])
        with temp_paths["mask"].open("wb") as handle:
            np.save(handle, mask, allow_pickle=False)
        with temp_paths["round"].open("wb") as handle:
            np.save(handle, round_ids, allow_pickle=False)
        with temp_paths["source"].open("wb") as handle:
            np.save(handle, source, allow_pickle=False)

        committed_meta = dict(meta)
        committed_meta["commit_id"] = commit_id
        committed_meta["output_sha256"] = {
            key: sha256_file(temp_paths[key]) for key in ("pcd", "mask", "round", "source")
        }
        committed_meta["commit_marker"] = "meta_written_last"
        temp_paths["meta"].write_text(
            json.dumps(committed_meta, ensure_ascii=False, indent=2, default=json_default),
            encoding="utf-8",
        )

        temp_row = dict(row)
        temp_row["output_pcd_absolute_path"] = str(temp_paths["pcd"])
        temp_row["mask_absolute_path"] = str(temp_paths["mask"])
        temp_row["round_absolute_path"] = str(temp_paths["round"])
        temp_row["source_index_absolute_path"] = str(temp_paths["source"])
        temp_row["meta_absolute_path"] = str(temp_paths["meta"])
        verify_final_upsample_output(
            row=temp_row,
            original_points=original_points,
            paths=temp_paths,
            global_fingerprint=global_fingerprint,
            atol=atol,
        )

        # Data files first; meta is the final commit marker.
        for key in ("pcd", "mask", "round", "source"):
            os.replace(temp_paths[key], paths[key])
        os.replace(temp_paths["meta"], paths["meta"])
        verify_final_upsample_output(
            row=row,
            original_points=original_points,
            paths=paths,
            global_fingerprint=global_fingerprint,
            atol=atol,
        )
    except Exception:
        for path in temp_paths.values():
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        raise



# -----------------------------------------------------------------------------
# Round cache / per-round log paths
# -----------------------------------------------------------------------------


def sample_key(row: Mapping[str, Any]) -> str:
    digest = hashlib.sha1(str(row["input_path"]).encode("utf-8")).hexdigest()[:12]
    stem = str(row["sample_stem"]).replace(os.sep, "_")
    return f"{stem}__{digest}"


def sample_cache_dir(summary_dir: Path, row: Mapping[str, Any]) -> Path:
    return summary_dir / "round_cache" / str(row["class_name"]) / sample_key(row)


def sample_log_dir(summary_dir: Path, row: Mapping[str, Any]) -> Path:
    return summary_dir / "replacement_logs" / str(row["class_name"]) / sample_key(row)


def round_cache_paths(cache_dir: Path, round_id: int) -> Dict[str, Path]:
    prefix = f"round_{int(round_id):02d}"
    return {
        "points": cache_dir / f"{prefix}_points.npy",
        "mask": cache_dir / f"{prefix}_mask.npy",
        "round": cache_dir / f"{prefix}_round_ids.npy",
        "source": cache_dir / f"{prefix}_source_index.npy",
        "state": cache_dir / f"{prefix}_state.json",
    }


def remove_sample_cache(cache_dir: Path) -> None:
    if cache_dir.exists():
        shutil.rmtree(cache_dir)


def remove_sample_logs(log_dir: Path) -> None:
    if log_dir.exists():
        shutil.rmtree(log_dir)


def save_round_cache(
    row: Mapping[str, Any],
    round_id: int,
    points: np.ndarray,
    mask: np.ndarray,
    round_ids: np.ndarray,
    source: np.ndarray,
    state: Mapping[str, Any],
) -> None:
    cache_dir = sample_cache_dir(Path(str(state["summary_dir"])), row)
    paths = round_cache_paths(cache_dir, round_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(paths["points"], np.asarray(points, dtype=np.float32))
    atomic_save_npy(paths["mask"], np.asarray(mask, dtype=np.uint8))
    atomic_save_npy(paths["round"], np.asarray(round_ids, dtype=np.int16))
    atomic_save_npy(paths["source"], np.asarray(source, dtype=np.int64))
    atomic_write_json(paths["state"], dict(state))


def validate_round_cache(
    row: Mapping[str, Any],
    round_id: int,
    cache_dir: Path,
    original_points: np.ndarray,
    global_fingerprint: str,
    input_signature: Mapping[str, Any],
    atol: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    paths = round_cache_paths(cache_dir, round_id)
    if not all(path.is_file() for path in paths.values()):
        raise RuntimeError(f"Incomplete cache for round {round_id}")
    points = np.load(paths["points"], allow_pickle=False)
    mask = np.load(paths["mask"], allow_pickle=False)
    round_ids = np.load(paths["round"], allow_pickle=False)
    source = np.load(paths["source"], allow_pickle=False)
    state = json.loads(paths["state"].read_text(encoding="utf-8"))
    if state.get("status") != "complete":
        raise RuntimeError("Round cache state is not complete")
    if int(state.get("round_id", -1)) != int(round_id):
        raise RuntimeError("Round cache id mismatch")
    if str(state.get("build_fingerprint", "")) != str(global_fingerprint):
        raise RuntimeError("Round cache build_fingerprint mismatch")
    if state.get("input_signature") != dict(input_signature):
        raise RuntimeError("Round cache input signature mismatch")
    verify_upsample_arrays(
        row=row,
        original_points=original_points,
        output_points=points,
        mask=mask,
        round_ids=round_ids,
        source=source,
        completed_rounds=round_id,
        atol=atol,
    )
    return (
        np.ascontiguousarray(points, dtype=np.float32),
        np.asarray(mask, dtype=np.uint8),
        np.asarray(round_ids, dtype=np.int16),
        np.asarray(source, dtype=np.int64),
        state,
    )


def find_latest_valid_round_cache(
    row: Mapping[str, Any],
    summary_dir: Path,
    original_points: np.ndarray,
    global_fingerprint: str,
    input_signature: Mapping[str, Any],
    atol: float,
) -> Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]]:
    cache_dir = sample_cache_dir(summary_dir, row)
    if not cache_dir.is_dir():
        return None
    planned = int(row["planned_rounds"])
    for round_id in range(planned, 0, -1):
        try:
            points, mask, round_ids, source, state = validate_round_cache(
                row=row,
                round_id=round_id,
                cache_dir=cache_dir,
                original_points=original_points,
                global_fingerprint=global_fingerprint,
                input_signature=input_signature,
                atol=atol,
            )
            return round_id, points, mask, round_ids, source, state
        except Exception as exc:
            paths = round_cache_paths(cache_dir, round_id)
            if any(path.exists() for path in paths.values()):
                print(
                    f"[WARN] Invalid round cache {row['class_name']}/{row['sample_name']} "
                    f"round={round_id}: {exc}",
                    flush=True,
                )
    return None


# -----------------------------------------------------------------------------
# Streaming pair logs
# -----------------------------------------------------------------------------


def sha256_array(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode("ascii"))
    digest.update(repr(tuple(int(x) for x in arr.shape)).encode("ascii"))
    digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def round_work_dir(summary_dir: Path, row: Mapping[str, Any], round_id: int) -> Path:
    return sample_cache_dir(summary_dir, row) / f"work_round_{int(round_id):02d}"


def round_work_paths(work_dir: Path) -> Dict[str, Path]:
    return {
        "full4x": work_dir / "candidate_full4x.npy",
        "selected": work_dir / "geometry_selected.npy",
        "candidate": work_dir / "candidate_pool.npy",
        "trace": work_dir / "geometry_trace.json",
        "state": work_dir / "geometry_state.json",
        "msc": work_dir / "msc_scores.npy",
        "msc_state": work_dir / "msc_state.json",
    }


def remove_round_work_cache(summary_dir: Path, row: Mapping[str, Any], round_id: int) -> None:
    path = round_work_dir(summary_dir, row, round_id)
    if path.exists():
        shutil.rmtree(path)


def save_geometry_work_cache(
    *,
    state: Mapping[str, Any],
    prepared: Mapping[str, Any],
) -> None:
    row = state["row"]
    round_id = int(prepared["round_id"])
    work_dir = round_work_dir(Path(state["summary_dir"]), row, round_id)
    paths = round_work_paths(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    full4x = np.ascontiguousarray(prepared["full4x_points"], dtype=np.float32)
    selected = np.ascontiguousarray(prepared["selected_geometry_points"], dtype=np.float32)
    candidate = np.ascontiguousarray(prepared["candidate_pool"], dtype=np.float32)
    trace = trace_without_arrays(prepared["trace"])
    cache_state = {
        "status": "complete",
        "schema": 2,
        "geometry_backend": str(prepared.get("trace", {}).get("geometry_backend", "stateful")),
        "geometry_schema_version": 22,
        "algorithm_version": ALGORITHM_VERSION,
        "build_fingerprint": str(state["global_fingerprint"]),
        "input_signature": dict(state["input_signature"]),
        "round_id": round_id,
        "current_points_sha256": sha256_array(state["current_points"]),
        "expected_input": int(prepared["expected_input"]),
        "round_target": int(prepared["round_target"]),
        "new_count": int(prepared["new_count"]),
        "full4x_shape": list(full4x.shape),
        "selected_shape": list(selected.shape),
        "candidate_shape": list(candidate.shape),
        "full4x_sha256": sha256_array(full4x),
        "selected_sha256": sha256_array(selected),
        "candidate_sha256": sha256_array(candidate),
        "candidate_seconds": float(prepared.get("candidate_seconds", 0.0)),
        "candidate_generation_seconds": float(prepared.get("candidate_generation_seconds", 0.0)),
        "geometry_selection_seconds": float(prepared.get("geometry_selection_seconds", 0.0)),
        "candidate_profile": dict(prepared.get("candidate_profile", {}) or {}),
    }
    atomic_save_npy(paths["full4x"], full4x)
    atomic_save_npy(paths["selected"], selected)
    atomic_save_npy(paths["candidate"], candidate)
    atomic_write_json(paths["trace"], trace)
    atomic_write_json(paths["state"], cache_state)
    print(
        f"[STAGE_CACHE_SAVED] {row['class_name']}/{row['sample_name']} "
        f"round={round_id} dir={work_dir}",
        flush=True,
    )


def load_geometry_work_cache(
    *,
    state: Mapping[str, Any],
    round_id: int,
) -> Optional[Dict[str, Any]]:
    row = state["row"]
    work_dir = round_work_dir(Path(state["summary_dir"]), row, round_id)
    paths = round_work_paths(work_dir)
    required = ("full4x", "selected", "candidate", "trace", "state")
    if not all(paths[key].is_file() for key in required):
        return None
    try:
        meta = json.loads(paths["state"].read_text(encoding="utf-8"))
        if meta.get("status") != "complete" or int(meta.get("schema", -1)) != 2:
            raise RuntimeError("bad geometry stage state")
        if str(meta.get("build_fingerprint")) != str(state["global_fingerprint"]):
            raise RuntimeError("geometry stage fingerprint mismatch")
        if meta.get("input_signature") != dict(state["input_signature"]):
            raise RuntimeError("geometry stage input signature mismatch")
        if int(meta.get("round_id", -1)) != int(round_id):
            raise RuntimeError("geometry stage round mismatch")
        if str(meta.get("current_points_sha256")) != sha256_array(state["current_points"]):
            raise RuntimeError("geometry stage current point hash mismatch")
        full4x = np.load(paths["full4x"], allow_pickle=False)
        selected = np.load(paths["selected"], allow_pickle=False)
        candidate = np.load(paths["candidate"], allow_pickle=False)
        for name, arr in (("full4x", full4x), ("selected", selected), ("candidate", candidate)):
            if not np.isfinite(arr).all():
                raise RuntimeError(f"{name} cache contains NaN/Inf")
            if sha256_array(arr) != str(meta[f"{name}_sha256"]):
                raise RuntimeError(f"{name} cache hash mismatch")
        trace = json.loads(paths["trace"].read_text(encoding="utf-8"))
        if str(meta.get("geometry_backend", "")) != str(trace.get("geometry_backend", "")):
            raise RuntimeError("geometry stage backend mismatch")
        trace["candidate_pool"] = np.ascontiguousarray(candidate, dtype=np.float32)
        prepared = {
            "round_id": int(round_id),
            "expected_input": int(meta["expected_input"]),
            "round_target": int(meta["round_target"]),
            "new_count": int(meta["new_count"]),
            "sample_tag": f"{row['class_name']}/{row['sample_stem']}__round{int(round_id):02d}",
            "full4x_points": np.ascontiguousarray(full4x, dtype=np.float32),
            "selected_geometry_points": np.ascontiguousarray(selected, dtype=np.float32),
            "trace": trace,
            "candidate_pool": np.ascontiguousarray(candidate, dtype=np.float32),
            "candidate_seconds": float(meta.get("candidate_seconds", 0.0)),
            "candidate_generation_seconds": float(meta.get("candidate_generation_seconds", 0.0)),
            "geometry_selection_seconds": float(meta.get("geometry_selection_seconds", 0.0)),
            "candidate_profile": dict(meta.get("candidate_profile", {}) or {}),
            "prepared_at": time.perf_counter(),
            "prefetched": False,
            "loaded_from_stage_cache": True,
        }
        print(
            f"[STAGE_CACHE_HIT] {row['class_name']}/{row['sample_name']} "
            f"round={round_id} dir={work_dir}",
            flush=True,
        )
        return prepared
    except Exception as exc:
        print(f"[WARN] Invalid geometry stage cache {work_dir}: {exc}", flush=True)
        shutil.rmtree(work_dir, ignore_errors=True)
        return None


class JsonlRecordSink:
    """List-like append sink used by both reference and GPU-equivalent score-guided replacement backends."""

    def __init__(self, final_path: Path, inject_fields: Mapping[str, Any]):
        self.final_path = final_path
        self.inject_fields = dict(inject_fields)
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_path = final_path.with_name(
            f".{final_path.name}.tmp-{os.getpid()}-{time.time_ns()}"
        )
        self.handle = self.temp_path.open("w", encoding="utf-8")
        self.count = 0
        self._committed = False

    def append(self, record: Mapping[str, Any]) -> None:
        # formal stores only swaps that survived collision resolution and were applied.
        if not bool(record.get("collision_applied", False)):
            return
        merged = {**self.inject_fields, **dict(record)}
        self.handle.write(
            json.dumps(merged, ensure_ascii=False, default=json_default) + "\n"
        )
        self.count += 1

    def commit(self) -> None:
        if not self.handle.closed:
            self.handle.flush()
            os.fsync(self.handle.fileno())
            self.handle.close()
        os.replace(self.temp_path, self.final_path)
        self._committed = True

    def abort(self) -> None:
        if not self.handle.closed:
            self.handle.close()
        try:
            self.temp_path.unlink()
        except FileNotFoundError:
            pass

    def __del__(self):
        if not self._committed:
            try:
                self.abort()
            except Exception:
                pass


def jsonl_to_csv(jsonl_path: Path, csv_path: Path) -> int:
    fieldnames: List[str] = []
    seen: set[str] = set()
    count = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            count += 1
            for key in record:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"tmp-{os.getpid()}-{time.time_ns()}"
    temp_path = atomic_temp_path(csv_path, token)
    try:
        with temp_path.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            with jsonl_path.open("r", encoding="utf-8") as input_handle:
                for line in input_handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    for key, value in list(record.items()):
                        if isinstance(value, (dict, list)):
                            record[key] = json.dumps(
                                value, ensure_ascii=False, default=json_default
                            )
                    writer.writerow(record)
        os.replace(temp_path, csv_path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
    return count


def rebuild_global_pair_csv(summary_dir: Path, progress_mode: str = "off") -> Tuple[Path, int]:
    jsonl_paths = sorted(
        (summary_dir / "replacement_logs").glob("**/round_*_accepted_swaps.jsonl")
    )
    output_path = summary_dir / "accepted_replacements.csv"
    if not jsonl_paths:
        atomic_write_csv(output_path, pd.DataFrame())
        return output_path, 0

    fieldnames: List[str] = []
    seen: set[str] = set()
    total = 0
    for path in jsonl_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                total += 1
                for key in record:
                    if key not in seen:
                        seen.add(key)
                        fieldnames.append(key)

    token = f"tmp-{os.getpid()}-{time.time_ns()}"
    temp_path = atomic_temp_path(output_path, token)
    try:
        with temp_path.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            rebuild_progress = ProgressTracker(
                total=len(jsonl_paths),
                desc="Rebuild global score-guided replacement pair CSV",
                mode=progress_mode,
                unit="file",
            )
            for path in jsonl_paths:
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        for key, value in list(record.items()):
                            if isinstance(value, (dict, list)):
                                record[key] = json.dumps(
                                    value, ensure_ascii=False, default=json_default
                                )
                        writer.writerow(record)
                rebuild_progress.update(1)
            rebuild_progress.close()
        os.replace(temp_path, output_path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
    return output_path, total


def rebuild_small_global_logs(summary_dir: Path) -> None:
    selection_rows: List[Dict[str, Any]] = []
    round_rows: List[Dict[str, Any]] = []
    for path in sorted(
        (summary_dir / "replacement_logs").glob("**/round_*_selection.json")
    ):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            selection_rows.extend(data)
        elif isinstance(data, dict):
            selection_rows.append(data)
    for path in sorted(
        (summary_dir / "replacement_logs").glob("**/round_*_summary.json")
    ):
        round_rows.append(json.loads(path.read_text(encoding="utf-8")))
    atomic_write_csv(
        summary_dir / "replacement_selection_records.csv",
        pd.DataFrame(selection_rows),
    )
    atomic_write_json(
        summary_dir / "replacement_selection_records.json",
        selection_rows,
    )
    atomic_write_csv(summary_dir / "round_summary.csv", pd.DataFrame(round_rows))
    atomic_write_json(summary_dir / "round_summary.json", round_rows)


# -----------------------------------------------------------------------------
# Chunked scorer preserving the reference scoring definition
# -----------------------------------------------------------------------------


def build_chunked_normality_scorer(geometry_module, args: argparse.Namespace):
    class ChunkedContrastiveNormalityScorer(geometry_module.ContrastiveNormalityScorer):
        def __init__(self, *scorer_args, query_chunk_size: int, knn_jobs: int, **scorer_kwargs):
            super().__init__(*scorer_args, **scorer_kwargs)
            self.query_chunk_size = int(query_chunk_size)
            self.knn_jobs = int(knn_jobs)
            self.last_profile: Dict[str, Any] = {}
            self._score_cache: Optional[Dict[str, Any]] = None
            print(
                f"[MSC_CKDTREE_READY] classes={len(self.banks)} device={self.device} "
                f"query_chunk={self.query_chunk_size} workers={self.knn_jobs} "
                f"mode=ckdtree_indices_gpu_encode_numpy_bank",
                flush=True,
            )

        def configure_score_cache(self, *, scores_path: Path, state_path: Path, metadata: Mapping[str, Any]) -> None:
            self._score_cache = {
                "scores_path": Path(scores_path),
                "state_path": Path(state_path),
                "metadata": dict(metadata),
            }

        def clear_score_cache(self) -> None:
            self._score_cache = None

        @torch.no_grad()
        def _encode_index_chunk(
            self,
            *,
            context_t: torch.Tensor,
            indices_np: np.ndarray,
        ) -> np.ndarray:
            idx_t = torch.from_numpy(np.ascontiguousarray(indices_np, dtype=np.int32)).to(
                self.device, dtype=torch.int64, non_blocking=True
            )
            patches = context_t[idx_t]
            centroid = patches.mean(dim=1, keepdim=True)
            centered = patches - centroid
            radius = torch.linalg.vector_norm(centered, dim=2).amax(dim=1, keepdim=True)
            patches = centered / radius.clamp_min(1e-12).unsqueeze(-1)
            outputs: List[np.ndarray] = []
            for start in range(0, patches.shape[0], int(self.batch_size)):
                end = min(int(patches.shape[0]), start + int(self.batch_size))
                _, z_raw = self.model(patches[start:end])
                z = torch.nn.functional.normalize(z_raw, dim=1)
                outputs.append(z.detach().cpu().numpy().astype(np.float32))
                del z_raw, z
            result = np.concatenate(outputs, axis=0).astype(np.float32)
            del idx_t, patches, centroid, centered, radius, outputs
            return result

        def _score_features_numpy(self, class_name: str, z: np.ndarray) -> np.ndarray:
            z = np.asarray(z, dtype=np.float32)
            z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
            bank = self.banks[class_name]
            sim = z @ bank.T
            actual_k = min(int(self.knn_k), int(bank.shape[0]))
            part = np.argpartition(-sim, kth=actual_k - 1, axis=1)[:, :actual_k]
            part_sims = np.take_along_axis(sim, part, axis=1)
            order = np.argsort(-part_sims, axis=1)
            knn_sims = np.take_along_axis(part_sims, order, axis=1)
            return (1.0 - knn_sims).sum(axis=1).astype(np.float32)

        def _try_load_score_cache(
            self,
            *,
            class_name: str,
            context: np.ndarray,
            queries: np.ndarray,
        ) -> Optional[np.ndarray]:
            cfg = self._score_cache
            if not cfg:
                return None
            scores_path = cfg["scores_path"]
            state_path = cfg["state_path"]
            if not scores_path.is_file() or not state_path.is_file():
                return None
            try:
                meta = json.loads(state_path.read_text(encoding="utf-8"))
                expected = dict(cfg["metadata"])
                for key, value in expected.items():
                    if meta.get(key) != value:
                        raise RuntimeError(f"metadata mismatch: {key}")
                if meta.get("class_name") != str(class_name):
                    raise RuntimeError("class mismatch")
                if meta.get("context_sha256") != sha256_array(context):
                    raise RuntimeError("context hash mismatch")
                if meta.get("query_sha256") != sha256_array(queries):
                    raise RuntimeError("query hash mismatch")
                scores = np.load(scores_path, allow_pickle=False)
                if scores.shape != (len(queries),) or scores.dtype != np.float32:
                    raise RuntimeError("score shape/dtype mismatch")
                if not np.isfinite(scores).all() or meta.get("scores_sha256") != sha256_array(scores):
                    raise RuntimeError("score data mismatch")
                print(f"[MSC_STAGE_CACHE_HIT] path={scores_path} queries={len(scores)}", flush=True)
                self.last_profile = {"query_count": len(scores), "cache_hit": True, "total_seconds": 0.0}
                return np.ascontiguousarray(scores, dtype=np.float32)
            except Exception as exc:
                print(f"[WARN] Invalid MSC stage cache: {exc}", flush=True)
                for path in (scores_path, state_path):
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                return None

        def _save_score_cache(
            self,
            *,
            class_name: str,
            context: np.ndarray,
            queries: np.ndarray,
            scores: np.ndarray,
        ) -> None:
            cfg = self._score_cache
            if not cfg:
                return
            scores_path = cfg["scores_path"]
            state_path = cfg["state_path"]
            metadata = dict(cfg["metadata"])
            metadata.update({
                "status": "complete",
                "schema": 1,
                "class_name": str(class_name),
                "context_count": int(len(context)),
                "query_count": int(len(queries)),
                "context_sha256": sha256_array(context),
                "query_sha256": sha256_array(queries),
                "scores_sha256": sha256_array(scores),
            })
            atomic_save_npy(scores_path, np.asarray(scores, dtype=np.float32))
            atomic_write_json(state_path, metadata)
            print(f"[MSC_STAGE_CACHE_SAVED] path={scores_path} queries={len(scores)}", flush=True)

        def score_query_points(self, class_name: str, context_points: np.ndarray, query_points: np.ndarray) -> np.ndarray:
            if class_name not in self.banks:
                raise KeyError(f"Missing bank for class={class_name}. Available={sorted(self.banks)}")
            context = np.ascontiguousarray(context_points, dtype=np.float32)
            queries = np.ascontiguousarray(query_points, dtype=np.float32)
            if context.ndim != 2 or context.shape[1] != 3 or len(context) == 0:
                raise ValueError(f"Bad context_points shape: {context.shape}")
            if queries.ndim != 2 or queries.shape[1] != 3:
                raise ValueError(f"Bad query_points shape: {queries.shape}")
            if len(queries) == 0:
                self.last_profile = {"query_count": 0, "total_seconds": 0.0}
                return np.zeros((0,), dtype=np.float32)

            cached = self._try_load_score_cache(class_name=class_name, context=context, queries=queries)
            if cached is not None:
                return cached

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            profile: Dict[str, Any] = {
                "class_name": str(class_name),
                "context_count": int(len(context)),
                "query_count": int(len(queries)),
                "query_chunk_size": int(self.query_chunk_size),
                "batch_size": int(self.batch_size),
                "knn_workers": int(self.knn_jobs),
                "patch_size": int(self.patch_size),
                "cache_hit": False,
            }
            total_start = time.perf_counter()
            patch_k = min(int(self.patch_size), int(len(context)))
            t0 = time.perf_counter()
            tree = cKDTree(context, compact_nodes=True, balanced_tree=True)
            profile["ckdtree_build_seconds"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            context_t = torch.from_numpy(context).to(self.device, dtype=torch.float32, non_blocking=True).contiguous()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            profile["context_h2d_seconds"] = time.perf_counter() - t0

            ranges = [(s, min(s + int(self.query_chunk_size), len(queries))) for s in range(0, len(queries), int(self.query_chunk_size))]
            outputs: List[np.ndarray] = []
            knn_seconds = 0.0
            gpu_seconds = 0.0
            bank_seconds = 0.0
            progress = ProgressTracker(total=len(ranges), desc=f"MSC {class_name}", mode=effective_progress_mode(args), unit="chunk")

            def prepare_indices(start: int, end: int) -> Tuple[int, np.ndarray, float]:
                q0 = time.perf_counter()
                _, idx = tree.query(queries[start:end], k=patch_k, workers=int(self.knn_jobs))
                idx = np.asarray(idx, dtype=np.int64)
                if patch_k == 1:
                    idx = idx.reshape(-1, 1)
                idx = np.ascontiguousarray(idx, dtype=np.int32)
                if patch_k < int(self.patch_size):
                    repeats = int(math.ceil(int(self.patch_size) / max(1, patch_k)))
                    idx = np.tile(idx, (1, repeats))[:, : int(self.patch_size)]
                    idx = np.ascontiguousarray(idx, dtype=np.int32)
                return end, idx, time.perf_counter() - q0

            def consume_indices(end: int, idx: np.ndarray) -> None:
                nonlocal gpu_seconds, bank_seconds
                q0 = time.perf_counter()
                z = self._encode_index_chunk(context_t=context_t, indices_np=idx)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                gpu_seconds += time.perf_counter() - q0
                q0 = time.perf_counter()
                d = self._score_features_numpy(class_name, z)
                bank_seconds += time.perf_counter() - q0
                outputs.append(d)
                progress.update(1, postfix={"queries": end})
                del z, d, idx

            if bool(args.normality_double_buffer) and len(ranges) > 1:
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="msc-ckdtree-prefetch") as executor:
                    first_start, first_end = ranges[0]
                    future: Future = executor.submit(prepare_indices, first_start, first_end)
                    for chunk_index in range(len(ranges)):
                        end, idx, elapsed = future.result()
                        knn_seconds += float(elapsed)
                        next_index = chunk_index + 1
                        if next_index < len(ranges):
                            ns, ne = ranges[next_index]
                            future = executor.submit(prepare_indices, ns, ne)
                        consume_indices(end, idx)
            else:
                for start, end in ranges:
                    prepared_end, idx, elapsed = prepare_indices(start, end)
                    knn_seconds += float(elapsed)
                    consume_indices(prepared_end, idx)

            progress.close()
            result = np.concatenate(outputs, axis=0).astype(np.float32)
            if result.shape != (len(queries),) or not np.isfinite(result).all():
                raise RuntimeError(f"Invalid MSC output: shape={result.shape}")
            profile["ckdtree_query_seconds"] = float(knn_seconds)
            profile["gpu_gather_normalize_encode_seconds"] = float(gpu_seconds)
            profile["numpy_bank_seconds"] = float(bank_seconds)
            profile["total_seconds"] = time.perf_counter() - total_start
            profile["peak_allocated_gb"] = float(torch.cuda.max_memory_allocated(self.device) / 1024**3) if self.device.type == "cuda" else 0.0
            self.last_profile = profile
            print(
                "[MSC_CKDTREE_PROFILE] " + " ".join(
                    f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}"
                    for key, value in profile.items() if key != "class_name"
                ) + f" class={class_name}",
                flush=True,
            )
            self._save_score_cache(class_name=class_name, context=context, queries=queries, scores=result)
            del context_t, outputs, tree
            return result

    return ChunkedContrastiveNormalityScorer(
        ckpt_path=Path(args.normality_checkpoint),
        bank_dir=Path(args.feature_bank_directory),
        threshold_json=Path(args.threshold_json),
        distance_summary_csv=Path(args.distance_summary_csv),
        device=args.normality_device,
        knn_k=int(args.normality_knn_k),
        patch_size=int(args.normality_patch_size),
        batch_size=int(args.normality_batch_size),
        query_chunk_size=int(args.normality_query_chunk_size),
        knn_jobs=int(args.normality_knn_jobs),
    )





# -----------------------------------------------------------------------------
# score-guided replacement backend dispatch and single-GPU rank acceleration
# -----------------------------------------------------------------------------


def _rank_descending_stable(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    values64 = np.asarray(values, dtype=np.float64)
    order = np.argsort(-values64, kind="mergesort")
    rank = np.empty((values64.shape[0],), dtype=np.int64)
    rank[order] = np.arange(values64.shape[0], dtype=np.int64)
    return order, rank


def _gpu_rank_neighbors_and_selected(
    *,
    rank_d: np.ndarray,
    type_all: np.ndarray,
    nearest_anchor_all: np.ndarray,
    anchor_with_quota: np.ndarray,
    selected_anchor: np.ndarray,
    n_anchor: int,
    n_selected: int,
    device: torch.device,
    anchor_chunk_size: int,
    progress_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact reference upper/lower rows and worst selected per active anchor."""
    total_rows = int(rank_d.shape[0])
    non_rows_np = np.arange(n_anchor, total_rows, dtype=np.int64)
    if non_rows_np.size == 0:
        size = int(anchor_with_quota.size)
        return (
            np.full(size, -1, dtype=np.int64),
            np.full(size, -1, dtype=np.int64),
            np.full(size, -1, dtype=np.int64),
            np.full(size, -1, dtype=np.int64),
        )

    stride = int(total_rows + 1)
    with torch.no_grad():
        non_rows = torch.from_numpy(non_rows_np).to(device=device, dtype=torch.int64)
        non_anchor = torch.from_numpy(nearest_anchor_all[non_rows_np]).to(
            device=device, dtype=torch.int64
        )
        non_rank = torch.from_numpy(rank_d[non_rows_np]).to(
            device=device, dtype=torch.int64
        )
        non_keys = non_anchor * stride + non_rank
        sort_index = torch.argsort(non_keys)
        sorted_keys = non_keys[sort_index]
        sorted_rows = non_rows[sort_index]
        sorted_anchor = non_anchor[sort_index]

        active = np.asarray(anchor_with_quota, dtype=np.int64)
        upper_out = np.full(active.shape[0], -1, dtype=np.int64)
        lower_out = np.full(active.shape[0], -1, dtype=np.int64)
        total_chunks = int(math.ceil(max(1, active.size) / int(anchor_chunk_size))) if active.size else 0
        progress = ProgressTracker(
            total=total_chunks,
            desc="score-guided replacement GPU rank-neighbor lookup",
            mode=progress_mode,
            unit="chunk",
        )
        for chunk_id, start in enumerate(range(0, active.size, int(anchor_chunk_size)), start=1):
            end = min(start + int(anchor_chunk_size), active.size)
            active_chunk_np = active[start:end]
            active_chunk = torch.from_numpy(active_chunk_np).to(device=device, dtype=torch.int64)
            active_rank = torch.from_numpy(rank_d[active_chunk_np]).to(
                device=device, dtype=torch.int64
            )
            query_keys = active_chunk * stride + active_rank
            positions = torch.searchsorted(sorted_keys, query_keys)

            upper_pos = positions - 1
            upper_safe = upper_pos.clamp(min=0, max=sorted_keys.numel() - 1)
            upper_valid = (upper_pos >= 0) & (sorted_anchor[upper_safe] == active_chunk)
            upper_rows = torch.where(
                upper_valid,
                sorted_rows[upper_safe],
                torch.full_like(upper_safe, -1),
            )

            lower_safe = positions.clamp(min=0, max=sorted_keys.numel() - 1)
            lower_valid = (positions < sorted_keys.numel()) & (
                sorted_anchor[lower_safe] == active_chunk
            )
            lower_rows = torch.where(
                lower_valid,
                sorted_rows[lower_safe],
                torch.full_like(lower_safe, -1),
            )
            upper_out[start:end] = upper_rows.cpu().numpy()
            lower_out[start:end] = lower_rows.cpu().numpy()
            progress.update(1, postfix={"anchors": end})
            del active_chunk, active_rank, query_keys, positions, upper_pos, upper_safe
            del upper_valid, upper_rows, lower_safe, lower_valid, lower_rows
        progress.close()

        # Exact np.flatnonzero + np.argmax semantics:
        # maximum rank gap, then the smallest selected local index on ties.
        selected_local = torch.arange(n_selected, device=device, dtype=torch.int64)
        selected_anchor_t = torch.from_numpy(np.asarray(selected_anchor, dtype=np.int64)).to(
            device=device, dtype=torch.int64
        )
        selected_rank_t = torch.from_numpy(
            np.asarray(rank_d[n_anchor : n_anchor + n_selected], dtype=np.int64)
        ).to(device=device, dtype=torch.int64)
        anchor_rank_all = torch.from_numpy(np.asarray(rank_d[:n_anchor], dtype=np.int64)).to(
            device=device, dtype=torch.int64
        )
        selected_gap = torch.abs(selected_rank_t - anchor_rank_all[selected_anchor_t])

        if not hasattr(torch.Tensor, "scatter_reduce_"):
            raise RuntimeError(
                "torch_gpu score-guided replacement requires Tensor.scatter_reduce_ (PyTorch >= 1.12)"
            )
        max_gap = torch.full((n_anchor,), -1, device=device, dtype=torch.int64)
        max_gap.scatter_reduce_(
            0, selected_anchor_t, selected_gap, reduce="amax", include_self=True
        )
        sentinel = int(n_selected)
        best_local_candidate = torch.where(
            selected_gap == max_gap[selected_anchor_t],
            selected_local,
            torch.full_like(selected_local, sentinel),
        )
        best_local = torch.full((n_anchor,), sentinel, device=device, dtype=torch.int64)
        best_local.scatter_reduce_(
            0,
            selected_anchor_t,
            best_local_candidate,
            reduce="amin",
            include_self=True,
        )
        best_local = torch.where(best_local == sentinel, torch.full_like(best_local, -1), best_local)
        active_t = torch.from_numpy(active).to(device=device, dtype=torch.int64)
        best_active = best_local[active_t].cpu().numpy().astype(np.int64)
        gap_active = max_gap[active_t].cpu().numpy().astype(np.int64)

    del non_rows, non_anchor, non_rank, non_keys, sort_index, sorted_keys, sorted_rows, sorted_anchor
    del selected_local, selected_anchor_t, selected_rank_t, anchor_rank_all, selected_gap
    del max_gap, best_local_candidate, best_local, active_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return upper_out, lower_out, best_active, gap_active


def _apply_replacement_torch_gpu(
    *,
    candidate_module,
    class_name: str,
    sample_name: str,
    original_points: np.ndarray,
    upsampled_points: np.ndarray,
    selected_geometry_points: np.ndarray,
    candidate_pool: np.ndarray,
    dedup_radius: float,
    normality_scorer: Any,
    min_rank_gap_improve: int,
    max_swap_count_per_sample: int,
    max_candidate_anchor_d_gap: float,
    safe_candidate_anchor_d_gap: float,
    strong_min_rank_gap_improve: int,
    strong_min_rank_gap_ratio: float,
    max_candidate_rank_gap_ratio: float,
    sample_log_records: List[Dict[str, Any]],
    pair_log_records: Any,
    replacement_device: str,
    anchor_chunk_size: int,
    progress_mode: str,
) -> np.ndarray:
    original_points = np.asarray(original_points, dtype=np.float32)
    upsampled_points = np.asarray(upsampled_points, dtype=np.float32)
    selected_geometry_points = np.asarray(selected_geometry_points, dtype=np.float32)
    candidate_pool = np.asarray(candidate_pool, dtype=np.float32)
    n_anchor = int(original_points.shape[0])
    n_selected = int(selected_geometry_points.shape[0])

    base_record: Dict[str, Any] = {
        "class_name": class_name,
        "sample_name": sample_name,
        "num_anchor": n_anchor,
        "num_selected_geometry_points": n_selected,
        "candidate_pool_count": int(candidate_pool.shape[0]),
        "num_unselected_candidate": 0,
        "num_score_rank_points": 0,
        "num_anchor_with_quota": 0,
        "num_anchor_checked": 0,
        "num_anchor_protected_by_selected_neighbor": 0,
        "num_anchor_with_candidate_neighbor": 0,
        "num_candidate_pairs": 0,
        "swap_success_count": 0,
        "rank_gap_improve_best": float("nan"),
        "fallback_reason": "",
        "score_type": "raw_D_msc_descending",
        "min_rank_gap_improve": int(min_rank_gap_improve),
        "max_swap_count_per_sample": int(max_swap_count_per_sample),
        "max_candidate_anchor_d_gap": float(max_candidate_anchor_d_gap),
        "safe_candidate_anchor_d_gap": float(safe_candidate_anchor_d_gap),
        "strong_min_rank_gap_improve": int(strong_min_rank_gap_improve),
        "strong_min_rank_gap_ratio": float(strong_min_rank_gap_ratio),
        "max_candidate_rank_gap_ratio": float(max_candidate_rank_gap_ratio),
        "swap_limit_mode": "nocap_1to1",
        "candidate_better_rule": "candidate_abs_D_gap <= selected_abs_D_gap",
        "num_candidate_pairs_rank_pass": 0,
        "num_candidate_pairs_dgap_rejected": 0,
        "num_candidate_pairs_better_selected_rejected": 0,
        "num_candidate_pairs_accepted_before_collision": 0,
        "num_candidate_pairs_chosen_after_collision": 0,
        "replacement_backend": "torch_gpu",
    }
    if selected_geometry_points.shape[0] == 0:
        base_record["fallback_reason"] = "selected_geometry_empty_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points
    if candidate_pool.shape[0] == 0:
        base_record["fallback_reason"] = "candidate_pool_empty_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    candidate_pool = candidate_module._voxel_deduplicate(
        candidate_pool.astype(np.float32), max(float(dedup_radius), 1e-6)
    )
    unselected_candidate = candidate_module._exclude_by_voxel(
        candidate_pool, selected_geometry_points, max(float(dedup_radius), 1e-6)
    )
    base_record["num_unselected_candidate"] = int(unselected_candidate.shape[0])
    if unselected_candidate.shape[0] == 0:
        base_record["fallback_reason"] = "unselected_candidate_empty_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    _, selected_anchor = candidate_module._nearest_original_info(original_points, selected_geometry_points)
    _, candidate_anchor = candidate_module._nearest_original_info(original_points, unselected_candidate)
    anchor_anchor = np.arange(n_anchor, dtype=np.int64)
    selected_anchor = np.asarray(selected_anchor, dtype=np.int64)
    candidate_anchor = np.asarray(candidate_anchor, dtype=np.int64)
    quota = np.bincount(selected_anchor, minlength=n_anchor).astype(np.int64)
    anchor_with_quota = np.flatnonzero(quota > 0).astype(np.int64)
    base_record["num_anchor_with_quota"] = int(anchor_with_quota.size)
    if anchor_with_quota.size == 0:
        base_record["fallback_reason"] = "no_anchor_quota_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    context_points = np.concatenate([original_points, upsampled_points], axis=0).astype(np.float32)
    query_all_points = np.concatenate(
        [original_points, selected_geometry_points, unselected_candidate], axis=0
    ).astype(np.float32)
    d_all_once = normality_scorer.score_query_points(class_name, context_points, query_all_points)
    anchor_d = d_all_once[:n_anchor]
    selected_d = d_all_once[n_anchor : n_anchor + n_selected]
    candidate_d = d_all_once[n_anchor + n_selected :]
    q_all_once = normality_scorer.d_to_percentile(class_name, d_all_once)
    anchor_q = q_all_once[:n_anchor]
    selected_q = q_all_once[n_anchor : n_anchor + n_selected]
    candidate_q = q_all_once[n_anchor + n_selected :]

    d_all = np.concatenate([anchor_d, selected_d, candidate_d], axis=0).astype(np.float32)
    q_all = np.concatenate([anchor_q, selected_q, candidate_q], axis=0).astype(np.float32)
    type_all = np.concatenate(
        [
            np.zeros((n_anchor,), dtype=np.int64),
            np.ones((n_selected,), dtype=np.int64),
            np.full((unselected_candidate.shape[0],), 2, dtype=np.int64),
        ],
        axis=0,
    )
    local_index_all = np.concatenate(
        [
            np.arange(n_anchor, dtype=np.int64),
            np.arange(n_selected, dtype=np.int64),
            np.arange(unselected_candidate.shape[0], dtype=np.int64),
        ],
        axis=0,
    )
    nearest_anchor_all = np.concatenate(
        [anchor_anchor, selected_anchor, candidate_anchor], axis=0
    ).astype(np.int64)
    order_d, rank_d = _rank_descending_stable(d_all)
    q_for_rank = np.nan_to_num(q_all.astype(np.float64), nan=-1e18)
    _, rank_q = _rank_descending_stable(q_for_rank)

    base_record["num_score_rank_points"] = int(d_all.shape[0])
    base_record["anchor_D_msc_mean"] = float(np.mean(anchor_d)) if anchor_d.size else float("nan")
    base_record["selected_D_msc_mean"] = float(np.mean(selected_d)) if selected_d.size else float("nan")
    base_record["candidate_D_msc_mean"] = float(np.mean(candidate_d)) if candidate_d.size else float("nan")

    device = validate_torch_device(replacement_device, require_cuda=True)
    print(
        f"[V2P_GPU] sample={class_name}/{sample_name} device={device} "
        f"active_anchors={anchor_with_quota.size} rank_points={d_all.size}",
        flush=True,
    )
    cleanup_memory()
    upper_rows, lower_rows, worst_selected_local, worst_selected_gap = (
        _gpu_rank_neighbors_and_selected(
            rank_d=rank_d,
            type_all=type_all,
            nearest_anchor_all=nearest_anchor_all,
            anchor_with_quota=anchor_with_quota,
            selected_anchor=selected_anchor,
            n_anchor=n_anchor,
            n_selected=n_selected,
            device=device,
            anchor_chunk_size=int(anchor_chunk_size),
            progress_mode=progress_mode,
        )
    )

    selected_global_offset = n_anchor
    candidate_pairs: List[Dict[str, Any]] = []
    rank_pass_count = 0
    dgap_reject_count = 0
    better_selected_reject_count = 0
    protected_count = 0
    candidate_neighbor_count = 0
    anchor_checked = 0
    pair_progress = ProgressTracker(
        total=int(anchor_with_quota.size),
        desc="score-guided replacement pair gates/logs",
        mode=progress_mode,
        unit="anchor",
    )

    for active_pos, anchor_id_value in enumerate(anchor_with_quota):
        anchor_id = int(anchor_id_value)
        anchor_checked += 1
        anchor_rank = int(rank_d[anchor_id])
        upper_row_value = int(upper_rows[active_pos])
        lower_row_value = int(lower_rows[active_pos])
        upper_row = None if upper_row_value < 0 else upper_row_value
        lower_row = None if lower_row_value < 0 else lower_row_value
        neighbor_rows = [row for row in (upper_row, lower_row) if row is not None]
        neighbor_types = [int(type_all[row]) for row in neighbor_rows]
        upper_type = "none" if upper_row is None else (
            "selected" if int(type_all[upper_row]) == 1 else "candidate"
        )
        lower_type = "none" if lower_row is None else (
            "selected" if int(type_all[lower_row]) == 1 else "candidate"
        )

        if 1 in neighbor_types:
            protected_count += 1
            pair_log_records.append(
                {
                    "class_name": class_name,
                    "sample_name": sample_name,
                    "anchor_id": anchor_id,
                    "quota": int(quota[anchor_id]),
                    "anchor_rank_D": int(anchor_rank),
                    "anchor_D_msc": float(anchor_d[anchor_id]),
                    "anchor_Q_msc": float(anchor_q[anchor_id]) if not np.isnan(anchor_q[anchor_id]) else float("nan"),
                    "upper_type": upper_type,
                    "lower_type": lower_type,
                    "swap_accepted": False,
                    "reject_reason": "selected_neighbor_found_protect",
                }
            )
            pair_progress.update(1)
            continue

        cand_rows = [row for row in neighbor_rows if int(type_all[row]) == 2]
        if not cand_rows:
            pair_log_records.append(
                {
                    "class_name": class_name,
                    "sample_name": sample_name,
                    "anchor_id": anchor_id,
                    "quota": int(quota[anchor_id]),
                    "anchor_rank_D": int(anchor_rank),
                    "anchor_D_msc": float(anchor_d[anchor_id]),
                    "anchor_Q_msc": float(anchor_q[anchor_id]) if not np.isnan(anchor_q[anchor_id]) else float("nan"),
                    "upper_type": upper_type,
                    "lower_type": lower_type,
                    "swap_accepted": False,
                    "reject_reason": "no_candidate_neighbor",
                }
            )
            pair_progress.update(1)
            continue

        candidate_neighbor_count += 1

        def candidate_tie_key(row_idx: int) -> Tuple[int, float]:
            cand_local = int(local_index_all[row_idx])
            rank_gap = abs(int(rank_d[row_idx]) - anchor_rank)
            dist = float(
                np.linalg.norm(unselected_candidate[cand_local] - original_points[anchor_id])
            )
            return rank_gap, dist

        cand_row = sorted(cand_rows, key=candidate_tie_key)[0]
        cand_local_idx = int(local_index_all[cand_row])
        candidate_rank_gap = abs(int(rank_d[cand_row]) - anchor_rank)
        candidate_dist = float(
            np.linalg.norm(unselected_candidate[cand_local_idx] - original_points[anchor_id])
        )
        selected_out_local_idx = int(worst_selected_local[active_pos])
        if selected_out_local_idx < 0:
            pair_log_records.append(
                {
                    "class_name": class_name,
                    "sample_name": sample_name,
                    "anchor_id": anchor_id,
                    "quota": int(quota[anchor_id]),
                    "anchor_rank_D": int(anchor_rank),
                    "anchor_D_msc": float(anchor_d[anchor_id]),
                    "anchor_Q_msc": float(anchor_q[anchor_id]) if not np.isnan(anchor_q[anchor_id]) else float("nan"),
                    "upper_type": upper_type,
                    "lower_type": lower_type,
                    "candidate_local_index": cand_local_idx,
                    "candidate_rank_D": int(rank_d[cand_row]),
                    "candidate_D_msc": float(candidate_d[cand_local_idx]),
                    "candidate_Q_msc": float(candidate_q[cand_local_idx]) if not np.isnan(candidate_q[cand_local_idx]) else float("nan"),
                    "candidate_rank_gap": int(candidate_rank_gap),
                    "swap_accepted": False,
                    "reject_reason": "quota_positive_but_no_selected_indices",
                }
            )
            pair_progress.update(1)
            continue

        selected_out_row = int(selected_global_offset + selected_out_local_idx)
        selected_rank_gap = int(worst_selected_gap[active_pos])
        rank_gap_improve = int(selected_rank_gap - candidate_rank_gap)
        selected_abs_D_gap = abs(
            float(selected_d[selected_out_local_idx]) - float(anchor_d[anchor_id])
        )
        candidate_abs_D_gap = abs(
            float(candidate_d[cand_local_idx]) - float(anchor_d[anchor_id])
        )
        raw_D_gap_improve = float(selected_abs_D_gap - candidate_abs_D_gap)
        rank_pass = rank_gap_improve >= int(min_rank_gap_improve)
        dgap_safe_pass = candidate_abs_D_gap <= float(safe_candidate_anchor_d_gap)
        dgap_mid_pass = (
            candidate_abs_D_gap > float(safe_candidate_anchor_d_gap)
            and candidate_abs_D_gap <= float(max_candidate_anchor_d_gap)
        )
        strong_rank_abs_pass = rank_gap_improve >= int(strong_min_rank_gap_improve)
        strong_rank_ratio_pass = rank_gap_improve >= float(strong_min_rank_gap_ratio) * max(
            1, int(selected_rank_gap)
        )
        candidate_rank_ratio_pass = candidate_rank_gap <= float(max_candidate_rank_gap_ratio) * max(
            1, int(selected_rank_gap)
        )
        strong_rank_pass = bool(
            strong_rank_abs_pass and strong_rank_ratio_pass and candidate_rank_ratio_pass
        )
        dgap_pass = bool(dgap_safe_pass or (dgap_mid_pass and strong_rank_pass))
        better_selected_pass = bool(candidate_abs_D_gap <= selected_abs_D_gap)
        accepted = bool(rank_pass and dgap_pass and better_selected_pass)
        if not rank_pass:
            reject_reason = "rank_gap_improve_lt_min"
        elif dgap_safe_pass:
            reject_reason = "" if better_selected_pass else "candidate_not_better_than_selected_dgap"
        elif dgap_mid_pass and not strong_rank_pass:
            reject_reason = "middle_dgap_but_rank_not_strong"
        elif not dgap_mid_pass:
            reject_reason = "candidate_anchor_d_gap_too_large"
        elif not better_selected_pass:
            reject_reason = "candidate_not_better_than_selected_dgap"
        else:
            reject_reason = ""

        pair_record = {
            "class_name": class_name,
            "sample_name": sample_name,
            "anchor_id": anchor_id,
            "quota": int(quota[anchor_id]),
            "anchor_rank_D": int(anchor_rank),
            "anchor_rank_Q": int(rank_q[anchor_id]),
            "anchor_D_msc": float(anchor_d[anchor_id]),
            "anchor_Q_msc": float(anchor_q[anchor_id]) if not np.isnan(anchor_q[anchor_id]) else float("nan"),
            "upper_type": upper_type,
            "lower_type": lower_type,
            "selected_out_local_index": selected_out_local_idx,
            "selected_out_rank_D": int(rank_d[selected_out_row]),
            "selected_out_rank_Q": int(rank_q[selected_out_row]),
            "selected_out_D_msc": float(selected_d[selected_out_local_idx]),
            "selected_out_Q_msc": float(selected_q[selected_out_local_idx]) if not np.isnan(selected_q[selected_out_local_idx]) else float("nan"),
            "candidate_in_local_index": cand_local_idx,
            "candidate_in_rank_D": int(rank_d[cand_row]),
            "candidate_in_rank_Q": int(rank_q[cand_row]),
            "candidate_in_D_msc": float(candidate_d[cand_local_idx]),
            "candidate_in_Q_msc": float(candidate_q[cand_local_idx]) if not np.isnan(candidate_q[cand_local_idx]) else float("nan"),
            "selected_abs_D_gap": float(selected_abs_D_gap),
            "candidate_abs_D_gap": float(candidate_abs_D_gap),
            "raw_D_gap_improve": float(raw_D_gap_improve),
            "better_selected_pass": bool(better_selected_pass),
            "better_selected_rule": "candidate_abs_D_gap <= selected_abs_D_gap",
            "max_candidate_anchor_d_gap": float(max_candidate_anchor_d_gap),
            "safe_candidate_anchor_d_gap": float(safe_candidate_anchor_d_gap),
            "strong_min_rank_gap_improve": int(strong_min_rank_gap_improve),
            "strong_min_rank_gap_ratio": float(strong_min_rank_gap_ratio),
            "max_candidate_rank_gap_ratio": float(max_candidate_rank_gap_ratio),
            "rank_pass": bool(rank_pass),
            "dgap_pass": bool(dgap_pass),
            "dgap_safe_pass": bool(dgap_safe_pass),
            "dgap_mid_pass": bool(dgap_mid_pass),
            "strong_rank_abs_pass": bool(strong_rank_abs_pass),
            "strong_rank_ratio_pass": bool(strong_rank_ratio_pass),
            "candidate_rank_ratio_pass": bool(candidate_rank_ratio_pass),
            "strong_rank_pass": bool(strong_rank_pass),
            "selected_rank_gap": int(selected_rank_gap),
            "candidate_rank_gap": int(candidate_rank_gap),
            "rank_gap_improve": int(rank_gap_improve),
            "candidate_dist_to_anchor": float(candidate_dist),
            "swap_accepted": bool(accepted),
            "reject_reason": reject_reason,
        }
        pair_log_records.append(pair_record)
        if rank_pass:
            rank_pass_count += 1
        if rank_pass and not dgap_pass:
            dgap_reject_count += 1
        if rank_pass and dgap_pass and not better_selected_pass:
            better_selected_reject_count += 1
        if accepted:
            candidate_pairs.append(
                {
                    **pair_record,
                    "selected_out_local_index": selected_out_local_idx,
                    "candidate_in_local_index": cand_local_idx,
                }
            )
        pair_progress.update(1)
    pair_progress.close()

    base_record["num_anchor_checked"] = int(anchor_checked)
    base_record["num_anchor_protected_by_selected_neighbor"] = int(protected_count)
    base_record["num_anchor_with_candidate_neighbor"] = int(candidate_neighbor_count)
    base_record["num_candidate_pairs"] = int(len(candidate_pairs))
    base_record["num_candidate_pairs_rank_pass"] = int(rank_pass_count)
    base_record["num_candidate_pairs_dgap_rejected"] = int(dgap_reject_count)
    base_record["num_candidate_pairs_better_selected_rejected"] = int(
        better_selected_reject_count
    )
    base_record["num_candidate_pairs_accepted_before_collision"] = int(
        len(candidate_pairs)
    )
    if not candidate_pairs:
        base_record["fallback_reason"] = "no_valid_swap_pair_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    candidate_pairs = sorted(
        candidate_pairs,
        key=lambda record: (
            -int(record["rank_gap_improve"]),
            -float(record["raw_D_gap_improve"]),
            float(record["candidate_dist_to_anchor"]),
        ),
    )
    adjusted = selected_geometry_points.copy()
    used_selected: set[int] = set()
    used_candidate: set[int] = set()
    swaps = 0
    collision_progress = ProgressTracker(
        total=len(candidate_pairs),
        desc="score-guided replacement collision resolution",
        mode=progress_mode,
        unit="pair",
    )
    for pair in candidate_pairs:
        out_idx = int(pair["selected_out_local_index"])
        in_idx = int(pair["candidate_in_local_index"])
        if out_idx not in used_selected and in_idx not in used_candidate:
            selected_xyz = selected_geometry_points[out_idx].astype(np.float32).tolist()
            candidate_xyz = unselected_candidate[in_idx].astype(np.float32).tolist()
            adjusted[out_idx] = unselected_candidate[in_idx]
            used_selected.add(out_idx)
            used_candidate.add(in_idx)
            swaps += 1
            pair_log_records.append({
                **pair,
                "collision_applied": True,
                "applied_swap_index": int(swaps - 1),
                "selected_out_xyz": selected_xyz,
                "candidate_in_xyz": candidate_xyz,
            })
        collision_progress.update(1, postfix={"swaps": swaps})
    collision_progress.close()

    if adjusted.shape[0] != selected_geometry_points.shape[0]:
        raise RuntimeError("score-guided replacement 1-to-1 adjusted count changed unexpectedly")
    _, adjusted_anchor = candidate_module._nearest_original_info(original_points, adjusted)
    quota_after = np.bincount(adjusted_anchor, minlength=n_anchor).astype(np.int64)
    if not np.array_equal(quota_after, quota):
        raise RuntimeError(
            f"score-guided replacement 1-to-1 quota changed unexpectedly for sample={sample_name}. "
            f"before_diff_after_count={int(np.sum(quota_after != quota))}"
        )
    base_record["swap_success_count"] = int(swaps)
    base_record["num_candidate_pairs_chosen_after_collision"] = int(swaps)
    base_record["rank_gap_improve_best"] = int(candidate_pairs[0]["rank_gap_improve"])
    base_record["fallback_reason"] = (
        "score_guided_one_to_one_replacement"
        if swaps > 0
        else "candidate_pair_chosen_but_swap_not_applied"
    )
    sample_log_records.append(base_record)
    return adjusted.astype(np.float32)


def apply_replacement_backend(
    *,
    geometry_module: Any,
    args: argparse.Namespace,
    progress_mode: str,
    **kwargs: Any,
) -> np.ndarray:
    if str(args.replacement_backend) == "reference_cpu":
        return geometry_module._apply_score_guided_one_to_one_replacement(
            **kwargs
        )
    return _apply_replacement_torch_gpu(
        **kwargs,
        replacement_device=str(args.replacement_device),
        anchor_chunk_size=int(args.replacement_anchor_chunk_size),
        progress_mode=progress_mode,
    )


# -----------------------------------------------------------------------------
# Per-sample processing
# -----------------------------------------------------------------------------


def trace_without_arrays(trace: Mapping[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in trace.items():
        if isinstance(value, np.ndarray):
            if key == "candidate_pool":
                result["candidate_pool_count"] = int(value.shape[0])
            continue
        result[key] = value
    return result


def process_non_upsample_task(
    row: Mapping[str, Any], verify_atol: float
) -> Dict[str, Any]:
    start = time.perf_counter()
    original = read_pcd_points(Path(str(row["input_path"])))
    if len(original) != int(row["original_points"]):
        raise RuntimeError(
            f"Plan/input count mismatch: plan={row['original_points']}, actual={len(original)}"
        )
    paths = output_paths_from_row(row)
    meta = verify_copy_fps_outputs(row, original, paths, verify_atol)
    return {
        "class_name": row["class_name"],
        "sample_name": row["sample_name"],
        "sample_stem": row["sample_stem"],
        "input_path": row["input_path"],
        "processing_mode": row["processing_mode"],
        "original_points": int(row["original_points"]),
        "target_points": int(row["target_points"]),
        "planned_rounds": 0,
        "actual_rounds": 0,
        "total_generated": 0,
        "total_replacements": 0,
        "output_path": str(paths["pcd"]),
        "runtime_seconds": round(time.perf_counter() - start, 6),
        "status": "skipped_verified",
        "resume_from_round": 0,
        "note": f"resolution-alignment {row['processing_mode']} output verified; gpu_id={meta.get('gpu_id')}",
    }


def cleanup_consumer_memory(args: argparse.Namespace) -> None:
    """Release only consumer-process caches; do not disturb Candidate Generator worker GPUs."""
    gc.collect()
    if not torch.cuda.is_available():
        return
    device_texts = {str(args.normality_device), str(args.replacement_device)}
    for text in device_texts:
        device = torch.device(text)
        if device.type != "cuda":
            continue
        index = 0 if device.index is None else int(device.index)
        try:
            with torch.cuda.device(index):
                torch.cuda.empty_cache()
        except Exception:
            pass


def initialize_upsample_task(
    *,
    row: Mapping[str, Any],
    args: argparse.Namespace,
    summary_dir: Path,
    global_fingerprint: str,
) -> Dict[str, Any]:
    """Verify/restore one upsample sample without running Candidate Generator or MSC."""
    init_start = time.perf_counter()
    input_path = Path(str(row["input_path"]))
    original_points = read_pcd_points(input_path)
    if len(original_points) != int(row["original_points"]):
        raise RuntimeError(
            f"Plan/input point-count mismatch: plan={row['original_points']}, "
            f"actual={len(original_points)}"
        )
    input_sig = file_signature(input_path, include_sha256=False)
    paths = output_paths_from_row(row)
    cache_dir = sample_cache_dir(summary_dir, row)
    log_dir = sample_log_dir(summary_dir, row)

    if bool(args.force_regenerate):
        remove_sample_outputs(paths)
        remove_sample_cache(cache_dir)
        remove_sample_logs(log_dir)
    elif all_output_files_exist(paths):
        try:
            meta = verify_final_upsample_output(
                row=row,
                original_points=original_points,
                paths=paths,
                global_fingerprint=global_fingerprint,
                atol=float(args.verify_atol),
            )
        except Exception as exc:
            print(
                f"[WARN] Existing final output failed verification and will be "
                f"regenerated/resumed: {row['class_name']}/{row['sample_name']} | {exc}",
                flush=True,
            )
            remove_sample_outputs(paths)
        else:
            return {
                "record": {
                    "class_name": row["class_name"],
                    "sample_name": row["sample_name"],
                    "sample_stem": row["sample_stem"],
                    "input_path": row["input_path"],
                    "processing_mode": PROCESSING_UPSAMPLE,
                    "original_points": int(row["original_points"]),
                    "target_points": int(row["target_points"]),
                    "planned_rounds": int(row["planned_rounds"]),
                    "actual_rounds": int(meta["actual_rounds"]),
                    "total_generated": int(meta["total_generated"]),
                    "total_replacements": int(meta.get("total_replacements", 0)),
                    "output_path": str(paths["pcd"]),
                    "runtime_seconds": round(time.perf_counter() - init_start, 6),
                    "status": "skipped_verified",
                    "resume_from_round": int(row["planned_rounds"]),
                    "note": "Complete final output verified.",
                }
            }
    elif any_output_file_exists(paths):
        print(
            f"[WARN] Incomplete final outputs will be removed and regenerated/resumed: "
            f"{row['class_name']}/{row['sample_name']}",
            flush=True,
        )
        remove_sample_outputs(paths)

    current_points = np.ascontiguousarray(original_points.copy(), dtype=np.float32)
    current_mask = np.ones(len(original_points), dtype=np.uint8)
    current_round_ids = np.zeros(len(original_points), dtype=np.int16)
    current_source = np.arange(len(original_points), dtype=np.int64)
    resume_from_round = 0
    total_swaps = 0

    if not bool(args.force_regenerate):
        latest = find_latest_valid_round_cache(
            row=row,
            summary_dir=summary_dir,
            original_points=original_points,
            global_fingerprint=global_fingerprint,
            input_signature=input_sig,
            atol=float(args.verify_atol),
        )
        if latest is not None:
            (
                resume_from_round,
                current_points,
                current_mask,
                current_round_ids,
                current_source,
                state_cache,
            ) = latest
            total_swaps = int(state_cache.get("cumulative_replacements", 0))
            print(
                f"[RESUME] {row['class_name']}/{row['sample_name']} "
                f"from completed round {resume_from_round}, points={len(current_points)}",
                flush=True,
            )

    planned_rounds = int(row["planned_rounds"])
    state = {
        "row": dict(row),
        "summary_dir": summary_dir,
        "global_fingerprint": str(global_fingerprint),
        "original_points": original_points,
        "input_signature": input_sig,
        "paths": paths,
        "cache_dir": cache_dir,
        "log_dir": log_dir,
        "current_points": current_points,
        "current_mask": current_mask,
        "current_round_ids": current_round_ids,
        "current_source": current_source,
        "resume_from_round": int(resume_from_round),
        "next_round_id": int(resume_from_round) + 1,
        "planned_rounds": planned_rounds,
        "round_inputs": list(row["round_input_counts_parsed"]),
        "round_targets": list(row["round_targets_parsed"]),
        "round_adds": list(row["round_add_counts_parsed"]),
        "total_swaps": int(total_swaps),
        "round_summaries": [],
        "initialization_seconds": float(time.perf_counter() - init_start),
        "compute_seconds": 0.0,
        "wall_started_at": time.perf_counter(),
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    return {"state": state}



def dynamic_multi_gpu_gradpu_upsample_once(
    *,
    candidate_module,
    points_np: np.ndarray,
    up_rate: int,
    gradpu_root: Path,
    dataset_name: str,
    worker_pool: Mapping[str, Any],
    sample_tag: str,
    chunks_per_gpu: int,
    progress_mode: str,
    prepare_backend: str = "reference",
    prepare_workers: int = 10,
    prepare_chunk_size: int = 1024,
) -> np.ndarray:
    """Dynamically dispatch ordered Grad-PU patch chunks to persistent workers.

    The original Candidate Generator preparation, patch contents, model, update iterations, merge,
    and final FPS are reused unchanged. Only the number of ordered refinement chunks
    and the worker-dispatch policy differ. Results are always restored by chunk_index
    before the original merge/finalize function is called.
    """
    gpu_ids = list(worker_pool["gpu_ids"])
    input_queues = list(worker_pool["input_queues"])
    output_queue = worker_pool["output_queue"]
    if not gpu_ids or not input_queues:
        raise ValueError("At least one persistent Candidate Generator worker is required")
    if len(gpu_ids) != len(input_queues):
        raise RuntimeError("Candidate Generator worker GPU/queue count mismatch")

    worker_count = len(gpu_ids)
    requested_chunks = max(worker_count, worker_count * int(chunks_per_gpu))
    master_device = f"cuda:{int(gpu_ids[0])}"

    t_prepare = time.perf_counter()
    prepare_backend = str(prepare_backend)
    if prepare_backend == "cpu_parallel":
        if not hasattr(candidate_module, "prepare_patch_chunks_for_multi_gpu_cpu_parallel"):
            raise RuntimeError(
                "Selected --candidate_prepare_backend cpu_parallel, but the loaded Candidate Generator module "
                "does not define prepare_patch_chunks_for_multi_gpu_cpu_parallel(). "
                "Use --candidate_module_path generate_g25_allcls_ddp_best_v16_cpuprep.py "
                "or switch --candidate_prepare_backend reference."
            )
        prep = candidate_module.prepare_patch_chunks_for_multi_gpu_cpu_parallel(
            points_np=points_np,
            up_rate=up_rate,
            gradpu_root=gradpu_root,
            dataset_name=dataset_name,
            master_device=master_device,
            num_gpus=requested_chunks,
            prepare_workers=int(prepare_workers),
            prepare_chunk_size=int(prepare_chunk_size),
        )
    elif prepare_backend == "reference":
        prep = candidate_module.prepare_patch_chunks_for_multi_gpu(
            points_np=points_np,
            up_rate=up_rate,
            gradpu_root=gradpu_root,
            dataset_name=dataset_name,
            master_device=master_device,
            # The reference helper only uses this argument as np.array_split count.
            num_gpus=requested_chunks,
        )
    else:
        raise ValueError(f"Unknown Candidate Generator prepare backend: {prepare_backend}")
    prepare_seconds = time.perf_counter() - t_prepare
    print(
        f"[CANDIDATE_PROFILE] sample={sample_tag} stage=prepare backend={prepare_backend} "
        f"seconds={prepare_seconds:.2f} requested_chunks={requested_chunks}",
        flush=True,
    )
    chunks_patches = prep["chunks_patches"]
    chunks_centroid = prep["chunks_centroid"]
    chunks_furthest = prep["chunks_furthest"]
    num_chunks = len(chunks_patches)
    if not (num_chunks == len(chunks_centroid) == len(chunks_furthest)):
        raise RuntimeError("Prepared Candidate Generator patch chunk arrays have inconsistent lengths")
    if num_chunks < 1:
        raise RuntimeError("Candidate Generator preparation produced no patch chunks")

    print(
        f"[CANDIDATE_DYNAMIC] sample={sample_tag} chunks={num_chunks} "
        f"workers={worker_count} chunks_per_gpu={int(chunks_per_gpu)}",
        flush=True,
    )
    t_refine = time.perf_counter()

    def submit(chunk_index: int, worker_rank: int) -> None:
        input_queues[worker_rank].put(
            {
                "chunk_index": int(chunk_index),
                "sample_tag": sample_tag,
                "patches_np": chunks_patches[chunk_index],
                "centroid_np": chunks_centroid[chunk_index],
                "furthest_np": chunks_furthest[chunk_index],
            }
        )

    next_chunk = 0
    in_flight = 0
    for worker_rank in range(min(worker_count, num_chunks)):
        submit(next_chunk, worker_rank)
        next_chunk += 1
        in_flight += 1

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    progress = ProgressTracker(
        total=num_chunks,
        desc="Candidate Generator dynamic refinement",
        mode=progress_mode,
        unit="chunk",
    )
    while in_flight > 0:
        msg = output_queue.get()
        in_flight -= 1
        if msg.get("type") != "chunk_result":
            progress.close()
            raise RuntimeError(f"Unexpected Candidate Generator worker message: {msg}")
        if msg.get("sample_tag") != sample_tag:
            progress.close()
            raise RuntimeError(
                f"Received stale Candidate Generator result: current={sample_tag}, "
                f"got={msg.get('sample_tag')}"
            )
        results.append(msg)
        progress.update(1, postfix={"gpu": msg.get("gpu_id")})
        if not bool(msg.get("ok", False)):
            failures.append(msg)
        elif not failures and next_chunk < num_chunks:
            worker_rank = int(msg["worker_rank"])
            submit(next_chunk, worker_rank)
            next_chunk += 1
            in_flight += 1

    progress.close()
    refine_seconds = time.perf_counter() - t_refine
    print(
        f"[CANDIDATE_PROFILE] sample={sample_tag} stage=gpu_refinement "
        f"seconds={refine_seconds:.2f} chunks={num_chunks}",
        flush=True,
    )
    if failures:
        errors = "\n\n".join(
            f"[chunk {r.get('chunk_index')} | worker_rank {r.get('worker_rank')} "
            f"| gpu {r.get('gpu_id')}]\n{r.get('error', 'unknown error')}"
            for r in failures
        )
        raise RuntimeError(f"Dynamic multi-GPU patch update failed:\n{errors}")
    if next_chunk != num_chunks or len(results) != num_chunks:
        raise RuntimeError(
            f"Dynamic Candidate Generator scheduler incomplete: submitted={next_chunk}, "
            f"received={len(results)}, expected={num_chunks}"
        )

    results.sort(key=lambda item: int(item["chunk_index"]))
    updated_patch_chunks = [item["updated_patch_np"] for item in results]
    t_merge = time.perf_counter()
    merged = candidate_module.merge_updated_chunks_and_finalize(
        updated_patch_chunks=updated_patch_chunks,
        output_pts_num=prep["output_pts_num"],
        input_centroid_np=prep["input_centroid_np"],
        input_furthest_np=prep["input_furthest_np"],
        gradpu_root=gradpu_root,
        master_device=master_device,
    )
    merge_seconds = time.perf_counter() - t_merge
    print(
        f"[CANDIDATE_PROFILE] sample={sample_tag} stage=merge_finalize "
        f"seconds={merge_seconds:.2f} output_points={len(merged)}",
        flush=True,
    )
    return merged

def _produce_candidate_round_compute(
    *,
    state: MutableMapping[str, Any],
    args: argparse.Namespace,
    candidate_module,
    geometry_module,
    worker_pool: Any,
    fps_select: Any,
    prefetched: bool = False,
) -> Dict[str, Any]:
    """Run only full4x Candidate Generator and original dual-pool selection for one round."""
    stage_start = time.perf_counter()
    row = state["row"]
    round_id = int(state["next_round_id"])
    planned_rounds = int(state["planned_rounds"])
    if not 1 <= round_id <= planned_rounds:
        raise RuntimeError(
            f"Invalid next round for {row['class_name']}/{row['sample_name']}: "
            f"{round_id}/{planned_rounds}"
        )
    current_points = np.asarray(state["current_points"], dtype=np.float32)
    expected_input = int(state["round_inputs"][round_id - 1])
    round_target = int(state["round_targets"][round_id - 1])
    new_count = int(state["round_adds"][round_id - 1])
    if len(current_points) != expected_input:
        raise RuntimeError(
            f"Round input mismatch at round {round_id}: "
            f"got={len(current_points)}, expected={expected_input}"
        )
    sample_tag = f"{row['class_name']}/{row['sample_stem']}__round{round_id:02d}"
    prefix = "[PIPELINE_CANDIDATE]" if prefetched else "[ROUND]"
    print(
        f"{prefix} {sample_tag} input={expected_input} "
        f"target={round_target} add={new_count}",
        flush=True,
    )

    generation_start = time.perf_counter()
    full4x_points = candidate_module.single_gpu_gradpu_upsample_gpufirst(
        runtime=worker_pool,
        points_np=current_points,
        up_rate=LOCAL_UP_RATE,
        sample_tag=sample_tag,
        patch_batch_size=int(args.candidate_patch_batch_size),
        fps_block_size=int(args.candidate_fps_block_size),
    )
    generation_seconds = time.perf_counter() - generation_start
    expected_full4x = expected_input * LOCAL_UP_RATE
    if full4x_points.shape != (expected_full4x, 3):
        raise RuntimeError(
            f"Candidate Generator full4x mismatch: got={full4x_points.shape}, "
            f"expected={(expected_full4x, 3)}"
        )
    if not np.isfinite(full4x_points).all():
        raise RuntimeError("Candidate Generator full4x contains NaN/Inf")

    geometry_start = time.perf_counter()
    if hasattr(candidate_module, "set_anchor_tree_context"):
        candidate_module.set_anchor_tree_context(
            current_points,
            workers=int(args.candidate_knn_jobs),
            query_chunk_size=max(1024, int(args.candidate_knn_query_chunk_size)),
        )
    selected_geometry_points, trace = geometry_module._select_refill_v3_dual_pool_with_trace(
        candidate_module=candidate_module,
        original_points=current_points,
        upsampled_points=full4x_points,
        new_count=new_count,
        fps_select=fps_select,
        device=str(worker_pool.device),
        near_alpha=float(args.near_alpha),
        far_alpha=float(args.far_alpha),
        dedup_alpha=float(args.dedup_alpha),
        refill_near_alpha=float(args.refill_near_alpha),
        refill_far_alpha=float(args.refill_far_alpha),
        region_voxel_alpha=float(args.region_voxel_alpha),
        geometry_backend=str(args.geometry_backend),
    )
    selected_geometry_points = np.asarray(selected_geometry_points, dtype=np.float32)
    if selected_geometry_points.shape != (new_count, 3):
        raise RuntimeError(
            f"Candidate Generator selected count mismatch: {selected_geometry_points.shape} vs {(new_count, 3)}"
        )
    candidate_pool = np.asarray(trace["candidate_pool"], dtype=np.float32)
    if candidate_pool.ndim != 2 or candidate_pool.shape[1] != 3:
        raise RuntimeError(f"Bad candidate_pool shape: {candidate_pool.shape}")
    geometry_seconds = time.perf_counter() - geometry_start
    stage_seconds = time.perf_counter() - stage_start
    if prefetched:
        print(
            f"[PIPELINE_READY] {sample_tag} candidate_seconds={stage_seconds:.2f} "
            f"candidate_pool={len(candidate_pool)}",
            flush=True,
        )
    return {
        "round_id": round_id,
        "expected_input": expected_input,
        "round_target": round_target,
        "new_count": new_count,
        "sample_tag": sample_tag,
        "full4x_points": np.ascontiguousarray(full4x_points, dtype=np.float32),
        "selected_geometry_points": selected_geometry_points,
        "trace": trace,
        "candidate_pool": candidate_pool,
        "candidate_seconds": float(stage_seconds),
        "candidate_generation_seconds": float(generation_seconds),
        "geometry_selection_seconds": float(geometry_seconds),
        "candidate_profile": dict(getattr(worker_pool, "last_profile", {}) or {}),
        "prepared_at": time.perf_counter(),
        "prefetched": bool(prefetched),
    }


def produce_candidate_round(
    *,
    state: MutableMapping[str, Any],
    args: argparse.Namespace,
    candidate_module,
    geometry_module,
    worker_pool: Any,
    fps_select: Any,
    prefetched: bool = False,
) -> Dict[str, Any]:
    round_id = int(state["next_round_id"])
    if not bool(args.force_regenerate):
        cached = load_geometry_work_cache(state=state, round_id=round_id)
        if cached is not None:
            if hasattr(candidate_module, "set_anchor_tree_context"):
                candidate_module.set_anchor_tree_context(
                    state["current_points"],
                    workers=int(args.candidate_knn_jobs),
                    query_chunk_size=max(1024, int(args.candidate_knn_query_chunk_size)),
                )
            return cached
    prepared = _produce_candidate_round_compute(
        state=state,
        args=args,
        candidate_module=candidate_module,
        geometry_module=geometry_module,
        worker_pool=worker_pool,
        fps_select=fps_select,
        prefetched=prefetched,
    )
    save_geometry_work_cache(state=state, prepared=prepared)
    return prepared


def consume_prepared_round(
    *,
    state: MutableMapping[str, Any],
    prepared: MutableMapping[str, Any],
    args: argparse.Namespace,
    candidate_module,
    geometry_module,
    normality_scorer: Any,
) -> None:
    """Run MSC/score-guided replacement, provenance, logs and round cache for one prepared round."""
    consume_start = time.perf_counter()
    row = state["row"]
    round_id = int(prepared["round_id"])
    if round_id != int(state["next_round_id"]):
        raise RuntimeError(
            f"Prepared round mismatch: prepared={round_id}, expected={state['next_round_id']}"
        )
    current_points = np.asarray(state["current_points"], dtype=np.float32)
    expected_input = int(prepared["expected_input"])
    round_target = int(prepared["round_target"])
    new_count = int(prepared["new_count"])
    sample_tag = str(prepared["sample_tag"])
    full4x_points = prepared["full4x_points"]
    selected_geometry_points = prepared["selected_geometry_points"]
    trace = prepared["trace"]
    candidate_pool = prepared["candidate_pool"]
    if hasattr(candidate_module, "set_anchor_tree_context"):
        candidate_module.set_anchor_tree_context(
            current_points,
            workers=int(args.candidate_knn_jobs),
            query_chunk_size=max(1024, int(args.candidate_knn_query_chunk_size)),
        )
    work_paths = round_work_paths(round_work_dir(Path(state["summary_dir"]), row, round_id))
    if hasattr(normality_scorer, "configure_score_cache"):
        normality_scorer.configure_score_cache(
            scores_path=work_paths["msc"],
            state_path=work_paths["msc_state"],
            metadata={
                "build_fingerprint": str(state["global_fingerprint"]),
                "input_signature": dict(state["input_signature"]),
                "round_id": int(round_id),
                "class_name": str(row["class_name"]),
            },
        )
    if bool(prepared.get("prefetched", False)):
        wait_seconds = max(0.0, consume_start - float(prepared["prepared_at"]))
        print(
            f"[PIPELINE_CONSUME] {sample_tag} ready_wait={wait_seconds:.2f}s",
            flush=True,
        )

    inject_fields = {
        "round_id": int(round_id),
        "round_input_points": int(expected_input),
        "round_target_points": int(round_target),
        "round_add_points": int(new_count),
    }
    log_dir = state["log_dir"]
    pair_jsonl = log_dir / f"round_{round_id:02d}_accepted_swaps.jsonl"
    pair_csv = log_dir / f"round_{round_id:02d}_accepted_swaps.csv"
    pair_sink = JsonlRecordSink(pair_jsonl, inject_fields)
    selection_records: List[Dict[str, Any]] = []
    try:
        adjusted = apply_replacement_backend(
            geometry_module=geometry_module,
            args=args,
            progress_mode=effective_progress_mode(args),
            candidate_module=candidate_module,
            class_name=str(row["class_name"]),
            sample_name=str(row["sample_name"]),
            original_points=current_points,
            upsampled_points=full4x_points,
            selected_geometry_points=selected_geometry_points,
            candidate_pool=candidate_pool,
            dedup_radius=float(trace["dedup_radius"]),
            normality_scorer=normality_scorer,
            min_rank_gap_improve=int(args.min_rank_gap_improve),
            max_swap_count_per_sample=int(args.max_swap_count_per_sample),
            max_candidate_anchor_d_gap=float(args.max_candidate_anchor_d_gap),
            safe_candidate_anchor_d_gap=float(args.safe_candidate_anchor_d_gap),
            strong_min_rank_gap_improve=int(args.strong_min_rank_gap_improve),
            strong_min_rank_gap_ratio=float(args.strong_min_rank_gap_ratio),
            max_candidate_rank_gap_ratio=float(args.max_candidate_rank_gap_ratio),
            sample_log_records=selection_records,
            pair_log_records=pair_sink,
        )
        adjusted = np.asarray(adjusted, dtype=np.float32)
        if adjusted.shape != (new_count, 3):
            raise RuntimeError(
                f"score-guided replacement adjusted count mismatch: {adjusted.shape} vs {(new_count, 3)}"
            )
        if not np.isfinite(adjusted).all():
            raise RuntimeError("score-guided replacement adjusted points contain NaN/Inf")
        if len(selection_records) != 1:
            raise RuntimeError(
                f"Expected one score-guided replacement selection record, got {len(selection_records)}"
            )

        state["current_points"] = np.concatenate(
            [current_points, adjusted], axis=0
        ).astype(np.float32)
        state["current_mask"] = np.concatenate(
            [state["current_mask"], np.zeros(new_count, dtype=np.uint8)]
        )
        state["current_round_ids"] = np.concatenate(
            [
                state["current_round_ids"],
                np.full(new_count, round_id, dtype=np.int16),
            ]
        )
        state["current_source"] = np.concatenate(
            [state["current_source"], np.full(new_count, -1, dtype=np.int64)]
        )
        verify_upsample_arrays(
            row=row,
            original_points=state["original_points"],
            output_points=state["current_points"],
            mask=state["current_mask"],
            round_ids=state["current_round_ids"],
            source=state["current_source"],
            completed_rounds=round_id,
            atol=float(args.verify_atol),
        )
        pair_sink.commit()
    except Exception:
        pair_sink.abort()
        raise

    pair_count = jsonl_to_csv(pair_jsonl, pair_csv)
    selection_record = {**inject_fields, **selection_records[0]}
    selection_record["accepted_swap_record_count"] = int(pair_count)
    selection_record["g25_trace"] = trace_without_arrays(trace)
    swap_count = int(selection_record.get("swap_success_count", 0) or 0)
    state["total_swaps"] = int(state["total_swaps"]) + swap_count

    consumer_seconds = time.perf_counter() - consume_start
    round_compute_seconds = float(prepared["candidate_seconds"]) + consumer_seconds
    round_wall_seconds = time.perf_counter() - (
        float(prepared["prepared_at"]) - float(prepared["candidate_seconds"])
    )
    state["compute_seconds"] = float(state["compute_seconds"]) + round_compute_seconds
    round_summary = {
        "class_name": str(row["class_name"]),
        "sample_name": str(row["sample_name"]),
        "sample_stem": str(row["sample_stem"]),
        "input_path": str(row["input_path"]),
        "round_id": int(round_id),
        "round_input_points": int(expected_input),
        "round_target_points": int(round_target),
        "round_add_points": int(new_count),
        "full4x_points": int(len(full4x_points)),
        "selected_geometry_point_count": int(len(selected_geometry_points)),
        "replacement_output_point_count": int(len(adjusted)),
        "candidate_pool_count": int(len(candidate_pool)),
        "swap_success_count": int(swap_count),
        "cumulative_replacements": int(state["total_swaps"]),
        "accepted_swap_record_count": int(pair_count),
        "candidate_seconds": round(float(prepared["candidate_seconds"]), 6),
        "candidate_generation_seconds": round(float(prepared.get("candidate_generation_seconds", 0.0)), 6),
        "geometry_selection_seconds": round(float(prepared.get("geometry_selection_seconds", 0.0)), 6),
        "candidate_profile": prepared.get("candidate_profile", {}),
        "msc_profile": dict(getattr(normality_scorer, "last_profile", {}) or {}),
        "consumer_seconds": round(consumer_seconds, 6),
        "runtime_seconds": round(round_compute_seconds, 6),
        "pipeline_wall_seconds": round(round_wall_seconds, 6),
        "prefetched": bool(prepared.get("prefetched", False)),
        "geometry_stage_cache_hit": bool(prepared.get("loaded_from_stage_cache", False)),
        "status": "success",
        "build_fingerprint": state["global_fingerprint"],
    }
    state["round_summaries"].append(round_summary)
    atomic_write_json(
        log_dir / f"round_{round_id:02d}_selection.json",
        [selection_record],
    )
    atomic_write_csv(
        log_dir / f"round_{round_id:02d}_selection.csv",
        pd.DataFrame([selection_record]),
    )
    atomic_write_json(
        log_dir / f"round_{round_id:02d}_summary.json",
        round_summary,
    )
    atomic_write_csv(
        log_dir / f"round_{round_id:02d}_summary.csv",
        pd.DataFrame([round_summary]),
    )

    cache_state = {
        "status": "complete",
        "algorithm_version": ALGORITHM_VERSION,
        "build_fingerprint": state["global_fingerprint"],
        "summary_dir": str(state["summary_dir"]),
        "class_name": str(row["class_name"]),
        "sample_name": str(row["sample_name"]),
        "input_path": str(row["input_path"]),
        "input_signature": state["input_signature"],
        "round_id": int(round_id),
        "points_count": int(len(state["current_points"])),
        "cumulative_replacements": int(state["total_swaps"]),
        "round_summary_path": str(log_dir / f"round_{round_id:02d}_summary.json"),
        "selection_log_path": str(log_dir / f"round_{round_id:02d}_selection.json"),
        "accepted_swap_jsonl_path": str(pair_jsonl),
        "accepted_swap_csv_path": str(pair_csv),
    }
    claim_guard = state.get("claim_guard")
    if callable(claim_guard):
        claim_guard()
    save_round_cache(
        row=row,
        round_id=round_id,
        points=state["current_points"],
        mask=state["current_mask"],
        round_ids=state["current_round_ids"],
        source=state["current_source"],
        state=cache_state,
    )
    state["next_round_id"] = round_id + 1
    remove_round_work_cache(Path(state["summary_dir"]), row, round_id)
    if hasattr(normality_scorer, "clear_score_cache"):
        normality_scorer.clear_score_cache()
    if hasattr(candidate_module, "clear_anchor_tree_context"):
        candidate_module.clear_anchor_tree_context()
    print(
        f"[ROUND_DONE] {sample_tag} points={len(state['current_points'])} "
        f"swaps={swap_count} compute={round_compute_seconds:.2f}s "
        f"prefetched={bool(prepared.get('prefetched', False))}",
        flush=True,
    )
    del adjusted
    prepared.clear()
    cleanup_consumer_memory(args)


def finalize_upsample_task(
    *,
    state: MutableMapping[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    row = state["row"]
    current_points = state["current_points"]
    if len(current_points) != int(row["target_points"]):
        raise RuntimeError(
            f"Final target mismatch: got={len(current_points)}, target={row['target_points']}"
        )
    planned_rounds = int(state["planned_rounds"])
    total_generated = int(row["target_points"]) - int(row["original_points"])
    compute_runtime = float(state["initialization_seconds"]) + float(state["compute_seconds"])
    pipeline_wall = time.perf_counter() - float(state["wall_started_at"])
    meta = {
        "status": "success",
        "algorithm_version": ALGORITHM_VERSION,
        "build_fingerprint": state["global_fingerprint"],
        "class_name": str(row["class_name"]),
        "sample_name": str(row["sample_name"]),
        "sample_stem": str(row["sample_stem"]),
        "input_path": str(row["input_path"]),
        "output_path": str(state["paths"]["pcd"]),
        "processing_mode": PROCESSING_UPSAMPLE,
        "original_points": int(row["original_points"]),
        "target_points": int(row["target_points"]),
        "output_points": int(len(current_points)),
        "planned_rounds": planned_rounds,
        "actual_rounds": planned_rounds,
        "resume_from_round": int(state["resume_from_round"]),
        "round_input_counts": state["round_inputs"],
        "round_targets": state["round_targets"],
        "round_add_counts": state["round_adds"],
        "total_generated": total_generated,
        "total_replacements": int(state["total_swaps"]),
        "mask_one_count": int(state["current_mask"].sum()),
        "mask_zero_count": int(np.sum(state["current_mask"] == 0)),
        "round_counts": {
            str(round_id): int(np.sum(state["current_round_ids"] == round_id))
            for round_id in range(planned_rounds + 1)
        },
        "source_original_count": int(np.sum(state["current_source"] >= 0)),
        "source_generated_count": int(np.sum(state["current_source"] == -1)),
        "candidate_checkpoint": str(Path(args.candidate_checkpoint).resolve()),
        "normality_checkpoint": str(Path(args.normality_checkpoint).resolve()),
        "feature_bank_directory": str(Path(args.feature_bank_directory).resolve()),
        "threshold_json": str(Path(args.threshold_json).resolve()),
        "distance_summary_csv": str(Path(args.distance_summary_csv).resolve()),
        "normality_knn_k": int(args.normality_knn_k),
        "normality_patch_size": int(args.normality_patch_size),
        "normality_query_chunk_size": int(args.normality_query_chunk_size),
        "normality_batch_size": int(args.normality_batch_size),
        "g25_gpus": parse_gpu_ids(args.gpus),
        "normality_device": str(args.normality_device),
        "replacement_backend": str(args.replacement_backend),
        "replacement_device": str(args.replacement_device),
        "replacement_anchor_chunk_size": int(args.replacement_anchor_chunk_size),
        "pipeline_enabled": bool(args.pipeline),
        "runtime_seconds": round(compute_runtime, 6),
        "pipeline_wall_seconds": round(pipeline_wall, 6),
    }
    claim_guard = state.get("claim_guard")
    if callable(claim_guard):
        claim_guard()
    commit_upsample_outputs(
        row=row,
        original_points=state["original_points"],
        output_points=current_points,
        mask=state["current_mask"],
        round_ids=state["current_round_ids"],
        source=state["current_source"],
        meta=meta,
        global_fingerprint=state["global_fingerprint"],
        atol=float(args.verify_atol),
    )
    if not bool(args.keep_round_cache):
        remove_sample_cache(state["cache_dir"])
    return {
        "class_name": row["class_name"],
        "sample_name": row["sample_name"],
        "sample_stem": row["sample_stem"],
        "input_path": row["input_path"],
        "processing_mode": PROCESSING_UPSAMPLE,
        "original_points": int(row["original_points"]),
        "target_points": int(row["target_points"]),
        "planned_rounds": planned_rounds,
        "actual_rounds": planned_rounds,
        "total_generated": total_generated,
        "total_replacements": int(state["total_swaps"]),
        "output_path": str(state["paths"]["pcd"]),
        "runtime_seconds": round(compute_runtime, 6),
        "pipeline_wall_seconds": round(pipeline_wall, 6),
        "status": "success",
        "resume_from_round": int(state["resume_from_round"]),
        "note": f"Candidate Generator + {args.replacement_backend} score-guided replacement completed.",
    }


def process_upsample_task(
    *,
    row: Mapping[str, Any],
    args: argparse.Namespace,
    summary_dir: Path,
    global_fingerprint: str,
    candidate_module,
    geometry_module,
    worker_pool: Any,
    fps_select: Any,
    normality_scorer: Any,
) -> Dict[str, Any]:
    """Strictly sequential fallback using the same staged implementation."""
    initialized = initialize_upsample_task(
        row=row,
        args=args,
        summary_dir=summary_dir,
        global_fingerprint=global_fingerprint,
    )
    if "record" in initialized:
        return initialized["record"]
    state = initialized["state"]
    while int(state["next_round_id"]) <= int(state["planned_rounds"]):
        prepared = produce_candidate_round(
            state=state,
            args=args,
            candidate_module=candidate_module,
            geometry_module=geometry_module,
            worker_pool=worker_pool,
            fps_select=fps_select,
            prefetched=False,
        )
        consume_prepared_round(
            state=state,
            prepared=prepared,
            args=args,
            candidate_module=candidate_module,
            geometry_module=geometry_module,
            normality_scorer=normality_scorer,
        )
    return finalize_upsample_task(state=state, args=args)

# -----------------------------------------------------------------------------
# Summary upsert / main
# -----------------------------------------------------------------------------


def upsert_generate_summary(path: Path, new_records: List[Dict[str, Any]]) -> pd.DataFrame:
    if path.is_file():
        existing = pd.read_csv(path, encoding="utf-8-sig")
    else:
        existing = pd.DataFrame()
    new_df = pd.DataFrame(new_records)
    if existing.empty:
        merged = new_df
    elif new_df.empty:
        merged = existing
    else:
        keys = ["class_name", "input_path"]
        selected_keys = set(
            zip(new_df["class_name"].astype(str), new_df["input_path"].astype(str))
        )
        keep_mask = [
            (str(class_name), str(input_path)) not in selected_keys
            for class_name, input_path in zip(
                existing["class_name"], existing["input_path"]
            )
        ]
        merged = pd.concat([existing.loc[keep_mask], new_df], ignore_index=True)
    if not merged.empty:
        class_order = {
            name: index
            for index, name in enumerate(
                dict.fromkeys(merged["class_name"].astype(str))
            )
        }
        merged["_class_order"] = merged["class_name"].map(class_order)
        merged = merged.sort_values(
            ["_class_order", "input_path"], kind="stable"
        ).drop(columns=["_class_order"])
    atomic_write_csv(path, merged)
    atomic_write_json(
        path.with_suffix(".json"),
        merged.to_dict("records"),
    )
    return merged


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(int(args.seed))
    validate_identity_cuda_visibility()
    if str(args.replacement_backend) == "torch_gpu":
        validate_torch_device(args.replacement_device, require_cuda=True)

    plan_csv = Path(args.plan_csv).expanduser().resolve()
    summary_dir = Path(args.summary_dir).expanduser().resolve()
    gradpu_root = Path(args.gradpu_root).expanduser().resolve()
    candidate_module_path = Path(args.candidate_module_path).expanduser().resolve()
    geometry_module_path = Path(args.geometry_module_path).expanduser().resolve()
    candidate_checkpoint = Path(args.candidate_checkpoint).expanduser().resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)

    if not gradpu_root.is_dir():
        raise FileNotFoundError(f"Grad-PU root not found: {gradpu_root}")
    if not candidate_checkpoint.is_file():
        raise FileNotFoundError(
            f"Candidate Generator checkpoint not found: {candidate_checkpoint}"
        )

    rows = load_plan(
        plan_csv=plan_csv,
        classes_raw=args.classes,
        debug_max_samples=int(args.debug_max_samples),
    )
    gpu_ids = parse_gpu_ids(args.gpus)
    if bool(args.pipeline):
        consumer_cuda_ids = set()
        for device_text in (str(args.normality_device), str(args.replacement_device)):
            device = torch.device(device_text)
            if device.type == "cuda":
                consumer_cuda_ids.add(0 if device.index is None else int(device.index))
        overlap = sorted(set(gpu_ids).intersection(consumer_cuda_ids))
        if overlap:
            raise RuntimeError(
                "Cross-sample pipeline requires disjoint Candidate Generator and MSC/score-guided replacement GPUs; "
                f"overlap={overlap}. Example: --gpus 0,1,2,3 with "
                "--normality_device cuda:4 --replacement_device cuda:4."
            )
    normality_resource_info = validate_normality_resources(
        b2_ckpt=Path(args.normality_checkpoint).expanduser().resolve(),
        bank_dir=Path(args.feature_bank_directory).expanduser().resolve(),
        threshold_json=Path(args.threshold_json).expanduser().resolve(),
        distance_summary_csv=Path(args.distance_summary_csv).expanduser().resolve(),
        expected_classes=list(
            dict.fromkeys(str(row["class_name"]) for row in rows)
        ),
    )
    global_fingerprint, build_contract = build_global_fingerprint(
        args=args,
        plan_csv=plan_csv,
        candidate_module_path=candidate_module_path,
        geometry_module_path=geometry_module_path,
        candidate_checkpoint=candidate_checkpoint,
        normality_resource_info=normality_resource_info,
    )
    atomic_write_json(summary_dir / "generation_config.json", {
        "args": vars(args),
        "build_fingerprint": global_fingerprint,
        "build_contract": build_contract,
        "selected_row_count": len(rows),
        "selected_mode_counts": pd.Series(
            [row["processing_mode"] for row in rows]
        ).value_counts().to_dict(),
    })

    print("[INFO] PC2-AD resolution alignment", flush=True)
    print(f"[INFO] plan_csv      = {plan_csv}", flush=True)
    print(f"[INFO] summary_dir   = {summary_dir}", flush=True)
    print(f"[INFO] selected rows = {len(rows)}", flush=True)
    print(
        f"[INFO] mode counts   = "
        f"{pd.Series([row['processing_mode'] for row in rows]).value_counts().to_dict()}",
        flush=True,
    )
    print(f"[INFO] candidate_module module    = {candidate_module_path}", flush=True)
    print(f"[INFO] geometry_module module    = {geometry_module_path}", flush=True)
    print(f"[INFO] candidate_module ckpt      = {candidate_checkpoint}", flush=True)
    print(f"[INFO] candidate_module GPUs      = {gpu_ids}", flush=True)
    print(
        f"[INFO] candidate_module scheduler = {args.candidate_scheduler} "
        f"| chunks_per_gpu={int(args.candidate_chunks_per_gpu)}",
        flush=True,
    )
    print(
        f"[INFO] candidate_module formal      = direct single-process | "
        f"block={int(args.candidate_fps_block_size)} batch_blocks={int(args.candidate_fps_batch_blocks)} "
        f"patch_batch={int(args.candidate_patch_batch_size)} knn_jobs={int(args.candidate_knn_jobs)}",
        flush=True,
    )
    print(f"[INFO] geometry      = {args.geometry_backend} | schema=22", flush=True)
    print(f"[INFO] normality device     = {args.normality_device}", flush=True)
    print(
        f"[INFO] normality chunk/batch= {args.normality_query_chunk_size}/{args.normality_batch_size}",
        flush=True,
    )
    print(
        f"[INFO] MSC buffering = "
        f"{'double' if bool(args.normality_double_buffer) else 'sequential'}",
        flush=True,
    )
    print(
        f"[INFO] geometry_module backend   = {args.replacement_backend} | device={args.replacement_device} "
        f"| anchor_chunk={args.replacement_anchor_chunk_size}",
        flush=True,
    )
    print(f"[INFO] progress mode = {effective_progress_mode(args)}", flush=True)
    print(
        f"[INFO] pipeline      = {bool(args.pipeline)} "
        f"(final-round consumer overlaps next-sample Candidate Generator)",
        flush=True,
    )
    print(f"[INFO] fingerprint   = {global_fingerprint}", flush=True)
    print(
        "[INFO] default existing behavior: complete+verified -> skipped_verified",
        flush=True,
    )

    # Import exact existing modules. Generation resources remain lazy so a run
    # containing only verified outputs does not allocate CUDA models.
    candidate_module = import_expected_module(candidate_module_path)
    geometry_module = import_expected_module(geometry_module_path)

    worker_pool = None
    fps_select = None
    normality_scorer = None
    records: List[Dict[str, Any]] = []

    def ensure_generation_resources() -> Tuple[Any, Any, Any]:
        nonlocal worker_pool, fps_select, normality_scorer
        if normality_scorer is None:
            normality_scorer = build_chunked_normality_scorer(geometry_module, args)
        if worker_pool is None:
            if len(gpu_ids) != 1:
                raise RuntimeError(
                    f"formal one-process runtime expects exactly one visible GPU per process, got {gpu_ids}"
                )
            worker_pool = candidate_module.create_gpufirst_runtime(
                gradpu_root=gradpu_root,
                ckpt_path=candidate_checkpoint,
                dataset_name=args.gradpu_dataset,
                device=f"cuda:{int(gpu_ids[0])}",
                fps_block_size=int(args.candidate_fps_block_size),
                fps_batch_blocks=int(args.candidate_fps_batch_blocks),
                patch_batch_size=int(args.candidate_patch_batch_size),
                knn_jobs=int(args.candidate_knn_jobs),
                knn_query_chunk_size=int(args.candidate_knn_query_chunk_size),
                morton_bits=int(args.candidate_morton_bits),
            )
            fps_select = worker_pool.fps_select_numpy
        return worker_pool, fps_select, normality_scorer

    sample_progress = ProgressTracker(
        total=len(rows),
        desc="generation samples",
        mode=effective_progress_mode(args),
        unit="sample",
    )
    pipeline_executor: Optional[ThreadPoolExecutor] = None
    prefetch_slot: Optional[Dict[str, Any]] = None
    if bool(args.pipeline):
        pipeline_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="generation-candidate-prefetch"
        )

    try:
        index = 0
        while index < len(rows):
            row = rows[index]
            print(
                f"[SAMPLE] [{index + 1}/{len(rows)}] "
                f"{row['class_name']}/{row['sample_name']} "
                f"mode={row['processing_mode']} "
                f"{row['original_points']}->{row['target_points']}",
                flush=True,
            )
            try:
                if row["processing_mode"] in {PROCESSING_COPY, PROCESSING_FPS}:
                    record = process_non_upsample_task(
                        row=row, verify_atol=float(args.verify_atol)
                    )
                elif not bool(args.pipeline):
                    active_worker_pool, active_fps, active_scorer = (
                        ensure_generation_resources()
                    )
                    record = process_upsample_task(
                        row=row,
                        args=args,
                        summary_dir=summary_dir,
                        global_fingerprint=global_fingerprint,
                        candidate_module=candidate_module,
                        geometry_module=geometry_module,
                        worker_pool=active_worker_pool,
                        fps_select=active_fps,
                        normality_scorer=active_scorer,
                    )
                else:
                    active_worker_pool, active_fps, active_scorer = (
                        ensure_generation_resources()
                    )
                    initial_prepared = None
                    if prefetch_slot is not None and int(prefetch_slot["index"]) == index:
                        current_slot = prefetch_slot
                        prefetch_slot = None
                        initialized = current_slot["initialized"]
                        future = current_slot.get("future")
                        if future is not None:
                            if not future.done():
                                print(
                                    f"[PIPELINE_WAIT] {row['class_name']}/{row['sample_name']} "
                                    "waiting for prefetched Candidate Generator stage",
                                    flush=True,
                                )
                            initial_prepared = future.result()
                    else:
                        if prefetch_slot is not None:
                            raise RuntimeError(
                                f"Pipeline slot index mismatch: slot={prefetch_slot['index']}, "
                                f"current={index}"
                            )
                        initialized = initialize_upsample_task(
                            row=row,
                            args=args,
                            summary_dir=summary_dir,
                            global_fingerprint=global_fingerprint,
                        )

                    if "record" in initialized:
                        record = initialized["record"]
                    else:
                        state = initialized["state"]

                        def launch_next_prefetch() -> None:
                            nonlocal prefetch_slot
                            if pipeline_executor is None or prefetch_slot is not None:
                                return
                            next_index = index + 1
                            if next_index >= len(rows):
                                return
                            next_row = rows[next_index]
                            if next_row["processing_mode"] != PROCESSING_UPSAMPLE:
                                return
                            print(
                                f"[PIPELINE_PREFETCH] initialize next sample "
                                f"{next_row['class_name']}/{next_row['sample_name']}",
                                flush=True,
                            )
                            next_initialized = initialize_upsample_task(
                                row=next_row,
                                args=args,
                                summary_dir=summary_dir,
                                global_fingerprint=global_fingerprint,
                            )
                            slot: Dict[str, Any] = {
                                "index": next_index,
                                "initialized": next_initialized,
                                "future": None,
                            }
                            if "state" in next_initialized:
                                next_state = next_initialized["state"]
                                if int(next_state["next_round_id"]) <= int(
                                    next_state["planned_rounds"]
                                ):
                                    slot["future"] = pipeline_executor.submit(
                                        produce_candidate_round,
                                        state=next_state,
                                        args=args,
                                        candidate_module=candidate_module,
                                        geometry_module=geometry_module,
                                        worker_pool=active_worker_pool,
                                        fps_select=active_fps,
                                        prefetched=True,
                                    )
                            prefetch_slot = slot

                        # A fully cached sample has no pending round on which to launch
                        # the overlap, so start the next prefetch before final commit.
                        if int(state["next_round_id"]) > int(state["planned_rounds"]):
                            launch_next_prefetch()

                        while int(state["next_round_id"]) <= int(state["planned_rounds"]):
                            if initial_prepared is not None:
                                prepared = initial_prepared
                                initial_prepared = None
                            else:
                                prepared = produce_candidate_round(
                                    state=state,
                                    args=args,
                                    candidate_module=candidate_module,
                                    geometry_module=geometry_module,
                                    worker_pool=active_worker_pool,
                                    fps_select=active_fps,
                                    prefetched=False,
                                )
                            # Preserve exact Candidate Generator call order: only after this sample's
                            # final Candidate Generator round is complete may the next sample start.
                            if int(prepared["round_id"]) == int(state["planned_rounds"]):
                                launch_next_prefetch()
                            consume_prepared_round(
                                state=state,
                                prepared=prepared,
                                args=args,
                                candidate_module=candidate_module,
                                geometry_module=geometry_module,
                                normality_scorer=active_scorer,
                            )
                        record = finalize_upsample_task(state=state, args=args)

                print(
                    f"[SAMPLE_DONE] {row['class_name']}/{row['sample_name']} "
                    f"status={record['status']}",
                    flush=True,
                )
            except Exception as exc:
                record = {
                    "class_name": row["class_name"],
                    "sample_name": row["sample_name"],
                    "sample_stem": row["sample_stem"],
                    "input_path": row["input_path"],
                    "processing_mode": row["processing_mode"],
                    "original_points": int(row["original_points"]),
                    "target_points": int(row["target_points"]),
                    "planned_rounds": int(row["planned_rounds"]),
                    "actual_rounds": None,
                    "total_generated": None,
                    "total_replacements": None,
                    "output_path": str(row["output_pcd_absolute_path"]),
                    "runtime_seconds": None,
                    "pipeline_wall_seconds": None,
                    "status": "failed",
                    "resume_from_round": None,
                    "note": f"{exc}\n{traceback.format_exc()}",
                }
                print(
                    f"[ERROR] {row['class_name']}/{row['sample_name']}: {exc}",
                    flush=True,
                )
                if bool(args.fail_fast):
                    records.append(record)
                    sample_progress.update(1, postfix={"status": record["status"]})
                    break
            records.append(record)
            sample_progress.update(1, postfix={"status": record["status"]})
            if bool(args.pipeline):
                cleanup_consumer_memory(args)
            else:
                cleanup_memory()
            index += 1
    finally:
        sample_progress.close()
        if pipeline_executor is not None:
            if prefetch_slot is not None and prefetch_slot.get("future") is not None:
                future = prefetch_slot["future"]
                if not future.done():
                    print(
                        "[PIPELINE_SHUTDOWN] waiting for active Candidate Generator prefetch to finish",
                        flush=True,
                    )
            pipeline_executor.shutdown(wait=True)
        if worker_pool is not None:
            candidate_module.stop_gpufirst_runtime(worker_pool)

    merged_summary = upsert_generate_summary(
        summary_dir / "generate_summary.csv", records
    )
    rebuild_small_global_logs(summary_dir)
    pair_csv_path = summary_dir / "accepted_replacements.csv"
    pair_record_count = -1
    if bool(args.rebuild_global_pair_csv):
        pair_csv_path, pair_record_count = rebuild_global_pair_csv(
            summary_dir, progress_mode=effective_progress_mode(args)
        )

    status_counts = pd.Series([record["status"] for record in records]).value_counts().to_dict()
    run_summary = {
        "status": "success" if status_counts.get("failed", 0) == 0 else "failed",
        "selected_rows": len(rows),
        "run_status_counts": status_counts,
        "all_summary_rows": int(len(merged_summary)),
        "build_fingerprint": global_fingerprint,
        "generate_summary_csv": str(summary_dir / "generate_summary.csv"),
        "round_summary_csv": str(summary_dir / "round_summary.csv"),
        "replacement_selection_records_csv": str(
            summary_dir / "replacement_selection_records.csv"
        ),
        "accepted_replacements_csv": str(pair_csv_path),
        "accepted_replacement_count": int(pair_record_count),
    }
    atomic_write_json(summary_dir / "generation_summary.json", run_summary)

    print(f"[INFO] Run status counts: {status_counts}", flush=True)
    print(
        f"[INFO] Generate summary: {summary_dir / 'generate_summary.csv'}",
        flush=True,
    )
    print(
        f"[INFO] Round summary: {summary_dir / 'round_summary.csv'}",
        flush=True,
    )
    print(
        f"[INFO] score-guided replacement selection records: "
        f"{summary_dir / 'replacement_selection_records.csv'}",
        flush=True,
    )
    if bool(args.rebuild_global_pair_csv):
        print(
            f"[INFO] score-guided replacement accepted swaps: {pair_csv_path} count={pair_record_count}",
            flush=True,
        )

    if status_counts.get("failed", 0) > 0:
        raise RuntimeError(
            f"Generation completed with {status_counts['failed']} failed sample(s). "
            f"See {summary_dir / 'generate_summary.csv'}"
        )
    print("[INFO] PASS: all selected generation tasks completed or were verified.", flush=True)


if __name__ == "__main__":
    main()
