#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Geometry-aware selection and contrastive-normality replacement.

This module is imported by the unified PC2-AD generation pipeline.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

DEFAULT_GRADPU_ROOT = (
    Path(__file__).resolve().parents[1] / "vendor" / "gradpu"
).resolve()
CANDIDATE_GENERATOR_MODULE_PATH = Path(__file__).with_name(
    "candidate_generator.py"
).resolve()


# -----------------------------------------------------------------------------
# Dataset / IO utilities
# -----------------------------------------------------------------------------

def list_pcd_files(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.glob("*.pcd") if p.is_file()])


def read_pcd_points(pcd_path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    points = np.asarray(pcd.points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"点云格式异常: {pcd_path}, shape={points.shape}")
    return points


def save_pcd_points(points: np.ndarray, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    ok = o3d.io.write_point_cloud(str(save_path), pcd, write_ascii=True)
    if not ok:
        raise IOError(f"保存点云失败: {save_path}")


def cleanup_cuda(tag: str = "") -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _discover_classes(
    datasets_root: Path,
    classes_arg: str,
    only_class: str,
    default_classes: List[str],
    require_split: str,
) -> List[str]:
    if only_class:
        classes = [only_class]
    elif classes_arg.strip() and classes_arg.strip().lower() != "all":
        classes = [x.strip() for x in classes_arg.split(",") if x.strip()]
    else:
        classes = list(default_classes)

    valid_classes = []
    for cls in classes:
        class_dir = datasets_root / cls
        train_dir = class_dir / "train"
        split_dir = class_dir / require_split
        if not class_dir.is_dir():
            print(f"[警告] 跳过不存在的小类目录: {class_dir}", flush=True)
            continue
        if not train_dir.is_dir():
            print(f"[警告] 跳过缺少 train 的小类目录: {train_dir}", flush=True)
            continue
        if not split_dir.is_dir():
            print(f"[警告] 跳过缺少 {require_split} 的小类目录: {split_dir}", flush=True)
            continue
        valid_classes.append(cls)
    if not valid_classes:
        raise RuntimeError("没有找到可用的小类。")
    return valid_classes


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _write_json(data: Any, json_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def _write_csv(records: List[Dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8-sig")


# -----------------------------------------------------------------------------
# Import Candidate Generator cleanbase
# -----------------------------------------------------------------------------

def validate_vendor_gradpu_root(gradpu_root: Path) -> Path:
    resolved = Path(gradpu_root).expanduser().resolve()
    if resolved != DEFAULT_GRADPU_ROOT:
        raise RuntimeError(
            f"External Grad-PU root is not allowed: {resolved}; "
            f"expected={DEFAULT_GRADPU_ROOT}"
        )
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"Vendored Grad-PU root not found: {resolved}"
        )
    return resolved


def import_candidate_generator():
    module_path = CANDIDATE_GENERATOR_MODULE_PATH
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Candidate Generator module not found: {module_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "pc2ad_candidate_generator",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot create module spec: {module_path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    loaded_path = Path(module.__file__).resolve()
    if loaded_path != module_path:
        raise RuntimeError(
            f"Wrong Candidate Generator loaded: {loaded_path}"
        )
    return module


# -----------------------------------------------------------------------------
# Contrastive Normality MSC PointNet model / scorer
# -----------------------------------------------------------------------------

class NormalityPointNetEncoder(nn.Module):
    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, self.out_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError(f"Expected [B,N,3], got {tuple(x.shape)}")
        x = x.transpose(1, 2).contiguous()
        feat = self.net(x)
        return torch.max(feat, dim=2).values


class NormalityProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 512, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim), bias=False),
            nn.BatchNorm1d(int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), int(out_dim), bias=True),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class ContrastiveNormalityModel(nn.Module):
    def __init__(self, encoder_dim: int = 512, proj_hidden_dim: int = 256, proj_dim: int = 128):
        super().__init__()
        self.encoder = NormalityPointNetEncoder(out_dim=encoder_dim)
        self.projector = NormalityProjectionHead(
            in_dim=encoder_dim,
            hidden_dim=proj_hidden_dim,
            out_dim=proj_dim,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


class ContrastiveNormalityScorer:
    """
    Classwise normal exemplar bank scorer.

    D_msc(x) = sum_{y in N_k(x)} [1 - cosine(z_x, z_y)]
    """

    def __init__(
        self,
        ckpt_path: Path,
        bank_dir: Path,
        threshold_json: Optional[Path] = None,
        distance_summary_csv: Optional[Path] = None,
        device: str = "cuda:0",
        knn_k: int = 2,
        patch_size: int = 1024,
        encoder_dim: int = 512,
        proj_hidden_dim: int = 256,
        proj_dim: int = 128,
        batch_size: int = 64,
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.bank_dir = Path(bank_dir)
        self.threshold_json = Path(threshold_json) if threshold_json is not None else None
        self.distance_summary_csv = Path(distance_summary_csv) if distance_summary_csv is not None else None
        self.device = torch.device(device)
        self.knn_k = int(knn_k)
        self.patch_size = int(patch_size)
        self.batch_size = int(batch_size)

        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Contrastive Normality Mean-Shifted Contrastive Fine-Tuning checkpoint not found: {self.ckpt_path}")
        if not self.bank_dir.exists():
            raise FileNotFoundError(f"Contrastive Normality bank_dir not found: {self.bank_dir}")
        if self.threshold_json is not None and not self.threshold_json.exists():
            raise FileNotFoundError(f"Contrastive Normality threshold_json not found: {self.threshold_json}")
        if self.distance_summary_csv is not None and not self.distance_summary_csv.exists():
            raise FileNotFoundError(f"Contrastive Normality distance_summary_csv not found: {self.distance_summary_csv}")

        self.model = ContrastiveNormalityModel(
            encoder_dim=encoder_dim,
            proj_hidden_dim=proj_hidden_dim,
            proj_dim=proj_dim,
        ).to(self.device)

        ckpt = torch.load(str(self.ckpt_path), map_location=self.device)
        if not isinstance(ckpt, dict):
            raise RuntimeError(f"Unsupported Contrastive Normality checkpoint format: {self.ckpt_path}")
        if "model_state_dict" in ckpt:
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        elif "encoder_state_dict" in ckpt and "projector_state_dict" in ckpt:
            self.model.encoder.load_state_dict(ckpt["encoder_state_dict"], strict=True)
            self.model.projector.load_state_dict(ckpt["projector_state_dict"], strict=True)
        else:
            self.model.load_state_dict(ckpt, strict=True)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.banks: Dict[str, np.ndarray] = {}
        for bank_path in sorted(self.bank_dir.glob("bank_*.npy")):
            cls = bank_path.stem.replace("bank_", "", 1)
            bank = np.load(bank_path).astype(np.float32)
            if bank.ndim != 2:
                raise ValueError(f"Bad bank shape for {cls}: {bank.shape}")
            bank = bank / np.clip(np.linalg.norm(bank, axis=1, keepdims=True), 1e-12, None)
            self.banks[cls] = bank.astype(np.float32)
        if not self.banks:
            raise RuntimeError(f"No bank_*.npy found in {self.bank_dir}")

        self._train_distance_cache: Optional[Dict[str, np.ndarray]] = None

        print(
            f"[ContrastiveNormalityScorer] loaded ckpt={self.ckpt_path} | bank_dir={self.bank_dir} | "
            f"device={self.device} | knn_k={self.knn_k} | patch_size={self.patch_size}",
            flush=True,
        )

    @staticmethod
    def _normalize_patches(patches: np.ndarray) -> np.ndarray:
        centroid = patches.mean(axis=1, keepdims=True)
        centered = patches - centroid
        radius = np.linalg.norm(centered, axis=2).max(axis=1, keepdims=True)
        radius = np.clip(radius, 1e-12, None)
        return (centered / radius[:, :, None]).astype(np.float32)

    def _build_patches(self, context_points: np.ndarray, query_points: np.ndarray) -> np.ndarray:
        context_points = np.asarray(context_points, dtype=np.float32)
        query_points = np.asarray(query_points, dtype=np.float32)
        if query_points.shape[0] == 0:
            return np.zeros((0, self.patch_size, 3), dtype=np.float32)
        if context_points.ndim != 2 or context_points.shape[1] != 3:
            raise ValueError(f"Bad context_points shape: {context_points.shape}")
        if query_points.ndim != 2 or query_points.shape[1] != 3:
            raise ValueError(f"Bad query_points shape: {query_points.shape}")
        n_context = int(context_points.shape[0])
        if n_context <= 0:
            raise ValueError("context_points is empty")
        k = min(self.patch_size, n_context)
        nn_model = NearestNeighbors(n_neighbors=k, algorithm="auto")
        nn_model.fit(context_points)
        idx = nn_model.kneighbors(query_points, return_distance=False)
        patches = context_points[idx].astype(np.float32)
        if k < self.patch_size:
            repeat_count = int(math.ceil(self.patch_size / k))
            patches = np.tile(patches, (1, repeat_count, 1))[:, : self.patch_size, :].astype(np.float32)
        return self._normalize_patches(patches)

    @torch.no_grad()
    def _encode_patches(self, patches: np.ndarray) -> np.ndarray:
        if patches.shape[0] == 0:
            return np.zeros((0, 128), dtype=np.float32)
        outputs: List[np.ndarray] = []
        for start in range(0, patches.shape[0], self.batch_size):
            end = min(start + self.batch_size, patches.shape[0])
            batch = torch.from_numpy(patches[start:end]).float().to(self.device)
            _, z_raw = self.model(batch)
            z = F.normalize(z_raw, dim=1)
            outputs.append(z.detach().cpu().numpy().astype(np.float32))
            del batch, z_raw, z
        return np.concatenate(outputs, axis=0).astype(np.float32)

    def score_query_points(self, class_name: str, context_points: np.ndarray, query_points: np.ndarray) -> np.ndarray:
        if class_name not in self.banks:
            raise KeyError(f"Missing bank for class={class_name}. Available={sorted(self.banks.keys())}")
        query_points = np.asarray(query_points, dtype=np.float32)
        if query_points.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        patches = self._build_patches(context_points=context_points, query_points=query_points)
        z = self._encode_patches(patches)
        z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
        bank = self.banks[class_name]
        sim = z @ bank.T
        actual_k = min(self.knn_k, bank.shape[0])
        part = np.argpartition(-sim, kth=actual_k - 1, axis=1)[:, :actual_k]
        part_sims = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(-part_sims, axis=1)
        knn_sims = np.take_along_axis(part_sims, order, axis=1)
        d = (1.0 - knn_sims).sum(axis=1)
        return d.astype(np.float32)

    def _load_train_distance_cache(self) -> Dict[str, np.ndarray]:
        if self._train_distance_cache is not None:
            return self._train_distance_cache
        cache: Dict[str, np.ndarray] = {}
        if self.distance_summary_csv is None:
            self._train_distance_cache = cache
            return cache
        train_dist_path = self.distance_summary_csv.parent / "train_distance_by_patch.csv"
        if not train_dist_path.exists():
            print(f"[WARN] train_distance_by_patch.csv not found, Q_msc will be NaN: {train_dist_path}", flush=True)
            self._train_distance_cache = cache
            return cache
        dist_df = pd.read_csv(train_dist_path, encoding="utf-8-sig")
        if "class_name" not in dist_df.columns or "D_msc" not in dist_df.columns:
            print(f"[WARN] bad train_distance_by_patch.csv schema, Q_msc will be NaN: {train_dist_path}", flush=True)
            self._train_distance_cache = cache
            return cache
        for cls, g in dist_df.groupby("class_name"):
            vals = np.sort(g["D_msc"].to_numpy(dtype=np.float64))
            cache[str(cls)] = vals
        self._train_distance_cache = cache
        return cache

    def d_to_percentile(self, class_name: str, d_values: np.ndarray) -> np.ndarray:
        d_values = np.asarray(d_values, dtype=np.float64)
        if d_values.size == 0:
            return np.zeros((0,), dtype=np.float32)
        cache = self._load_train_distance_cache()
        if class_name not in cache or cache[class_name].size == 0:
            return np.full(d_values.shape, np.nan, dtype=np.float32)
        ref = cache[class_name]
        # percentile rank in [0,100], higher means more abnormal relative to train-normal distances.
        q = np.searchsorted(ref, d_values, side="right") / max(1, ref.size) * 100.0
        return q.astype(np.float32)


# -----------------------------------------------------------------------------
# Candidate Generator dual-pool trace and score-guided replacement score-rank adjustment
# -----------------------------------------------------------------------------

def _dedup_concat_with_voxel(candidate_module, arrays: List[np.ndarray], dedup_radius: float) -> np.ndarray:
    valid = [np.asarray(a, dtype=np.float32) for a in arrays if a is not None and np.asarray(a).size > 0]
    if not valid:
        return np.zeros((0, 3), dtype=np.float32)
    merged = np.concatenate(valid, axis=0).astype(np.float32)
    return candidate_module._voxel_deduplicate(merged, max(float(dedup_radius), 1e-6)).astype(np.float32)


def _select_refill_v3_dual_pool_with_trace_reference(
    *,
    candidate_module,
    original_points: np.ndarray,
    upsampled_points: np.ndarray,
    new_count: int,
    fps_select,
    device: str,
    near_alpha: float,
    far_alpha: float,
    dedup_alpha: float,
    refill_near_alpha: float,
    refill_far_alpha: float,
    region_voxel_alpha: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Original dual-pool control flow with one shared full4x anchor query."""
    stage_start = time.perf_counter() if 'time' in globals() else None
    print(
        f"[GEOMETRY_START] anchors={len(original_points)} candidates={len(upsampled_points)} "
        f"need={int(new_count)}",
        flush=True,
    )
    mean_nn = candidate_module._compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, float(dedup_alpha) * mean_nn)

    query_start = time.perf_counter() if 'time' in globals() else None
    all_distances, all_nearest = candidate_module._nearest_original_info(original_points, upsampled_points)
    near_thr = max(1e-6, float(near_alpha) * mean_nn)
    far_thr = max(near_thr + 1e-6, float(far_alpha) * mean_nn)
    strict_mask = (all_distances >= near_thr) & (all_distances <= far_thr)
    strict_band = upsampled_points[strict_mask].astype(np.float32)
    strict_selected = candidate_module._voxel_deduplicate(strict_band, dedup_radius)
    query_seconds = (time.perf_counter() - query_start) if query_start is not None else 0.0
    print(
        f"[GEOMETRY_STRICT] band={len(strict_band)} dedup={len(strict_selected)} "
        f"query_seconds={query_seconds:.3f}",
        flush=True,
    )

    trace: Dict[str, Any] = {
        "geometry_backend": "reference",
        "mean_nn": float(mean_nn),
        "dedup_radius": float(dedup_radius),
        "strict_band_count": int(strict_band.shape[0]),
        "strict_selected_count": int(strict_selected.shape[0]),
        "strict_pool_count": 0,
        "relaxed_band_count": 0,
        "relaxed_pool_count": 0,
        "complete_selection_used": False,
        "strict_sufficient": bool(strict_selected.shape[0] >= new_count),
        "full4x_anchor_query_seconds": float(query_seconds),
    }

    if strict_selected.shape[0] >= new_count:
        selected_geometry_points = candidate_module._fps_or_all(strict_selected, new_count, fps_select, device).astype(np.float32)
        candidate_pool = strict_selected.astype(np.float32)
        trace["selected_geometry_point_count"] = int(selected_geometry_points.shape[0])
        trace["candidate_pool_count"] = int(candidate_pool.shape[0])
        print(
            f"[GEOMETRY_DONE] strict_sufficient=1 selected={len(selected_geometry_points)} "
            f"pool={len(candidate_pool)}",
            flush=True,
        )
        return selected_geometry_points, {**trace, "candidate_pool": candidate_pool}

    strict_pool = candidate_module._exclude_by_voxel(
        strict_band,
        strict_selected,
        max(dedup_radius * float(candidate_module.DUAL_POOL_SECONDARY_DEDUP_ALPHA), 1e-6),
    )
    refill_near_thr = max(1e-6, float(refill_near_alpha) * mean_nn)
    refill_far_thr = max(refill_near_thr + 1e-6, float(refill_far_alpha) * mean_nn)
    relaxed_mask = (all_distances >= refill_near_thr) & (all_distances <= refill_far_thr)
    relaxed_band = upsampled_points[relaxed_mask].astype(np.float32)
    relaxed_pool = candidate_module._exclude_by_voxel(
        candidate_module._voxel_deduplicate(relaxed_band, dedup_radius),
        strict_band,
        dedup_radius,
    )
    print(
        f"[GEOMETRY_POOLS] strict_remaining={len(strict_pool)} "
        f"relaxed_band={len(relaxed_band)} relaxed_pool={len(relaxed_pool)}",
        flush=True,
    )

    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = candidate_module._build_region_info(original_points, region_voxel_size)
    neighbors = candidate_module._region_neighbors(region_info)
    budgets = candidate_module._allocate_region_budgets(region_info["region_counts"], new_count)

    selected_points = strict_selected.astype(np.float32)
    strict_regions = candidate_module._region_ids_from_points(original_points, strict_pool, region_info)
    relaxed_regions = candidate_module._region_ids_from_points(original_points, relaxed_pool, region_info)

    layers = [
        ("strict_same", strict_pool, strict_regions),
        ("strict_neighbor", strict_pool, strict_regions),
        ("relaxed_same", relaxed_pool, relaxed_regions),
        ("relaxed_neighbor", relaxed_pool, relaxed_regions),
        ("strict_global", strict_pool, strict_regions),
        ("relaxed_global", relaxed_pool, relaxed_regions),
    ]

    layer_take_counts: Dict[str, int] = {}
    for layer_name, pool, region_ids in layers:
        layer_start = time.perf_counter() if 'time' in globals() else None
        before = int(selected_points.shape[0])
        if selected_points.shape[0] >= new_count or pool.shape[0] == 0:
            layer_take_counts[layer_name] = 0
            print(f"[GEOMETRY_REFILL] layer={layer_name} take=0 selected={len(selected_points)}", flush=True)
            continue
        deficits = candidate_module._current_deficits(original_points, selected_points, region_info, budgets)
        if "global" in layer_name:
            pts = candidate_module._exclude_by_voxel(pool.astype(np.float32), selected_points, dedup_radius)
            if pts.shape[0] > 0:
                chosen = candidate_module._fps_or_all(pts, min(new_count - selected_points.shape[0], pts.shape[0]), fps_select, device)
                selected_points = candidate_module._voxel_deduplicate(
                    np.concatenate([selected_points, chosen], axis=0), dedup_radius
                )
            layer_take_counts[layer_name] = int(max(0, selected_points.shape[0] - before))
        else:
            for rid in np.argsort(-deficits):
                need = int(max(0, deficits[int(rid)]))
                if need <= 0:
                    continue
                if "same" in layer_name:
                    mask = region_ids == rid
                else:
                    nb_ids = neighbors.get(int(rid), [])
                    if len(nb_ids) == 0:
                        continue
                    mask = np.isin(region_ids, np.asarray(nb_ids, dtype=np.int64))
                pts = candidate_module._exclude_by_voxel(pool[mask].astype(np.float32), selected_points, dedup_radius)
                if pts.shape[0] == 0:
                    continue
                chosen = candidate_module._fps_or_all(pts, min(need, pts.shape[0]), fps_select, device)
                if chosen.shape[0] > 0:
                    selected_points = candidate_module._voxel_deduplicate(
                        np.concatenate([selected_points, chosen], axis=0), dedup_radius
                    )
                if selected_points.shape[0] >= new_count:
                    break
            layer_take_counts[layer_name] = int(max(0, selected_points.shape[0] - before))
        elapsed = (time.perf_counter() - layer_start) if layer_start is not None else 0.0
        print(
            f"[GEOMETRY_REFILL] layer={layer_name} take={layer_take_counts[layer_name]} "
            f"selected={len(selected_points)} seconds={elapsed:.3f}",
            flush=True,
        )

    pre_complete_count = int(selected_points.shape[0])
    selected_geometry_points = candidate_module._complete_selection(
        selected_points,
        original_points,
        upsampled_points,
        new_count,
        fps_select,
        device,
        dedup_radius,
    ).astype(np.float32)
    complete_selection_used = bool(pre_complete_count < new_count)

    candidate_pool = _dedup_concat_with_voxel(
        candidate_module,
        [strict_selected, strict_pool, relaxed_pool],
        dedup_radius,
    )

    trace.update({
        "strict_pool_count": int(strict_pool.shape[0]),
        "relaxed_band_count": int(relaxed_band.shape[0]),
        "relaxed_pool_count": int(relaxed_pool.shape[0]),
        "selected_pre_complete_count": int(pre_complete_count),
        "selected_geometry_point_count": int(selected_geometry_points.shape[0]),
        "candidate_pool_count": int(candidate_pool.shape[0]),
        "complete_selection_used": complete_selection_used,
        "layer_take_counts": layer_take_counts,
    })
    total_seconds = (time.perf_counter() - stage_start) if stage_start is not None else 0.0
    trace["geometry_total_seconds"] = float(total_seconds)
    print(
        f"[GEOMETRY_DONE] strict_sufficient=0 selected={len(selected_geometry_points)} "
        f"pool={len(candidate_pool)} complete={int(complete_selection_used)} "
        f"seconds={total_seconds:.3f}",
        flush=True,
    )
    return selected_geometry_points, {**trace, "candidate_pool": candidate_pool}




def _voxel_key_tuples(points: np.ndarray, radius: float) -> List[Tuple[int, int, int]]:
    """Return voxel keys in input order, matching the original floor-based semantics."""
    if points.shape[0] == 0:
        return []
    keys = np.floor(np.asarray(points, dtype=np.float32) / max(float(radius), 1e-6)).astype(np.int64)
    return [(int(k[0]), int(k[1]), int(k[2])) for k in keys]


class _StatefulGeometryRefill:
    """Stateful equivalent of the original six-layer refill control flow.

    The class removes repeated full selected-cloud scans while preserving:
      * candidate order;
      * layer order and per-layer frozen deficits;
      * per-region FPS calls;
      * original voxel exclusion and append-dedup semantics.
    """

    def __init__(
        self,
        *,
        candidate_module,
        original_points: np.ndarray,
        strict_selected: np.ndarray,
        strict_pool: np.ndarray,
        strict_regions: np.ndarray,
        relaxed_pool: np.ndarray,
        relaxed_regions: np.ndarray,
        region_info: Dict[str, Any],
        neighbors: Dict[int, List[int]],
        budgets: np.ndarray,
        dedup_radius: float,
        new_count: int,
        fps_select,
        device: str,
    ) -> None:
        self.candidate_module = candidate_module
        self.original_points = np.ascontiguousarray(original_points, dtype=np.float32)
        self.strict_pool = np.ascontiguousarray(strict_pool, dtype=np.float32)
        self.relaxed_pool = np.ascontiguousarray(relaxed_pool, dtype=np.float32)
        self.strict_regions = np.asarray(strict_regions, dtype=np.int64)
        self.relaxed_regions = np.asarray(relaxed_regions, dtype=np.int64)
        self.region_info = region_info
        self.neighbors = neighbors
        self.budgets = np.asarray(budgets, dtype=np.int64)
        self.dedup_radius = max(float(dedup_radius), 1e-6)
        self.new_count = int(new_count)
        self.fps_select = fps_select
        self.device = str(device)

        capacity = max(
            self.new_count,
            int(strict_selected.shape[0] + strict_pool.shape[0] + relaxed_pool.shape[0]),
            1,
        )
        self.selected_buffer = np.empty((capacity, 3), dtype=np.float32)
        self.selected_count = int(strict_selected.shape[0])
        if self.selected_count:
            self.selected_buffer[: self.selected_count] = np.asarray(strict_selected, dtype=np.float32)

        self.selected_voxel_set = set(_voxel_key_tuples(strict_selected, self.dedup_radius))
        strict_selected_regions = candidate_module._region_ids_from_points(
            self.original_points,
            np.asarray(strict_selected, dtype=np.float32),
            self.region_info,
        )
        self.selected_region_counts = np.bincount(
            strict_selected_regions,
            minlength=int(self.budgets.shape[0]),
        ).astype(np.int64)

        self._same_index = {
            "strict": self._group_indices(self.strict_regions),
            "relaxed": self._group_indices(self.relaxed_regions),
        }
        self._neighbor_index: Dict[str, Dict[int, np.ndarray]] = {
            "strict": {},
            "relaxed": {},
        }
        self._pending_region_points: List[np.ndarray] = []

    @staticmethod
    def _group_indices(region_ids: np.ndarray) -> Dict[int, np.ndarray]:
        groups: Dict[int, List[int]] = {}
        for index, rid in enumerate(np.asarray(region_ids, dtype=np.int64)):
            groups.setdefault(int(rid), []).append(int(index))
        return {
            rid: np.asarray(indices, dtype=np.int64)
            for rid, indices in groups.items()
        }

    def _ensure_capacity(self, required: int) -> None:
        if required <= self.selected_buffer.shape[0]:
            return
        new_capacity = max(required, int(self.selected_buffer.shape[0] * 1.5) + 1)
        grown = np.empty((new_capacity, 3), dtype=np.float32)
        grown[: self.selected_count] = self.selected_buffer[: self.selected_count]
        self.selected_buffer = grown

    def selected_view(self) -> np.ndarray:
        return self.selected_buffer[: self.selected_count]

    def deficits_snapshot(self) -> np.ndarray:
        return np.maximum(self.budgets - self.selected_region_counts, 0)

    def _indices_for(self, pool_name: str, rid: int, neighbor: bool) -> np.ndarray:
        if not neighbor:
            return self._same_index[pool_name].get(int(rid), np.zeros((0,), dtype=np.int64))
        cache = self._neighbor_index[pool_name]
        rid = int(rid)
        cached = cache.get(rid)
        if cached is not None:
            return cached
        arrays: List[np.ndarray] = []
        for nb in self.neighbors.get(rid, []):
            arr = self._same_index[pool_name].get(int(nb))
            if arr is not None and arr.size:
                arrays.append(arr)
        if not arrays:
            result = np.zeros((0,), dtype=np.int64)
        elif len(arrays) == 1:
            result = arrays[0]
        else:
            # np.isin-based reference selection preserves global pool order.
            result = np.sort(np.concatenate(arrays, axis=0), kind="quicksort")
        cache[rid] = result
        return result

    def _filter_against_selected(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        if points.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        keys = _voxel_key_tuples(points, self.dedup_radius)
        keep = np.fromiter(
            (key not in self.selected_voxel_set for key in keys),
            dtype=np.bool_,
            count=len(keys),
        )
        return points[keep].astype(np.float32, copy=False)

    def _append_with_voxel_semantics(self, chosen: np.ndarray) -> int:
        chosen = np.asarray(chosen, dtype=np.float32)
        if chosen.shape[0] == 0:
            return 0
        accepted_points: List[np.ndarray] = []
        for point, key in zip(chosen, _voxel_key_tuples(chosen, self.dedup_radius)):
            if key in self.selected_voxel_set:
                continue
            self.selected_voxel_set.add(key)
            accepted_points.append(point)
        if not accepted_points:
            return 0
        accepted = np.asarray(accepted_points, dtype=np.float32)
        start = self.selected_count
        end = start + int(accepted.shape[0])
        self._ensure_capacity(end)
        self.selected_buffer[start:end] = accepted
        self.selected_count = end

        # Region deficits are frozen within a layer. Defer region-count updates
        # and query all newly accepted points once at layer end.
        self._pending_region_points.append(accepted)
        return int(accepted.shape[0])

    def _flush_region_counts(self) -> None:
        if not self._pending_region_points:
            return
        accepted = np.concatenate(self._pending_region_points, axis=0).astype(np.float32, copy=False)
        accepted_regions = self.candidate_module._region_ids_from_points(
            self.original_points,
            accepted,
            self.region_info,
        )
        np.add.at(self.selected_region_counts, accepted_regions, 1)
        self._pending_region_points.clear()

    def run_region_layer(self, layer_name: str, pool_name: str, neighbor: bool) -> int:
        pool = self.strict_pool if pool_name == "strict" else self.relaxed_pool
        if self.selected_count >= self.new_count or pool.shape[0] == 0:
            return 0
        before = self.selected_count
        deficits = self.deficits_snapshot()
        # Preserve the reference default argsort behavior exactly.
        for rid in np.argsort(-deficits):
            need = int(max(0, deficits[int(rid)]))
            if need <= 0:
                continue
            indices = self._indices_for(pool_name, int(rid), neighbor)
            if indices.size == 0:
                continue
            points = self._filter_against_selected(pool[indices])
            if points.shape[0] == 0:
                continue
            chosen = self.candidate_module._fps_or_all(
                points,
                min(need, int(points.shape[0])),
                self.fps_select,
                self.device,
            )
            self._append_with_voxel_semantics(chosen)
            if self.selected_count >= self.new_count:
                break
        self._flush_region_counts()
        return int(self.selected_count - before)

    def run_global_layer(self, pool_name: str) -> int:
        pool = self.strict_pool if pool_name == "strict" else self.relaxed_pool
        if self.selected_count >= self.new_count or pool.shape[0] == 0:
            return 0
        before = self.selected_count
        points = self._filter_against_selected(pool)
        if points.shape[0] > 0:
            chosen = self.candidate_module._fps_or_all(
                points,
                min(self.new_count - self.selected_count, int(points.shape[0])),
                self.fps_select,
                self.device,
            )
            self._append_with_voxel_semantics(chosen)
        self._flush_region_counts()
        return int(self.selected_count - before)


def _select_refill_v3_dual_pool_with_trace_stateful(
    *,
    candidate_module,
    original_points: np.ndarray,
    upsampled_points: np.ndarray,
    new_count: int,
    fps_select,
    device: str,
    near_alpha: float,
    far_alpha: float,
    dedup_alpha: float,
    refill_near_alpha: float,
    refill_far_alpha: float,
    region_voxel_alpha: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Stateful, output-equivalent implementation of the original dual-pool refill."""
    stage_start = time.perf_counter()
    print(
        f"[GEOMETRY_START] backend=stateful anchors={len(original_points)} "
        f"candidates={len(upsampled_points)} need={int(new_count)}",
        flush=True,
    )
    mean_nn = candidate_module._compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, float(dedup_alpha) * mean_nn)

    query_start = time.perf_counter()
    all_distances, _all_nearest = candidate_module._nearest_original_info(original_points, upsampled_points)
    near_thr = max(1e-6, float(near_alpha) * mean_nn)
    far_thr = max(near_thr + 1e-6, float(far_alpha) * mean_nn)
    strict_mask = (all_distances >= near_thr) & (all_distances <= far_thr)
    strict_band = upsampled_points[strict_mask].astype(np.float32)
    strict_selected = candidate_module._voxel_deduplicate(strict_band, dedup_radius)
    query_seconds = time.perf_counter() - query_start
    print(
        f"[GEOMETRY_STRICT] band={len(strict_band)} dedup={len(strict_selected)} "
        f"query_seconds={query_seconds:.3f}",
        flush=True,
    )

    trace: Dict[str, Any] = {
        "geometry_backend": "stateful",
        "geometry_schema_version": 22,
        "mean_nn": float(mean_nn),
        "dedup_radius": float(dedup_radius),
        "strict_band_count": int(strict_band.shape[0]),
        "strict_selected_count": int(strict_selected.shape[0]),
        "strict_pool_count": 0,
        "relaxed_band_count": 0,
        "relaxed_pool_count": 0,
        "complete_selection_used": False,
        "strict_sufficient": bool(strict_selected.shape[0] >= new_count),
        "full4x_anchor_query_seconds": float(query_seconds),
    }

    if strict_selected.shape[0] >= new_count:
        selected_geometry_points = candidate_module._fps_or_all(strict_selected, new_count, fps_select, device).astype(np.float32)
        candidate_pool = strict_selected.astype(np.float32)
        trace["selected_geometry_point_count"] = int(selected_geometry_points.shape[0])
        trace["candidate_pool_count"] = int(candidate_pool.shape[0])
        trace["geometry_total_seconds"] = float(time.perf_counter() - stage_start)
        print(
            f"[GEOMETRY_DONE] backend=stateful strict_sufficient=1 "
            f"selected={len(selected_geometry_points)} pool={len(candidate_pool)} "
            f"seconds={trace['geometry_total_seconds']:.3f}",
            flush=True,
        )
        return selected_geometry_points, {**trace, "candidate_pool": candidate_pool}

    strict_pool = candidate_module._exclude_by_voxel(
        strict_band,
        strict_selected,
        max(dedup_radius * float(candidate_module.DUAL_POOL_SECONDARY_DEDUP_ALPHA), 1e-6),
    )
    refill_near_thr = max(1e-6, float(refill_near_alpha) * mean_nn)
    refill_far_thr = max(refill_near_thr + 1e-6, float(refill_far_alpha) * mean_nn)
    relaxed_mask = (all_distances >= refill_near_thr) & (all_distances <= refill_far_thr)
    relaxed_band = upsampled_points[relaxed_mask].astype(np.float32)
    relaxed_pool = candidate_module._exclude_by_voxel(
        candidate_module._voxel_deduplicate(relaxed_band, dedup_radius),
        strict_band,
        dedup_radius,
    )
    print(
        f"[GEOMETRY_POOLS] strict_remaining={len(strict_pool)} "
        f"relaxed_band={len(relaxed_band)} relaxed_pool={len(relaxed_pool)}",
        flush=True,
    )

    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = candidate_module._build_region_info(original_points, region_voxel_size)
    neighbors = candidate_module._region_neighbors(region_info)
    budgets = candidate_module._allocate_region_budgets(region_info["region_counts"], new_count)
    strict_regions = candidate_module._region_ids_from_points(original_points, strict_pool, region_info)
    relaxed_regions = candidate_module._region_ids_from_points(original_points, relaxed_pool, region_info)

    state = _StatefulGeometryRefill(
        candidate_module=candidate_module,
        original_points=original_points,
        strict_selected=strict_selected,
        strict_pool=strict_pool,
        strict_regions=strict_regions,
        relaxed_pool=relaxed_pool,
        relaxed_regions=relaxed_regions,
        region_info=region_info,
        neighbors=neighbors,
        budgets=budgets,
        dedup_radius=dedup_radius,
        new_count=new_count,
        fps_select=fps_select,
        device=device,
    )

    layer_specs = (
        ("strict_same", "strict", False, False),
        ("strict_neighbor", "strict", True, False),
        ("relaxed_same", "relaxed", False, False),
        ("relaxed_neighbor", "relaxed", True, False),
        ("strict_global", "strict", False, True),
        ("relaxed_global", "relaxed", False, True),
    )
    layer_take_counts: Dict[str, int] = {}
    layer_seconds: Dict[str, float] = {}
    for layer_name, pool_name, neighbor, is_global in layer_specs:
        layer_start = time.perf_counter()
        if is_global:
            taken = state.run_global_layer(pool_name)
        else:
            taken = state.run_region_layer(layer_name, pool_name, neighbor)
        elapsed = time.perf_counter() - layer_start
        layer_take_counts[layer_name] = int(taken)
        layer_seconds[layer_name] = float(elapsed)
        print(
            f"[GEOMETRY_REFILL] backend=stateful layer={layer_name} "
            f"take={taken} selected={state.selected_count} seconds={elapsed:.3f}",
            flush=True,
        )

    pre_complete = np.ascontiguousarray(state.selected_view(), dtype=np.float32)
    pre_complete_count = int(pre_complete.shape[0])
    selected_geometry_points = candidate_module._complete_selection(
        pre_complete,
        original_points,
        upsampled_points,
        new_count,
        fps_select,
        device,
        dedup_radius,
    ).astype(np.float32)
    complete_selection_used = bool(pre_complete_count < new_count)

    candidate_pool = _dedup_concat_with_voxel(
        candidate_module,
        [strict_selected, strict_pool, relaxed_pool],
        dedup_radius,
    )
    trace.update({
        "strict_pool_count": int(strict_pool.shape[0]),
        "relaxed_band_count": int(relaxed_band.shape[0]),
        "relaxed_pool_count": int(relaxed_pool.shape[0]),
        "selected_pre_complete_count": int(pre_complete_count),
        "selected_geometry_point_count": int(selected_geometry_points.shape[0]),
        "candidate_pool_count": int(candidate_pool.shape[0]),
        "complete_selection_used": complete_selection_used,
        "layer_take_counts": layer_take_counts,
        "layer_seconds": layer_seconds,
    })
    total_seconds = time.perf_counter() - stage_start
    trace["geometry_total_seconds"] = float(total_seconds)
    print(
        f"[GEOMETRY_DONE] backend=stateful strict_sufficient=0 "
        f"selected={len(selected_geometry_points)} pool={len(candidate_pool)} "
        f"complete={int(complete_selection_used)} seconds={total_seconds:.3f}",
        flush=True,
    )
    return selected_geometry_points, {**trace, "candidate_pool": candidate_pool}


def _select_refill_v3_dual_pool_with_trace(
    *,
    geometry_backend: str = "stateful",
    **kwargs,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    backend = str(geometry_backend).strip().lower()
    if backend == "reference":
        return _select_refill_v3_dual_pool_with_trace_reference(**kwargs)
    if backend == "stateful":
        return _select_refill_v3_dual_pool_with_trace_stateful(**kwargs)
    raise ValueError(f"Unknown geometry_backend={geometry_backend!r}")

def _rank_descending(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(-values, kind="mergesort")
    rank = np.empty((values.shape[0],), dtype=np.int64)
    rank[order] = np.arange(values.shape[0], dtype=np.int64)
    return order, rank


def _find_rank_neighbor(
    *,
    order: np.ndarray,
    type_all: np.ndarray,
    nearest_anchor_all: np.ndarray,
    anchor_id: int,
    anchor_rank: int,
    direction: int,
) -> Optional[int]:
    pos = int(anchor_rank) + int(direction)
    n = int(order.shape[0])
    while 0 <= pos < n:
        row_idx = int(order[pos])
        if int(type_all[row_idx]) != 0 and int(nearest_anchor_all[row_idx]) == int(anchor_id):
            return row_idx
        pos += int(direction)
    return None


def _apply_score_guided_one_to_one_replacement(
    *,
    candidate_module,
    class_name: str,
    sample_name: str,
    original_points: np.ndarray,
    upsampled_points: np.ndarray,
    selected_geometry_points: np.ndarray,
    candidate_pool: np.ndarray,
    dedup_radius: float,
    normality_scorer: ContrastiveNormalityScorer,
    min_rank_gap_improve: int,
    max_swap_count_per_sample: int,
    max_candidate_anchor_d_gap: float,
    safe_candidate_anchor_d_gap: float,
    strong_min_rank_gap_improve: int,
    strong_min_rank_gap_ratio: float,
    max_candidate_rank_gap_ratio: float,
    sample_log_records: List[Dict[str, Any]],
    pair_log_records: List[Dict[str, Any]],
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
    }

    if selected_geometry_points.shape[0] == 0:
        base_record["fallback_reason"] = "selected_geometry_empty_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    if candidate_pool.shape[0] == 0:
        base_record["fallback_reason"] = "candidate_pool_empty_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    candidate_pool = candidate_module._voxel_deduplicate(candidate_pool.astype(np.float32), max(float(dedup_radius), 1e-6))
    unselected_candidate = candidate_module._exclude_by_voxel(candidate_pool, selected_geometry_points, max(float(dedup_radius), 1e-6))
    base_record["num_unselected_candidate"] = int(unselected_candidate.shape[0])

    if unselected_candidate.shape[0] == 0:
        base_record["fallback_reason"] = "unselected_candidate_empty_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    # Spatial assignment: point belongs to its nearest original anchor.
    _, selected_anchor = candidate_module._nearest_original_info(original_points, selected_geometry_points)
    _, candidate_anchor = candidate_module._nearest_original_info(original_points, unselected_candidate)
    anchor_anchor = np.arange(n_anchor, dtype=np.int64)

    quota = np.bincount(selected_anchor, minlength=n_anchor).astype(np.int64)
    anchor_with_quota = np.flatnonzero(quota > 0).astype(np.int64)
    base_record["num_anchor_with_quota"] = int(anchor_with_quota.size)
    if anchor_with_quota.size == 0:
        base_record["fallback_reason"] = "no_anchor_quota_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    context_points = np.concatenate([original_points, upsampled_points], axis=0).astype(np.float32)

    # MSC scoring for anchors, selected, and unselected candidates.
    # Speedup: concatenate all query points and score once.
    # This uses more CPU/GPU memory but avoids three repeated KNN fits and three model-forward loops.
    query_all_points = np.concatenate(
        [original_points, selected_geometry_points, unselected_candidate],
        axis=0,
    ).astype(np.float32)

    d_all_once = normality_scorer.score_query_points(class_name, context_points, query_all_points)

    anchor_d = d_all_once[:n_anchor]
    selected_d = d_all_once[n_anchor:n_anchor + n_selected]
    candidate_d = d_all_once[n_anchor + n_selected:]

    q_all_once = normality_scorer.d_to_percentile(class_name, d_all_once)

    anchor_q = q_all_once[:n_anchor]
    selected_q = q_all_once[n_anchor:n_anchor + n_selected]
    candidate_q = q_all_once[n_anchor + n_selected:]

    # point type: 0=anchor, 1=selected_added, 2=unselected_candidate
    d_all = np.concatenate([anchor_d, selected_d, candidate_d], axis=0).astype(np.float32)
    q_all = np.concatenate([anchor_q, selected_q, candidate_q], axis=0).astype(np.float32)
    type_all = np.concatenate([
        np.zeros((n_anchor,), dtype=np.int64),
        np.ones((n_selected,), dtype=np.int64),
        np.full((unselected_candidate.shape[0],), 2, dtype=np.int64),
    ], axis=0)
    local_index_all = np.concatenate([
        np.arange(n_anchor, dtype=np.int64),
        np.arange(n_selected, dtype=np.int64),
        np.arange(unselected_candidate.shape[0], dtype=np.int64),
    ], axis=0)
    nearest_anchor_all = np.concatenate([anchor_anchor, selected_anchor, candidate_anchor], axis=0).astype(np.int64)

    order_d, rank_d = _rank_descending(d_all)
    # Q rank is only for logging. NaN values are placed at the end.
    q_for_rank = np.nan_to_num(q_all.astype(np.float64), nan=-1e18)
    order_q, rank_q = _rank_descending(q_for_rank)
    _ = order_q

    base_record["num_score_rank_points"] = int(d_all.shape[0])
    base_record["anchor_D_msc_mean"] = float(np.mean(anchor_d)) if anchor_d.size else float("nan")
    base_record["selected_D_msc_mean"] = float(np.mean(selected_d)) if selected_d.size else float("nan")
    base_record["candidate_D_msc_mean"] = float(np.mean(candidate_d)) if candidate_d.size else float("nan")

    selected_global_offset = n_anchor
    candidate_global_offset = n_anchor + n_selected

    candidate_pairs: List[Dict[str, Any]] = []
    rank_pass_count = 0
    dgap_reject_count = 0
    better_selected_reject_count = 0
    protected_count = 0
    candidate_neighbor_count = 0
    anchor_checked = 0

    for anchor_id in anchor_with_quota:
        anchor_id = int(anchor_id)
        anchor_checked += 1
        anchor_rank = int(rank_d[anchor_id])
        upper_row = _find_rank_neighbor(
            order=order_d,
            type_all=type_all,
            nearest_anchor_all=nearest_anchor_all,
            anchor_id=anchor_id,
            anchor_rank=anchor_rank,
            direction=-1,
        )
        lower_row = _find_rank_neighbor(
            order=order_d,
            type_all=type_all,
            nearest_anchor_all=nearest_anchor_all,
            anchor_id=anchor_id,
            anchor_rank=anchor_rank,
            direction=1,
        )

        neighbor_rows = [r for r in [upper_row, lower_row] if r is not None]
        neighbor_types = [int(type_all[r]) for r in neighbor_rows]

        upper_type = "none" if upper_row is None else ("selected" if int(type_all[upper_row]) == 1 else "candidate")
        lower_type = "none" if lower_row is None else ("selected" if int(type_all[lower_row]) == 1 else "candidate")

        # Selected-first protection.
        if 1 in neighbor_types:
            protected_count += 1
            pair_log_records.append({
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
            })
            continue

        cand_rows = [r for r in neighbor_rows if int(type_all[r]) == 2]
        if not cand_rows:
            pair_log_records.append({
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
            })
            continue

        candidate_neighbor_count += 1

        def candidate_tie_key(row_idx: int) -> Tuple[int, float]:
            cand_local = int(local_index_all[row_idx])
            rank_gap = abs(int(rank_d[row_idx]) - anchor_rank)
            dist = float(np.linalg.norm(unselected_candidate[cand_local] - original_points[anchor_id]))
            return rank_gap, dist

        cand_row = sorted(cand_rows, key=candidate_tie_key)[0]
        cand_local_idx = int(local_index_all[cand_row])
        candidate_rank_gap = abs(int(rank_d[cand_row]) - anchor_rank)
        candidate_dist = float(np.linalg.norm(unselected_candidate[cand_local_idx] - original_points[anchor_id]))

        selected_local_indices = np.flatnonzero(selected_anchor == anchor_id).astype(np.int64)
        if selected_local_indices.size == 0:
            pair_log_records.append({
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
            })
            continue

        selected_rows = selected_global_offset + selected_local_indices
        selected_rank_gaps = np.abs(rank_d[selected_rows] - anchor_rank)
        worst_pos = int(np.argmax(selected_rank_gaps))
        selected_out_local_idx = int(selected_local_indices[worst_pos])
        selected_out_row = int(selected_global_offset + selected_out_local_idx)
        selected_rank_gap = int(selected_rank_gaps[worst_pos])
        rank_gap_improve = int(selected_rank_gap - candidate_rank_gap)

        selected_abs_D_gap = abs(float(selected_d[selected_out_local_idx]) - float(anchor_d[anchor_id]))
        candidate_abs_D_gap = abs(float(candidate_d[cand_local_idx]) - float(anchor_d[anchor_id]))
        raw_D_gap_improve = float(selected_abs_D_gap - candidate_abs_D_gap)

        rank_pass = rank_gap_improve >= int(min_rank_gap_improve)

        # score-guided replacement two-level unified gate:
        #   1) safe zone: candidate_abs_D_gap <= safe_candidate_anchor_d_gap -> pass
        #   2) middle zone: safe_dgap < candidate_abs_D_gap <= max_dgap
        #      only pass if rank evidence is strong enough
        #   3) above max_dgap -> reject
        dgap_safe_pass = candidate_abs_D_gap <= float(safe_candidate_anchor_d_gap)
        dgap_mid_pass = (
            candidate_abs_D_gap > float(safe_candidate_anchor_d_gap)
            and candidate_abs_D_gap <= float(max_candidate_anchor_d_gap)
        )

        strong_rank_abs_pass = rank_gap_improve >= int(strong_min_rank_gap_improve)
        strong_rank_ratio_pass = rank_gap_improve >= float(strong_min_rank_gap_ratio) * max(1, int(selected_rank_gap))
        candidate_rank_ratio_pass = candidate_rank_gap <= float(max_candidate_rank_gap_ratio) * max(1, int(selected_rank_gap))
        strong_rank_pass = bool(strong_rank_abs_pass and strong_rank_ratio_pass and candidate_rank_ratio_pass)

        dgap_pass = bool(dgap_safe_pass or (dgap_mid_pass and strong_rank_pass))

        # score-guided replacement strict better-selected gate:
        #   every accepted swap must be strictly 1-to-1 and must not replace a selected point
        #   by a candidate that is farther from the anchor in MSC D-gap space.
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
        if rank_pass and (not dgap_pass):
            dgap_reject_count += 1
        if rank_pass and dgap_pass and (not better_selected_pass):
            better_selected_reject_count += 1

        if accepted:
            candidate_pairs.append({
                **pair_record,
                "selected_out_local_index": selected_out_local_idx,
                "candidate_in_local_index": cand_local_idx,
            })

    base_record["num_anchor_checked"] = int(anchor_checked)
    base_record["num_anchor_protected_by_selected_neighbor"] = int(protected_count)
    base_record["num_anchor_with_candidate_neighbor"] = int(candidate_neighbor_count)
    base_record["num_candidate_pairs"] = int(len(candidate_pairs))
    base_record["num_candidate_pairs_rank_pass"] = int(rank_pass_count)
    base_record["num_candidate_pairs_dgap_rejected"] = int(dgap_reject_count)
    base_record["num_candidate_pairs_better_selected_rejected"] = int(better_selected_reject_count)
    base_record["num_candidate_pairs_accepted_before_collision"] = int(len(candidate_pairs))

    if not candidate_pairs:
        base_record["fallback_reason"] = "no_valid_swap_pair_keep_original"
        sample_log_records.append(base_record)
        return selected_geometry_points

    # score-guided replacement-1to1-nocap: apply all accepted strict 1-to-1 replacements.
    # Sorting is only for deterministic conflict resolution; there is no per-sample cap.
    candidate_pairs = sorted(
        candidate_pairs,
        key=lambda r: (-int(r["rank_gap_improve"]), -float(r["raw_D_gap_improve"]), float(r["candidate_dist_to_anchor"])),
    )
    chosen_pairs = candidate_pairs

    adjusted = selected_geometry_points.copy()
    used_selected: set[int] = set()
    used_candidate: set[int] = set()
    swaps = 0
    for pair in chosen_pairs:
        out_idx = int(pair["selected_out_local_index"])
        in_idx = int(pair["candidate_in_local_index"])
        if out_idx in used_selected or in_idx in used_candidate:
            continue
        adjusted[out_idx] = unselected_candidate[in_idx]
        used_selected.add(out_idx)
        used_candidate.add(in_idx)
        swaps += 1

    # Strong validation: same total added count and same per-anchor quota.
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
    base_record["rank_gap_improve_best"] = int(chosen_pairs[0]["rank_gap_improve"]) if chosen_pairs else float("nan")
    base_record["fallback_reason"] = "score_guided_one_to_one_replacement" if swaps > 0 else "candidate_pair_chosen_but_swap_not_applied"
    sample_log_records.append(base_record)
    return adjusted.astype(np.float32)


# Imported by the unified PC2-AD generation pipeline.
