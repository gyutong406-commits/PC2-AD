#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors  # legacy non-main helpers only

DEFAULT_GRADPU_ROOT = (
    Path(__file__).resolve().parents[1] / "vendor" / "gradpu"
).resolve()


# One explicit per-round anchor-tree context.  The caller sets it before the
# geometry/replacement stages and clears it after the round.  This avoids repeated tree
# construction without changing any selection rule.
_ANCHOR_TREE_CONTEXT: Dict[str, Any] = {}


def _array_identity(points: np.ndarray) -> Tuple[int, Tuple[int, ...], Tuple[int, ...], str]:
    arr = np.asarray(points)
    return (
        int(arr.__array_interface__["data"][0]),
        tuple(int(x) for x in arr.shape),
        tuple(int(x) for x in arr.strides),
        str(arr.dtype),
    )


def set_anchor_tree_context(
    original_points: np.ndarray,
    *,
    workers: int = 1,
    query_chunk_size: int = 131072,
) -> cKDTree:
    points = np.ascontiguousarray(original_points, dtype=np.float32)
    identity = _array_identity(points)
    current = _ANCHOR_TREE_CONTEXT.get("identity")
    if current == identity and "tree" in _ANCHOR_TREE_CONTEXT:
        _ANCHOR_TREE_CONTEXT["workers"] = int(workers)
        _ANCHOR_TREE_CONTEXT["query_chunk_size"] = int(query_chunk_size)
        return _ANCHOR_TREE_CONTEXT["tree"]
    tree = cKDTree(points, compact_nodes=True, balanced_tree=True)
    _ANCHOR_TREE_CONTEXT.clear()
    _ANCHOR_TREE_CONTEXT.update({
        "identity": identity,
        "points": points,
        "tree": tree,
        "workers": int(workers),
        "query_chunk_size": int(query_chunk_size),
    })
    print(
        f"[ANCHOR_CKDTREE_READY] points={len(points)} workers={int(workers)} "
        f"query_chunk={int(query_chunk_size)}",
        flush=True,
    )
    return tree


def clear_anchor_tree_context() -> None:
    _ANCHOR_TREE_CONTEXT.clear()


def _get_anchor_tree(points: np.ndarray) -> Tuple[cKDTree, int, int]:
    arr = np.ascontiguousarray(points, dtype=np.float32)
    identity = _array_identity(arr)
    if _ANCHOR_TREE_CONTEXT.get("identity") == identity and "tree" in _ANCHOR_TREE_CONTEXT:
        return (
            _ANCHOR_TREE_CONTEXT["tree"],
            int(_ANCHOR_TREE_CONTEXT.get("workers", 1)),
            int(_ANCHOR_TREE_CONTEXT.get("query_chunk_size", 131072)),
        )
    return cKDTree(arr, compact_nodes=True, balanced_tree=True), 1, 131072


def _ckdtree_query(
    tree: cKDTree,
    query_points: np.ndarray,
    *,
    k: int,
    workers: int,
    query_chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    query = np.ascontiguousarray(query_points, dtype=np.float32)
    if query.ndim != 2 or query.shape[1] != 3:
        raise ValueError(f"Bad KNN query shape: {query.shape}")
    if len(query) == 0:
        shape = (0,) if int(k) == 1 else (0, int(k))
        return np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.int64)
    dist_parts: List[np.ndarray] = []
    idx_parts: List[np.ndarray] = []
    chunk = max(1, int(query_chunk_size))
    for start in range(0, len(query), chunk):
        end = min(len(query), start + chunk)
        dist, idx = tree.query(
            query[start:end],
            k=int(k),
            workers=int(workers),
        )
        dist_parts.append(np.asarray(dist, dtype=np.float64))
        idx_parts.append(np.asarray(idx, dtype=np.int64))
    return np.concatenate(dist_parts, axis=0), np.concatenate(idx_parts, axis=0)


def _is_normal_sample(file_name: str, normal_keywords: List[str]) -> bool:
    lower_name = file_name.lower()
    return any(keyword.lower() in lower_name for keyword in normal_keywords)


def cleanup_cuda(tag: str = "") -> None:
    """Best-effort cleanup after each class/sample to reduce CPU/CUDA cache accumulation."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def print_cuda_mem(tag: str) -> None:
    """Optional diagnostic; prints allocated/reserved CUDA memory for current process."""
    if not torch.cuda.is_available():
        return
    try:
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        reserved = torch.cuda.memory_reserved() / 1024 ** 3
        max_allocated = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(
            f"[CUDA_MEM] {tag} | allocated={allocated:.2f}GB | reserved={reserved:.2f}GB | max_allocated={max_allocated:.2f}GB",
            flush=True,
        )
    except Exception:
        pass

METHOD_KEY = "dual_threshold_refill_v3_dual_pool"

SAFE_NEAR_LAYER_RATIO = 0.70
DUAL_POOL_SECONDARY_DEDUP_ALPHA = 0.50
SOFT_CAP_ALPHA = 1.10
SOFT_CAP_PENALTY_WEIGHT = 0.80
LAYER_SCORE_PRESELECT_MULTIPLIER = 4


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


VENDOR_GRADPU_ROOT = DEFAULT_GRADPU_ROOT


def _load_gradpu_package():
    package_name = "pc2ad_gradpu"
    init_path = VENDOR_GRADPU_ROOT / "__init__.py"

    if not init_path.is_file():
        raise FileNotFoundError(
            f"Vendored Grad-PU package not found: {init_path}"
        )

    existing = sys.modules.get(package_name)
    if existing is not None:
        loaded_root = Path(existing.__file__).resolve().parent
        if loaded_root != VENDOR_GRADPU_ROOT:
            raise RuntimeError(
                f"Wrong Grad-PU package loaded: {loaded_root}"
            )
        return existing

    spec = importlib.util.spec_from_file_location(
        package_name,
        init_path,
        submodule_search_locations=[str(VENDOR_GRADPU_ROOT)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot create Grad-PU package spec: {init_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    spec.loader.exec_module(module)
    return module


def _validate_gradpu_root(gradpu_root: Path) -> Path:
    resolved = Path(gradpu_root).expanduser().resolve()
    if resolved != VENDOR_GRADPU_ROOT:
        raise RuntimeError(
            f"External Grad-PU root is not allowed: {resolved}; "
            f"expected={VENDOR_GRADPU_ROOT}"
        )
    _load_gradpu_package()
    return resolved


class GradPUCommon:
    def __init__(self, gradpu_root: Path, dataset_name: str) -> None:
        self.gradpu_root = Path(gradpu_root)
        self.dataset_name = dataset_name

        if not self.gradpu_root.exists():
            raise FileNotFoundError(f"Grad-PU 根目录不存在: {self.gradpu_root}")

        _validate_gradpu_root(self.gradpu_root)

        from einops import rearrange
        from pc2ad_gradpu.models.utils import FPS, extract_knn_patch, midpoint_interpolate, normalize_point_cloud
        from pc2ad_gradpu.args.pu1k_args import parse_pu1k_args
        from pc2ad_gradpu.args.pugan_args import parse_pugan_args

        self.rearrange = rearrange
        self.FPS = FPS
        self.extract_knn_patch = extract_knn_patch
        self.midpoint_interpolate = midpoint_interpolate
        self.normalize_point_cloud = normalize_point_cloud

        old_argv = sys.argv[:]
        try:
            sys.argv = [old_argv[0]]
            if dataset_name == "pu1k":
                self.args = parse_pu1k_args()
            elif dataset_name == "pugan":
                self.args = parse_pugan_args()
            else:
                raise ValueError("dataset_name 只能是 pu1k 或 pugan")
        finally:
            sys.argv = old_argv



# -----------------------------------------------------------------------------
# formal GPU-first direct runtime
# -----------------------------------------------------------------------------

CANDIDATE_EXECUTION_VERSION = "pc2ad_candidate_generator_morton_blockfps_ckdtree_gpufirst"


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _morton_codes_3d(points_n3: torch.Tensor, bits: int = 10) -> torch.Tensor:
    """Return deterministic Morton codes for one CUDA/CPU point tensor [N,3].

    Ten quantization bits per axis produce a 30-bit Morton key.  Original row
    index is appended by the caller as a deterministic tie breaker.
    """
    if points_n3.ndim != 2 or points_n3.shape[1] != 3:
        raise ValueError(f"Expected [N,3] points, got {tuple(points_n3.shape)}")
    if int(bits) < 1 or int(bits) > 20:
        raise ValueError(f"Morton bits must be in [1,20], got {bits}")
    if points_n3.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int64, device=points_n3.device)
    pts = points_n3.to(dtype=torch.float32)
    mins = pts.amin(dim=0)
    maxs = pts.amax(dim=0)
    scale = (maxs - mins).clamp_min(1e-12)
    levels = (1 << int(bits)) - 1
    quant = torch.round((pts - mins) / scale * float(levels)).clamp_(0, levels).to(torch.int64)
    code = torch.zeros((pts.shape[0],), dtype=torch.int64, device=pts.device)
    for bit in range(int(bits)):
        code |= ((quant[:, 0] >> bit) & 1) << (3 * bit)
        code |= ((quant[:, 1] >> bit) & 1) << (3 * bit + 1)
        code |= ((quant[:, 2] >> bit) & 1) << (3 * bit + 2)
    return code


def _proportional_block_quotas(block_sizes: Sequence[int], target_points: int) -> List[int]:
    """Exact deterministic proportional quota allocation."""
    sizes = [int(x) for x in block_sizes]
    total = int(sum(sizes))
    target = int(target_points)
    if target < 0 or target > total:
        raise ValueError(f"Bad target={target} for total={total}")
    if total == 0:
        return []
    numerators = [target * size for size in sizes]
    quotas = [num // total for num in numerators]
    remainders = [num % total for num in numerators]
    remaining = target - sum(quotas)
    order = sorted(range(len(sizes)), key=lambda i: (-remainders[i], i))
    for i in order:
        if remaining <= 0:
            break
        if quotas[i] < sizes[i]:
            quotas[i] += 1
            remaining -= 1
    if remaining:
        # Defensive redistribution for pathological tiny/empty blocks.
        for i in range(len(sizes)):
            while remaining > 0 and quotas[i] < sizes[i]:
                quotas[i] += 1
                remaining -= 1
    if remaining != 0 or sum(quotas) != target:
        raise RuntimeError(
            f"Quota allocation failed: target={target}, got={sum(quotas)}, remaining={remaining}"
        )
    return quotas


def morton_block_fps_tensor(
    points_n3: torch.Tensor,
    target_points: int,
    *,
    block_size: int = 4096,
    fps_batch_blocks: int = 16,
    morton_bits: int = 10,
) -> torch.Tensor:
    """Deterministic Morton partition + exact per-block CUDA FPS.

    The selected count is exact.  Blocks are merged in Morton block order.
    This deliberately replaces million-point global FPS in formal.
    """
    if points_n3.ndim != 2 or points_n3.shape[1] != 3:
        raise ValueError(f"Expected [N,3], got {tuple(points_n3.shape)}")
    points_n3 = points_n3.contiguous().to(dtype=torch.float32)
    n = int(points_n3.shape[0])
    target = int(target_points)
    if target < 1:
        raise ValueError(f"target_points must be >=1, got {target}")
    if target > n:
        raise ValueError(f"FPS target {target} exceeds input {n}")
    if target == n:
        return points_n3.clone()
    block_size = max(2, int(block_size))
    fps_batch_blocks = max(1, int(fps_batch_blocks))

    from pc2ad_gradpu.models.pointops.functions import pointops

    codes = _morton_codes_3d(points_n3, bits=int(morton_bits))
    original_index = torch.arange(n, dtype=torch.int64, device=points_n3.device)
    # code <= 2^30 and n is million-scale, so the composite key remains int64-safe.
    composite = codes * int(n + 1) + original_index
    order = torch.argsort(composite)
    sorted_points = points_n3.index_select(0, order).contiguous()
    del codes, composite, order, original_index

    block_ranges: List[Tuple[int, int]] = [
        (start, min(n, start + block_size)) for start in range(0, n, block_size)
    ]
    block_sizes = [end - start for start, end in block_ranges]
    quotas = _proportional_block_quotas(block_sizes, target)
    selected_by_block: List[Optional[torch.Tensor]] = [None] * len(block_ranges)

    grouped: Dict[Tuple[int, int], List[int]] = {}
    for block_id, ((start, end), quota) in enumerate(zip(block_ranges, quotas)):
        size = end - start
        if quota == 0:
            selected_by_block[block_id] = sorted_points.new_empty((0, 3))
        elif quota == size:
            selected_by_block[block_id] = sorted_points[start:end]
        else:
            grouped.setdefault((size, quota), []).append(block_id)

    for (size, quota), block_ids in grouped.items():
        for offset in range(0, len(block_ids), fps_batch_blocks):
            ids = block_ids[offset : offset + fps_batch_blocks]
            batch = torch.stack(
                [sorted_points[block_ranges[i][0] : block_ranges[i][1]] for i in ids],
                dim=0,
            ).contiguous()  # [B,N,3]
            sample_idx = pointops.furthestsampling(batch, int(quota)).long()
            sampled = torch.gather(
                batch,
                1,
                sample_idx.unsqueeze(-1).expand(-1, -1, 3),
            ).contiguous()
            for local_i, block_id in enumerate(ids):
                selected_by_block[block_id] = sampled[local_i]
            del batch, sample_idx, sampled

    if any(item is None for item in selected_by_block):
        raise RuntimeError("Internal block FPS result is incomplete")
    result = torch.cat([item for item in selected_by_block if item is not None], dim=0).contiguous()
    if result.shape != (target, 3):
        raise RuntimeError(f"Block FPS count mismatch: got={tuple(result.shape)}, expected={(target,3)}")
    return result


def morton_block_fps_numpy(
    points_np: np.ndarray,
    target_points: int,
    device: str,
    *,
    block_size: int = 4096,
    fps_batch_blocks: int = 16,
    morton_bits: int = 10,
) -> np.ndarray:
    points = np.ascontiguousarray(points_np, dtype=np.float32)
    if points.shape[0] == int(target_points):
        return points.copy()
    pts_t = torch.from_numpy(points).to(device=device, dtype=torch.float32)
    sampled = morton_block_fps_tensor(
        pts_t,
        int(target_points),
        block_size=int(block_size),
        fps_batch_blocks=int(fps_batch_blocks),
        morton_bits=int(morton_bits),
    )
    return sampled.detach().cpu().numpy().astype(np.float32)


def _exact_cpu_knn_indices(
    context_n3: np.ndarray,
    query_n3: np.ndarray,
    k: int,
    *,
    n_jobs: int,
    query_chunk_size: int = 1024,
) -> np.ndarray:
    """Exact SciPy cKDTree query returning indices only."""
    context = np.ascontiguousarray(context_n3, dtype=np.float32)
    query = np.ascontiguousarray(query_n3, dtype=np.float32)
    if context.ndim != 2 or context.shape[1] != 3 or len(context) == 0:
        raise ValueError(f"Bad KNN context shape: {context.shape}")
    if query.ndim != 2 or query.shape[1] != 3:
        raise ValueError(f"Bad KNN query shape: {query.shape}")
    actual_k = min(int(k), int(context.shape[0]))
    tree = cKDTree(context, compact_nodes=True, balanced_tree=True)
    _, idx = _ckdtree_query(
        tree,
        query,
        k=actual_k,
        workers=int(n_jobs),
        query_chunk_size=int(query_chunk_size),
    )
    if actual_k == 1:
        idx = idx.reshape(-1, 1)
    result = np.ascontiguousarray(idx, dtype=np.int32)
    if actual_k < int(k):
        repeats = int(np.ceil(int(k) / max(1, actual_k)))
        result = np.tile(result, (1, repeats))[:, : int(k)]
        result = np.ascontiguousarray(result, dtype=np.int32)
    return result



class GradPUGPUFirstRuntime:
    """One-process, one-GPU frozen Candidate Generator runtime for formal."""

    def __init__(
        self,
        *,
        gradpu_root: Path,
        ckpt_path: Path,
        dataset_name: str,
        device: str = "cuda:0",
        fps_block_size: int = 4096,
        fps_batch_blocks: int = 16,
        patch_batch_size: int = 512,
        knn_jobs: int = 6,
        knn_query_chunk_size: int = 1024,
        morton_bits: int = 10,
    ) -> None:
        self.gradpu_root = Path(gradpu_root).resolve()
        self.ckpt_path = Path(ckpt_path).resolve()
        self.dataset_name = str(dataset_name)
        self.device = torch.device(device)
        self.fps_block_size = int(fps_block_size)
        self.fps_batch_blocks = int(fps_batch_blocks)
        self.patch_batch_size = int(patch_batch_size)
        self.knn_jobs = int(knn_jobs)
        self.knn_query_chunk_size = int(knn_query_chunk_size)
        self.morton_bits = int(morton_bits)
        self.last_profile: Dict[str, Any] = {}
        if self.device.type != "cuda":
            raise ValueError(f"Candidate Generator direct runtime requires CUDA, got {self.device}")
        if not self.gradpu_root.is_dir():
            raise FileNotFoundError(f"Grad-PU root not found: {self.gradpu_root}")
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Candidate Generator checkpoint not found: {self.ckpt_path}")
        _validate_gradpu_root(self.gradpu_root)
        torch.cuda.set_device(self.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

        from pc2ad_gradpu.models.P2PNet import P2PNet
        from pc2ad_gradpu.models.utils import get_knn_pts, normalize_point_cloud

        self.common = GradPUCommon(self.gradpu_root, self.dataset_name)
        self.args = self.common.args
        self.get_knn_pts = get_knn_pts
        self.normalize_point_cloud = normalize_point_cloud
        self.model = P2PNet(self.args).to(self.device)
        state_dict = torch.load(str(self.ckpt_path), map_location=self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        print(
            f"[CANDIDATE_DIRECT_READY] version={CANDIDATE_EXECUTION_VERSION} device={self.device} "
            f"fps_block={self.fps_block_size} fps_batch_blocks={self.fps_batch_blocks} "
            f"patch_batch={self.patch_batch_size} knn_jobs={self.knn_jobs}",
            flush=True,
        )

    def _block_fps(self, points_n3: torch.Tensor, target_points: int) -> torch.Tensor:
        return morton_block_fps_tensor(
            points_n3,
            int(target_points),
            block_size=self.fps_block_size,
            fps_batch_blocks=self.fps_batch_blocks,
            morton_bits=self.morton_bits,
        )

    def _midpoint_interpolate_blockfps(self, sparse_b3n: torch.Tensor, up_rate: int) -> torch.Tensor:
        from einops import rearrange, repeat

        pts_num = int(sparse_b3n.shape[-1])
        target = int(pts_num * int(up_rate))
        k = int(2 * int(up_rate))
        knn_pts = self.get_knn_pts(k, sparse_b3n, sparse_b3n)
        repeated = repeat(sparse_b3n, "b c n -> b c n k", k=k)
        mid = (knn_pts + repeated) * 0.5
        mid_n3 = rearrange(mid, "1 c n k -> (n k) c").contiguous()
        selected = self._block_fps(mid_n3, target)
        return rearrange(selected, "n c -> 1 c n").contiguous()

    def _refine_patch_batch(self, patch_b3k: torch.Tensor) -> torch.Tensor:
        original = patch_b3k.detach()
        updated = original.clone().detach().requires_grad_(True)
        with torch.no_grad():
            global_feats, local_feats = self.model.extract_feature(original)
        for _ in range(int(self.args.num_iterations)):
            if updated.grad is not None:
                updated.grad = None
            pred = self.model.regress_distance(original, updated, global_feats, local_feats)
            if bool(self.args.truncate_distance):
                pred = torch.clamp(pred, max=float(self.args.max_dist))
            loss = pred.mean()
            loss.backward()
            with torch.no_grad():
                updated_next = updated - float(self.args.test_step_size) * updated.grad
            updated = updated_next.detach().requires_grad_(True)
            del pred, loss, updated_next
        result = updated.detach()
        del updated, global_feats, local_feats
        return result

    def upsample_once(
        self,
        *,
        points_np: np.ndarray,
        up_rate: int,
        sample_tag: str,
        patch_batch_size: Optional[int] = None,
        fps_block_size: Optional[int] = None,
    ) -> np.ndarray:
        """Generate one full4x Candidate Generator cloud with GPU-first execution."""
        from einops import rearrange

        if int(up_rate) != 4:
            raise ValueError(f"formal formal path expects up_rate=4, got {up_rate}")
        points = np.ascontiguousarray(points_np, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(f"Bad input point cloud: {points.shape}")
        batch_size = max(1, int(patch_batch_size or self.patch_batch_size))
        old_block_size = self.fps_block_size
        if fps_block_size is not None:
            self.fps_block_size = max(2, int(fps_block_size))
        torch.cuda.reset_peak_memory_stats(self.device)
        profile: Dict[str, Any] = {
            "sample_tag": str(sample_tag),
            "input_points": int(len(points)),
            "up_rate": int(up_rate),
            "fps_block_size": int(self.fps_block_size),
            "fps_batch_blocks": int(self.fps_batch_blocks),
            "patch_batch_size": int(batch_size),
            "knn_jobs": int(self.knn_jobs),
        }
        total_start = time.perf_counter()
        try:
            _cuda_sync(self.device)
            t = time.perf_counter()
            input_n3 = torch.from_numpy(points).to(self.device, dtype=torch.float32)
            input_b3n = rearrange(input_n3, "n c -> 1 c n").contiguous()
            normalized, input_centroid, input_furthest = self.normalize_point_cloud(input_b3n)
            _cuda_sync(self.device)
            profile["h2d_normalize_seconds"] = time.perf_counter() - t

            t = time.perf_counter()
            interpolated = self._midpoint_interpolate_blockfps(normalized, int(up_rate))
            interpolated_n3 = rearrange(interpolated.squeeze(0), "c n -> n c").contiguous()
            output_points = int(interpolated_n3.shape[0])
            _cuda_sync(self.device)
            profile["midpoint_blockfps_seconds"] = time.perf_counter() - t

            patch_points = int(self.args.num_points) * 4
            sample_num = max(1, int(output_points / patch_points * int(self.args.patch_rate)))
            t = time.perf_counter()
            seed_n3 = self._block_fps(interpolated_n3, sample_num)
            _cuda_sync(self.device)
            profile["seed_blockfps_seconds"] = time.perf_counter() - t
            profile["seed_count"] = int(sample_num)
            profile["patch_points"] = int(patch_points)

            t = time.perf_counter()
            # CPU performs only exact spatial-tree index search.  Full patches stay on GPU.
            context_cpu = interpolated_n3.detach().cpu().numpy().astype(np.float32, copy=False)
            seed_cpu = seed_n3.detach().cpu().numpy().astype(np.float32, copy=False)
            knn_idx = _exact_cpu_knn_indices(
                context_cpu,
                seed_cpu,
                patch_points,
                n_jobs=self.knn_jobs,
                query_chunk_size=self.knn_query_chunk_size,
            )
            profile["knn_index_seconds"] = time.perf_counter() - t
            profile["knn_index_bytes"] = int(knn_idx.nbytes)
            del context_cpu, seed_cpu, seed_n3

            t = time.perf_counter()
            updated_parts: List[torch.Tensor] = []
            for start in range(0, sample_num, batch_size):
                end = min(sample_num, start + batch_size)
                idx_t = torch.from_numpy(knn_idx[start:end]).to(
                    self.device, dtype=torch.int64, non_blocking=True
                )
                patches_bk3 = interpolated_n3[idx_t]
                patches_b3k = patches_bk3.permute(0, 2, 1).contiguous()
                patches_norm, centroid, furthest = self.normalize_point_cloud(patches_b3k)
                refined_norm = self._refine_patch_batch(patches_norm)
                refined = centroid + refined_norm * furthest
                updated_parts.append(refined.detach())
                del idx_t, patches_bk3, patches_b3k, patches_norm, centroid, furthest, refined_norm, refined
            del knn_idx
            updated_full = torch.cat(updated_parts, dim=0).contiguous()
            del updated_parts
            _cuda_sync(self.device)
            profile["patch_gather_refine_seconds"] = time.perf_counter() - t

            t = time.perf_counter()
            merged_n3 = rearrange(updated_full, "b c k -> (b k) c").contiguous()
            final_normalized_n3 = self._block_fps(merged_n3, output_points)
            final_b3n = rearrange(final_normalized_n3, "n c -> 1 c n").contiguous()
            final_b3n.mul_(input_furthest).add_(input_centroid)
            final_n3 = rearrange(final_b3n.squeeze(0), "c n -> n c").contiguous()
            _cuda_sync(self.device)
            profile["merge_blockfps_inverse_seconds"] = time.perf_counter() - t

            t = time.perf_counter()
            result = final_n3.detach().cpu().numpy().astype(np.float32)
            profile["d2h_seconds"] = time.perf_counter() - t
            if result.shape != (len(points) * int(up_rate), 3):
                raise RuntimeError(
                    f"Candidate Generator direct output mismatch: got={result.shape}, "
                    f"expected={(len(points) * int(up_rate), 3)}"
                )
            if not np.isfinite(result).all():
                raise RuntimeError("Candidate Generator direct output contains NaN/Inf")
            profile["output_points"] = int(len(result))
            profile["peak_allocated_gb"] = float(torch.cuda.max_memory_allocated(self.device) / 1024**3)
            profile["total_seconds"] = time.perf_counter() - total_start
            self.last_profile = profile
            print(
                "[CANDIDATE_DIRECT_PROFILE] "
                + " ".join(
                    f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}"
                    for key, value in profile.items()
                    if key not in {"sample_tag"}
                )
                + f" sample={sample_tag}",
                flush=True,
            )
            return result
        finally:
            self.fps_block_size = old_block_size

    def fps_select_numpy(self, points_np: np.ndarray, target_points: int, device: Optional[str] = None) -> np.ndarray:
        return morton_block_fps_numpy(
            points_np,
            int(target_points),
            str(device or self.device),
            block_size=self.fps_block_size,
            fps_batch_blocks=self.fps_batch_blocks,
            morton_bits=self.morton_bits,
        )

    def close(self) -> None:
        try:
            del self.model
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_gpufirst_runtime(
    *,
    gradpu_root: Path,
    ckpt_path: Path,
    dataset_name: str,
    device: str = "cuda:0",
    fps_block_size: int = 4096,
    fps_batch_blocks: int = 16,
    patch_batch_size: int = 512,
    knn_jobs: int = 6,
    knn_query_chunk_size: int = 1024,
    morton_bits: int = 10,
) -> GradPUGPUFirstRuntime:
    return GradPUGPUFirstRuntime(
        gradpu_root=gradpu_root,
        ckpt_path=ckpt_path,
        dataset_name=dataset_name,
        device=device,
        fps_block_size=fps_block_size,
        fps_batch_blocks=fps_batch_blocks,
        patch_batch_size=patch_batch_size,
        knn_jobs=knn_jobs,
        knn_query_chunk_size=knn_query_chunk_size,
        morton_bits=morton_bits,
    )


def stop_gpufirst_runtime(runtime: Optional[GradPUGPUFirstRuntime]) -> None:
    if runtime is not None:
        runtime.close()


def single_gpu_gradpu_upsample_gpufirst(
    *,
    runtime: GradPUGPUFirstRuntime,
    points_np: np.ndarray,
    up_rate: int,
    sample_tag: str,
    patch_batch_size: Optional[int] = None,
    fps_block_size: Optional[int] = None,
) -> np.ndarray:
    return runtime.upsample_once(
        points_np=points_np,
        up_rate=up_rate,
        sample_tag=sample_tag,
        patch_batch_size=patch_batch_size,
        fps_block_size=fps_block_size,
    )

def split_numpy_into_chunks(array: np.ndarray, num_chunks: int) -> List[np.ndarray]:
    chunks = np.array_split(array, num_chunks, axis=0)
    return [chunk for chunk in chunks if chunk.shape[0] > 0]


def prepare_patch_chunks_for_multi_gpu(
    points_np: np.ndarray,
    up_rate: int,
    gradpu_root: Path,
    dataset_name: str,
    master_device: str,
    num_gpus: int,
) -> Dict:
    common = GradPUCommon(gradpu_root=gradpu_root, dataset_name=dataset_name)
    args = common.args
    args.up_rate = int(up_rate)

    with torch.no_grad():
        input_pcd = torch.from_numpy(points_np).float().to(master_device)
        input_pcd = common.rearrange(input_pcd, "n c -> c n").contiguous().unsqueeze(0)

        input_pcd, input_centroid, input_furthest_distance = common.normalize_point_cloud(input_pcd)
        interpolated_pcd = common.midpoint_interpolate(args, input_pcd)

        pcd_pts_num = interpolated_pcd.shape[-1]
        patch_pts_num = args.num_points * 4
        sample_num = int(pcd_pts_num / patch_pts_num * args.patch_rate)
        if sample_num <= 0:
            sample_num = 1

        seed = common.FPS(interpolated_pcd, sample_num)
        patches = common.extract_knn_patch(patch_pts_num, interpolated_pcd, seed)
        patches, patch_centroid, patch_furthest_distance = common.normalize_point_cloud(patches)

        patches_np = patches.detach().cpu().numpy().astype(np.float32)
        patch_centroid_np = patch_centroid.detach().cpu().numpy().astype(np.float32)
        patch_furthest_np = patch_furthest_distance.detach().cpu().numpy().astype(np.float32)
        input_centroid_np = input_centroid.detach().cpu().numpy().astype(np.float32)
        input_furthest_np = input_furthest_distance.detach().cpu().numpy().astype(np.float32)
        output_pts_num = int(interpolated_pcd.shape[-1])

    chunks_patches = split_numpy_into_chunks(patches_np, num_gpus)
    chunks_centroid = split_numpy_into_chunks(patch_centroid_np, num_gpus)
    chunks_furthest = split_numpy_into_chunks(patch_furthest_np, num_gpus)

    return {
        "chunks_patches": chunks_patches,
        "chunks_centroid": chunks_centroid,
        "chunks_furthest": chunks_furthest,
        "output_pts_num": output_pts_num,
        "input_centroid_np": input_centroid_np,
        "input_furthest_np": input_furthest_np,
    }


def prepare_patch_chunks_for_multi_gpu_cpu_parallel(
    points_np: np.ndarray,
    up_rate: int,
    gradpu_root: Path,
    dataset_name: str,
    master_device: str,
    num_gpus: int,
    prepare_workers: int = 10,
    prepare_chunk_size: int = 1024,
) -> Dict:
    """CPU-parallel replacement for the patch extraction part of Candidate Generator prepare.

    This function preserves the original Candidate Generator global candidate initialization:
      input -> normalize_point_cloud -> midpoint_interpolate -> FPS seeds.

    Only the expensive per-seed KNN patch materialization and patch normalization
    are moved from the single reference helper into CPU thread chunks. Returned
    keys and array shapes match prepare_patch_chunks_for_multi_gpu(), so the
    existing persistent GPU refinement workers and merge/finalize code can remain
    unchanged.
    """
    t_total = time.perf_counter()
    common = GradPUCommon(gradpu_root=gradpu_root, dataset_name=dataset_name)
    args = common.args
    args.up_rate = int(up_rate)
    prepare_workers = max(1, int(prepare_workers))
    prepare_chunk_size = max(1, int(prepare_chunk_size))

    with torch.no_grad():
        t_cuda_base = time.perf_counter()
        input_pcd = torch.from_numpy(points_np).float().to(master_device)
        input_pcd = common.rearrange(input_pcd, "n c -> c n").contiguous().unsqueeze(0)

        input_pcd, input_centroid, input_furthest_distance = common.normalize_point_cloud(input_pcd)
        interpolated_pcd = common.midpoint_interpolate(args, input_pcd)

        pcd_pts_num = interpolated_pcd.shape[-1]
        patch_pts_num = args.num_points * 4
        sample_num = int(pcd_pts_num / patch_pts_num * args.patch_rate)
        if sample_num <= 0:
            sample_num = 1

        seed = common.FPS(interpolated_pcd, sample_num)

        # Convert to CPU numpy. Shapes:
        #   interpolated_xyz: [N, 3]
        #   seed_xyz:         [S, 3]
        interpolated_xyz = common.rearrange(
            interpolated_pcd.squeeze(0), "c n -> n c"
        ).detach().cpu().numpy().astype(np.float32)
        seed_xyz = common.rearrange(
            seed.squeeze(0), "c n -> n c"
        ).detach().cpu().numpy().astype(np.float32)

        input_centroid_np = input_centroid.detach().cpu().numpy().astype(np.float32)
        input_furthest_np = input_furthest_distance.detach().cpu().numpy().astype(np.float32)
        output_pts_num = int(interpolated_pcd.shape[-1])
        cuda_base_seconds = time.perf_counter() - t_cuda_base

    if seed_xyz.ndim != 2 or seed_xyz.shape[1] != 3:
        raise RuntimeError(f"Bad seed_xyz shape in cpu_parallel prepare: {seed_xyz.shape}")
    if interpolated_xyz.ndim != 2 or interpolated_xyz.shape[1] != 3:
        raise RuntimeError(f"Bad interpolated_xyz shape in cpu_parallel prepare: {interpolated_xyz.shape}")

    t_fit = time.perf_counter()
    nn = NearestNeighbors(n_neighbors=int(patch_pts_num), algorithm="auto", n_jobs=1)
    nn.fit(interpolated_xyz)
    fit_seconds = time.perf_counter() - t_fit

    ranges = []
    for start in range(0, int(seed_xyz.shape[0]), prepare_chunk_size):
        end = min(int(seed_xyz.shape[0]), start + prepare_chunk_size)
        ranges.append((len(ranges), start, end))

    def _prepare_one_range(chunk_id: int, start: int, end: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q = seed_xyz[start:end]
        indices = nn.kneighbors(q, return_distance=False)
        # [B, K, 3] -> [B, 3, K], matching Grad-PU patch tensor convention.
        patches_bkc = interpolated_xyz[indices]
        patches = np.ascontiguousarray(np.transpose(patches_bkc, (0, 2, 1)), dtype=np.float32)
        centroid = patches.mean(axis=2, keepdims=True).astype(np.float32)
        centered = patches - centroid
        dist = np.sqrt(np.sum(centered * centered, axis=1, keepdims=True))
        furthest = np.max(dist, axis=2, keepdims=True).astype(np.float32)
        furthest = np.maximum(furthest, np.float32(1e-12))
        patches_norm = (centered / furthest).astype(np.float32)
        return {
            "chunk_id": int(chunk_id),
            "start": int(start),
            "end": int(end),
            "patches": np.ascontiguousarray(patches_norm, dtype=np.float32),
            "centroid": np.ascontiguousarray(centroid, dtype=np.float32),
            "furthest": np.ascontiguousarray(furthest, dtype=np.float32),
            "seconds": float(time.perf_counter() - t0),
        }

    t_cpu = time.perf_counter()
    if prepare_workers == 1 or len(ranges) <= 1:
        prepared = [_prepare_one_range(*r) for r in ranges]
    else:
        prepared = []
        with ThreadPoolExecutor(max_workers=prepare_workers, thread_name_prefix="candidate_module-cpuprep") as ex:
            futures = [ex.submit(_prepare_one_range, *r) for r in ranges]
            for fut in as_completed(futures):
                prepared.append(fut.result())
    cpu_prepare_seconds = time.perf_counter() - t_cpu

    prepared.sort(key=lambda x: int(x["chunk_id"]))
    patches_np = np.concatenate([x["patches"] for x in prepared], axis=0).astype(np.float32)
    patch_centroid_np = np.concatenate([x["centroid"] for x in prepared], axis=0).astype(np.float32)
    patch_furthest_np = np.concatenate([x["furthest"] for x in prepared], axis=0).astype(np.float32)

    if patches_np.shape[0] != seed_xyz.shape[0]:
        raise RuntimeError(
            f"CPU patch prepare count mismatch: patches={patches_np.shape[0]}, seeds={seed_xyz.shape[0]}"
        )
    if patches_np.ndim != 3 or patches_np.shape[1] != 3:
        raise RuntimeError(f"Bad patches_np shape after CPU prepare: {patches_np.shape}")

    chunks_patches = split_numpy_into_chunks(patches_np, num_gpus)
    chunks_centroid = split_numpy_into_chunks(patch_centroid_np, num_gpus)
    chunks_furthest = split_numpy_into_chunks(patch_furthest_np, num_gpus)
    total_seconds = time.perf_counter() - t_total
    slowest_chunk = max((float(x["seconds"]) for x in prepared), default=0.0)

    print(
        f"[CANDIDATE_CPUPREP] seeds={seed_xyz.shape[0]} patch_pts={patch_pts_num} "
        f"cpu_chunks={len(ranges)} out_chunks={len(chunks_patches)} workers={prepare_workers} "
        f"cuda_base={cuda_base_seconds:.2f}s fit={fit_seconds:.2f}s "
        f"cpu_prepare={cpu_prepare_seconds:.2f}s slowest_cpu_chunk={slowest_chunk:.2f}s "
        f"total={total_seconds:.2f}s",
        flush=True,
    )

    return {
        "chunks_patches": chunks_patches,
        "chunks_centroid": chunks_centroid,
        "chunks_furthest": chunks_furthest,
        "output_pts_num": output_pts_num,
        "input_centroid_np": input_centroid_np,
        "input_furthest_np": input_furthest_np,
    }


def merge_updated_chunks_and_finalize(
    updated_patch_chunks: List[np.ndarray],
    output_pts_num: int,
    input_centroid_np: np.ndarray,
    input_furthest_np: np.ndarray,
    gradpu_root: Path,
    master_device: str,
) -> np.ndarray:
    _validate_gradpu_root(gradpu_root)
    from einops import rearrange
    from pc2ad_gradpu.models.utils import FPS

    updated_patch_full = np.concatenate(updated_patch_chunks, axis=0).astype(np.float32)
    updated_patch_full_t = torch.from_numpy(updated_patch_full).float().to(master_device)

    updated_pcd = rearrange(updated_patch_full_t, "b c n -> c (b n)").contiguous()
    updated_pcd = FPS(updated_pcd.unsqueeze(0), output_pts_num)

    input_centroid = torch.from_numpy(input_centroid_np).float().to(master_device)
    input_furthest = torch.from_numpy(input_furthest_np).float().to(master_device)

    # In-place global inverse transform. Same formula, less temporary allocation.
    updated_pcd.mul_(input_furthest)
    updated_pcd.add_(input_centroid)
    updated_pcd = rearrange(updated_pcd.squeeze(0), "c n -> n c").contiguous()

    return updated_pcd.detach().cpu().numpy().astype(np.float32)


def build_fps_selector(
    gradpu_root: Path,
    block_size: int = 4096,
    fps_batch_blocks: int = 16,
    morton_bits: int = 10,
):
    """formal deterministic Morton-block FPS selector used by Candidate Generator dual-pool logic."""
    _validate_gradpu_root(gradpu_root)

    def fps_select(points_np: np.ndarray, target_points: int, device: str) -> np.ndarray:
        return morton_block_fps_numpy(
            points_np,
            int(target_points),
            device,
            block_size=int(block_size),
            fps_batch_blocks=int(fps_batch_blocks),
            morton_bits=int(morton_bits),
        )

    return fps_select


def patch_worker_loop(
    worker_rank: int,
    gpu_id: int,
    gradpu_root_str: str,
    ckpt_path_str: str,
    dataset_name: str,
    input_queue,
    output_queue,
):
    pid = os.getpid()
    device = f"cuda:{gpu_id}"

    try:
        print(f"[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 启动中，准备常驻加载模型。", flush=True)
        torch.cuda.set_device(gpu_id)

        gradpu_root = Path(gradpu_root_str)
        ckpt_path = Path(ckpt_path_str)
        _validate_gradpu_root(gradpu_root)

        from pc2ad_gradpu.models.P2PNet import P2PNet
        from pc2ad_gradpu.args.pu1k_args import parse_pu1k_args
        from pc2ad_gradpu.args.pugan_args import parse_pugan_args

        old_argv = sys.argv[:]
        try:
            sys.argv = [old_argv[0]]
            if dataset_name == "pu1k":
                args = parse_pu1k_args()
            elif dataset_name == "pugan":
                args = parse_pugan_args()
            else:
                raise ValueError("dataset_name 只能是 pu1k 或 pugan")
        finally:
            sys.argv = old_argv

        model = P2PNet(args).to(device)
        state_dict = torch.load(str(ckpt_path), map_location=device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        for param in model.parameters():
            param.requires_grad = False

        output_queue.put({
            "type": "worker_ready",
            "ok": True,
            "worker_rank": worker_rank,
            "gpu_id": gpu_id,
            "pid": pid,
        })
        print(f"[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 已常驻，就绪。", flush=True)

    except Exception as e:
        output_queue.put({
            "type": "worker_ready",
            "ok": False,
            "worker_rank": worker_rank,
            "gpu_id": gpu_id,
            "pid": pid,
            "error": f"{e}\\n{traceback.format_exc()}",
        })
        print(f"[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 启动失败 | 错误={e}", flush=True)
        return

    while True:
        task = input_queue.get()
        if task is None:
            print(f"[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 收到退出信号，准备结束。", flush=True)
            break

        chunk_index = int(task["chunk_index"])
        sample_tag = str(task["sample_tag"])
        patches_np = task["patches_np"]
        centroid_np = task["centroid_np"]
        furthest_np = task["furthest_np"]

        try:
            patch_chunk = torch.from_numpy(patches_np).float().to(device)
            centroid_chunk = torch.from_numpy(centroid_np).float().to(device)
            furthest_chunk = torch.from_numpy(furthest_np).float().to(device)

            updated_patch = patch_chunk.clone()
            updated_patch.requires_grad = True

            with torch.no_grad():
                global_feats, local_feats = model.extract_feature(patch_chunk)

            for _ in range(args.num_iterations):
                if updated_patch.grad is not None:
                    updated_patch.grad.zero_()

                pred_p2p = model.regress_distance(patch_chunk, updated_patch, global_feats, local_feats)
                if args.truncate_distance is True:
                    pred_p2p = torch.clamp(pred_p2p, max=args.max_dist)

                loss = pred_p2p.mean()
                loss.backward()

                with torch.no_grad():
                    gradient = updated_patch.grad.detach()
                    updated_patch = updated_patch - args.test_step_size * gradient

                updated_patch = updated_patch.detach().requires_grad_(True)
                del pred_p2p, loss, gradient

            updated_patch = centroid_chunk + updated_patch * furthest_chunk
            updated_patch_np = updated_patch.detach().cpu().numpy().astype(np.float32)

            output_queue.put({
                "type": "chunk_result",
                "ok": True,
                "chunk_index": chunk_index,
                "worker_rank": worker_rank,
                "gpu_id": gpu_id,
                "sample_tag": sample_tag,
                "updated_patch_np": updated_patch_np,
            })

            del patch_chunk, centroid_chunk, furthest_chunk, updated_patch, global_feats, local_feats
            cleanup_cuda(f"worker {worker_rank} finished {sample_tag}")

        except Exception as e:
            output_queue.put({
                "type": "chunk_result",
                "ok": False,
                "chunk_index": chunk_index,
                "worker_rank": worker_rank,
                "gpu_id": gpu_id,
                "sample_tag": sample_tag,
                "error": f"{e}\\n{traceback.format_exc()}",
            })

        finally:
            cleanup_cuda(f"worker {worker_rank} finally")

    try:
        del model
    except Exception:
        pass
    cleanup_cuda(f"worker {worker_rank} exit")


def start_patch_workers(
    gradpu_root: Path,
    ckpt_path: Path,
    dataset_name: str,
    gpu_ids: List[int],
) -> Dict:
    if len(gpu_ids) == 0:
        raise ValueError("至少需要一张 GPU")

    ctx = mp.get_context("spawn")
    output_queue = ctx.Queue()
    input_queues = []
    processes = []

    for worker_rank, gpu_id in enumerate(gpu_ids):
        input_queue = ctx.Queue()
        p = ctx.Process(
            target=patch_worker_loop,
            args=(
                worker_rank,
                gpu_id,
                str(gradpu_root),
                str(ckpt_path),
                dataset_name,
                input_queue,
                output_queue,
            ),
        )
        p.start()
        input_queues.append(input_queue)
        processes.append(p)

    ready_results = []
    for _ in range(len(gpu_ids)):
        msg = output_queue.get()
        ready_results.append(msg)

    failed = [x for x in ready_results if (x.get("type") != "worker_ready") or (not x.get("ok", False))]
    if failed:
        try:
            for q in input_queues:
                q.put(None)
        except Exception:
            pass

        for p in processes:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
                p.join()

        errors = "\n\n".join(
            [f"[worker_rank {x.get('worker_rank')} | gpu {x.get('gpu_id')}]\n{x.get('error', '未知错误')}" for x in failed]
        )
        raise RuntimeError(f"常驻 worker 启动失败:\n{errors}")

    ready_results = sorted(ready_results, key=lambda x: int(x["worker_rank"]))
    for x in ready_results:
        print(f"[Main] 常驻 worker 就绪 | worker_rank={x['worker_rank']} | gpu={x['gpu_id']} | pid={x['pid']}", flush=True)

    return {
        "ctx": ctx,
        "gpu_ids": gpu_ids,
        "input_queues": input_queues,
        "output_queue": output_queue,
        "processes": processes,
    }


def stop_patch_workers(worker_pool: Dict) -> None:
    if worker_pool is None:
        return

    for q in worker_pool["input_queues"]:
        try:
            q.put(None)
        except Exception:
            pass

    for p in worker_pool["processes"]:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
            p.join()


def multi_gpu_gradpu_upsample_once(
    points_np: np.ndarray,
    up_rate: int,
    gradpu_root: Path,
    dataset_name: str,
    worker_pool: Dict,
    sample_tag: str,
) -> np.ndarray:
    gpu_ids = worker_pool["gpu_ids"]
    input_queues = worker_pool["input_queues"]
    output_queue = worker_pool["output_queue"]

    if len(gpu_ids) == 0:
        raise ValueError("至少需要一张 GPU")

    master_gpu = worker_pool["gpu_ids"][0]
    master_device = f"cuda:{master_gpu}"

    prep = prepare_patch_chunks_for_multi_gpu(
        points_np=points_np,
        up_rate=up_rate,
        gradpu_root=gradpu_root,
        dataset_name=dataset_name,
        master_device=master_device,
        num_gpus=len(gpu_ids),
    )

    chunks_patches = prep["chunks_patches"]
    chunks_centroid = prep["chunks_centroid"]
    chunks_furthest = prep["chunks_furthest"]
    num_chunks = len(chunks_patches)

    print(
        f"[Main] 当前样本切成 {num_chunks} 个 patch 分块，将在 {min(len(gpu_ids), num_chunks)} 张卡上并行更新。 | sample={sample_tag}",
        flush=True,
    )

    for chunk_index in range(num_chunks):
        worker_rank = chunk_index % len(input_queues)
        input_queues[worker_rank].put({
            "chunk_index": chunk_index,
            "sample_tag": sample_tag,
            "patches_np": chunks_patches[chunk_index],
            "centroid_np": chunks_centroid[chunk_index],
            "furthest_np": chunks_furthest[chunk_index],
        })

    results = []
    for _ in range(num_chunks):
        msg = output_queue.get()
        if msg.get("type") != "chunk_result":
            raise RuntimeError(f"收到异常消息类型: {msg}")
        if msg.get("sample_tag") != sample_tag:
            raise RuntimeError(f"收到不属于当前样本的结果: current_sample={sample_tag}, got_sample={msg.get('sample_tag')}")
        results.append(msg)

    failed = [r for r in results if not r["ok"]]
    if failed:
        errors = "\n\n".join(
            [f"[chunk {r['chunk_index']} | worker_rank {r['worker_rank']} | gpu {r['gpu_id']}]\n{r['error']}" for r in failed]
        )
        raise RuntimeError(f"多卡 patch 更新失败:\n{errors}")

    results = sorted(results, key=lambda x: x["chunk_index"])
    updated_patch_chunks = [r["updated_patch_np"] for r in results]

    upsampled_np = merge_updated_chunks_and_finalize(
        updated_patch_chunks=updated_patch_chunks,
        output_pts_num=prep["output_pts_num"],
        input_centroid_np=prep["input_centroid_np"],
        input_furthest_np=prep["input_furthest_np"],
        gradpu_root=gradpu_root,
        master_device=master_device,
    )

    return upsampled_np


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

    if len(valid_classes) == 0:
        raise RuntimeError("没有找到可用的小类。")

    return valid_classes



def _compute_mean_nn_distance(points: np.ndarray) -> float:
    points = np.ascontiguousarray(points, dtype=np.float32)
    if points.shape[0] < 2:
        return 1e-6
    tree, workers, query_chunk = _get_anchor_tree(points)
    distances, _ = _ckdtree_query(
        tree,
        points,
        k=2,
        workers=workers,
        query_chunk_size=query_chunk,
    )
    mean_nn = float(np.mean(np.asarray(distances, dtype=np.float64)[:, 1]))
    return max(1e-6, mean_nn)



def _compute_local_scales(points: np.ndarray, local_k: int) -> np.ndarray:
    points = np.ascontiguousarray(points, dtype=np.float32)
    if points.shape[0] <= 1:
        return np.ones((points.shape[0],), dtype=np.float32) * 1e-6
    k = min(max(2, int(local_k)), points.shape[0])
    tree, workers, query_chunk = _get_anchor_tree(points)
    distances, _ = _ckdtree_query(
        tree,
        points,
        k=k,
        workers=workers,
        query_chunk_size=query_chunk,
    )
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim == 1 or distances.shape[1] <= 1:
        scales = np.full((points.shape[0],), _compute_mean_nn_distance(points), dtype=np.float32)
    else:
        scales = np.mean(distances[:, 1:], axis=1).astype(np.float32)
    return np.maximum(scales, 1e-6)



def _nearest_original_info(original_points: np.ndarray, candidate_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    candidates = np.ascontiguousarray(candidate_points, dtype=np.float32)
    if candidates.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    tree, workers, query_chunk = _get_anchor_tree(original_points)
    distances, indices = _ckdtree_query(
        tree,
        candidates,
        k=1,
        workers=workers,
        query_chunk_size=query_chunk,
    )
    return (
        np.asarray(distances).reshape(-1).astype(np.float32),
        np.asarray(indices).reshape(-1).astype(np.int64),
    )



def _voxel_deduplicate(points: np.ndarray, voxel_radius: float) -> np.ndarray:
    if points.shape[0] == 0:
        return points.astype(np.float32)
    voxel_radius = max(float(voxel_radius), 1e-6)
    keys = np.floor(points / voxel_radius).astype(np.int64)
    _, keep_idx = np.unique(keys, axis=0, return_index=True)
    keep_idx = np.sort(keep_idx)
    return points[keep_idx].astype(np.float32)


def _global_band_filter(
    original_points: np.ndarray,
    candidate_points: np.ndarray,
    near_alpha: float,
    far_alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    distances, nearest_idx = _nearest_original_info(original_points, candidate_points)
    mean_nn = _compute_mean_nn_distance(original_points)
    near_thr = max(1e-6, float(near_alpha) * mean_nn)
    far_thr = max(near_thr + 1e-6, float(far_alpha) * mean_nn)
    mask = (distances >= near_thr) & (distances <= far_thr)
    return candidate_points[mask].astype(np.float32), distances[mask], nearest_idx[mask]


def _local_scale_band_filter(
    original_points: np.ndarray,
    candidate_points: np.ndarray,
    near_alpha: float,
    far_alpha: float,
    local_k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    distances, nearest_idx = _nearest_original_info(original_points, candidate_points)
    local_scales = _compute_local_scales(original_points, local_k)
    near_thr = np.maximum(local_scales[nearest_idx] * float(near_alpha), 1e-6)
    far_thr = np.maximum(local_scales[nearest_idx] * float(far_alpha), near_thr + 1e-6)
    mask = (distances >= near_thr) & (distances <= far_thr)
    return candidate_points[mask].astype(np.float32), distances[mask], nearest_idx[mask]


def _build_region_info(original_points: np.ndarray, voxel_size: float) -> Dict:
    voxel_size = max(float(voxel_size), 1e-6)
    voxel_keys = np.floor(original_points / voxel_size).astype(np.int64)
    unique_keys, inverse, counts = np.unique(voxel_keys, axis=0, return_inverse=True, return_counts=True)
    return {
        "voxel_size": voxel_size,
        "unique_keys": unique_keys,
        "orig_region_ids": inverse.astype(np.int64),
        "region_counts": counts.astype(np.int64),
    }


def _assign_candidates_to_regions(nearest_original_idx: np.ndarray, region_info: Dict) -> np.ndarray:
    if nearest_original_idx.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    return region_info["orig_region_ids"][nearest_original_idx].astype(np.int64)


def _allocate_region_budgets(region_counts: np.ndarray, total_budget: int) -> np.ndarray:
    region_counts = region_counts.astype(np.float64)
    if region_counts.sum() <= 0 or total_budget <= 0:
        return np.zeros_like(region_counts, dtype=np.int64)
    raw = region_counts / region_counts.sum() * float(total_budget)
    base = np.floor(raw).astype(np.int64)
    remain = int(total_budget - base.sum())
    if remain > 0:
        frac = raw - base
        order = np.argsort(-frac)
        for idx in order[:remain]:
            base[idx] += 1
    return base.astype(np.int64)


def _fps_or_all(points: np.ndarray, target: int, fps_select, device: str) -> np.ndarray:
    if target <= 0 or points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if points.shape[0] <= target:
        return points.astype(np.float32)
    return fps_select(points.astype(np.float32), int(target), device=device)


def _complete_selection(
    selected_points: np.ndarray,
    original_points: np.ndarray,
    backup_points: np.ndarray,
    new_count: int,
    fps_select,
    device: str,
    dedup_radius: float,
) -> np.ndarray:
    dedup_radius = max(float(dedup_radius), 1e-6)
    if selected_points.shape[0] > 0:
        selected_points = _voxel_deduplicate(selected_points, dedup_radius)
    else:
        selected_points = np.zeros((0, 3), dtype=np.float32)

    if selected_points.shape[0] >= new_count:
        return _fps_or_all(selected_points, new_count, fps_select, device)

    if backup_points.shape[0] == 0:
        raise RuntimeError("候选新点为空，无法补齐到目标点数。")

    # remove points too close to original points using the same dedup radius
    dist_to_orig, _ = _nearest_original_info(original_points, backup_points)
    backup = backup_points[dist_to_orig > dedup_radius * 0.5].astype(np.float32)
    if backup.shape[0] == 0:
        backup = backup_points.astype(np.float32)

    if selected_points.shape[0] > 0:
        sel_keys = set(map(tuple, np.floor(selected_points / dedup_radius).astype(np.int64)))
        backup_keys = np.floor(backup / dedup_radius).astype(np.int64)
        keep = [i for i, k in enumerate(backup_keys) if tuple(k) not in sel_keys]
        if len(keep) > 0:
            backup = backup[keep]

    merged = np.concatenate([selected_points, backup], axis=0).astype(np.float32)
    merged = _voxel_deduplicate(merged, dedup_radius)

    if merged.shape[0] < new_count:
        dist_all, _ = _nearest_original_info(original_points, backup_points)
        order = np.argsort(-dist_all)
        extra = backup_points[order].astype(np.float32)
        merged = np.concatenate([merged, extra], axis=0).astype(np.float32)
        merged = _voxel_deduplicate(merged, dedup_radius)
        if merged.shape[0] < new_count:
            merged = np.concatenate([merged, backup_points.astype(np.float32)], axis=0)

    if merged.shape[0] < new_count:
        raise RuntimeError(f"补齐后仍不足目标点数: got={merged.shape[0]}, expected={new_count}")

    return _fps_or_all(merged.astype(np.float32), new_count, fps_select, device)


def _select_dual_threshold_global_fps(
    original_points: np.ndarray,
    upsampled_points: np.ndarray,
    new_count: int,
    fps_select,
    device: str,
    near_alpha: float,
    far_alpha: float,
    dedup_alpha: float,
) -> np.ndarray:
    band_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    dedup_radius = max(1e-6, dedup_alpha * _compute_mean_nn_distance(original_points))
    band_points = _voxel_deduplicate(band_points, dedup_radius)
    return _complete_selection(band_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _select_region_balanced_from_candidates(
    original_points: np.ndarray,
    candidate_points: np.ndarray,
    nearest_idx: np.ndarray,
    new_count: int,
    fps_select,
    device: str,
    dedup_radius: float,
    region_voxel_alpha: float,
    backup_points: np.ndarray,
) -> np.ndarray:
    mean_nn = _compute_mean_nn_distance(original_points)
    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)
    region_ids = _assign_candidates_to_regions(nearest_idx, region_info)
    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)

    selected_parts = []
    leftovers = []
    for rid in range(len(budgets)):
        pts = candidate_points[region_ids == rid]
        if pts.shape[0] == 0:
            continue
        pts = _voxel_deduplicate(pts, dedup_radius)
        budget = int(budgets[rid])
        take = min(budget, pts.shape[0])
        if take > 0:
            chosen = _fps_or_all(pts, take, fps_select, device)
            selected_parts.append(chosen)
        if pts.shape[0] > take:
            leftovers.append(pts)

    selected = np.concatenate(selected_parts, axis=0).astype(np.float32) if selected_parts else np.zeros((0, 3), dtype=np.float32)
    if leftovers:
        backup = np.concatenate([backup_points.astype(np.float32)] + leftovers, axis=0).astype(np.float32)
    else:
        backup = backup_points.astype(np.float32)
    return _complete_selection(selected, original_points, backup, new_count, fps_select, device, dedup_radius)



def _exclude_by_voxel(points: np.ndarray, existing_points: np.ndarray, dedup_radius: float) -> np.ndarray:
    if points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if existing_points.shape[0] == 0:
        return points.astype(np.float32)
    keys_existing = set(map(tuple, np.floor(existing_points / dedup_radius).astype(np.int64)))
    keys_points = np.floor(points / dedup_radius).astype(np.int64)
    keep = [i for i, k in enumerate(keys_points) if tuple(k) not in keys_existing]
    if len(keep) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return points[keep].astype(np.float32)


def _region_neighbors(region_info: Dict) -> Dict[int, List[int]]:
    keys = region_info["unique_keys"]
    key_to_idx = {tuple(k.tolist()): int(i) for i, k in enumerate(keys)}
    neighbors: Dict[int, List[int]] = {}
    offsets = [-1, 0, 1]
    for i, key in enumerate(keys):
        cur = []
        base = tuple(key.tolist())
        for dx in offsets:
            for dy in offsets:
                for dz in offsets:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nb = (base[0] + dx, base[1] + dy, base[2] + dz)
                    if nb in key_to_idx:
                        cur.append(key_to_idx[nb])
        neighbors[int(i)] = sorted(set(cur))
    return neighbors


def _select_local_refill(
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
) -> np.ndarray:
    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    dedup_radius = max(1e-6, dedup_alpha * _compute_mean_nn_distance(original_points))
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    relaxed_points, _, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
    relaxed_points = _voxel_deduplicate(relaxed_points, dedup_radius)
    refill_pool = _exclude_by_voxel(relaxed_points, strict_points, dedup_radius)

    base_selected = strict_points.astype(np.float32)
    shortfall = max(0, new_count - base_selected.shape[0])
    if shortfall <= 0:
        return _fps_or_all(base_selected, new_count, fps_select, device)

    mean_nn = _compute_mean_nn_distance(original_points)
    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)

    if base_selected.shape[0] > 0:
        _, strict_nearest = _nearest_original_info(original_points, base_selected)
        strict_region_ids = _assign_candidates_to_regions(strict_nearest, region_info)
    else:
        strict_region_ids = np.zeros((0,), dtype=np.int64)

    if refill_pool.shape[0] > 0:
        _, refill_nearest = _nearest_original_info(original_points, refill_pool)
        refill_region_ids = _assign_candidates_to_regions(refill_nearest, region_info)
    else:
        refill_region_ids = np.zeros((0,), dtype=np.int64)

    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    strict_counts = np.zeros_like(budgets)
    for rid in strict_region_ids:
        strict_counts[int(rid)] += 1
    deficits = np.maximum(budgets - strict_counts, 0)

    refill_selected_parts = []
    for rid in np.argsort(-deficits):
        deficit = int(deficits[int(rid)])
        if deficit <= 0:
            continue
        pts = refill_pool[refill_region_ids == rid]
        if pts.shape[0] == 0:
            continue
        take = min(deficit, pts.shape[0])
        refill_selected_parts.append(_fps_or_all(pts, take, fps_select, device))

    refill_selected = np.concatenate(refill_selected_parts, axis=0).astype(np.float32) if refill_selected_parts else np.zeros((0, 3), dtype=np.float32)
    selected = np.concatenate([base_selected, refill_selected], axis=0).astype(np.float32)
    return _complete_selection(selected, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _select_local_refill_v2_hierarchical(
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
) -> np.ndarray:
    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    dedup_radius = max(1e-6, dedup_alpha * _compute_mean_nn_distance(original_points))
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    relaxed_points, _, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
    relaxed_points = _voxel_deduplicate(relaxed_points, dedup_radius)
    refill_pool = _exclude_by_voxel(relaxed_points, strict_points, dedup_radius)

    mean_nn = _compute_mean_nn_distance(original_points)
    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)
    neighbors = _region_neighbors(region_info)

    if strict_points.shape[0] > 0:
        _, strict_nearest = _nearest_original_info(original_points, strict_points)
        strict_region_ids = _assign_candidates_to_regions(strict_nearest, region_info)
    else:
        strict_region_ids = np.zeros((0,), dtype=np.int64)

    if refill_pool.shape[0] > 0:
        _, refill_nearest = _nearest_original_info(original_points, refill_pool)
        refill_region_ids = _assign_candidates_to_regions(refill_nearest, region_info)
    else:
        refill_region_ids = np.zeros((0,), dtype=np.int64)

    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    strict_counts = np.zeros_like(budgets)
    for rid in strict_region_ids:
        strict_counts[int(rid)] += 1
    deficits = np.maximum(budgets - strict_counts, 0)

    selected_parts = [strict_points.astype(np.float32)] if strict_points.shape[0] > 0 else []
    selected_points = strict_points.astype(np.float32)

    # layer 1: same-region refill
    for rid in np.argsort(-deficits):
        need = int(max(0, deficits[int(rid)]))
        if need <= 0:
            continue
        pts = refill_pool[refill_region_ids == rid]
        pts = _exclude_by_voxel(pts, selected_points, dedup_radius)
        if pts.shape[0] == 0:
            continue
        chosen = _fps_or_all(pts, min(need, pts.shape[0]), fps_select, device)
        if chosen.shape[0] > 0:
            selected_parts.append(chosen)
            selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)

    shortfall = max(0, new_count - selected_points.shape[0])

    # layer 2: neighbor-region refill
    if shortfall > 0:
        strict_counts2 = np.zeros_like(budgets)
        if selected_points.shape[0] > 0:
            _, selected_nearest = _nearest_original_info(original_points, selected_points)
            selected_region_ids = _assign_candidates_to_regions(selected_nearest, region_info)
            for rid in selected_region_ids:
                strict_counts2[int(rid)] += 1
        deficits2 = np.maximum(budgets - strict_counts2, 0)

        for rid in np.argsort(-deficits2):
            need = int(max(0, deficits2[int(rid)]))
            if need <= 0:
                continue
            nb_ids = neighbors.get(int(rid), [])
            if len(nb_ids) == 0:
                continue
            mask = np.isin(refill_region_ids, np.asarray(nb_ids, dtype=np.int64))
            pts = refill_pool[mask]
            pts = _exclude_by_voxel(pts, selected_points, dedup_radius)
            if pts.shape[0] == 0:
                continue
            chosen = _fps_or_all(pts, min(need, pts.shape[0]), fps_select, device)
            if chosen.shape[0] > 0:
                selected_parts.append(chosen)
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)
            shortfall = max(0, new_count - selected_points.shape[0])
            if shortfall <= 0:
                break

    selected = np.concatenate(selected_parts, axis=0).astype(np.float32) if selected_parts else np.zeros((0, 3), dtype=np.float32)
    return _complete_selection(selected, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _select_local_refill_scored(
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
    score_band_weight: float,
    score_diversity_weight: float,
    score_region_weight: float,
    score_density_weight: float,
) -> np.ndarray:
    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    mean_nn = _compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, dedup_alpha * mean_nn)
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    relaxed_points, relaxed_dist, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
    relaxed_points = _voxel_deduplicate(relaxed_points, dedup_radius)
    refill_pool = _exclude_by_voxel(relaxed_points, strict_points, dedup_radius)
    if refill_pool.shape[0] == 0:
        return _complete_selection(strict_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)

    refill_dist, refill_nearest = _nearest_original_info(original_points, refill_pool)
    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)
    refill_region_ids = _assign_candidates_to_regions(refill_nearest, region_info)

    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    strict_counts = np.zeros_like(budgets)
    if strict_points.shape[0] > 0:
        _, strict_nearest = _nearest_original_info(original_points, strict_points)
        strict_region_ids = _assign_candidates_to_regions(strict_nearest, region_info)
        for rid in strict_region_ids:
            strict_counts[int(rid)] += 1
    deficits = np.maximum(budgets - strict_counts, 0)
    deficit_norm = deficits.astype(np.float32)
    if deficit_norm.size > 0 and deficit_norm.max() > 0:
        deficit_norm = deficit_norm / deficit_norm.max()

    near_thr = max(1e-6, float(near_alpha) * mean_nn)
    far_thr = max(near_thr + 1e-6, float(far_alpha) * mean_nn)
    center = 0.5 * (near_thr + far_thr)
    half = max(1e-6, 0.5 * (far_thr - near_thr))

    band_score = 1.0 - np.abs(refill_dist - center) / half
    band_score = np.clip(band_score, -1.0, 1.0)

    if strict_points.shape[0] > 0:
        nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
        nn.fit(strict_points)
        dist_to_selected, _ = nn.kneighbors(refill_pool, return_distance=True)
        diversity = np.clip(dist_to_selected.reshape(-1) / max(mean_nn, 1e-6), 0.0, 2.0)
    else:
        diversity = np.ones((refill_pool.shape[0],), dtype=np.float32)

    region_score = deficit_norm[refill_region_ids] if deficit_norm.size > 0 else np.zeros((refill_pool.shape[0],), dtype=np.float32)
    region_counts = np.bincount(refill_region_ids, minlength=len(budgets)).astype(np.float32)
    region_density = region_counts[refill_region_ids]
    if region_density.size > 0 and region_density.max() > 0:
        region_density = region_density / region_density.max()

    scores = (
        float(score_band_weight) * band_score +
        float(score_diversity_weight) * diversity +
        float(score_region_weight) * region_score -
        float(score_density_weight) * region_density
    )

    shortfall = max(0, new_count - strict_points.shape[0])
    preselect_k = min(refill_pool.shape[0], max(shortfall * 4, shortfall))
    order = np.argsort(-scores)[:preselect_k]
    chosen_pool = refill_pool[order].astype(np.float32)
    chosen_pool = _exclude_by_voxel(chosen_pool, strict_points, dedup_radius)
    refill_selected = _fps_or_all(chosen_pool, min(shortfall, chosen_pool.shape[0]), fps_select, device)
    selected = np.concatenate([strict_points, refill_selected], axis=0).astype(np.float32)
    return _complete_selection(selected, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _select_local_refill_near_first(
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
) -> np.ndarray:
    mean_nn = _compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, dedup_alpha * mean_nn)

    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    dist_all, _ = _nearest_original_info(original_points, upsampled_points)
    near_thr = max(1e-6, float(near_alpha) * mean_nn)
    far_thr = max(near_thr + 1e-6, float(far_alpha) * mean_nn)
    refill_near_thr = max(1e-6, float(refill_near_alpha) * mean_nn)
    refill_far_thr = max(far_thr + 1e-6, float(refill_far_alpha) * mean_nn)

    near_mask = (dist_all >= refill_near_thr) & (dist_all < near_thr)
    far_mask = (dist_all > far_thr) & (dist_all <= refill_far_thr)

    near_pool = _voxel_deduplicate(upsampled_points[near_mask].astype(np.float32), dedup_radius)
    far_pool = _voxel_deduplicate(upsampled_points[far_mask].astype(np.float32), dedup_radius)
    near_pool = _exclude_by_voxel(near_pool, strict_points, dedup_radius)
    far_pool = _exclude_by_voxel(far_pool, np.concatenate([strict_points, near_pool], axis=0) if near_pool.shape[0] > 0 else strict_points, dedup_radius)

    selected = strict_points.astype(np.float32)
    shortfall = max(0, new_count - selected.shape[0])
    if shortfall > 0 and near_pool.shape[0] > 0:
        chosen_near = _fps_or_all(near_pool, min(shortfall, near_pool.shape[0]), fps_select, device)
        selected = np.concatenate([selected, chosen_near], axis=0).astype(np.float32)

    shortfall = max(0, new_count - selected.shape[0])
    if shortfall > 0 and far_pool.shape[0] > 0:
        chosen_far = _fps_or_all(far_pool, min(shortfall, far_pool.shape[0]), fps_select, device)
        selected = np.concatenate([selected, chosen_far], axis=0).astype(np.float32)

    return _complete_selection(selected, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _select_local_refill_capped(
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
    region_cap_alpha: float,
) -> np.ndarray:
    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    mean_nn = _compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, dedup_alpha * mean_nn)
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    relaxed_points, _, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
    relaxed_points = _voxel_deduplicate(relaxed_points, dedup_radius)
    refill_pool = _exclude_by_voxel(relaxed_points, strict_points, dedup_radius)

    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)

    if strict_points.shape[0] > 0:
        _, strict_nearest = _nearest_original_info(original_points, strict_points)
        strict_region_ids = _assign_candidates_to_regions(strict_nearest, region_info)
    else:
        strict_region_ids = np.zeros((0,), dtype=np.int64)

    if refill_pool.shape[0] > 0:
        _, refill_nearest = _nearest_original_info(original_points, refill_pool)
        refill_region_ids = _assign_candidates_to_regions(refill_nearest, region_info)
    else:
        refill_region_ids = np.zeros((0,), dtype=np.int64)

    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    caps = np.maximum(np.ceil(budgets.astype(np.float64) * float(region_cap_alpha)).astype(np.int64), budgets)

    strict_counts = np.zeros_like(budgets)
    for rid in strict_region_ids:
        strict_counts[int(rid)] += 1
    deficits = np.maximum(budgets - strict_counts, 0)
    capacities = np.maximum(caps - strict_counts, 0)

    refill_selected_parts = []
    for rid in np.argsort(-capacities):
        take_cap = int(capacities[int(rid)])
        if take_cap <= 0:
            continue
        want = int(max(deficits[int(rid)], 0))
        take = take_cap if want <= 0 else min(take_cap, want)
        if take <= 0:
            continue
        pts = refill_pool[refill_region_ids == rid]
        pts = _exclude_by_voxel(pts, strict_points if len(refill_selected_parts)==0 else np.concatenate([strict_points] + refill_selected_parts, axis=0), dedup_radius)
        if pts.shape[0] == 0:
            continue
        refill_selected_parts.append(_fps_or_all(pts, min(take, pts.shape[0]), fps_select, device))

    refill_selected = np.concatenate(refill_selected_parts, axis=0).astype(np.float32) if refill_selected_parts else np.zeros((0, 3), dtype=np.float32)
    selected = np.concatenate([strict_points, refill_selected], axis=0).astype(np.float32)

    # backup only from regions still below cap
    if upsampled_points.shape[0] > 0:
        _, backup_nearest = _nearest_original_info(original_points, upsampled_points)
        backup_region_ids = _assign_candidates_to_regions(backup_nearest, region_info)
        selected_counts = np.zeros_like(budgets)
        if selected.shape[0] > 0:
            _, sel_nearest = _nearest_original_info(original_points, selected)
            sel_region_ids = _assign_candidates_to_regions(sel_nearest, region_info)
            for rid in sel_region_ids:
                selected_counts[int(rid)] += 1
        allow_regions = np.where(selected_counts < caps)[0]
        if allow_regions.size > 0:
            backup_mask = np.isin(backup_region_ids, allow_regions.astype(np.int64))
            backup_points = upsampled_points[backup_mask].astype(np.float32)
        else:
            backup_points = upsampled_points.astype(np.float32)
    else:
        backup_points = upsampled_points.astype(np.float32)

    return _complete_selection(selected, original_points, backup_points, new_count, fps_select, device, dedup_radius)



def _normalize_scores(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.zeros((0,), dtype=np.float32)
    x = x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def _compute_layer_scores(
    original_points: np.ndarray,
    candidate_points: np.ndarray,
    selected_points: np.ndarray,
    candidate_dist: np.ndarray,
    candidate_region_ids: np.ndarray,
    deficits: np.ndarray,
    mean_nn: float,
    near_thr: float,
    far_thr: float,
    score_band_weight: float,
    score_diversity_weight: float,
    score_region_weight: float,
    score_density_weight: float,
    region_penalty: Optional[np.ndarray] = None,
) -> np.ndarray:
    if candidate_points.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    center = 0.5 * (near_thr + far_thr)
    half = max(1e-6, 0.5 * (far_thr - near_thr))
    band_score = 1.0 - np.abs(candidate_dist - center) / half
    band_score = np.clip(band_score, -1.0, 1.0)
    band_score = _normalize_scores(band_score)

    if selected_points.shape[0] > 0:
        nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
        nn.fit(selected_points)
        dist_to_selected, _ = nn.kneighbors(candidate_points, return_distance=True)
        diversity = np.clip(dist_to_selected.reshape(-1) / max(mean_nn, 1e-6), 0.0, 2.0)
    else:
        diversity = np.ones((candidate_points.shape[0],), dtype=np.float32)
    diversity = _normalize_scores(diversity)

    if deficits.size > 0:
        deficit_norm = deficits.astype(np.float32)
        if deficit_norm.max() > 0:
            deficit_norm = deficit_norm / deficit_norm.max()
        region_score = deficit_norm[candidate_region_ids]
    else:
        region_score = np.zeros((candidate_points.shape[0],), dtype=np.float32)

    region_counts = np.bincount(candidate_region_ids, minlength=max(len(deficits), int(candidate_region_ids.max()) + 1 if candidate_region_ids.size else 0)).astype(np.float32)
    density = region_counts[candidate_region_ids] if candidate_region_ids.size > 0 else np.zeros((candidate_points.shape[0],), dtype=np.float32)
    density = _normalize_scores(density)

    scores = (
        float(score_band_weight) * band_score +
        float(score_diversity_weight) * diversity +
        float(score_region_weight) * region_score -
        float(score_density_weight) * density
    )
    if region_penalty is not None and region_penalty.size > 0:
        scores = scores - region_penalty[candidate_region_ids]
    return scores.astype(np.float32)


def _take_scored_subset(
    points: np.ndarray,
    scores: np.ndarray,
    selected_points: np.ndarray,
    need: int,
    fps_select,
    device: str,
    dedup_radius: float,
    preselect_multiplier: int,
) -> np.ndarray:
    if need <= 0 or points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    points = _exclude_by_voxel(points, selected_points, dedup_radius)
    if points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if scores.shape[0] != points.shape[0]:
        return _fps_or_all(points, min(need, points.shape[0]), fps_select, device)
    preselect_k = min(points.shape[0], max(int(need) * int(preselect_multiplier), int(need)))
    order = np.argsort(-scores)[:preselect_k]
    chosen_pool = points[order].astype(np.float32)
    return _fps_or_all(chosen_pool, min(need, chosen_pool.shape[0]), fps_select, device)


def _region_ids_from_points(original_points: np.ndarray, points: np.ndarray, region_info: Dict) -> np.ndarray:
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    _, nearest = _nearest_original_info(original_points, points)
    return _assign_candidates_to_regions(nearest, region_info)


def _current_deficits(original_points: np.ndarray, selected_points: np.ndarray, region_info: Dict, budgets: np.ndarray) -> np.ndarray:
    counts = np.zeros_like(budgets)
    if selected_points.shape[0] > 0:
        sel_regions = _region_ids_from_points(original_points, selected_points, region_info)
        for rid in sel_regions:
            counts[int(rid)] += 1
    return np.maximum(budgets - counts, 0)


def _select_refill_v3_scored_hierarchical(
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
    score_band_weight: float,
    score_diversity_weight: float,
    score_region_weight: float,
    score_density_weight: float,
) -> np.ndarray:
    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    mean_nn = _compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, dedup_alpha * mean_nn)
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    relaxed_points, _, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
    relaxed_points = _voxel_deduplicate(relaxed_points, dedup_radius)
    refill_pool = _exclude_by_voxel(relaxed_points, strict_points, dedup_radius)
    if refill_pool.shape[0] == 0:
        return _complete_selection(strict_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)

    refill_dist, refill_nearest = _nearest_original_info(original_points, refill_pool)
    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)
    neighbors = _region_neighbors(region_info)
    refill_region_ids = _assign_candidates_to_regions(refill_nearest, region_info)
    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    selected_points = strict_points.astype(np.float32)

    for rid in np.argsort(-_current_deficits(original_points, selected_points, region_info, budgets)):
        deficits = _current_deficits(original_points, selected_points, region_info, budgets)
        need = int(max(0, deficits[int(rid)]))
        if need <= 0:
            continue
        mask = refill_region_ids == rid
        pts = refill_pool[mask].astype(np.float32)
        pts = _exclude_by_voxel(pts, selected_points, dedup_radius)
        if pts.shape[0] == 0:
            continue
        cand_dist, cand_nearest = _nearest_original_info(original_points, pts)
        cand_regions = _assign_candidates_to_regions(cand_nearest, region_info)
        scores = _compute_layer_scores(original_points, pts, selected_points, cand_dist, cand_regions, deficits, mean_nn, near_alpha * mean_nn, far_alpha * mean_nn, score_band_weight, score_diversity_weight, score_region_weight, score_density_weight)
        chosen = _take_scored_subset(pts, scores, selected_points, need, fps_select, device, dedup_radius, LAYER_SCORE_PRESELECT_MULTIPLIER)
        if chosen.shape[0] > 0:
            selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)

    if selected_points.shape[0] < new_count:
        deficits = _current_deficits(original_points, selected_points, region_info, budgets)
        for rid in np.argsort(-deficits):
            need = int(max(0, deficits[int(rid)]))
            if need <= 0:
                continue
            nb_ids = neighbors.get(int(rid), [])
            if len(nb_ids) == 0:
                continue
            mask = np.isin(refill_region_ids, np.asarray(nb_ids, dtype=np.int64))
            pts = refill_pool[mask].astype(np.float32)
            pts = _exclude_by_voxel(pts, selected_points, dedup_radius)
            if pts.shape[0] == 0:
                continue
            cand_dist, cand_nearest = _nearest_original_info(original_points, pts)
            cand_regions = _assign_candidates_to_regions(cand_nearest, region_info)
            scores = _compute_layer_scores(original_points, pts, selected_points, cand_dist, cand_regions, deficits, mean_nn, near_alpha * mean_nn, far_alpha * mean_nn, score_band_weight, score_diversity_weight, score_region_weight, score_density_weight)
            chosen = _take_scored_subset(pts, scores, selected_points, need, fps_select, device, dedup_radius, LAYER_SCORE_PRESELECT_MULTIPLIER)
            if chosen.shape[0] > 0:
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)
            if selected_points.shape[0] >= new_count:
                break

    if selected_points.shape[0] < new_count:
        deficits = _current_deficits(original_points, selected_points, region_info, budgets)
        pts = _exclude_by_voxel(refill_pool.astype(np.float32), selected_points, dedup_radius)
        if pts.shape[0] > 0:
            cand_dist, cand_nearest = _nearest_original_info(original_points, pts)
            cand_regions = _assign_candidates_to_regions(cand_nearest, region_info)
            scores = _compute_layer_scores(original_points, pts, selected_points, cand_dist, cand_regions, deficits, mean_nn, near_alpha * mean_nn, far_alpha * mean_nn, score_band_weight, score_diversity_weight, score_region_weight, score_density_weight)
            chosen = _take_scored_subset(pts, scores, selected_points, new_count - selected_points.shape[0], fps_select, device, dedup_radius, LAYER_SCORE_PRESELECT_MULTIPLIER)
            if chosen.shape[0] > 0:
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)

    return _complete_selection(selected_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _split_near_far_pools(
    original_points: np.ndarray,
    upsampled_points: np.ndarray,
    near_alpha: float,
    far_alpha: float,
    refill_near_alpha: float,
    refill_far_alpha: float,
    dedup_radius: float,
    existing_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean_nn = _compute_mean_nn_distance(original_points)
    dist_all, _ = _nearest_original_info(original_points, upsampled_points)
    near_thr = max(1e-6, float(near_alpha) * mean_nn)
    far_thr = max(near_thr + 1e-6, float(far_alpha) * mean_nn)
    refill_near_thr = max(1e-6, float(refill_near_alpha) * mean_nn)
    refill_far_thr = max(far_thr + 1e-6, float(refill_far_alpha) * mean_nn)
    near_mask = (dist_all >= refill_near_thr) & (dist_all < near_thr)
    far_mask = (dist_all > far_thr) & (dist_all <= refill_far_thr)
    near_pool = _voxel_deduplicate(upsampled_points[near_mask].astype(np.float32), dedup_radius)
    far_pool = _voxel_deduplicate(upsampled_points[far_mask].astype(np.float32), dedup_radius)
    near_pool = _exclude_by_voxel(near_pool, existing_points, dedup_radius)
    far_pool = _exclude_by_voxel(far_pool, np.concatenate([existing_points, near_pool], axis=0) if near_pool.shape[0] > 0 else existing_points, dedup_radius)
    return near_pool, far_pool


def _select_refill_v3_safe_near(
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
) -> np.ndarray:
    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    mean_nn = _compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, dedup_alpha * mean_nn)
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)
    neighbors = _region_neighbors(region_info)
    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    selected_points = strict_points.astype(np.float32)
    near_pool, far_pool = _split_near_far_pools(original_points, upsampled_points, near_alpha, far_alpha, refill_near_alpha, refill_far_alpha, dedup_radius, strict_points)
    near_regions = _region_ids_from_points(original_points, near_pool, region_info)
    far_regions = _region_ids_from_points(original_points, far_pool, region_info)

    for layer in ('same', 'neighbor'):
        deficits = _current_deficits(original_points, selected_points, region_info, budgets)
        for rid in np.argsort(-deficits):
            need = int(max(0, deficits[int(rid)]))
            if need <= 0:
                continue
            if layer == 'same':
                near_mask = near_regions == rid
                far_mask = far_regions == rid
            else:
                nb_ids = neighbors.get(int(rid), [])
                if len(nb_ids) == 0:
                    continue
                near_mask = np.isin(near_regions, np.asarray(nb_ids, dtype=np.int64))
                far_mask = np.isin(far_regions, np.asarray(nb_ids, dtype=np.int64))
            layer_near = _exclude_by_voxel(near_pool[near_mask].astype(np.float32), selected_points, dedup_radius)
            layer_far = _exclude_by_voxel(far_pool[far_mask].astype(np.float32), selected_points, dedup_radius)
            near_take = min(int(np.ceil(need * SAFE_NEAR_LAYER_RATIO)), layer_near.shape[0])
            if near_take > 0:
                chosen_near = _fps_or_all(layer_near, near_take, fps_select, device)
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen_near], axis=0), dedup_radius)
            remain = max(0, new_count - selected_points.shape[0])
            if remain > 0 and layer_far.shape[0] > 0:
                chosen_far = _fps_or_all(layer_far, min(remain, layer_far.shape[0], need), fps_select, device)
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen_far], axis=0), dedup_radius)
            if selected_points.shape[0] >= new_count:
                break
        if selected_points.shape[0] >= new_count:
            break

    if selected_points.shape[0] < new_count:
        relaxed_points, _, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
        relaxed_points = _voxel_deduplicate(relaxed_points.astype(np.float32), dedup_radius)
        relaxed_points = _exclude_by_voxel(relaxed_points, selected_points, dedup_radius)
        if relaxed_points.shape[0] > 0:
            chosen = _fps_or_all(relaxed_points, min(new_count - selected_points.shape[0], relaxed_points.shape[0]), fps_select, device)
            selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)

    return _complete_selection(selected_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _select_refill_v3_dual_pool(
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
) -> np.ndarray:
    mean_nn = _compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, dedup_alpha * mean_nn)
    strict_band, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    strict_selected = _voxel_deduplicate(strict_band.astype(np.float32), dedup_radius)
    if strict_selected.shape[0] >= new_count:
        return _fps_or_all(strict_selected, new_count, fps_select, device)
    strict_pool = _exclude_by_voxel(strict_band.astype(np.float32), strict_selected, max(dedup_radius * DUAL_POOL_SECONDARY_DEDUP_ALPHA, 1e-6))
    relaxed_band, _, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
    relaxed_pool = _exclude_by_voxel(_voxel_deduplicate(relaxed_band.astype(np.float32), dedup_radius), strict_band.astype(np.float32), dedup_radius)

    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)
    neighbors = _region_neighbors(region_info)
    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    selected_points = strict_selected.astype(np.float32)
    strict_regions = _region_ids_from_points(original_points, strict_pool, region_info)
    relaxed_regions = _region_ids_from_points(original_points, relaxed_pool, region_info)

    layers = [
        ('strict_same', strict_pool, strict_regions),
        ('strict_neighbor', strict_pool, strict_regions),
        ('relaxed_same', relaxed_pool, relaxed_regions),
        ('relaxed_neighbor', relaxed_pool, relaxed_regions),
        ('strict_global', strict_pool, strict_regions),
        ('relaxed_global', relaxed_pool, relaxed_regions),
    ]
    for layer_name, pool, region_ids in layers:
        if selected_points.shape[0] >= new_count or pool.shape[0] == 0:
            continue
        deficits = _current_deficits(original_points, selected_points, region_info, budgets)
        if 'global' in layer_name:
            pts = _exclude_by_voxel(pool.astype(np.float32), selected_points, dedup_radius)
            if pts.shape[0] > 0:
                chosen = _fps_or_all(pts, min(new_count - selected_points.shape[0], pts.shape[0]), fps_select, device)
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)
            continue
        for rid in np.argsort(-deficits):
            need = int(max(0, deficits[int(rid)]))
            if need <= 0:
                continue
            if 'same' in layer_name:
                mask = region_ids == rid
            else:
                nb_ids = neighbors.get(int(rid), [])
                if len(nb_ids) == 0:
                    continue
                mask = np.isin(region_ids, np.asarray(nb_ids, dtype=np.int64))
            pts = _exclude_by_voxel(pool[mask].astype(np.float32), selected_points, dedup_radius)
            if pts.shape[0] == 0:
                continue
            chosen = _fps_or_all(pts, min(need, pts.shape[0]), fps_select, device)
            if chosen.shape[0] > 0:
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)
            if selected_points.shape[0] >= new_count:
                break

    return _complete_selection(selected_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)


def _select_refill_v3_capped_soft(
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
    score_band_weight: float,
    score_diversity_weight: float,
    score_region_weight: float,
    score_density_weight: float,
) -> np.ndarray:
    strict_points, _, _ = _global_band_filter(original_points, upsampled_points, near_alpha, far_alpha)
    mean_nn = _compute_mean_nn_distance(original_points)
    dedup_radius = max(1e-6, dedup_alpha * mean_nn)
    strict_points = _voxel_deduplicate(strict_points, dedup_radius)
    if strict_points.shape[0] >= new_count:
        return _fps_or_all(strict_points, new_count, fps_select, device)

    relaxed_points, _, _ = _global_band_filter(original_points, upsampled_points, refill_near_alpha, refill_far_alpha)
    relaxed_points = _voxel_deduplicate(relaxed_points, dedup_radius)
    refill_pool = _exclude_by_voxel(relaxed_points, strict_points, dedup_radius)
    if refill_pool.shape[0] == 0:
        return _complete_selection(strict_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)

    region_voxel_size = max(1e-6, float(region_voxel_alpha) * mean_nn)
    region_info = _build_region_info(original_points, region_voxel_size)
    neighbors = _region_neighbors(region_info)
    budgets = _allocate_region_budgets(region_info["region_counts"], new_count)
    soft_caps = np.maximum(np.ceil(budgets.astype(np.float64) * float(SOFT_CAP_ALPHA)).astype(np.int64), budgets)
    refill_regions = _region_ids_from_points(original_points, refill_pool, region_info)
    selected_points = strict_points.astype(np.float32)

    def _region_penalty(sel_points: np.ndarray) -> np.ndarray:
        counts = np.zeros_like(budgets)
        if sel_points.shape[0] > 0:
            sel_regions = _region_ids_from_points(original_points, sel_points, region_info)
            for rid in sel_regions:
                counts[int(rid)] += 1
        penalty = np.maximum(counts - soft_caps, 0).astype(np.float32)
        if penalty.size > 0 and penalty.max() > 0:
            penalty = penalty / penalty.max() * float(SOFT_CAP_PENALTY_WEIGHT)
        else:
            penalty = np.zeros_like(counts, dtype=np.float32)
        return penalty

    for layer in ('same', 'neighbor', 'global'):
        if selected_points.shape[0] >= new_count:
            break
        deficits = _current_deficits(original_points, selected_points, region_info, budgets)
        penalty = _region_penalty(selected_points)
        if layer == 'global':
            pts = _exclude_by_voxel(refill_pool.astype(np.float32), selected_points, dedup_radius)
            if pts.shape[0] == 0:
                continue
            cand_dist, cand_nearest = _nearest_original_info(original_points, pts)
            cand_regions = _assign_candidates_to_regions(cand_nearest, region_info)
            scores = _compute_layer_scores(original_points, pts, selected_points, cand_dist, cand_regions, deficits, mean_nn, near_alpha * mean_nn, far_alpha * mean_nn, score_band_weight, score_diversity_weight, score_region_weight, score_density_weight, penalty)
            chosen = _take_scored_subset(pts, scores, selected_points, new_count - selected_points.shape[0], fps_select, device, dedup_radius, LAYER_SCORE_PRESELECT_MULTIPLIER)
            if chosen.shape[0] > 0:
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)
            continue
        for rid in np.argsort(-deficits):
            need = int(max(0, deficits[int(rid)]))
            if need <= 0:
                continue
            if layer == 'same':
                mask = refill_regions == rid
            else:
                nb_ids = neighbors.get(int(rid), [])
                if len(nb_ids) == 0:
                    continue
                mask = np.isin(refill_regions, np.asarray(nb_ids, dtype=np.int64))
            pts = _exclude_by_voxel(refill_pool[mask].astype(np.float32), selected_points, dedup_radius)
            if pts.shape[0] == 0:
                continue
            cand_dist, cand_nearest = _nearest_original_info(original_points, pts)
            cand_regions = _assign_candidates_to_regions(cand_nearest, region_info)
            scores = _compute_layer_scores(original_points, pts, selected_points, cand_dist, cand_regions, deficits, mean_nn, near_alpha * mean_nn, far_alpha * mean_nn, score_band_weight, score_diversity_weight, score_region_weight, score_density_weight, penalty)
            chosen = _take_scored_subset(pts, scores, selected_points, need, fps_select, device, dedup_radius, LAYER_SCORE_PRESELECT_MULTIPLIER)
            if chosen.shape[0] > 0:
                selected_points = _voxel_deduplicate(np.concatenate([selected_points, chosen], axis=0), dedup_radius)
            if selected_points.shape[0] >= new_count:
                break

    return _complete_selection(selected_points, original_points, upsampled_points, new_count, fps_select, device, dedup_radius)
def _select_new_points(
    original_points: np.ndarray,
    upsampled_points: np.ndarray,
    new_count: int,
    fps_select,
    device: str,
    near_alpha: float,
    far_alpha: float,
    dedup_alpha: float,
    local_k: int,
    region_voxel_alpha: float,
    refill_near_alpha: float,
    refill_far_alpha: float,
    score_band_weight: float,
    score_diversity_weight: float,
    score_region_weight: float,
    score_density_weight: float,
    region_cap_alpha: float,
) -> np.ndarray:
    if METHOD_KEY == "dual_threshold_refill_v3_scored_hierarchical":
        return _select_refill_v3_scored_hierarchical(
            original_points=original_points,
            upsampled_points=upsampled_points,
            new_count=new_count,
            fps_select=fps_select,
            device=device,
            near_alpha=near_alpha,
            far_alpha=far_alpha,
            dedup_alpha=dedup_alpha,
            refill_near_alpha=refill_near_alpha,
            refill_far_alpha=refill_far_alpha,
            region_voxel_alpha=region_voxel_alpha,
            score_band_weight=score_band_weight,
            score_diversity_weight=score_diversity_weight,
            score_region_weight=score_region_weight,
            score_density_weight=score_density_weight,
        )
    elif METHOD_KEY == "dual_threshold_refill_v3_safe_near":
        return _select_refill_v3_safe_near(
            original_points=original_points,
            upsampled_points=upsampled_points,
            new_count=new_count,
            fps_select=fps_select,
            device=device,
            near_alpha=near_alpha,
            far_alpha=far_alpha,
            dedup_alpha=dedup_alpha,
            refill_near_alpha=refill_near_alpha,
            refill_far_alpha=refill_far_alpha,
            region_voxel_alpha=region_voxel_alpha,
        )
    elif METHOD_KEY == "dual_threshold_refill_v3_dual_pool":
        return _select_refill_v3_dual_pool(
            original_points=original_points,
            upsampled_points=upsampled_points,
            new_count=new_count,
            fps_select=fps_select,
            device=device,
            near_alpha=near_alpha,
            far_alpha=far_alpha,
            dedup_alpha=dedup_alpha,
            refill_near_alpha=refill_near_alpha,
            refill_far_alpha=refill_far_alpha,
            region_voxel_alpha=region_voxel_alpha,
        )
    elif METHOD_KEY == "dual_threshold_refill_v3_capped_soft":
        return _select_refill_v3_capped_soft(
            original_points=original_points,
            upsampled_points=upsampled_points,
            new_count=new_count,
            fps_select=fps_select,
            device=device,
            near_alpha=near_alpha,
            far_alpha=far_alpha,
            dedup_alpha=dedup_alpha,
            refill_near_alpha=refill_near_alpha,
            refill_far_alpha=refill_far_alpha,
            region_voxel_alpha=region_voxel_alpha,
            score_band_weight=score_band_weight,
            score_diversity_weight=score_diversity_weight,
            score_region_weight=score_region_weight,
            score_density_weight=score_density_weight,
        )
    raise ValueError(f"未知 METHOD_KEY: {METHOD_KEY}")


def _write_generation_record(records: List[Dict], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(save_path, index=False, encoding="utf-8-sig")


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def _write_json(data: Any, json_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)





# Imported by the unified PC2-AD generation pipeline.
