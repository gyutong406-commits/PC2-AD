"""Deterministic Morton-block FPS with exact original indices."""

from __future__ import annotations

import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Protocol, Sequence, Tuple

import numpy as np

FROZEN_SOURCES = {
    "S7": "8cef0b3d0ce698d7851286dcb8c821a0438782eda9b795f77ffb7dd217e9a87e",
}


class FPSBackend(Protocol):
    def sample_equal_blocks(
        self, blocks_bnc: np.ndarray, target_count: int
    ) -> np.ndarray:
        ...


def split_by_3(values: np.ndarray) -> np.ndarray:
    """Expand 21-bit integers so bits occupy positions 0,3,6,..."""
    x = np.asarray(values, dtype=np.uint64) & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def morton_codes(points: np.ndarray, bits: int) -> np.ndarray:
    points64 = np.asarray(points, dtype=np.float64)
    if points64.ndim != 2 or points64.shape[1] != 3 or len(points64) == 0:
        raise ValueError(f"Expected [N,3] points, got {points64.shape}")
    if not np.isfinite(points64).all():
        raise ValueError("Points contain NaN or Inf")
    if not 1 <= int(bits) <= 21:
        raise ValueError(f"bits must be in [1,21], got {bits}")

    mins = points64.min(axis=0)
    maxs = points64.max(axis=0)
    spans = maxs - mins
    spans[spans < 1e-15] = 1.0

    max_coord = (1 << int(bits)) - 1
    normalized = np.clip((points64 - mins) / spans, 0.0, 1.0)
    quantized = np.floor(normalized * max_coord + 0.5).astype(np.uint64)

    x = split_by_3(quantized[:, 0])
    y = split_by_3(quantized[:, 1]) << np.uint64(1)
    z = split_by_3(quantized[:, 2]) << np.uint64(2)
    return x | y | z


def build_morton_blocks(
    points: np.ndarray,
    block_size: int,
    bits: int,
) -> List[np.ndarray]:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    codes = morton_codes(points, bits=bits)
    order = np.argsort(codes, kind="stable").astype(np.int64)
    return [
        order[start : start + block_size]
        for start in range(0, len(order), block_size)
    ]


def allocate_block_quotas(
    block_sizes: Sequence[int],
    target_points: int,
) -> np.ndarray:
    sizes = np.asarray(block_sizes, dtype=np.int64)
    total_points = int(sizes.sum())
    target_points = int(target_points)

    if total_points <= 0:
        raise ValueError("No block points")
    if target_points < 0 or target_points > total_points:
        raise ValueError(
            f"Invalid target_points={target_points} for total_points={total_points}"
        )

    raw = target_points * sizes.astype(np.float64) / float(total_points)
    quotas = np.floor(raw).astype(np.int64)
    quotas = np.minimum(quotas, sizes)

    remaining = target_points - int(quotas.sum())
    if remaining > 0:
        fractions = raw - quotas.astype(np.float64)
        order = np.argsort(-fractions, kind="stable")
        for idx in order:
            if remaining == 0:
                break
            if quotas[idx] < sizes[idx]:
                quotas[idx] += 1
                remaining -= 1

    if remaining != 0:
        capacity_order = np.argsort(-(sizes - quotas), kind="stable")
        for idx in capacity_order:
            if remaining == 0:
                break
            capacity = int(sizes[idx] - quotas[idx])
            if capacity <= 0:
                continue
            take = min(capacity, remaining)
            quotas[idx] += take
            remaining -= take

    if int(quotas.sum()) != target_points:
        raise RuntimeError(
            f"Quota allocation failed: sum={quotas.sum()}, target={target_points}"
        )
    if np.any(quotas < 0) or np.any(quotas > sizes):
        raise RuntimeError("Invalid per-block quota")
    return quotas


def exact_indices_from_sampled_coordinates(
    block_points: np.ndarray,
    sampled_points: np.ndarray,
) -> np.ndarray:
    block = np.ascontiguousarray(block_points, dtype=np.float32)
    sampled = np.ascontiguousarray(sampled_points, dtype=np.float32)

    coordinate_queues: Dict[bytes, deque[int]] = defaultdict(deque)
    for index, point in enumerate(block):
        coordinate_queues[point.tobytes()].append(index)

    local_indices: List[int] = []
    for point in sampled:
        key = point.tobytes()
        queue = coordinate_queues.get(key)
        if not queue:
            raise RuntimeError(
                "FPS returned a coordinate absent from its source block"
            )
        local_indices.append(queue.popleft())

    result = np.asarray(local_indices, dtype=np.int64)
    if len(np.unique(result)) != len(result):
        raise RuntimeError("Recovered block-local FPS indices are not unique")
    if not np.array_equal(block[result], sampled):
        raise RuntimeError("Exact FPS index recovery verification failed")
    return result


class GradPUFPSBackend:
    """Lazy CUDA backend preserving the frozen source's tensor contract."""

    def __init__(self, gradpu_root: Path, gpu_id: int, seed: int) -> None:
        self.gradpu_root = Path(gradpu_root).resolve()
        self.gpu_id = int(gpu_id)
        self.seed = int(seed)
        if str(self.gradpu_root) not in sys.path:
            sys.path.insert(0, str(self.gradpu_root))

        import torch
        from models.utils import FPS

        torch.cuda.set_device(self.gpu_id)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.torch = torch
        self.FPS = FPS
        self.device = torch.device(f"cuda:{self.gpu_id}")

    def sample_equal_blocks(
        self, blocks_bnc: np.ndarray, target_count: int
    ) -> np.ndarray:
        blocks = np.ascontiguousarray(blocks_bnc, dtype=np.float32)
        if blocks.ndim != 3 or blocks.shape[2] != 3:
            raise ValueError(f"Expected [B,N,3], got {blocks.shape}")
        if target_count <= 0 or target_count > blocks.shape[1]:
            raise ValueError(
                f"Invalid target_count={target_count} for block={blocks.shape[1]}"
            )
        if target_count == blocks.shape[1]:
            return blocks.copy()

        torch = self.torch
        with torch.no_grad():
            tensor = torch.from_numpy(blocks).to(self.device)
            tensor = tensor.transpose(1, 2).contiguous()
            sampled = self.FPS(tensor, int(target_count))
            sampled = sampled.transpose(1, 2).contiguous()
            result = sampled.detach().cpu().numpy().astype(np.float32)

        del tensor, sampled
        torch.cuda.empty_cache()
        return result


class NumpyFPSBackend:
    """Deterministic CPU backend used only by dependency-free synthetic tests."""

    @staticmethod
    def _sample_one(points: np.ndarray, count: int) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        if count == len(points):
            return points.copy()
        selected = np.empty(count, dtype=np.int64)
        selected[0] = 0
        min_dist = np.full(len(points), np.inf, dtype=np.float64)
        for pos in range(1, count):
            last = points[selected[pos - 1]].astype(np.float64)
            delta = points.astype(np.float64) - last
            dist = np.einsum("ij,ij->i", delta, delta)
            min_dist = np.minimum(min_dist, dist)
            min_dist[selected[:pos]] = -1.0
            selected[pos] = int(np.argmax(min_dist))
        return points[selected]

    def sample_equal_blocks(
        self, blocks_bnc: np.ndarray, target_count: int
    ) -> np.ndarray:
        blocks = np.ascontiguousarray(blocks_bnc, dtype=np.float32)
        return np.stack(
            [self._sample_one(block, int(target_count)) for block in blocks],
            axis=0,
        )


def hierarchical_spatial_fps_indices(
    points: np.ndarray,
    target_points: int,
    backend: FPSBackend,
    block_size: int,
    fps_batch_size: int,
    morton_bits: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    points = np.ascontiguousarray(points, dtype=np.float32)
    original_count = int(len(points))
    target_points = int(target_points)

    if target_points <= 0 or target_points >= original_count:
        raise ValueError(
            f"FPS requires 0 < target < original, got target={target_points}, "
            f"original={original_count}"
        )
    if fps_batch_size <= 0:
        raise ValueError("fps_batch_size must be positive")

    blocks = build_morton_blocks(points, block_size, morton_bits)
    block_sizes = [len(block) for block in blocks]
    quotas = allocate_block_quotas(block_sizes, target_points)

    selected_parts: List[np.ndarray] = []
    grouped: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    for block_index, (block_indices, quota) in enumerate(zip(blocks, quotas)):
        block_len = int(len(block_indices))
        quota_int = int(quota)
        if quota_int == 0:
            continue
        if quota_int == block_len:
            selected_parts.append(block_indices.astype(np.int64, copy=True))
            continue
        grouped[(block_len, quota_int)].append(block_index)

    for (block_len, quota), block_ids in sorted(grouped.items()):
        del block_len
        for start in range(0, len(block_ids), fps_batch_size):
            batch_ids = block_ids[start : start + fps_batch_size]
            batch_points = np.stack(
                [points[blocks[block_id]] for block_id in batch_ids], axis=0
            ).astype(np.float32, copy=False)
            sampled_batch = backend.sample_equal_blocks(batch_points, quota)

            for batch_pos, block_id in enumerate(batch_ids):
                local_indices = exact_indices_from_sampled_coordinates(
                    batch_points[batch_pos], sampled_batch[batch_pos]
                )
                selected_parts.append(
                    blocks[block_id][local_indices].astype(np.int64, copy=False)
                )

    if not selected_parts:
        raise RuntimeError("Hierarchical FPS selected no points")

    selected = np.concatenate(selected_parts).astype(np.int64)
    selected.sort()

    if len(selected) != target_points:
        raise RuntimeError(
            f"Selected count mismatch: {len(selected)} != {target_points}"
        )
    if len(np.unique(selected)) != target_points:
        raise RuntimeError("Selected original indices are not unique")
    if selected[0] < 0 or selected[-1] >= original_count:
        raise RuntimeError("Selected original indices are out of range")

    stats = {
        "fps_method": "hierarchical_spatial_fps",
        "fps_partition": "morton",
        "morton_bits": int(morton_bits),
        "fps_block_size": int(block_size),
        "fps_batch_size": int(fps_batch_size),
        "num_blocks": int(len(blocks)),
        "min_block_size": int(min(block_sizes)),
        "max_block_size": int(max(block_sizes)),
        "min_block_quota": int(quotas.min()),
        "max_block_quota": int(quotas.max()),
    }
    return selected, stats
