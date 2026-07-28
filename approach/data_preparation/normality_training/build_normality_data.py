from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import random
import shutil
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

import h5py
import numpy as np
import open3d as o3d
import torch
import yaml
from einops import rearrange
from tqdm import tqdm

from approach.train.candidate_generator.backend import (
    multi_gpu_gradpu_upsample_once,
    start_patch_workers,
    stop_patch_workers,
)
import sys
import os
import time
import gc
import multiprocessing as mp
import queue


PATCH_KEY = "patch_1024"


ANOMALY_CANONICAL_H5_FIELDS = (
    "patch_1024",
    "seed_xyz",
    "patch_centroid",
    "patch_furthest",
    "class_name",
    "sample_name",
    "patch_idx",
)

ANOMALY_CANONICAL_FLOAT_FIELDS = (
    "patch_1024",
    "seed_xyz",
    "patch_centroid",
    "patch_furthest",
)

ANOMALY_CANONICAL_STRING_FIELDS = (
    "class_name",
    "sample_name",
)

ANOMALY_CANONICAL_INTEGER_FIELDS = (
    "patch_idx",
)
TRAIN_H5_NAME = "train_normality_patches.h5"
VALIDATION_H5_NAME = "validation_normality_patches.h5"
GENERATOR_DATASET = "pu1k"
UPSAMPLING_RATE = 4
PATCH_POINTS = 1024
PATCH_RATE = 3


class NormalityDataError(RuntimeError):
    pass


def repository_root() -> Path:
    current_file = Path(__file__).resolve()

    for parent in current_file.parents:
        if (
            (parent / "approach").is_dir()
            and (parent / "configs").is_dir()
            and (parent / "training_artifacts").is_dir()
        ):
            return parent

    raise NormalityDataError(
        "Could not locate the PC2-AD repository root "
        "from {}".format(current_file)
    )



def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build normality-training data through one "
            "configuration-driven public entry."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--max_samples",
        "--max-samples",
        dest="max_samples",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max_patches_per_sample",
        "--max-patches-per-sample",
        dest="max_patches_per_sample",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--validate_only",
        "--validate-only",
        dest="validate_only",
        action="store_true",
    )
    return parser.parse_args(argv)

def load_config(
    path: Path,
) -> Mapping[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        value = yaml.safe_load(handle)

    if not isinstance(value, dict):
        raise NormalityDataError(
            f"configuration must be a mapping: {path}"
        )

    return value



def parse_config_gpu_ids(value: Any) -> List[int]:
    if isinstance(value, str):
        gpu_ids = parse_gpu_ids(value)
    elif isinstance(value, list):
        try:
            gpu_ids = [int(item) for item in value]
        except (TypeError, ValueError) as error:
            raise NormalityDataError(
                "execution.gpus contains a non-integer value"
            ) from error
    else:
        raise NormalityDataError(
            "execution.gpus must be a list or comma-separated string"
        )

    if not gpu_ids:
        raise NormalityDataError(
            "execution.gpus must contain at least one GPU"
        )

    if len(gpu_ids) != len(set(gpu_ids)):
        raise NormalityDataError(
            "duplicate GPU identifiers are not allowed"
        )

    if any(gpu_id < 0 for gpu_id in gpu_ids):
        raise NormalityDataError(
            "GPU identifiers must be non-negative"
        )

    return gpu_ids




def prebuilt_sparse_model_arguments(
    refine_iterations: int,
    test_step_size: float,
):
    from approach.train.candidate_generator.vendor.gradpu.args.pu1k_args import (
        parse_pu1k_args,
    )

    old_argv = sys.argv[:]

    try:
        sys.argv = [old_argv[0]]
        args = parse_pu1k_args()
    finally:
        sys.argv = old_argv

    args.dataset = "real3d_ad_normality_patch"
    args.num_points = 256
    args.up_rate = 4
    args.use_random_input = False
    args.truncate_distance = False
    args.num_iterations = int(
        refine_iterations
    )
    args.test_step_size = float(
        test_step_size
    )

    if args.num_iterations != 10:
        raise NormalityDataError(
            "Real3D-AD normality generation requires "
            "refine_iterations=10"
        )

    if args.test_step_size != 500.0:
        raise NormalityDataError(
            "Real3D-AD normality generation requires "
            "test_step_size=500"
        )

    return args


def prebuilt_sparse_torch_load(
    path: Path,
    map_location: Any,
) -> Any:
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


def prebuilt_sparse_extract_model_state(
    checkpoint: Any,
) -> Mapping[str, Any]:
    if isinstance(checkpoint, dict):
        for key in (
            "model_state_dict",
            "model",
            "state_dict",
        ):
            value = checkpoint.get(key)

            if isinstance(value, dict):
                return value

        if checkpoint and all(
            torch.is_tensor(value)
            for value in checkpoint.values()
        ):
            return checkpoint

    raise NormalityDataError(
        "Could not locate a model state_dict "
        "in candidate checkpoint"
    )


def prebuilt_sparse_clean_state_dict(
    state: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        (
            key[7:]
            if key.startswith("module.")
            else key
        ): value
        for key, value in state.items()
    }


def normalize_candidate_sparse_batch(
    sparse_global: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sparse_global = np.asarray(
        sparse_global,
        dtype=np.float32,
    )

    if (
        sparse_global.ndim != 3
        or sparse_global.shape[1:] != (256, 3)
    ):
        raise NormalityDataError(
            "Bad sparse shape: {}".format(
                sparse_global.shape
            )
        )

    if not np.isfinite(
        sparse_global
    ).all():
        raise NormalityDataError(
            "Sparse batch contains NaN/Inf"
        )

    centroid = sparse_global.mean(
        axis=1
    ).astype(np.float32)

    centered = (
        sparse_global
        - centroid[:, None, :]
    )

    furthest = np.linalg.norm(
        centered,
        axis=2,
    ).max(axis=1).astype(np.float32)

    if (
        np.any(~np.isfinite(furthest))
        or np.any(furthest <= 1e-12)
    ):
        raise NormalityDataError(
            "Degenerate sparse patch found"
        )

    normalized = (
        centered
        / furthest[:, None, None]
    )

    return (
        normalized.astype(np.float32),
        centroid.astype(np.float32),
        furthest.astype(np.float32),
    )


def normalize_candidate_refined_batch(
    refined_normalized: np.ndarray,
    source_centroid: np.ndarray,
    source_furthest: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    refined = np.asarray(
        refined_normalized,
        dtype=np.float64,
    )
    source_center = np.asarray(
        source_centroid,
        dtype=np.float64,
    )
    source_scale = np.asarray(
        source_furthest,
        dtype=np.float64,
    )

    if (
        refined.ndim != 3
        or refined.shape[1:] != (1024, 3)
    ):
        raise NormalityDataError(
            "Bad refined shape: {}".format(
                refined.shape
            )
        )

    if source_center.shape != (
        refined.shape[0],
        3,
    ):
        raise NormalityDataError(
            "Bad source_centroid shape: {}".format(
                source_center.shape
            )
        )

    if source_scale.shape != (
        refined.shape[0],
    ):
        raise NormalityDataError(
            "Bad source_furthest shape: {}".format(
                source_scale.shape
            )
        )

    if not np.isfinite(refined).all():
        raise NormalityDataError(
            "Refined patches contain NaN/Inf"
        )

    if not np.isfinite(
        source_center
    ).all():
        raise NormalityDataError(
            "Source centroids contain NaN/Inf"
        )

    if (
        np.any(~np.isfinite(source_scale))
        or np.any(source_scale <= 1e-12)
    ):
        raise NormalityDataError(
            "Invalid source patch scales"
        )

    refined_centroid = refined.mean(
        axis=1,
        dtype=np.float64,
    )

    centered = (
        refined
        - refined_centroid[:, None, :]
    )

    refined_furthest = np.linalg.norm(
        centered,
        axis=2,
    ).max(axis=1)

    if (
        np.any(
            ~np.isfinite(
                refined_furthest
            )
        )
        or np.any(
            refined_furthest <= 1e-12
        )
    ):
        raise NormalityDataError(
            "Degenerate refined patch found"
        )

    patch_normalized = (
        centered
        / refined_furthest[:, None, None]
    )

    patch_centroid = (
        source_center
        + source_scale[:, None]
        * refined_centroid
    )

    patch_furthest = (
        source_scale
        * refined_furthest
    )

    return (
        patch_normalized.astype(np.float32),
        patch_centroid.astype(np.float32),
        patch_furthest.astype(np.float32),
    )


class PrebuiltSparseFrozenBackend:
    def __init__(
        self,
        checkpoint_path: Path,
        gpu_id: int,
        seed: int,
        refine_iterations: int,
        test_step_size: float,
        model_args=None,
    ) -> None:
        from approach.train.candidate_generator.vendor.gradpu.models.P2PNet import (
            P2PNet,
        )

        self.gpu_id = int(gpu_id)
        self.device = torch.device(
            "cuda:{}".format(self.gpu_id)
        )

        torch.cuda.set_device(
            self.gpu_id
        )

        worker_seed = (
            int(seed)
            + self.gpu_id
        )

        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        torch.cuda.manual_seed_all(
            worker_seed
        )

        self.model_args = (
            SimpleNamespace(**vars(model_args))
            if model_args is not None
            else prebuilt_sparse_model_arguments(
                refine_iterations=refine_iterations,
                test_step_size=test_step_size,
            )
        )

        self.model = P2PNet(
            self.model_args
        )

        checkpoint = prebuilt_sparse_torch_load(
            checkpoint_path,
            map_location="cpu",
        )

        state = (
            prebuilt_sparse_clean_state_dict(
                prebuilt_sparse_extract_model_state(
                    checkpoint
                )
            )
        )

        self.model.load_state_dict(
            state,
            strict=True,
        )

        self.model = self.model.to(
            self.device
        )
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad_(
                False
            )

    def refine_candidate_tensor(self, candidate: torch.Tensor) -> torch.Tensor:
        if candidate.ndim != 3 or tuple(candidate.shape[1:]) != (3, 1024):
            raise NormalityDataError("Bad candidate tensor shape: {}".format(tuple(candidate.shape)))
        candidate = candidate.to(self.device, dtype=torch.float32, non_blocking=True).contiguous()
        with torch.no_grad():
            global_features, local_features = self.model.extract_feature(candidate)
        updated = candidate.clone().detach().requires_grad_(True)
        for _ in range(int(self.model_args.num_iterations)):
            predicted_distance = self.model.regress_distance(candidate, updated, global_features, local_features)
            if bool(self.model_args.truncate_distance):
                predicted_distance = torch.clamp(predicted_distance, max=float(self.model_args.max_dist))
            gradient = torch.autograd.grad(predicted_distance.mean(), updated, create_graph=False, retain_graph=False, only_inputs=True)[0]
            with torch.no_grad():
                updated = updated - float(self.model_args.test_step_size) * gradient
            updated = updated.detach().requires_grad_(True)
        return updated.detach().contiguous()

    def refine_batch_tensor(self, sparse_normalized: torch.Tensor) -> torch.Tensor:
        from approach.train.candidate_generator.vendor.gradpu.models.utils import midpoint_interpolate
        if sparse_normalized.ndim != 3 or tuple(sparse_normalized.shape[1:]) != (256, 3):
            raise NormalityDataError("Bad normalized sparse tensor shape: {}".format(tuple(sparse_normalized.shape)))
        sparse = sparse_normalized.to(self.device, dtype=torch.float32, non_blocking=True).transpose(1, 2).contiguous()
        with torch.no_grad():
            candidate = midpoint_interpolate(self.model_args, sparse).detach().contiguous()
        expected_shape = (sparse.shape[0], 3, 1024)
        if tuple(candidate.shape) != expected_shape:
            raise NormalityDataError("midpoint_interpolate returned {}, expected {}".format(tuple(candidate.shape), expected_shape))
        with torch.no_grad():
            global_features, local_features = self.model.extract_feature(candidate)
        updated = candidate.clone().detach().requires_grad_(True)
        for _ in range(int(self.model_args.num_iterations)):
            predicted_distance = self.model.regress_distance(candidate, updated, global_features, local_features)
            if bool(self.model_args.truncate_distance):
                predicted_distance = torch.clamp(predicted_distance, max=float(self.model_args.max_dist))
            gradient = torch.autograd.grad(predicted_distance.mean(), updated, create_graph=False, retain_graph=False, only_inputs=True)[0]
            with torch.no_grad():
                updated = updated - float(self.model_args.test_step_size) * gradient
            updated = updated.detach().requires_grad_(True)
        return updated.detach().transpose(1, 2).contiguous()

    def refine_batch(
        self,
        sparse_normalized: np.ndarray,
    ) -> np.ndarray:
        from approach.train.candidate_generator.vendor.gradpu.models.utils import (
            midpoint_interpolate,
        )

        sparse_value = np.ascontiguousarray(
            sparse_normalized,
            dtype=np.float32,
        )

        if (
            sparse_value.ndim != 3
            or sparse_value.shape[1:]
            != (256, 3)
        ):
            raise NormalityDataError(
                "Bad normalized sparse shape: {}".format(
                    sparse_value.shape
                )
            )

        sparse = torch.from_numpy(
            sparse_value
        ).to(self.device)

        sparse = sparse.transpose(
            1,
            2,
        ).contiguous()

        with torch.no_grad():
            candidate = midpoint_interpolate(
                self.model_args,
                sparse,
            )

        candidate = (
            candidate
            .detach()
            .contiguous()
        )

        expected_shape = (
            sparse.shape[0],
            3,
            1024,
        )

        if tuple(
            candidate.shape
        ) != expected_shape:
            raise NormalityDataError(
                "midpoint_interpolate returned {}, "
                "expected {}".format(
                    tuple(candidate.shape),
                    expected_shape,
                )
            )

        with torch.no_grad():
            (
                global_features,
                local_features,
            ) = self.model.extract_feature(
                candidate
            )

        updated = (
            candidate.clone()
            .detach()
            .requires_grad_(True)
        )

        for _ in range(
            int(
                self.model_args.num_iterations
            )
        ):
            predicted_distance = (
                self.model.regress_distance(
                    candidate,
                    updated,
                    global_features,
                    local_features,
                )
            )

            if bool(
                self.model_args.truncate_distance
            ):
                predicted_distance = torch.clamp(
                    predicted_distance,
                    max=float(
                        self.model_args.max_dist
                    ),
                )

            gradient = torch.autograd.grad(
                predicted_distance.mean(),
                updated,
                create_graph=False,
                retain_graph=False,
                only_inputs=True,
            )[0]

            with torch.no_grad():
                updated = (
                    updated
                    - float(
                        self.model_args.test_step_size
                    )
                    * gradient
                )

            updated = (
                updated.detach()
                .requires_grad_(True)
            )

        refined = (
            updated.detach()
            .transpose(1, 2)
            .contiguous()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        del (
            sparse,
            candidate,
            global_features,
            local_features,
            updated,
        )

        return refined


def infer_prebuilt_sparse_arrays(
    sparse_global: np.ndarray,
    backend: PrebuiltSparseFrozenBackend,
    inference_batch_size: int,
) -> Dict[str, np.ndarray]:
    sparse_value = np.ascontiguousarray(sparse_global, dtype=np.float32)
    if sparse_value.ndim != 3 or tuple(sparse_value.shape[1:]) != (256, 3):
        raise NormalityDataError(
            "Bad candidate sparse shape: {}".format(sparse_value.shape)
        )

    patch_count = int(sparse_value.shape[0])
    if patch_count <= 0:
        raise NormalityDataError("Candidate-patch batch is empty")
    if inference_batch_size <= 0:
        raise NormalityDataError("inference_batch_size must be positive")

    host_tensor = torch.from_numpy(sparse_value).pin_memory()
    sparse_gpu = host_tensor.to(
        backend.device,
        dtype=torch.float32,
        non_blocking=True,
    )

    patch_chunks = []
    source_center_chunks = []
    source_scale_chunks = []
    patch_center_chunks = []
    patch_scale_chunks = []

    for start in range(0, patch_count, inference_batch_size):
        end = min(start + inference_batch_size, patch_count)
        sparse64 = sparse_gpu[start:end].to(torch.float64)
        sparse_center64 = sparse64.mean(dim=1)
        sparse_centered64 = sparse64 - sparse_center64[:, None, :]
        sparse_scale64 = (
            torch.linalg.vector_norm(sparse_centered64, dim=2)
            .amax(dim=1)
            .clamp_min(1e-12)
        )
        sparse_normalized = (
            sparse_centered64 / sparse_scale64[:, None, None]
        ).to(torch.float32)

        refined = backend.refine_batch_tensor(sparse_normalized)
        refined64 = refined.to(torch.float64)
        refined_center64 = refined64.mean(dim=1)
        refined_centered64 = refined64 - refined_center64[:, None, :]
        refined_scale64 = (
            torch.linalg.vector_norm(refined_centered64, dim=2)
            .amax(dim=1)
            .clamp_min(1e-12)
        )

        patch_chunks.append(
            (refined_centered64 / refined_scale64[:, None, None]).to(
                torch.float32
            )
        )
        source_center_chunks.append(sparse_center64.to(torch.float32))
        source_scale_chunks.append(sparse_scale64.to(torch.float32))
        patch_center_chunks.append(
            (
                sparse_center64
                + sparse_scale64[:, None] * refined_center64
            ).to(torch.float32)
        )
        patch_scale_chunks.append(
            (sparse_scale64 * refined_scale64).to(torch.float32)
        )

    patch_gpu = torch.cat(patch_chunks, dim=0).contiguous()
    source_center_gpu = torch.cat(source_center_chunks, dim=0).contiguous()
    source_scale_gpu = torch.cat(source_scale_chunks, dim=0).contiguous()
    patch_center_gpu = torch.cat(patch_center_chunks, dim=0).contiguous()
    patch_scale_gpu = torch.cat(patch_scale_chunks, dim=0).contiguous()

    sizes = (
        patch_gpu.numel(),
        source_center_gpu.numel(),
        source_scale_gpu.numel(),
        patch_center_gpu.numel(),
        patch_scale_gpu.numel(),
    )
    packed = torch.cat(
        (
            patch_gpu.reshape(-1),
            source_center_gpu.reshape(-1),
            source_scale_gpu.reshape(-1),
            patch_center_gpu.reshape(-1),
            patch_scale_gpu.reshape(-1),
        ),
        dim=0,
    )
    packed_cpu = packed.cpu().numpy()
    offsets = np.cumsum((0,) + sizes)

    return {
        "patch_1024": packed_cpu[offsets[0]:offsets[1]].reshape(
            patch_count, 1024, 3
        ),
        "source_sparse_centroid": packed_cpu[offsets[1]:offsets[2]].reshape(
            patch_count, 3
        ),
        "source_sparse_furthest": packed_cpu[offsets[2]:offsets[3]],
        "patch_centroid": packed_cpu[offsets[3]:offsets[4]].reshape(
            patch_count, 3
        ),
        "patch_furthest": packed_cpu[offsets[4]:offsets[5]],
    }



PREBUILT_SPARSE_REQUIRED_FIELDS = (
    "poisson_256",
    "class_name",
    "sample_name",
    "patch_idx",
    "seed_source_index",
    "seed_xyz",
)


def decode_string_array(
    values: np.ndarray,
) -> List[str]:
    return [
        value.decode("utf-8")
        if isinstance(value, bytes)
        else str(value)
        for value in values
    ]


def resolve_required_source_file(
    source: Mapping[str, Any],
    path_key: str,
    sha256_key: str,
) -> Tuple[Path, str]:
    value = str(
        source.get(path_key, "")
    ).strip()

    if not value:
        raise NormalityDataError(
            "source.{} must not be empty".format(
                path_key
            )
        )

    source_path = resolve_repository_path(
        repository_root(),
        value,
    )

    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    expected_sha256 = str(
        source.get(sha256_key, "")
    ).strip()

    if not expected_sha256:
        raise NormalityDataError(
            "source.{} must not be empty".format(
                sha256_key
            )
        )

    actual_sha256 = sha256_file(
        source_path
    )

    if actual_sha256 != expected_sha256:
        raise NormalityDataError(
            "{} SHA256 mismatch: {} != {}".format(
                path_key,
                actual_sha256,
                expected_sha256,
            )
        )

    return source_path, actual_sha256


def inspect_prebuilt_sparse_patches(
    path: Path,
    split: str,
    expected_rows: int,
    expected_per_class: int,
    expected_classes: Sequence[str],
) -> Dict[str, Any]:
    with h5py.File(path, "r") as handle:
        missing = sorted(
            set(
                PREBUILT_SPARSE_REQUIRED_FIELDS
            ).difference(handle.keys())
        )

        if missing:
            raise NormalityDataError(
                "{} is missing fields {}".format(
                    path,
                    missing,
                )
            )

        if tuple(handle["poisson_256"].shape) != (
            expected_rows,
            256,
            3,
        ):
            raise NormalityDataError(
                "{} poisson_256 shape mismatch: {}".format(
                    split,
                    handle["poisson_256"].shape,
                )
            )

        one_dimensional_fields = (
            "class_name",
            "sample_name",
            "patch_idx",
            "seed_source_index",
        )

        for field_name in one_dimensional_fields:
            if tuple(
                handle[field_name].shape
            ) != (expected_rows,):
                raise NormalityDataError(
                    "{} {} shape mismatch: {}".format(
                        split,
                        field_name,
                        handle[field_name].shape,
                    )
                )

        if tuple(handle["seed_xyz"].shape) != (
            expected_rows,
            3,
        ):
            raise NormalityDataError(
                "{} seed_xyz shape mismatch: {}".format(
                    split,
                    handle["seed_xyz"].shape,
                )
            )

        pre_normalized = bool(
            handle.attrs.get(
                "pre_normalized",
                True,
            )
        )

        if pre_normalized:
            raise NormalityDataError(
                "{} must have pre_normalized=False".format(
                    path
                )
            )

        class_names = decode_string_array(
            handle["class_name"][:]
        )
        sample_names = decode_string_array(
            handle["sample_name"][:]
        )
        patch_indices = np.asarray(
            handle["patch_idx"][:],
            dtype=np.int64,
        )

        if any(not value for value in sample_names):
            raise NormalityDataError(
                "{} contains an empty sample_name".format(
                    path
                )
            )

        unknown_classes = sorted(
            set(class_names).difference(
                expected_classes
            )
        )

        if unknown_classes:
            raise NormalityDataError(
                "{} contains unknown classes {}".format(
                    path,
                    unknown_classes,
                )
            )

        class_counts = {
            class_name: int(
                class_names.count(class_name)
            )
            for class_name in expected_classes
        }

        for class_name, count in class_counts.items():
            if count != expected_per_class:
                raise NormalityDataError(
                    "{}/{} expected {} rows, got {}".format(
                        split,
                        class_name,
                        expected_per_class,
                        count,
                    )
                )

        groups: Dict[
            Tuple[str, str],
            List[int],
        ] = {}

        for row_index, group_key in enumerate(
            zip(
                class_names,
                sample_names,
            )
        ):
            groups.setdefault(
                group_key,
                [],
            ).append(row_index)

        expected_template_count = (
            expected_rows // 256
        )

        if len(groups) != expected_template_count:
            raise NormalityDataError(
                "{} expected {} templates, got {}".format(
                    split,
                    expected_template_count,
                    len(groups),
                )
            )

        group_records: Dict[
            Tuple[str, str],
            Dict[str, int],
        ] = {}

        for group_key, row_indices in groups.items():
            rows = np.asarray(
                row_indices,
                dtype=np.int64,
            )

            if rows.shape != (256,):
                raise NormalityDataError(
                    "{}/{} expected 256 rows, got {}".format(
                        split,
                        group_key,
                        rows.shape[0],
                    )
                )

            expected_source_rows = np.arange(
                rows[0],
                rows[0] + 256,
                dtype=np.int64,
            )

            if not np.array_equal(
                rows,
                expected_source_rows,
            ):
                raise NormalityDataError(
                    "{}/{} source rows are not contiguous".format(
                        split,
                        group_key,
                    )
                )

            local_patch_indices = (
                patch_indices[rows]
            )

            if not np.array_equal(
                local_patch_indices,
                np.arange(
                    256,
                    dtype=np.int64,
                ),
            ):
                raise NormalityDataError(
                    "{}/{} patch_idx is not 0..255".format(
                        split,
                        group_key,
                    )
                )

            group_records[group_key] = {
                "source_row_start": int(
                    rows[0]
                ),
                "source_row_end": int(
                    rows[-1] + 1
                ),
                "patch_count": 256,
            }

    return {
        "path": str(path),
        "split": split,
        "row_count": expected_rows,
        "template_count": len(
            group_records
        ),
        "class_counts": class_counts,
        "pre_normalized": False,
        "groups": group_records,
    }


def read_template_split_contract(
    path: Path,
    expected_classes: Sequence[str],
) -> Dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(
            reader.fieldnames or []
        )

        required_columns = {
            "class_name",
            "sample_name",
            "relative_train_path",
            "input_path",
            "split",
        }

        missing = sorted(
            required_columns.difference(
                fieldnames
            )
        )

        if missing:
            raise NormalityDataError(
                "{} is missing columns {}".format(
                    path,
                    missing,
                )
            )

        rows = [
            dict(row)
            for row in reader
        ]

    if len(rows) != 48:
        raise NormalityDataError(
            "template_split.csv expected 48 rows, got {}".format(
                len(rows)
            )
        )

    keys = [
        (
            str(row["class_name"]),
            str(row["sample_name"]),
        )
        for row in rows
    ]

    if len(keys) != len(set(keys)):
        raise NormalityDataError(
            "template_split.csv contains duplicate templates"
        )

    unknown_classes = sorted(
        {
            str(row["class_name"])
            for row in rows
        }.difference(expected_classes)
    )

    if unknown_classes:
        raise NormalityDataError(
            "template_split.csv contains unknown classes {}".format(
                unknown_classes
            )
        )

    normalized_rows = []
    split_counts = {
        "train": 0,
        "validation": 0,
    }
    class_split_counts = {
        class_name: {
            "train": 0,
            "validation": 0,
        }
        for class_name in expected_classes
    }

    for row in rows:
        split = str(
            row["split"]
        ).strip().lower()

        if split == "val":
            split = "validation"

        if split not in {
            "train",
            "validation",
        }:
            raise NormalityDataError(
                "Unknown template split {!r}".format(
                    row["split"]
                )
            )

        class_name = str(
            row["class_name"]
        )
        sample_name = str(
            row["sample_name"]
        )

        split_counts[split] += 1
        class_split_counts[
            class_name
        ][split] += 1

        normalized = dict(row)
        normalized["split"] = split
        normalized_rows.append(
            normalized
        )

    if split_counts != {
        "train": 36,
        "validation": 12,
    }:
        raise NormalityDataError(
            "template split counts mismatch: {}".format(
                split_counts
            )
        )

    for class_name, counts in class_split_counts.items():
        if counts != {
            "train": 3,
            "validation": 1,
        }:
            raise NormalityDataError(
                "{} template split mismatch: {}".format(
                    class_name,
                    counts,
                )
            )

    return {
        "path": str(path),
        "row_count": len(
            normalized_rows
        ),
        "split_counts": split_counts,
        "class_split_counts": (
            class_split_counts
        ),
        "rows": normalized_rows,
    }



PREBUILT_SPARSE_CACHE_FIELDS = (
    "patch_1024",
    "seed_xyz",
    "patch_centroid",
    "patch_furthest",
    "patch_idx",
    "seed_source_index",
    "source_sparse_centroid",
    "source_sparse_furthest",
)


def prebuilt_sparse_stable_hash(
    value: Mapping[str, Any],
) -> str:
    payload = json.dumps(
        dict(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")

    return hashlib.sha256(
        payload
    ).hexdigest()


def prebuilt_sparse_discover_groups(
    path: Path,
    split: str,
) -> Dict[Tuple[str, str], Dict[str, int]]:
    with h5py.File(path, "r") as handle:
        class_names = decode_string_array(
            handle["class_name"][:]
        )
        sample_names = decode_string_array(
            handle["sample_name"][:]
        )
        patch_indices = np.asarray(
            handle["patch_idx"][:],
            dtype=np.int64,
        )

    groups: Dict[
        Tuple[str, str],
        List[int],
    ] = {}

    for row_index, key in enumerate(
        zip(class_names, sample_names)
    ):
        groups.setdefault(
            key,
            [],
        ).append(row_index)

    result = {}

    for key, row_list in groups.items():
        rows = np.asarray(
            row_list,
            dtype=np.int64,
        )

        if rows.shape != (256,):
            raise NormalityDataError(
                "{}/{} expected 256 rows, got {}".format(
                    split,
                    key,
                    rows.shape[0],
                )
            )

        expected_rows = np.arange(
            rows[0],
            rows[0] + 256,
            dtype=np.int64,
        )

        if not np.array_equal(
            rows,
            expected_rows,
        ):
            raise NormalityDataError(
                "{}/{} rows are not contiguous".format(
                    split,
                    key,
                )
            )

        if not np.array_equal(
            patch_indices[rows],
            np.arange(
                256,
                dtype=np.int64,
            ),
        ):
            raise NormalityDataError(
                "{}/{} patch_idx is not 0..255".format(
                    split,
                    key,
                )
            )

        result[key] = {
            "source_row_start": int(
                rows[0]
            ),
            "source_row_end": int(
                rows[-1] + 1
            ),
            "patch_count": 256,
        }

    return result


def prebuilt_sparse_cache_path(
    output_root: Path,
    class_name: str,
    sample_name: str,
) -> Path:
    return (
        output_root
        / "cache"
        / class_name
        / "{}.npz".format(sample_name)
    ).resolve()


def prebuilt_sparse_build_tasks(
    public_config: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    source = public_config["source"]
    output_root = Path(
        public_config["output_root"]
    ).resolve()

    train_h5, _ = resolve_required_source_file(
        source,
        "train_h5",
        "train_sha256",
    )

    validation_h5, _ = (
        resolve_required_source_file(
            source,
            "validation_h5",
            "validation_sha256",
        )
    )

    template_csv, _ = (
        resolve_required_source_file(
            source,
            "template_split_csv",
            "template_split_sha256",
        )
    )

    with template_csv.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = [
            dict(row)
            for row in csv.DictReader(handle)
        ]

    group_maps = {
        "train": prebuilt_sparse_discover_groups(
            train_h5,
            "train",
        ),
        "validation": (
            prebuilt_sparse_discover_groups(
                validation_h5,
                "validation",
            )
        ),
    }

    h5_paths = {
        "train": train_h5.resolve(),
        "validation": (
            validation_h5.resolve()
        ),
    }

    tasks = []

    for row in rows:
        split = str(
            row["split"]
        ).strip().lower()

        if split == "val":
            split = "validation"

        class_name = str(
            row["class_name"]
        )
        sample_name = str(
            row["sample_name"]
        )
        key = (
            class_name,
            sample_name,
        )

        if split not in group_maps:
            raise NormalityDataError(
                "Unknown split {!r}".format(
                    split
                )
            )

        if key not in group_maps[split]:
            raise NormalityDataError(
                "Template {}/{}/{} is absent "
                "from source H5".format(
                    split,
                    class_name,
                    sample_name,
                )
            )

        group = group_maps[split][key]

        tasks.append(
            {
                "class_name": class_name,
                "sample_name": sample_name,
                "relative_train_path": str(
                    row["relative_train_path"]
                ),
                "input_path": str(
                    row["input_path"]
                ),
                "split": split,
                "source_h5": str(
                    h5_paths[split]
                ),
                "source_row_start": int(
                    group[
                        "source_row_start"
                    ]
                ),
                "source_row_end": int(
                    group[
                        "source_row_end"
                    ]
                ),
                "patch_count": 256,
                "cache_path": str(
                    prebuilt_sparse_cache_path(
                        output_root,
                        class_name,
                        sample_name,
                    )
                ),
            }
        )

    task_keys = {
        (
            task["split"],
            task["class_name"],
            task["sample_name"],
        )
        for task in tasks
    }

    source_keys = {
        (
            split,
            class_name,
            sample_name,
        )
        for split, groups in group_maps.items()
        for (
            class_name,
            sample_name,
        ) in groups
    }

    if task_keys != source_keys:
        raise NormalityDataError(
            "Template/H5 task mismatch: "
            "missing={} extra={}".format(
                sorted(
                    source_keys.difference(
                        task_keys
                    )
                ),
                sorted(
                    task_keys.difference(
                        source_keys
                    )
                ),
            )
        )

    tasks.sort(
        key=lambda task: (
            (
                0
                if task["split"] == "train"
                else 1
            ),
            int(
                task[
                    "source_row_start"
                ]
            ),
        )
    )

    if len(tasks) != 48:
        raise NormalityDataError(
            "Expected 48 template tasks, got {}".format(
                len(tasks)
            )
        )

    return tasks


def prebuilt_sparse_build_contract(
    public_config: Mapping[str, Any],
) -> Dict[str, Any]:
    source = public_config["source"]
    processing = public_config[
        "processing"
    ]

    contract = {
        "schema_version": 1,
        "dataset": public_config[
            "dataset_name"
        ],
        "source_mode": (
            "prebuilt_sparse_patches"
        ),
        "train_sha256": str(
            source["train_sha256"]
        ),
        "validation_sha256": str(
            source["validation_sha256"]
        ),
        "template_split_sha256": str(
            source[
                "template_split_sha256"
            ]
        ),
        "checkpoint_sha256": (
            public_config[
                "candidate_checkpoint_sha256"
            ]
        ),
        "input_field": "poisson_256",
        "input_points": 256,
        "output_field": "patch_1024",
        "output_points": 1024,
        "refine_iterations": int(
            processing.get(
                "refine_iterations",
                10,
            )
        ),
        "test_step_size": float(
            processing.get(
                "test_step_size",
                500.0,
            )
        ),
        "inference_batch_size": int(
            processing.get(
                "inference_batch_size",
                16,
            )
        ),
        "seed": int(
            processing.get(
                "seed",
                42,
            )
        ),
    }

    if contract["refine_iterations"] != 10:
        raise NormalityDataError(
            "refine_iterations must be 10"
        )

    if contract["test_step_size"] != 500.0:
        raise NormalityDataError(
            "test_step_size must be 500"
        )

    return contract


def prebuilt_sparse_validate_normalized(
    patches: np.ndarray,
) -> None:
    value = np.asarray(
        patches,
        dtype=np.float32,
    )

    if value.shape != (
        256,
        1024,
        3,
    ):
        raise NormalityDataError(
            "Invalid cached patch shape {}".format(
                value.shape
            )
        )

    if not np.isfinite(value).all():
        raise NormalityDataError(
            "Cached patches contain NaN/Inf"
        )

    center_error = float(
        np.abs(
            value.mean(
                axis=1,
                dtype=np.float64,
            )
        ).max()
    )

    radius_error = float(
        np.abs(
            np.linalg.norm(
                value,
                axis=2,
            ).max(axis=1)
            - 1.0
        ).max()
    )

    if center_error > 5e-6:
        raise NormalityDataError(
            "Cached patch center error={}".format(
                center_error
            )
        )

    if radius_error > 5e-5:
        raise NormalityDataError(
            "Cached patch radius error={}".format(
                radius_error
            )
        )


def prebuilt_sparse_save_cache(
    cache_path: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> None:
    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = cache_path.with_name(
        ".{}.tmp-{}-{}".format(
            cache_path.name,
            os.getpid(),
            time.time_ns(),
        )
    )

    missing = sorted(
        set(
            PREBUILT_SPARSE_CACHE_FIELDS
        ).difference(arrays.keys())
    )

    if missing:
        raise NormalityDataError(
            "Cache arrays are missing {}".format(
                missing
            )
        )

    try:
        with temporary.open("wb") as handle:
            np.savez(
                handle,
                **{
                    key: np.asarray(
                        arrays[key]
                    )
                    for key in (
                        PREBUILT_SPARSE_CACHE_FIELDS
                    )
                },
                metadata_json=np.asarray(
                    json.dumps(
                        dict(metadata),
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    )
                ),
            )

        os.replace(
            temporary,
            cache_path,
        )
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def prebuilt_sparse_load_cache(
    cache_path: Path,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, Any],
]:
    with np.load(
        cache_path,
        allow_pickle=False,
    ) as handle:
        missing = sorted(
            set(
                PREBUILT_SPARSE_CACHE_FIELDS
            ).difference(handle.files)
        )

        if missing:
            raise NormalityDataError(
                "{} is missing cache fields {}".format(
                    cache_path,
                    missing,
                )
            )

        if "metadata_json" not in handle.files:
            raise NormalityDataError(
                "{} is missing metadata_json".format(
                    cache_path
                )
            )

        arrays = {
            key: handle[key].copy()
            for key in (
                PREBUILT_SPARSE_CACHE_FIELDS
            )
        }

        raw_metadata = handle[
            "metadata_json"
        ].item()

    if isinstance(
        raw_metadata,
        bytes,
    ):
        raw_metadata = raw_metadata.decode(
            "utf-8"
        )

    metadata = json.loads(
        str(raw_metadata)
    )

    return arrays, metadata


def prebuilt_sparse_validate_cache(
    task: Mapping[str, Any],
    build_fingerprint: str,
) -> Dict[str, Any]:
    cache_path = Path(
        str(task["cache_path"])
    )

    if not cache_path.is_file():
        raise FileNotFoundError(
            cache_path
        )

    arrays, metadata = (
        prebuilt_sparse_load_cache(
            cache_path
        )
    )

    expected_shapes = {
        "patch_1024": (
            256,
            1024,
            3,
        ),
        "seed_xyz": (256, 3),
        "patch_centroid": (256, 3),
        "patch_furthest": (256,),
        "patch_idx": (256,),
        "seed_source_index": (256,),
        "source_sparse_centroid": (
            256,
            3,
        ),
        "source_sparse_furthest": (
            256,
        ),
    }

    for key, expected_shape in (
        expected_shapes.items()
    ):
        if arrays[key].shape != expected_shape:
            raise NormalityDataError(
                "{} {} shape {} != {}".format(
                    cache_path,
                    key,
                    arrays[key].shape,
                    expected_shape,
                )
            )

    for key in (
        "patch_1024",
        "seed_xyz",
        "patch_centroid",
        "patch_furthest",
        "source_sparse_centroid",
        "source_sparse_furthest",
    ):
        if arrays[key].dtype != np.float32:
            raise NormalityDataError(
                "{} {} must be float32".format(
                    cache_path,
                    key,
                )
            )

        if not np.isfinite(
            arrays[key]
        ).all():
            raise NormalityDataError(
                "{} {} contains NaN/Inf".format(
                    cache_path,
                    key,
                )
            )

    for key in (
        "patch_idx",
        "seed_source_index",
    ):
        if arrays[key].dtype != np.int64:
            raise NormalityDataError(
                "{} {} must be int64".format(
                    cache_path,
                    key,
                )
            )

    if not np.array_equal(
        arrays["patch_idx"],
        np.arange(
            256,
            dtype=np.int64,
        ),
    ):
        raise NormalityDataError(
            "{} patch_idx changed".format(
                cache_path
            )
        )

    if np.any(
        arrays["patch_furthest"]
        <= 0
    ):
        raise NormalityDataError(
            "{} has invalid patch_furthest".format(
                cache_path
            )
        )

    if np.any(
        arrays[
            "source_sparse_furthest"
        ]
        <= 0
    ):
        raise NormalityDataError(
            "{} has invalid source scale".format(
                cache_path
            )
        )

    prebuilt_sparse_validate_normalized(
        arrays["patch_1024"]
    )

    expected_metadata = {
        "class_name": str(
            task["class_name"]
        ),
        "sample_name": str(
            task["sample_name"]
        ),
        "split": str(
            task["split"]
        ),
        "source_row_start": int(
            task["source_row_start"]
        ),
        "source_row_end": int(
            task["source_row_end"]
        ),
        "patch_count": 256,
        "build_fingerprint": str(
            build_fingerprint
        ),
    }

    for key, expected_value in (
        expected_metadata.items()
    ):
        if metadata.get(key) != expected_value:
            raise NormalityDataError(
                "{} metadata {} mismatch: "
                "{!r} != {!r}".format(
                    cache_path,
                    key,
                    metadata.get(key),
                    expected_value,
                )
            )

    return metadata



PREBUILT_SPARSE_PROVENANCE_FIELDS = (
    "seed_source_index",
    "source_sparse_centroid",
    "source_sparse_furthest",
)

PREBUILT_SPARSE_OUTPUT_FIELDS = (
    *ANOMALY_CANONICAL_H5_FIELDS,
    *PREBUILT_SPARSE_PROVENANCE_FIELDS,
)


def prebuilt_sparse_output_path(
    output_root: Path,
    split: str,
) -> Path:
    split_value = str(split).strip().lower()

    if split_value == "train":
        filename = TRAIN_H5_NAME
    elif split_value in (
        "val",
        "validation",
    ):
        filename = VALIDATION_H5_NAME
    else:
        raise NormalityDataError(
            "Unknown output split {!r}".format(
                split
            )
        )

    return (
        Path(output_root)
        / filename
    ).resolve()


def prebuilt_sparse_write_split_h5(
    output_path: Path,
    source_h5: Path,
    tasks: Sequence[Mapping[str, Any]],
    split: str,
    expected_count: int,
    build_fingerprint: str,
    build_contract: Mapping[str, Any],
) -> None:
    output_path = Path(
        output_path
    ).resolve()

    source_h5 = Path(
        source_h5
    ).resolve()

    split_value = str(
        split
    ).strip().lower()

    if split_value == "val":
        split_value = "validation"

    selected_tasks = [
        dict(task)
        for task in tasks
        if str(
            task["split"]
        ).strip().lower()
        in (
            {split_value}
            if split_value != "validation"
            else {
                "validation",
                "val",
            }
        )
    ]

    if not selected_tasks:
        raise NormalityDataError(
            "No tasks were provided for split {}".format(
                split_value
            )
        )

    selected_tasks.sort(
        key=lambda task: int(
            task["source_row_start"]
        )
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_name(
        ".{}.tmp-{}-{}".format(
            output_path.name,
            os.getpid(),
            time.time_ns(),
        )
    )

    string_dtype = h5py.string_dtype(
        encoding="utf-8"
    )

    written = np.zeros(
        int(expected_count),
        dtype=np.uint8,
    )

    try:
        with h5py.File(
            source_h5,
            "r",
        ) as source, h5py.File(
            temporary_path,
            "w",
        ) as output:
            patch_ds = output.create_dataset(
                "patch_1024",
                shape=(
                    int(expected_count),
                    1024,
                    3,
                ),
                dtype=np.float32,
                chunks=(
                    1,
                    1024,
                    3,
                ),
                compression="gzip",
                compression_opts=4,
            )

            seed_xyz_ds = output.create_dataset(
                "seed_xyz",
                shape=(
                    int(expected_count),
                    3,
                ),
                dtype=np.float32,
                compression="gzip",
                compression_opts=4,
            )

            patch_centroid_ds = (
                output.create_dataset(
                    "patch_centroid",
                    shape=(
                        int(expected_count),
                        3,
                    ),
                    dtype=np.float32,
                    compression="gzip",
                    compression_opts=4,
                )
            )

            patch_furthest_ds = (
                output.create_dataset(
                    "patch_furthest",
                    shape=(
                        int(expected_count),
                    ),
                    dtype=np.float32,
                    compression="gzip",
                    compression_opts=4,
                )
            )

            class_name_ds = (
                output.create_dataset(
                    "class_name",
                    shape=(
                        int(expected_count),
                    ),
                    dtype=string_dtype,
                )
            )

            sample_name_ds = (
                output.create_dataset(
                    "sample_name",
                    shape=(
                        int(expected_count),
                    ),
                    dtype=string_dtype,
                )
            )

            patch_idx_ds = output.create_dataset(
                "patch_idx",
                shape=(
                    int(expected_count),
                ),
                dtype=np.int64,
                compression="gzip",
                compression_opts=4,
            )

            seed_source_index_ds = (
                output.create_dataset(
                    "seed_source_index",
                    shape=(
                        int(expected_count),
                    ),
                    dtype=np.int64,
                    compression="gzip",
                    compression_opts=4,
                )
            )

            source_centroid_ds = (
                output.create_dataset(
                    "source_sparse_centroid",
                    shape=(
                        int(expected_count),
                        3,
                    ),
                    dtype=np.float32,
                    compression="gzip",
                    compression_opts=4,
                )
            )

            source_furthest_ds = (
                output.create_dataset(
                    "source_sparse_furthest",
                    shape=(
                        int(expected_count),
                    ),
                    dtype=np.float32,
                    compression="gzip",
                    compression_opts=4,
                )
            )

            for task in selected_tasks:
                start = int(
                    task[
                        "source_row_start"
                    ]
                )
                end = int(
                    task[
                        "source_row_end"
                    ]
                )

                if (
                    start < 0
                    or end > int(
                        expected_count
                    )
                    or end <= start
                ):
                    raise NormalityDataError(
                        "Invalid output row range "
                        "[{}:{}) for {}".format(
                            start,
                            end,
                            task[
                                "sample_name"
                            ],
                        )
                    )

                row_slice = slice(
                    start,
                    end,
                )

                arrays, _metadata = (
                    prebuilt_sparse_load_cache(
                        Path(
                            str(
                                task[
                                    "cache_path"
                                ]
                            )
                        )
                    )
                )

                expected_task_count = (
                    end - start
                )

                if expected_task_count != int(
                    task["patch_count"]
                ):
                    raise NormalityDataError(
                        "Task row count does not "
                        "match patch_count"
                    )

                if arrays[
                    "patch_1024"
                ].shape[0] != expected_task_count:
                    raise NormalityDataError(
                        "Cached patch count does not "
                        "match task row range"
                    )

                patch_ds[row_slice] = arrays[
                    "patch_1024"
                ]

                seed_xyz_ds[row_slice] = arrays[
                    "seed_xyz"
                ]

                patch_centroid_ds[row_slice] = (
                    arrays[
                        "patch_centroid"
                    ]
                )

                patch_furthest_ds[row_slice] = (
                    arrays[
                        "patch_furthest"
                    ]
                )

                patch_idx_ds[row_slice] = arrays[
                    "patch_idx"
                ]

                seed_source_index_ds[
                    row_slice
                ] = arrays[
                    "seed_source_index"
                ]

                source_centroid_ds[
                    row_slice
                ] = arrays[
                    "source_sparse_centroid"
                ]

                source_furthest_ds[
                    row_slice
                ] = arrays[
                    "source_sparse_furthest"
                ]

                class_name_ds[row_slice] = (
                    source[
                        "class_name"
                    ][row_slice]
                )

                sample_name_ds[row_slice] = (
                    source[
                        "sample_name"
                    ][row_slice]
                )

                written[row_slice] += 1

            if not np.all(
                written == 1
            ):
                bad_rows = np.where(
                    written != 1
                )[0][:20].tolist()

                raise NormalityDataError(
                    "{} output rows were not "
                    "written exactly once: {}".format(
                        split_value,
                        bad_rows,
                    )
                )

            output.attrs["split"] = (
                split_value
            )
            output.attrs["patch_count"] = int(
                expected_count
            )
            output.attrs["patch_size"] = 1024
            output.attrs["normalized"] = True
            output.attrs[
                "normalize_mode"
            ] = (
                "refined_patch_centroid_furthest"
            )
            output.attrs[
                "canonical_baseline"
            ] = "anomaly_shapenet"
            output.attrs[
                "source_mode"
            ] = "prebuilt_sparse_patches"
            output.attrs[
                "source_field"
            ] = "poisson_256"
            output.attrs[
                "source_pre_normalized"
            ] = False
            output.attrs[
                "build_fingerprint"
            ] = str(build_fingerprint)
            output.attrs[
                "build_contract_json"
            ] = json.dumps(
                dict(build_contract),
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def validate_prebuilt_sparse_output_h5(
    output_path: Path,
    source_h5: Path,
    split: str,
    expected_count: int,
    build_fingerprint: str,
    chunk_size: int = 64,
) -> Dict[str, Any]:
    output_path = Path(
        output_path
    ).resolve()

    source_h5 = Path(
        source_h5
    ).resolve()

    canonical_summary = (
        validate_anomaly_canonical_h5(
            output_path,
            expected_patch_count=int(
                expected_count
            ),
            expected_patch_points=1024,
            validate_patch_normalization=True,
            chunk_size=int(
                chunk_size
            ),
        )
    )

    with h5py.File(
        output_path,
        "r",
    ) as output, h5py.File(
        source_h5,
        "r",
    ) as source:
        missing = sorted(
            set(
                PREBUILT_SPARSE_PROVENANCE_FIELDS
            ).difference(output.keys())
        )

        if missing:
            raise NormalityDataError(
                "{} is missing provenance fields {}".format(
                    output_path,
                    missing,
                )
            )

        if str(
            output.attrs.get(
                "canonical_baseline",
                "",
            )
        ) != "anomaly_shapenet":
            raise NormalityDataError(
                "canonical_baseline attribute mismatch"
            )

        if str(
            output.attrs.get(
                "source_mode",
                "",
            )
        ) != "prebuilt_sparse_patches":
            raise NormalityDataError(
                "source_mode attribute mismatch"
            )

        if str(
            output.attrs.get(
                "build_fingerprint",
                "",
            )
        ) != str(build_fingerprint):
            raise NormalityDataError(
                "build_fingerprint attribute mismatch"
            )

        output_classes = decode_string_array(
            output["class_name"][:]
        )

        source_classes = decode_string_array(
            source["class_name"][:]
        )

        output_samples = decode_string_array(
            output["sample_name"][:]
        )

        source_samples = decode_string_array(
            source["sample_name"][:]
        )

        if output_classes != source_classes:
            raise NormalityDataError(
                "class_name source row order changed"
            )

        if output_samples != source_samples:
            raise NormalityDataError(
                "sample_name source row order changed"
            )

        if not np.array_equal(
            output["patch_idx"][:],
            source["patch_idx"][:],
        ):
            raise NormalityDataError(
                "patch_idx changed from source H5"
            )

        if not np.array_equal(
            output[
                "seed_source_index"
            ][:],
            source[
                "seed_source_index"
            ][:],
        ):
            raise NormalityDataError(
                "seed_source_index changed "
                "from source H5"
            )

        if not np.array_equal(
            output["seed_xyz"][:],
            source["seed_xyz"][:],
        ):
            raise NormalityDataError(
                "seed_xyz changed from source H5"
            )

        expected_shapes = {
            "seed_source_index": (
                int(expected_count),
            ),
            "source_sparse_centroid": (
                int(expected_count),
                3,
            ),
            "source_sparse_furthest": (
                int(expected_count),
            ),
        }

        for field, expected_shape in (
            expected_shapes.items()
        ):
            actual_shape = tuple(
                output[field].shape
            )

            if actual_shape != expected_shape:
                raise NormalityDataError(
                    "{} shape {} != {}".format(
                        field,
                        actual_shape,
                        expected_shape,
                    )
                )

        if output[
            "seed_source_index"
        ].dtype != np.dtype(np.int64):
            raise NormalityDataError(
                "seed_source_index must be int64"
            )

        for field in (
            "source_sparse_centroid",
            "source_sparse_furthest",
        ):
            if output[field].dtype != np.dtype(
                np.float32
            ):
                raise NormalityDataError(
                    "{} must be float32".format(
                        field
                    )
                )

        for start in range(
            0,
            int(expected_count),
            int(chunk_size),
        ):
            end = min(
                start + int(chunk_size),
                int(expected_count),
            )

            for field in (
                "source_sparse_centroid",
                "source_sparse_furthest",
            ):
                values = output[field][
                    start:end
                ]

                if not np.isfinite(
                    values
                ).all():
                    raise NormalityDataError(
                        "{} contains NaN/Inf in "
                        "rows [{}:{})".format(
                            field,
                            start,
                            end,
                        )
                    )

            if np.any(
                output[
                    "source_sparse_furthest"
                ][start:end]
                <= 0
            ):
                raise NormalityDataError(
                    "source_sparse_furthest "
                    "contains non-positive values"
                )

    result = dict(
        canonical_summary
    )

    result.update(
        {
            "split": str(split),
            "source_mode": (
                "prebuilt_sparse_patches"
            ),
            "canonical_baseline": (
                "anomaly_shapenet"
            ),
            "provenance_fields": list(
                PREBUILT_SPARSE_PROVENANCE_FIELDS
            ),
            "build_fingerprint": str(
                build_fingerprint
            ),
        }
    )

    return result



def prebuilt_sparse_remove_cache_files(
    cache_path: Path,
) -> None:
    cache_path = Path(
        cache_path
    )

    try:
        cache_path.unlink()
    except FileNotFoundError:
        pass

    if cache_path.parent.is_dir():
        pattern = ".{}.tmp-*".format(
            cache_path.name
        )

        for temporary in (
            cache_path.parent.glob(pattern)
        ):
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def prebuilt_sparse_process_task(
    task: Mapping[str, Any],
    h5_handles: Mapping[str, h5py.File],
    backend: Any,
    gpu_id: int,
    inference_batch_size: int,
    build_fingerprint: str,
    build_contract: Mapping[str, Any],
    force_regenerate: bool,
) -> Dict[str, Any]:
    started = time.perf_counter()

    cache_path = Path(
        str(task["cache_path"])
    ).resolve()

    if force_regenerate:
        prebuilt_sparse_remove_cache_files(
            cache_path
        )

    elif cache_path.is_file():
        metadata = (
            prebuilt_sparse_validate_cache(
                task,
                build_fingerprint,
            )
        )

        return {
            "class_name": str(
                task["class_name"]
            ),
            "sample_name": str(
                task["sample_name"]
            ),
            "split": str(
                task["split"]
            ),
            "source_row_start": int(
                task["source_row_start"]
            ),
            "source_row_end": int(
                task["source_row_end"]
            ),
            "patch_count": int(
                task["patch_count"]
            ),
            "gpu_id": int(
                metadata.get(
                    "gpu_id",
                    gpu_id,
                )
            ),
            "runtime_seconds": round(
                time.perf_counter()
                - started,
                6,
            ),
            "status": "skipped_verified",
            "cache_path": str(
                cache_path
            ),
            "error": "",
        }

    split = str(
        task["split"]
    ).strip().lower()

    if split == "val":
        split = "validation"

    if split not in h5_handles:
        raise NormalityDataError(
            "No source H5 handle for split {}".format(
                split
            )
        )

    source = h5_handles[split]

    row_start = int(
        task["source_row_start"]
    )
    row_end = int(
        task["source_row_end"]
    )
    patch_count = int(
        task["patch_count"]
    )

    if patch_count != 256:
        raise NormalityDataError(
            "Prebuilt sparse template must contain "
            "exactly 256 patches"
        )

    if row_end - row_start != patch_count:
        raise NormalityDataError(
            "Source row range does not match patch_count"
        )

    row_slice = slice(
        row_start,
        row_end,
    )

    sparse_global = np.asarray(
        source[
            "poisson_256"
        ][row_slice],
        dtype=np.float32,
    )

    seed_xyz = np.asarray(
        source[
            "seed_xyz"
        ][row_slice],
        dtype=np.float32,
    )

    patch_idx = np.asarray(
        source[
            "patch_idx"
        ][row_slice],
        dtype=np.int64,
    )

    seed_source_index = np.asarray(
        source[
            "seed_source_index"
        ][row_slice],
        dtype=np.int64,
    )

    class_names = decode_string_array(
        source[
            "class_name"
        ][row_slice]
    )

    sample_names = decode_string_array(
        source[
            "sample_name"
        ][row_slice]
    )

    expected_shapes = {
        "poisson_256": (
            sparse_global.shape,
            (
                256,
                256,
                3,
            ),
        ),
        "seed_xyz": (
            seed_xyz.shape,
            (
                256,
                3,
            ),
        ),
        "patch_idx": (
            patch_idx.shape,
            (
                256,
            ),
        ),
        "seed_source_index": (
            seed_source_index.shape,
            (
                256,
            ),
        ),
    }

    for field, (
        actual_shape,
        expected_shape,
    ) in expected_shapes.items():
        if actual_shape != expected_shape:
            raise NormalityDataError(
                "{} shape {} != {}".format(
                    field,
                    actual_shape,
                    expected_shape,
                )
            )

    if set(class_names) != {
        str(task["class_name"])
    }:
        raise NormalityDataError(
            "Source class_name rows do not match task"
        )

    if set(sample_names) != {
        str(task["sample_name"])
    }:
        raise NormalityDataError(
            "Source sample_name rows do not match task"
        )

    if not np.array_equal(
        patch_idx,
        np.arange(
            256,
            dtype=np.int64,
        ),
    ):
        raise NormalityDataError(
            "Source patch_idx is not exactly 0..255"
        )

    inferred = infer_prebuilt_sparse_arrays(
        sparse_global=sparse_global,
        backend=backend,
        inference_batch_size=int(
            inference_batch_size
        ),
    )

    arrays = {
        "patch_1024": np.asarray(
            inferred["patch_1024"],
            dtype=np.float32,
        ),
        "seed_xyz": seed_xyz.astype(
            np.float32,
            copy=False,
        ),
        "patch_centroid": np.asarray(
            inferred["patch_centroid"],
            dtype=np.float32,
        ),
        "patch_furthest": np.asarray(
            inferred["patch_furthest"],
            dtype=np.float32,
        ),
        "patch_idx": patch_idx.astype(
            np.int64,
            copy=False,
        ),
        "seed_source_index": (
            seed_source_index.astype(
                np.int64,
                copy=False,
            )
        ),
        "source_sparse_centroid": (
            np.asarray(
                inferred[
                    "source_sparse_centroid"
                ],
                dtype=np.float32,
            )
        ),
        "source_sparse_furthest": (
            np.asarray(
                inferred[
                    "source_sparse_furthest"
                ],
                dtype=np.float32,
            )
        ),
    }

    metadata = {
        "class_name": str(
            task["class_name"]
        ),
        "sample_name": str(
            task["sample_name"]
        ),
        "relative_train_path": str(
            task["relative_train_path"]
        ),
        "input_path": str(
            task["input_path"]
        ),
        "split": split,
        "source_h5": str(
            Path(
                str(task["source_h5"])
            ).resolve()
        ),
        "source_row_start": row_start,
        "source_row_end": row_end,
        "patch_count": patch_count,
        "gpu_id": int(gpu_id),
        "runtime_seconds": round(
            time.perf_counter()
            - started,
            6,
        ),
        "build_fingerprint": str(
            build_fingerprint
        ),
        "build_contract": dict(
            build_contract
        ),
        "status": "success",
    }

    prebuilt_sparse_save_cache(
        cache_path,
        arrays,
        metadata,
    )

    prebuilt_sparse_validate_cache(
        task,
        build_fingerprint,
    )

    return {
        "class_name": str(
            task["class_name"]
        ),
        "sample_name": str(
            task["sample_name"]
        ),
        "split": split,
        "source_row_start": row_start,
        "source_row_end": row_end,
        "patch_count": patch_count,
        "gpu_id": int(gpu_id),
        "runtime_seconds": round(
            time.perf_counter()
            - started,
            6,
        ),
        "status": "success",
        "cache_path": str(
            cache_path
        ),
        "error": "",
    }


def prebuilt_sparse_worker_main(
    gpu_id: int,
    checkpoint_path: str,
    train_h5: str,
    validation_h5: str,
    seed: int,
    refine_iterations: int,
    test_step_size: float,
    inference_batch_size: int,
    build_fingerprint: str,
    build_contract: Mapping[str, Any],
    force_regenerate: bool,
    task_queue: Any,
    result_queue: Any,
) -> None:
    backend = None
    h5_handles: Dict[
        str,
        h5py.File,
    ] = {}

    try:
        backend = PrebuiltSparseFrozenBackend(
            checkpoint_path=Path(
                checkpoint_path
            ),
            gpu_id=int(gpu_id),
            seed=int(seed),
            refine_iterations=int(
                refine_iterations
            ),
            test_step_size=float(
                test_step_size
            ),
        )

        h5_handles = {
            "train": h5py.File(
                train_h5,
                "r",
            ),
            "validation": h5py.File(
                validation_h5,
                "r",
            ),
        }

        result_queue.put(
            {
                "kind": "worker_ready",
                "gpu_id": int(gpu_id),
                "num_iterations": int(
                    backend.model_args.num_iterations
                ),
                "test_step_size": float(
                    backend.model_args.test_step_size
                ),
            }
        )

    except Exception as error:
        result_queue.put(
            {
                "kind": "worker_init_error",
                "gpu_id": int(gpu_id),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
        )

        for handle in h5_handles.values():
            try:
                handle.close()
            except Exception:
                pass

        return

    try:
        while True:
            task = task_queue.get()

            if task is None:
                break

            try:
                result = prebuilt_sparse_process_task(
                    task=task,
                    h5_handles=h5_handles,
                    backend=backend,
                    gpu_id=int(gpu_id),
                    inference_batch_size=int(
                        inference_batch_size
                    ),
                    build_fingerprint=(
                        build_fingerprint
                    ),
                    build_contract=(
                        build_contract
                    ),
                    force_regenerate=bool(
                        force_regenerate
                    ),
                )

                result_queue.put(
                    {
                        "kind": "template_result",
                        "result": result,
                    }
                )

            except Exception as error:
                result_queue.put(
                    {
                        "kind": "template_error",
                        "gpu_id": int(gpu_id),
                        "task": dict(task),
                        "error": repr(error),
                        "traceback": traceback.format_exc(),
                    }
                )

            finally:
                pass

    finally:
        for handle in h5_handles.values():
            try:
                handle.close()
            except Exception:
                pass


def prebuilt_sparse_validate_gpu_ids(
    gpu_ids: Sequence[int],
) -> List[int]:
    values = [
        int(gpu_id)
        for gpu_id in gpu_ids
    ]

    if not values:
        raise NormalityDataError(
            "At least one GPU is required"
        )

    if len(values) != len(
        set(values)
    ):
        raise NormalityDataError(
            "Duplicate GPU identifiers are not allowed"
        )

    if not torch.cuda.is_available():
        raise NormalityDataError(
            "CUDA is unavailable"
        )

    visible_count = int(
        torch.cuda.device_count()
    )

    invalid = [
        gpu_id
        for gpu_id in values
        if (
            gpu_id < 0
            or gpu_id >= visible_count
        )
    ]

    if invalid:
        raise NormalityDataError(
            "Invalid GPU identifiers {}; "
            "visible GPU count={}".format(
                invalid,
                visible_count,
            )
        )

    return values


def prebuilt_sparse_stop_processes(
    processes: Sequence[Any],
) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()

    for process in processes:
        process.join(
            timeout=30
        )


def prebuilt_sparse_run_template_workers(
    public_config: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    force_regenerate: bool,
    startup_timeout_seconds: int = 900,
    result_timeout_seconds: int = 7200,
) -> List[Dict[str, Any]]:
    task_list = [
        dict(task)
        for task in tasks
    ]

    if not task_list:
        return []

    gpu_ids = (
        prebuilt_sparse_validate_gpu_ids(
            public_config["gpu_ids"]
        )
    )

    source = public_config["source"]
    processing = public_config[
        "processing"
    ]

    train_h5, _ = resolve_required_source_file(
        source,
        "train_h5",
        "train_sha256",
    )

    validation_h5, _ = (
        resolve_required_source_file(
            source,
            "validation_h5",
            "validation_sha256",
        )
    )

    build_contract = (
        prebuilt_sparse_build_contract(
            public_config
        )
    )

    build_fingerprint = (
        prebuilt_sparse_stable_hash(
            build_contract
        )
    )

    context = mp.get_context(
        "spawn"
    )

    task_queue = context.Queue()
    result_queue = context.Queue()

    processes = []

    try:
        for gpu_id in gpu_ids:
            process = context.Process(
                target=prebuilt_sparse_worker_main,
                kwargs={
                    "gpu_id": int(gpu_id),
                    "checkpoint_path": str(
                        public_config[
                            "candidate_checkpoint"
                        ]
                    ),
                    "train_h5": str(
                        train_h5
                    ),
                    "validation_h5": str(
                        validation_h5
                    ),
                    "seed": int(
                        processing.get(
                            "seed",
                            42,
                        )
                    ),
                    "refine_iterations": int(
                        processing.get(
                            "refine_iterations",
                            10,
                        )
                    ),
                    "test_step_size": float(
                        processing.get(
                            "test_step_size",
                            500.0,
                        )
                    ),
                    "inference_batch_size": int(
                        processing.get(
                            "inference_batch_size",
                            16,
                        )
                    ),
                    "build_fingerprint": (
                        build_fingerprint
                    ),
                    "build_contract": (
                        build_contract
                    ),
                    "force_regenerate": bool(
                        force_regenerate
                    ),
                    "task_queue": task_queue,
                    "result_queue": result_queue,
                },
            )

            process.start()
            processes.append(
                process
            )

        ready_gpu_ids = set()
        startup_deadline = (
            time.monotonic()
            + float(
                startup_timeout_seconds
            )
        )

        while len(ready_gpu_ids) < len(
            gpu_ids
        ):
            remaining = (
                startup_deadline
                - time.monotonic()
            )

            if remaining <= 0:
                raise NormalityDataError(
                    "Timed out waiting for "
                    "prebuilt sparse workers"
                )

            try:
                message = result_queue.get(
                    timeout=min(
                        5.0,
                        remaining,
                    )
                )

            except queue.Empty:
                dead_workers = {
                    process.pid: process.exitcode
                    for process in processes
                    if (
                        not process.is_alive()
                        and process.exitcode
                        not in (
                            None,
                            0,
                        )
                    )
                }

                if dead_workers:
                    raise NormalityDataError(
                        "Workers exited during "
                        "initialization: {}".format(
                            dead_workers
                        )
                    )

                continue

            kind = message.get(
                "kind"
            )

            if kind == "worker_ready":
                ready_gpu_ids.add(
                    int(
                        message["gpu_id"]
                    )
                )

            elif kind == "worker_init_error":
                raise NormalityDataError(
                    "Worker initialization failed: {}".format(
                        json.dumps(
                            message,
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )
                )

            else:
                raise NormalityDataError(
                    "Unexpected startup message: {}".format(
                        message
                    )
                )

        for task in task_list:
            task_queue.put(
                dict(task)
            )

        for _ in processes:
            task_queue.put(None)

        results = []
        errors = []

        result_deadline = (
            time.monotonic()
            + float(
                result_timeout_seconds
            )
        )

        while (
            len(results)
            + len(errors)
            < len(task_list)
        ):
            remaining = (
                result_deadline
                - time.monotonic()
            )

            if remaining <= 0:
                raise NormalityDataError(
                    "Timed out waiting for "
                    "template results"
                )

            try:
                message = result_queue.get(
                    timeout=min(
                        5.0,
                        remaining,
                    )
                )

            except queue.Empty:
                dead_workers = {
                    process.pid: process.exitcode
                    for process in processes
                    if (
                        not process.is_alive()
                        and process.exitcode
                        not in (
                            None,
                            0,
                        )
                    )
                }

                if dead_workers:
                    raise NormalityDataError(
                        "Workers exited during "
                        "template processing: {}".format(
                            dead_workers
                        )
                    )

                continue

            kind = message.get(
                "kind"
            )

            if kind == "template_result":
                results.append(
                    dict(
                        message["result"]
                    )
                )

            elif kind == "template_error":
                errors.append(
                    dict(message)
                )

            else:
                raise NormalityDataError(
                    "Unexpected result message: {}".format(
                        message
                    )
                )

        for process in processes:
            process.join(
                timeout=60
            )

        alive_workers = [
            process.pid
            for process in processes
            if process.is_alive()
        ]

        if alive_workers:
            raise NormalityDataError(
                "Workers did not exit: {}".format(
                    alive_workers
                )
            )

        bad_exit_codes = {
            process.pid: process.exitcode
            for process in processes
            if process.exitcode != 0
        }

        if bad_exit_codes:
            raise NormalityDataError(
                "Worker exit-code failure: {}".format(
                    bad_exit_codes
                )
            )

        if errors:
            raise NormalityDataError(
                "Template generation failed: {}".format(
                    json.dumps(
                        errors,
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
            )

        results.sort(
            key=lambda result: (
                (
                    0
                    if result["split"]
                    == "train"
                    else 1
                ),
                int(
                    result[
                        "source_row_start"
                    ]
                ),
            )
        )

        return results

    except Exception:
        prebuilt_sparse_stop_processes(
            processes
        )
        raise

    finally:
        try:
            task_queue.close()
            task_queue.join_thread()
        except Exception:
            pass

        try:
            result_queue.close()
            result_queue.join_thread()
        except Exception:
            pass


def validate_prebuilt_sparse_patches_source(
    public_config: Mapping[str, Any],
) -> Dict[str, Any]:
    source = public_config["source"]

    expected_classes_value = source.get(
        "classes"
    )

    if not isinstance(
        expected_classes_value,
        list,
    ):
        raise NormalityDataError(
            "prebuilt_sparse_patches requires source.classes"
        )

    expected_classes = [
        str(value)
        for value in expected_classes_value
    ]

    if len(expected_classes) != 12:
        raise NormalityDataError(
            "prebuilt_sparse_patches expected 12 classes, got {}".format(
                len(expected_classes)
            )
        )

    if len(expected_classes) != len(
        set(expected_classes)
    ):
        raise NormalityDataError(
            "source.classes contains duplicates"
        )

    train_h5, train_sha256 = (
        resolve_required_source_file(
            source,
            "train_h5",
            "train_sha256",
        )
    )
    validation_h5, validation_sha256 = (
        resolve_required_source_file(
            source,
            "validation_h5",
            "validation_sha256",
        )
    )
    template_split_csv, split_sha256 = (
        resolve_required_source_file(
            source,
            "template_split_csv",
            "template_split_sha256",
        )
    )

    train_summary = inspect_prebuilt_sparse_patches(
        path=train_h5,
        split="train",
        expected_rows=9216,
        expected_per_class=768,
        expected_classes=expected_classes,
    )

    validation_summary = inspect_prebuilt_sparse_patches(
        path=validation_h5,
        split="validation",
        expected_rows=3072,
        expected_per_class=256,
        expected_classes=expected_classes,
    )

    split_summary = read_template_split_contract(
        path=template_split_csv,
        expected_classes=expected_classes,
    )

    source_group_keys = {
        (
            "train",
            class_name,
            sample_name,
        )
        for (
            class_name,
            sample_name,
        ) in train_summary["groups"]
    }.union(
        {
            (
                "validation",
                class_name,
                sample_name,
            )
            for (
                class_name,
                sample_name,
            ) in validation_summary[
                "groups"
            ]
        }
    )

    split_group_keys = {
        (
            str(row["split"]),
            str(row["class_name"]),
            str(row["sample_name"]),
        )
        for row in split_summary["rows"]
    }

    if source_group_keys != split_group_keys:
        missing = sorted(
            source_group_keys.difference(
                split_group_keys
            )
        )
        extra = sorted(
            split_group_keys.difference(
                source_group_keys
            )
        )

        raise NormalityDataError(
            "Template/H5 group mismatch. "
            "missing={} extra={}".format(
                missing,
                extra,
            )
        )

    return {
        "source_mode": "prebuilt_sparse_patches",
        "train_h5": str(train_h5),
        "validation_h5": str(
            validation_h5
        ),
        "template_split_csv": str(
            template_split_csv
        ),
        "train_sha256": train_sha256,
        "validation_sha256": (
            validation_sha256
        ),
        "template_split_sha256": (
            split_sha256
        ),
        "class_count": len(
            expected_classes
        ),
        "train_row_count": 9216,
        "validation_row_count": 3072,
        "train_template_count": 36,
        "validation_template_count": 12,
        "patches_per_template": 256,
        "input_field": "poisson_256",
        "input_patch_points": 256,
        "output_field": "patch_1024",
        "output_patch_points": 1024,
        "pre_normalized": False,
        "source_group_contract": "pass",
    }


def load_public_build_config(
    path: Path,
) -> Dict[str, Any]:
    root = repository_root()
    path = path.resolve()
    config = load_config(path)

    if int(config.get("schema_version", -1)) != 1:
        raise NormalityDataError(
            "schema_version must be 1"
        )

    for section_name in (
        "dataset",
        "source",
        "candidate",
        "processing",
        "output",
        "execution",
    ):
        if not isinstance(config.get(section_name), dict):
            raise NormalityDataError(
                "missing configuration mapping: "
                + section_name
            )

    dataset = dict(config["dataset"])
    source = dict(config["source"])
    candidate = dict(config["candidate"])
    processing = dict(config["processing"])
    output = dict(config["output"])
    execution = dict(config["execution"])

    dataset_name = str(
        dataset.get("name", "")
    ).strip()

    if not dataset_name:
        raise NormalityDataError(
            "dataset.name must not be empty"
        )

    source_mode = str(
        source.get("mode", "")
    ).strip()

    if source_mode not in {
        "normal_clouds",
        "prebuilt_sparse_patches",
    }:
        raise NormalityDataError(
            "source.mode must be normal_clouds "
            "or prebuilt_sparse_patches"
        )

    checkpoint_value = str(
        candidate.get("checkpoint", "")
    ).strip()

    if not checkpoint_value:
        raise NormalityDataError(
            "candidate.checkpoint must not be empty"
        )

    checkpoint = resolve_repository_path(
        root,
        checkpoint_value,
    )

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    expected_sha256 = str(
        candidate.get("sha256", "")
    ).strip()

    if not expected_sha256:
        raise NormalityDataError(
            "candidate.sha256 must not be empty"
        )

    actual_sha256 = sha256_file(checkpoint)

    if actual_sha256 != expected_sha256:
        raise NormalityDataError(
            "candidate checkpoint SHA256 mismatch: "
            "{} != {}".format(
                actual_sha256,
                expected_sha256,
            )
        )

    patch_points = int(
        processing.get("patch_points", 1024)
    )

    if patch_points != PATCH_POINTS:
        raise NormalityDataError(
            "processing.patch_points must be 1024"
        )

    upsampling_rate = int(
        processing.get("upsampling_rate", 4)
    )

    if upsampling_rate != UPSAMPLING_RATE:
        raise NormalityDataError(
            "processing.upsampling_rate must be 4"
        )

    patch_rate = int(
        processing.get("patch_rate", PATCH_RATE)
    )

    if patch_rate != PATCH_RATE:
        raise NormalityDataError(
            "processing.patch_rate must be {}".format(
                PATCH_RATE
            )
        )

    validation_ratio = float(
        processing.get("validation_ratio", 0.2)
    )

    if validation_ratio != 0.2:
        raise NormalityDataError(
            "processing.validation_ratio must be 0.2"
        )

    seed = int(
        processing.get("seed", 42)
    )

    if seed != 42:
        raise NormalityDataError(
            "processing.seed must be 42"
        )

    output_root_value = str(
        output.get("root", "")
    ).strip()

    if not output_root_value:
        raise NormalityDataError(
            "output.root must not be empty"
        )

    output_root = resolve_repository_path(
        root,
        output_root_value,
    )

    dataset_config = None

    if source_mode == "normal_clouds":
        dataset_config_value = str(
            source.get("dataset_config", "")
        ).strip()

        if not dataset_config_value:
            raise NormalityDataError(
                "normal_clouds requires "
                "source.dataset_config"
            )

        dataset_config = resolve_repository_path(
            root,
            dataset_config_value,
        )

        if not dataset_config.is_file():
            raise FileNotFoundError(
                dataset_config
            )

        training_config = load_config(
            dataset_config
        )

        training_dataset = training_config.get(
            "dataset"
        )

        if not isinstance(training_dataset, dict):
            raise NormalityDataError(
                "dataset config is missing dataset mapping"
            )

        configured_name = str(
            training_dataset.get("name", "")
        )

        if configured_name != dataset_name:
            raise NormalityDataError(
                "dataset name mismatch: {} != {}".format(
                    configured_name,
                    dataset_name,
                )
            )

        stages = training_config.get("stages")

        if not isinstance(stages, dict):
            raise NormalityDataError(
                "dataset config is missing stages mapping"
            )

        normality_stage = stages.get(
            "normality_data"
        )

        if not isinstance(normality_stage, dict):
            raise NormalityDataError(
                "dataset config is missing "
                "stages.normality_data"
            )

        stage_output = str(
            normality_stage.get("output_root", "")
        )

        if stage_output != output_root_value:
            raise NormalityDataError(
                "output.root mismatch with dataset config: "
                "{} != {}".format(
                    output_root_value,
                    stage_output,
                )
            )

    classes_value = source.get("classes")
    classes = None

    if classes_value is not None:
        if not isinstance(classes_value, list):
            raise NormalityDataError(
                "source.classes must be a list"
            )

        classes = [
            str(item)
            for item in classes_value
        ]

    return {
        "config_path": path,
        "dataset_name": dataset_name,
        "source_mode": source_mode,
        "dataset_config": dataset_config,
        "candidate_checkpoint": checkpoint,
        "candidate_checkpoint_sha256": actual_sha256,
        "gpu_ids": parse_config_gpu_ids(
            execution.get("gpus")
        ),
        "classes": classes,
        "output_root": output_root,
        "output_root_value": output_root_value,
        "processing": processing,
        "source": source,
        "raw_config": config,
    }


def resolve_repository_path(
    root: Path,
    value: str,
) -> Path:
    path = (root / value).resolve()

    if path != root and root not in path.parents:
        raise NormalityDataError(
            f"path escapes repository: {value}"
        )

    return path


def parse_gpu_ids(value: str) -> List[int]:
    values = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]

    gpu_ids = [
        int(item)
        for item in values
    ]

    if len(gpu_ids) != len(set(gpu_ids)):
        raise NormalityDataError(
            "duplicate GPU identifiers are not allowed"
        )

    if any(gpu_id < 0 for gpu_id in gpu_ids):
        raise NormalityDataError(
            "GPU identifiers must be non-negative"
        )

    return gpu_ids


def parse_classes(
    value: str,
) -> Optional[List[str]]:
    classes = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]
    return classes or None


def filter_samples(
    samples: Sequence[Any],
    selected_classes: Optional[Sequence[str]],
) -> List[Any]:
    result = list(samples)

    if selected_classes is None:
        return result

    available = {
        sample.class_name
        for sample in result
    }
    requested = set(selected_classes)
    unknown = sorted(
        requested - available
    )

    if unknown:
        raise NormalityDataError(
            f"unknown classes: {unknown}"
        )

    return [
        sample
        for sample in result
        if sample.class_name in requested
    ]


def group_samples(
    samples: Sequence[Any],
) -> Dict[str, List[Any]]:
    grouped: Dict[str, List[Any]] = {}

    for sample in samples:
        grouped.setdefault(
            sample.class_name,
            [],
        ).append(sample)

    return grouped


def split_samples_by_class(
    grouped: Mapping[str, Sequence[Any]],
    validation_ratio: float,
    seed: int,
) -> Dict[Path, str]:
    rng = random.Random(seed)
    split_map: Dict[Path, str] = {}

    for class_name in grouped:
        samples = list(grouped[class_name])
        rng.shuffle(samples)

        validation_count = 0

        if validation_ratio > 0 and len(samples) > 1:
            validation_count = int(
                round(
                    len(samples)
                    * validation_ratio
                )
            )
            validation_count = max(
                1,
                min(
                    validation_count,
                    len(samples) - 1,
                ),
            )

        validation_paths = {
            sample.absolute_path
            for sample in samples[
                :validation_count
            ]
        }

        for sample in samples:
            split_map[sample.absolute_path] = (
                "val"
                if sample.absolute_path
                in validation_paths
                else "train"
            )

    return split_map


def generator_arguments():
    from approach.train.candidate_generator.vendor.gradpu.args.pu1k_args import parse_pu1k_args
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]]
        args = parse_pu1k_args()
    finally:
        sys.argv = old_argv
    args.num_points = 256
    args.up_rate = UPSAMPLING_RATE
    args.patch_rate = PATCH_RATE
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(
                4 * 1024 * 1024
            ),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def validate_stage(
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    stages = config.get("stages")

    if not isinstance(stages, dict):
        raise NormalityDataError(
            "missing configuration section: stages"
        )

    stage = stages.get("normality_data")

    if not isinstance(stage, dict):
        raise NormalityDataError(
            "missing configuration section: "
            "stages.normality_data"
        )

    expected = {
        "implementation": "shared",
        "patch_key": PATCH_KEY,
        "patch_points": PATCH_POINTS,
        "validation_ratio": 0.2,
        "seed": 42,
        "overwrite": False,
    }

    for key, expected_value in expected.items():
        actual = stage.get(key)

        if actual != expected_value:
            raise NormalityDataError(
                f"normality_data.{key}: "
                f"expected {expected_value!r}, "
                f"received {actual!r}"
            )

    return stage



def validate_candidate_checkpoint_path(
    config: Mapping[str, Any],
    checkpoint: Path,
    require_exists: bool,
) -> Dict[str, Any]:
    root = repository_root()
    checkpoint = checkpoint.resolve()

    if checkpoint != root and root not in checkpoint.parents:
        raise NormalityDataError(
            "candidate checkpoint is outside repository"
        )

    stages = config.get("stages")

    if not isinstance(stages, dict):
        raise NormalityDataError(
            "configuration is missing stages mapping"
        )

    candidate_stage = stages.get(
        "candidate_generator"
    )

    if not isinstance(candidate_stage, dict):
        raise NormalityDataError(
            "configuration is missing "
            "stages.candidate_generator"
        )

    output_root_value = candidate_stage.get(
        "output_root"
    )

    if not isinstance(output_root_value, str):
        raise NormalityDataError(
            "candidate_generator.output_root "
            "must be a string"
        )

    candidate_output_root = resolve_repository_path(
        root,
        output_root_value,
    )

    inside_output_root = (
        checkpoint != candidate_output_root
        and candidate_output_root in checkpoint.parents
    )

    relative_parts: List[str] = []

    if inside_output_root:
        relative_parts = list(
            checkpoint.relative_to(
                candidate_output_root
            ).parts
        )

    selected_layout = (
        inside_output_root
        and relative_parts
        == [
            "selected",
            "best.pth",
        ]
    )

    if require_exists and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    if require_exists and not selected_layout:
        raise NormalityDataError(
            "formal normality-data construction requires "
            "<candidate_generator.output_root>/selected/best.pth"
        )

    registry_path = (
        root
        / "training_artifacts"
        / "candidate_generator_selected_registry.json"
    )

    registry_match = False
    registry_dataset = None
    registry_sha256 = None

    if registry_path.is_file():
        registry = json.loads(
            registry_path.read_text(
                encoding="utf-8"
            )
        )

        datasets = registry.get(
            "datasets",
            {},
        )

        if isinstance(datasets, dict):
            for dataset_name, record in datasets.items():
                if not isinstance(record, dict):
                    continue

                selected_checkpoint = record.get(
                    "selected_checkpoint"
                )

                if not selected_checkpoint:
                    continue

                registered_path = Path(
                    str(selected_checkpoint)
                ).resolve()

                if registered_path == checkpoint:
                    registry_match = True
                    registry_dataset = str(
                        dataset_name
                    )
                    registry_sha256 = str(
                        record.get(
                            "sha256",
                            "",
                        )
                    )
                    break

    checkpoint_sha256 = (
        sha256_file(checkpoint)
        if checkpoint.is_file()
        else None
    )

    if require_exists and not registry_match:
        raise NormalityDataError(
            "selected checkpoint is absent from "
            "candidate_generator_selected_registry.json"
        )

    if (
        require_exists
        and registry_sha256
        and checkpoint_sha256
        != registry_sha256
    ):
        raise NormalityDataError(
            "selected checkpoint SHA256 does not "
            "match the selected registry"
        )

    return {
        "path": str(
            checkpoint.relative_to(root)
        ),
        "exists": checkpoint.is_file(),
        "inside_candidate_output_root": (
            inside_output_root
        ),
        "selected_layout": selected_layout,
        "expected_layout": selected_layout,
        "filename": checkpoint.name,
        "sha256": checkpoint_sha256,
        "selected_registry_path": str(
            registry_path.relative_to(root)
        ),
        "selected_registry_match": registry_match,
        "selected_registry_dataset": (
            registry_dataset
        ),
        "selected_registry_sha256": (
            registry_sha256
        ),
    }

def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
        return

    fieldnames = sorted(
        {
            str(key)
            for row in rows
            for key in row
        }
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)



def read_pcd_points(path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Bad pcd shape: {path}, shape={pts.shape}")
    if pts.shape[0] == 0:
        raise ValueError(f"Empty pcd: {path}")
    return pts.astype(np.float32)

def fps_select(points_np: np.ndarray, target: int, device: str) -> np.ndarray:
    from approach.train.candidate_generator.vendor.gradpu.models.utils import FPS

    if target <= 0:
        raise ValueError(f"target must be positive, got {target}")
    if points_np.shape[0] < target:
        raise ValueError(f"target {target} > point count {points_np.shape[0]}")
    if points_np.shape[0] == target:
        return points_np.astype(np.float32).copy()

    with torch.no_grad():
        pts = torch.from_numpy(points_np).float().to(device)
        pts = rearrange(pts, "n c -> 1 c n").contiguous()
        sampled = FPS(pts, target)
        sampled = rearrange(sampled.squeeze(0), "c n -> n c").contiguous()

    return sampled.detach().cpu().numpy().astype(np.float32)

def normalize_patches(patches_global: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize each patch by its own centroid and furthest distance.

    Args:
      patches_global: [B, K, 3]

    Returns:
      patches_norm:    [B, K, 3]
      patch_centroid:  [B, 3]
      patch_furthest:  [B]
    """
    if patches_global.ndim != 3 or patches_global.shape[-1] != 3:
        raise ValueError(f"Bad patches_global shape: {patches_global.shape}")

    patch_centroid = patches_global.mean(axis=1).astype(np.float32)
    centered = patches_global - patch_centroid[:, None, :]
    dist = np.linalg.norm(centered, axis=2)
    patch_furthest = np.maximum(dist.max(axis=1), 1e-12).astype(np.float32)
    patches_norm = centered / patch_furthest[:, None, None]

    return patches_norm.astype(np.float32), patch_centroid.astype(np.float32), patch_furthest.astype(np.float32)

def extract_normality_patches_from_refined_cloud(
    refined_cloud: np.ndarray,
    generator_args,
    device: str,
    patch_size: int = 1024,
    debug_max_patches_per_cloud: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Extract normality normal patch_1024 from one frozen-candidate generator refined full4x cloud.

    Returns:
      patch_norm      [B, 1024, 3]
      seed_xyz        [B, 3]
      patch_centroid  [B, 3]
      patch_furthest  [B]
      stats           dict
    """
    refined_cloud = np.asarray(refined_cloud, dtype=np.float32)

    if refined_cloud.ndim != 2 or refined_cloud.shape[1] != 3:
        raise ValueError(f"Bad refined_cloud shape: {refined_cloud.shape}")
    if refined_cloud.shape[0] < int(patch_size):
        raise ValueError(f"refined_cloud points {refined_cloud.shape[0]} < patch_size {patch_size}")

    candidate_total = int(refined_cloud.shape[0])
    patch_pts_num = int(patch_size)

    patch_rate = int(getattr(generator_args, "patch_rate", 1))
    sample_num = int(candidate_total / patch_pts_num * patch_rate)
    if sample_num <= 0:
        sample_num = 1

    if debug_max_patches_per_cloud > 0:
        sample_num = min(sample_num, int(debug_max_patches_per_cloud))

    sample_num = min(sample_num, candidate_total)

    seed_xyz = fps_select(refined_cloud, sample_num, device=device).astype(np.float32)

    refined_t = torch.as_tensor(
        refined_cloud,
        dtype=torch.float32,
        device=device,
    )
    seed_t = torch.as_tensor(
        seed_xyz,
        dtype=torch.float32,
        device=device,
    )

    refined_t_transposed = refined_t.transpose(0, 1).contiguous()
    refined_sq = (refined_t * refined_t).sum(dim=1).unsqueeze(0)
    patch_chunks = []
    query_chunk_size = 64

    with torch.inference_mode():
        for query_start in range(0, sample_num, query_chunk_size):
            query_t = seed_t[
                query_start:query_start + query_chunk_size
            ]

            distance_sq = (
                (query_t * query_t).sum(dim=1, keepdim=True)
                + refined_sq
                - 2.0 * torch.matmul(
                    query_t,
                    refined_t_transposed,
                )
            )

            patch_idx_t = torch.topk(
                distance_sq,
                k=patch_pts_num,
                dim=1,
                largest=False,
                sorted=True,
            ).indices

            patch_chunks.append(
                refined_t[patch_idx_t]
            )

        patches_t = torch.cat(
            patch_chunks,
            dim=0,
        )

        patch_centroid_t = patches_t.mean(
            dim=1
        )

        centered_t = (
            patches_t
            - patch_centroid_t[:, None, :]
        )

        patch_furthest_t = (
            torch.linalg.vector_norm(
                centered_t,
                dim=2,
            )
            .amax(dim=1)
            .clamp_min(1e-12)
        )

        patch_norm_t = (
            centered_t
            / patch_furthest_t[:, None, None]
        )

    patch_norm = (
        patch_norm_t.cpu().numpy()
        .astype(np.float32, copy=False)
    )
    patch_centroid = (
        patch_centroid_t.cpu().numpy()
        .astype(np.float32, copy=False)
    )
    patch_furthest = (
        patch_furthest_t.cpu().numpy()
        .astype(np.float32, copy=False)
    )

    stats = {
        "refined_points": int(candidate_total),
        "patch_pts_num": int(patch_pts_num),
        "sample_num": int(sample_num),
        "num_patches": int(patch_norm.shape[0]),
        "patch_rate": int(patch_rate),
    }
    return patch_norm, seed_xyz, patch_centroid, patch_furthest, stats

def build_normality_patches_for_one_cloud_tensor(
    raw_points: np.ndarray,
    generator_args,
    backend: PrebuiltSparseFrozenBackend,
    patch_size: int = 1024,
    up_rate: int = 4,
    debug_max_patches_per_cloud: int = 0,
    inference_batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    from approach.train.candidate_generator.vendor.gradpu.models.utils import (
        FPS,
        extract_knn_patch,
        midpoint_interpolate,
        normalize_point_cloud,
    )

    raw_value = np.ascontiguousarray(raw_points, dtype=np.float32)
    if raw_value.ndim != 2 or raw_value.shape[1] != 3:
        raise NormalityDataError(
            "Bad raw point-cloud shape: {}".format(raw_value.shape)
        )

    raw_count = int(raw_value.shape[0])
    sparse_count = raw_count // int(up_rate)
    if sparse_count < int(backend.model_args.num_points):
        raise NormalityDataError(
            "Sparse point count {} is smaller than model input {}".format(
                sparse_count,
                int(backend.model_args.num_points),
            )
        )
    if raw_count < int(patch_size):
        raise NormalityDataError(
            "Raw point count {} is smaller than patch size {}".format(
                raw_count,
                int(patch_size),
            )
        )

    torch.cuda.set_device(backend.gpu_id)
    device = backend.device

    raw_cpu = torch.from_numpy(raw_value)
    if not raw_cpu.is_pinned():
        raw_cpu = raw_cpu.pin_memory()
    raw_tensor = raw_cpu.to(
        device,
        dtype=torch.float32,
        non_blocking=True,
    )

    with torch.no_grad():
        input_pcd = (
            raw_tensor.transpose(0, 1)
            .contiguous()
            .unsqueeze(0)
        )
        sparse_pcd = FPS(input_pcd, sparse_count)
        (
            sparse_normalized,
            input_centroid,
            input_furthest,
        ) = normalize_point_cloud(sparse_pcd)
        interpolated_pcd = midpoint_interpolate(
            backend.model_args,
            sparse_normalized,
        )

        output_point_count = int(interpolated_pcd.shape[-1])
        candidate_patch_points = (
            int(backend.model_args.num_points) * int(up_rate)
        )
        candidate_patch_count = int(
            output_point_count
            / candidate_patch_points
            * int(getattr(generator_args, "patch_rate", 1))
        )
        candidate_patch_count = max(1, candidate_patch_count)

        candidate_seeds = FPS(
            interpolated_pcd,
            candidate_patch_count,
        )
        candidate_patches = extract_knn_patch(
            candidate_patch_points,
            interpolated_pcd,
            candidate_seeds,
        )
        (
            candidate_patches,
            candidate_centroid,
            candidate_furthest,
        ) = normalize_point_cloud(candidate_patches)

    refined_patch_chunks = []
    start = 0
    active_batch_size = min(
        max(1, int(inference_batch_size)),
        int(candidate_patches.shape[0]),
    )
    minimum_batch_size = active_batch_size

    while start < int(candidate_patches.shape[0]):
        end = min(
            start + active_batch_size,
            int(candidate_patches.shape[0]),
        )
        try:
            refined_chunk = backend.refine_candidate_tensor(
                candidate_patches[start:end]
            )
        except RuntimeError as error:
            if (
                "out of memory" in str(error).lower()
                and active_batch_size > 1
            ):
                torch.cuda.empty_cache()
                active_batch_size = max(
                    1,
                    active_batch_size // 2,
                )
                minimum_batch_size = min(
                    minimum_batch_size,
                    active_batch_size,
                )
                continue
            raise

        refined_patch_chunks.append(
            candidate_centroid[start:end]
            + refined_chunk
            * candidate_furthest[start:end]
        )
        start = end

    refined_patch_tensor = torch.cat(
        refined_patch_chunks,
        dim=0,
    )

    with torch.no_grad():
        merged_normalized = (
            refined_patch_tensor
            .permute(1, 0, 2)
            .contiguous()
            .reshape(3, -1)
            .unsqueeze(0)
        )
        merged_normalized = FPS(
            merged_normalized,
            output_point_count,
        )
        refined_global = (
            input_centroid
            + merged_normalized
            * input_furthest
        )

        normality_patch_count = int(
            output_point_count
            / int(patch_size)
            * int(getattr(generator_args, "patch_rate", 1))
        )
        normality_patch_count = max(
            1,
            min(normality_patch_count, output_point_count),
        )
        if debug_max_patches_per_cloud > 0:
            normality_patch_count = min(
                normality_patch_count,
                int(debug_max_patches_per_cloud),
            )

        normality_seeds = FPS(
            refined_global,
            normality_patch_count,
        )
        normality_patches = extract_knn_patch(
            int(patch_size),
            refined_global,
            normality_seeds,
        )
        (
            normality_patches,
            normality_centroid,
            normality_furthest,
        ) = normalize_point_cloud(normality_patches)

        patch_tensor = (
            normality_patches.transpose(1, 2)
            .contiguous()
        )
        seed_tensor = (
            normality_seeds.squeeze(0)
            .transpose(0, 1)
            .contiguous()
        )
        centroid_tensor = (
            normality_centroid.squeeze(-1)
            .contiguous()
        )
        furthest_tensor = (
            normality_furthest.reshape(-1)
            .contiguous()
        )

        patch_elements = int(patch_tensor.numel())
        seed_elements = int(seed_tensor.numel())
        centroid_elements = int(centroid_tensor.numel())
        packed = torch.cat(
            (
                patch_tensor.reshape(-1),
                seed_tensor.reshape(-1),
                centroid_tensor.reshape(-1),
                furthest_tensor,
            ),
            dim=0,
        ).cpu().numpy().astype(np.float32, copy=False)

    offset = 0
    patch_1024 = packed[
        offset:offset + patch_elements
    ].reshape(normality_patch_count, int(patch_size), 3)
    offset += patch_elements
    seed_xyz = packed[
        offset:offset + seed_elements
    ].reshape(normality_patch_count, 3)
    offset += seed_elements
    patch_centroid = packed[
        offset:offset + centroid_elements
    ].reshape(normality_patch_count, 3)
    offset += centroid_elements
    patch_furthest = packed[
        offset:offset + normality_patch_count
    ]

    statistics = {
        "raw_points": raw_count,
        "sparse_input_C": sparse_count,
        "up_rate": int(up_rate),
        "refined_points": output_point_count,
        "patch_pts_num": int(patch_size),
        "sample_num": normality_patch_count,
        "num_patches": normality_patch_count,
        "patch_rate": int(
            getattr(generator_args, "patch_rate", 1)
        ),
        "candidate_patch_count": int(
            candidate_patches.shape[0]
        ),
        "candidate_refine_batch_size": int(
            minimum_batch_size
        ),
        "gpu_tensor_pipeline": 1,
        "gpu_to_cpu_transfer_count": 1,
    }

    return (
        patch_1024,
        seed_xyz,
        patch_centroid,
        patch_furthest,
        statistics,
    )

def build_normality_patches_for_one_cloud(
    raw_points: np.ndarray,
    generator_args,
    generator_dataset: str,
    worker_pool: Dict,
    fps_device: str,
    sample_tag: str,
    patch_size: int = 1024,
    up_rate: int = 4,
    debug_max_patches_per_cloud: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """
    raw normal train cloud
      -> sparse_input by FPS to A//4
      -> frozen Current candidate generator refined full4x cloud
      -> normality patch_1024 samples
    """
    raw_points = np.asarray(raw_points, dtype=np.float32)

    a_points = int(raw_points.shape[0])
    c_points = a_points // int(up_rate)

    if c_points < 1:
        raise ValueError(f"A//{up_rate} is invalid: A={a_points}, C={c_points}")
    if c_points < int(generator_args.num_points):
        raise ValueError(
            f"C=A//{up_rate} too small for stable Grad-PU input: A={a_points}, C={c_points}, "
            f"num_points={int(generator_args.num_points)}"
        )
    if a_points < int(patch_size):
        raise ValueError(f"raw point count A={a_points} < patch_size={patch_size}")

    sparse_input = fps_select(raw_points, c_points, device=fps_device).astype(np.float32)

    refined_cloud = multi_gpu_gradpu_upsample_once(
        points_np=sparse_input,
        up_rate=int(up_rate),
        dataset_name=generator_dataset,
        worker_pool=worker_pool,
        sample_tag=sample_tag,
    ).astype(np.float32)

    patch_norm, seed_xyz, patch_centroid, patch_furthest, patch_stats = extract_normality_patches_from_refined_cloud(
        refined_cloud=refined_cloud,
        generator_args=generator_args,
        device=fps_device,
        patch_size=patch_size,
        debug_max_patches_per_cloud=debug_max_patches_per_cloud,
    )

    stats = {
        "raw_points": int(a_points),
        "sparse_input_C": int(c_points),
        "up_rate": int(up_rate),
        **patch_stats,
    }

    return patch_norm, seed_xyz, patch_centroid, patch_furthest, stats

def init_split_buffers() -> Dict[str, Dict[str, list]]:
    return {
        "train": {
            "patch_1024": [],
            "seed_xyz": [],
            "patch_centroid": [],
            "patch_furthest": [],
            "class_name": [],
            "sample_name": [],
            "patch_idx": [],
        },
        "val": {
            "patch_1024": [],
            "seed_xyz": [],
            "patch_centroid": [],
            "patch_furthest": [],
            "class_name": [],
            "sample_name": [],
            "patch_idx": [],
        },
    }

def append_to_split_buffer(
    split_buffers: Dict[str, Dict[str, list]],
    split: str,
    patch_1024: np.ndarray,
    seed_xyz: np.ndarray,
    patch_centroid: np.ndarray,
    patch_furthest: np.ndarray,
    class_name: str,
    sample_name: str,
) -> None:
    n = int(patch_1024.shape[0])

    split_buffers[split]["patch_1024"].append(patch_1024.astype(np.float32))
    split_buffers[split]["seed_xyz"].append(seed_xyz.astype(np.float32))
    split_buffers[split]["patch_centroid"].append(patch_centroid.astype(np.float32))
    split_buffers[split]["patch_furthest"].append(patch_furthest.astype(np.float32))

    split_buffers[split]["class_name"].extend([class_name] * n)
    split_buffers[split]["sample_name"].extend([sample_name] * n)
    split_buffers[split]["patch_idx"].extend(list(range(n)))

def materialize_split_buffer(buf: Dict[str, list], patch_size: int) -> Dict[str, np.ndarray | List[str]]:
    if buf["patch_1024"]:
        patch_1024 = np.concatenate(buf["patch_1024"], axis=0).astype(np.float32)
        seed_xyz = np.concatenate(buf["seed_xyz"], axis=0).astype(np.float32)
        patch_centroid = np.concatenate(buf["patch_centroid"], axis=0).astype(np.float32)
        patch_furthest = np.concatenate(buf["patch_furthest"], axis=0).astype(np.float32)
    else:
        patch_1024 = np.zeros((0, patch_size, 3), dtype=np.float32)
        seed_xyz = np.zeros((0, 3), dtype=np.float32)
        patch_centroid = np.zeros((0, 3), dtype=np.float32)
        patch_furthest = np.zeros((0,), dtype=np.float32)

    return {
        "patch_1024": patch_1024,
        "seed_xyz": seed_xyz,
        "patch_centroid": patch_centroid,
        "patch_furthest": patch_furthest,
        "class_name": list(buf["class_name"]),
        "sample_name": list(buf["sample_name"]),
        "patch_idx": np.asarray(buf["patch_idx"], dtype=np.int64),
    }


def validate_anomaly_canonical_h5(
    path: Path,
    expected_patch_count: Optional[int] = None,
    expected_patch_points: int = 1024,
    validate_patch_normalization: bool = True,
    chunk_size: int = 64,
) -> Dict[str, Any]:
    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as handle:
        missing = sorted(
            set(
                ANOMALY_CANONICAL_H5_FIELDS
            ).difference(handle.keys())
        )

        if missing:
            raise NormalityDataError(
                "{} is missing canonical fields {}".format(
                    path,
                    missing,
                )
            )

        patch_shape = tuple(
            handle["patch_1024"].shape
        )

        if (
            len(patch_shape) != 3
            or patch_shape[1:] != (
                int(expected_patch_points),
                3,
            )
        ):
            raise NormalityDataError(
                "{} patch_1024 shape is invalid: {}".format(
                    path,
                    patch_shape,
                )
            )

        patch_count = int(
            patch_shape[0]
        )

        if (
            expected_patch_count is not None
            and patch_count
            != int(expected_patch_count)
        ):
            raise NormalityDataError(
                "{} expected {} patches, got {}".format(
                    path,
                    expected_patch_count,
                    patch_count,
                )
            )

        expected_shapes = {
            "seed_xyz": (
                patch_count,
                3,
            ),
            "patch_centroid": (
                patch_count,
                3,
            ),
            "patch_furthest": (
                patch_count,
            ),
            "class_name": (
                patch_count,
            ),
            "sample_name": (
                patch_count,
            ),
            "patch_idx": (
                patch_count,
            ),
        }

        for field, expected_shape in (
            expected_shapes.items()
        ):
            actual_shape = tuple(
                handle[field].shape
            )

            if actual_shape != expected_shape:
                raise NormalityDataError(
                    "{} {} shape {} != {}".format(
                        path,
                        field,
                        actual_shape,
                        expected_shape,
                    )
                )

        for field in (
            ANOMALY_CANONICAL_FLOAT_FIELDS
        ):
            if handle[field].dtype != np.dtype(
                np.float32
            ):
                raise NormalityDataError(
                    "{} {} must be float32, got {}".format(
                        path,
                        field,
                        handle[field].dtype,
                    )
                )

        if handle["patch_idx"].dtype != np.dtype(
            np.int64
        ):
            raise NormalityDataError(
                "{} patch_idx must be int64, got {}".format(
                    path,
                    handle["patch_idx"].dtype,
                )
            )

        class_names = decode_string_array(
            handle["class_name"][:]
        )
        sample_names = decode_string_array(
            handle["sample_name"][:]
        )

        if any(
            not value
            for value in class_names
        ):
            raise NormalityDataError(
                "{} contains empty class_name".format(
                    path
                )
            )

        if any(
            not value
            for value in sample_names
        ):
            raise NormalityDataError(
                "{} contains empty sample_name".format(
                    path
                )
            )

        patch_indices = np.asarray(
            handle["patch_idx"][:],
            dtype=np.int64,
        )

        sample_groups: Dict[
            Tuple[str, str],
            List[int],
        ] = {}

        for row_index, key in enumerate(
            zip(
                class_names,
                sample_names,
            )
        ):
            sample_groups.setdefault(
                key,
                [],
            ).append(row_index)

        for key, rows in sample_groups.items():
            rows_array = np.asarray(
                rows,
                dtype=np.int64,
            )

            expected_local_indices = np.arange(
                rows_array.shape[0],
                dtype=np.int64,
            )

            actual_local_indices = (
                patch_indices[rows_array]
            )

            if not np.array_equal(
                actual_local_indices,
                expected_local_indices,
            ):
                raise NormalityDataError(
                    "{} sample {} patch_idx is not "
                    "0..N-1 in stored row order".format(
                        path,
                        key,
                    )
                )

        for start in range(
            0,
            patch_count,
            int(chunk_size),
        ):
            end = min(
                start + int(chunk_size),
                patch_count,
            )

            for field in (
                ANOMALY_CANONICAL_FLOAT_FIELDS
            ):
                values = np.asarray(
                    handle[field][start:end]
                )

                if not np.isfinite(
                    values
                ).all():
                    raise NormalityDataError(
                        "{} {} contains NaN/Inf "
                        "in rows [{}:{})".format(
                            path,
                            field,
                            start,
                            end,
                        )
                    )

            if np.any(
                handle[
                    "patch_furthest"
                ][start:end]
                <= 0
            ):
                raise NormalityDataError(
                    "{} contains non-positive "
                    "patch_furthest in rows [{}:{})".format(
                        path,
                        start,
                        end,
                    )
                )

            if validate_patch_normalization:
                patches = np.asarray(
                    handle[
                        "patch_1024"
                    ][start:end],
                    dtype=np.float32,
                )

                center_error = float(
                    np.abs(
                        patches.mean(
                            axis=1,
                            dtype=np.float64,
                        )
                    ).max()
                )

                radius_error = float(
                    np.abs(
                        np.linalg.norm(
                            patches,
                            axis=2,
                        ).max(axis=1)
                        - 1.0
                    ).max()
                )

                if center_error > 5e-6:
                    raise NormalityDataError(
                        "{} patch center error={} "
                        "in rows [{}:{})".format(
                            path,
                            center_error,
                            start,
                            end,
                        )
                    )

                if radius_error > 5e-5:
                    raise NormalityDataError(
                        "{} patch radius error={} "
                        "in rows [{}:{})".format(
                            path,
                            radius_error,
                            start,
                            end,
                        )
                    )

    return {
        "path": str(path),
        "patch_count": patch_count,
        "patch_points": int(
            expected_patch_points
        ),
        "sample_count": len(
            sample_groups
        ),
        "class_count": len(
            set(class_names)
        ),
        "fields": list(
            ANOMALY_CANONICAL_H5_FIELDS
        ),
        "normalized": bool(
            validate_patch_normalization
        ),
        "contract": (
            "anomaly_shapenet_canonical"
        ),
    }


def write_normality_h5(path: Path, data: Dict[str, np.ndarray | List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refuse to overwrite existing H5: {path}")

    patch_1024 = data["patch_1024"]
    seed_xyz = data["seed_xyz"]
    patch_centroid = data["patch_centroid"]
    patch_furthest = data["patch_furthest"]
    class_name = data["class_name"]
    sample_name = data["sample_name"]
    patch_idx = data["patch_idx"]

    n = int(patch_1024.shape[0])
    if seed_xyz.shape[0] != n or patch_centroid.shape[0] != n or patch_furthest.shape[0] != n:
        raise ValueError(
            f"H5 data length mismatch: patch={patch_1024.shape}, seed={seed_xyz.shape}, "
            f"centroid={patch_centroid.shape}, furthest={patch_furthest.shape}"
        )
    if len(class_name) != n or len(sample_name) != n or patch_idx.shape[0] != n:
        raise ValueError(
            f"H5 metadata length mismatch: n={n}, class={len(class_name)}, sample={len(sample_name)}, idx={patch_idx.shape}"
        )

    string_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(path, "w") as f:
        f.create_dataset("patch_1024", data=patch_1024.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("seed_xyz", data=seed_xyz.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("patch_centroid", data=patch_centroid.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("patch_furthest", data=patch_furthest.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("patch_idx", data=patch_idx.astype(np.int64), compression="gzip", compression_opts=4)
        f.create_dataset("class_name", data=np.asarray(class_name, dtype=object), dtype=string_dtype)
        f.create_dataset("sample_name", data=np.asarray(sample_name, dtype=object), dtype=string_dtype)



def build_normal_cloud_registry(
    config_path: Path,
    repository_root: Path,
) -> SimpleNamespace:
    config = load_config(config_path)
    dataset = config.get("dataset")

    if not isinstance(dataset, dict):
        raise NormalityDataError(
            "dataset configuration is missing dataset mapping"
        )

    dataset_name = str(
        dataset.get("name", "")
    ).strip()

    if not dataset_name:
        raise NormalityDataError(
            "dataset.name must not be empty"
        )

    dataset_root_value = str(
        dataset.get("root", "")
    ).strip()

    if not dataset_root_value:
        raise NormalityDataError(
            "dataset.root must not be empty"
        )

    dataset_root = resolve_repository_path(
        repository_root,
        dataset_root_value,
    )

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    configured_classes = dataset.get("classes")

    if configured_classes is None:
        classes = sorted(
            child.name
            for child in dataset_root.iterdir()
            if child.is_dir()
        )
    elif isinstance(configured_classes, list):
        classes = [
            str(value)
            for value in configured_classes
        ]
    else:
        raise NormalityDataError(
            "dataset.classes must be a list"
        )

    if not classes:
        raise NormalityDataError(
            "No dataset classes were resolved"
        )

    expected_train_files = dataset.get(
        "expected_train_files",
        {},
    )

    if expected_train_files is None:
        expected_train_files = {}

    if not isinstance(expected_train_files, dict):
        raise NormalityDataError(
            "dataset.expected_train_files must be a mapping"
        )

    samples = []

    for class_name in classes:
        train_root = (
            dataset_root
            / class_name
            / "train"
        )

        if not train_root.is_dir():
            raise FileNotFoundError(train_root)

        files = sorted(
            path
            for path in train_root.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".pcd"
        )

        if not files:
            raise NormalityDataError(
                "No normal training PCD files found in {}".format(
                    train_root
                )
            )

        expected_count = expected_train_files.get(
            class_name
        )

        if expected_count is not None:
            expected_count = int(expected_count)

            if len(files) != expected_count:
                raise NormalityDataError(
                    "{}: expected {} training PCD files, got {}".format(
                        class_name,
                        expected_count,
                        len(files),
                    )
                )

        for source_path in files:
            samples.append(
                SimpleNamespace(
                    class_name=class_name,
                    sample_name=source_path.name,
                    absolute_path=source_path.resolve(),
                    relative_path=str(
                        source_path.relative_to(
                            dataset_root
                        )
                    ),
                )
            )

    samples.sort(
        key=lambda sample: (
            sample.class_name,
            sample.relative_path,
        )
    )

    return SimpleNamespace(
        dataset_name=dataset_name,
        dataset_root=dataset_root,
        samples=samples,
        sample_count=len(samples),
        classes=classes,
    )


def build_normality_data(
    config_path: Path,
    candidate_checkpoint: Path,
    gpu_ids: Sequence[int],
    classes: Optional[Sequence[str]] = None,
    max_samples: int = 0,
    max_patches_per_cloud: int = 0,
    overwrite: bool = False,
    validate_only: bool = False,
) -> Dict[str, Any]:
    root = repository_root()
    config_path = config_path.resolve()
    config = load_config(config_path)
    stage = validate_stage(config)

    registry = build_normal_cloud_registry(
        config_path=config_path,
        repository_root=root,
    )

    samples = filter_samples(
        registry.samples,
        classes,
    )

    if max_samples > 0:
        samples = samples[:max_samples]

    grouped = group_samples(samples)
    validation_ratio = float(
        stage["validation_ratio"]
    )
    seed = int(stage["seed"])

    split_map = split_samples_by_class(
        grouped,
        validation_ratio,
        seed,
    )

    output_root_value = stage.get(
        "output_root"
    )

    if not isinstance(output_root_value, str):
        raise NormalityDataError(
            "normality_data.output_root must be a string"
        )

    output_root = resolve_repository_path(
        root,
        output_root_value,
    )

    checkpoint_record = validate_candidate_checkpoint_path(
        config=config,
        checkpoint=candidate_checkpoint,
        require_exists=not validate_only,
    )

    summary: Dict[str, Any] = {
        "dataset": registry.dataset_name,
        "class_count": len(grouped),
        "sample_count": len(samples),
        "registry_sample_count": registry.sample_count,
        "candidate_checkpoint": checkpoint_record,
        "output_root": str(
            output_root.relative_to(root)
        ),
        "patch_key": PATCH_KEY,
        "patch_points": PATCH_POINTS,
        "patch_rate": PATCH_RATE,
        "upsampling_rate": UPSAMPLING_RATE,
        "generator_dataset": GENERATOR_DATASET,
        "validation_ratio": validation_ratio,
        "seed": seed,
        "gpu_ids": list(gpu_ids),
        "train_h5": TRAIN_H5_NAME,
        "validation_h5": VALIDATION_H5_NAME,
        "validate_only": validate_only,
    }

    if validate_only:
        return summary

    if not gpu_ids:
        raise NormalityDataError(
            "at least one GPU identifier is required"
        )

    if not torch.cuda.is_available():
        raise NormalityDataError(
            "CUDA is required"
        )

    visible_count = torch.cuda.device_count()

    for gpu_id in gpu_ids:
        if gpu_id >= visible_count:
            raise NormalityDataError(
                f"GPU {gpu_id} is not visible; "
                f"visible count is {visible_count}"
            )

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"output already exists: {output_root}"
            )

        shutil.rmtree(output_root)

    output_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    generator_args = generator_arguments()

    split_buffers = init_split_buffers()
    sample_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []

    sample_queue: "queue.Queue[Tuple[int, Any]]" = queue.Queue()
    for sample_index, sample in enumerate(samples):
        sample_queue.put((int(sample_index), sample))

    lane_backends: Dict[int, PrebuiltSparseFrozenBackend] = {}
    results_by_index: Dict[int, Dict[str, Any]] = {}

    def run_gpu_lane(gpu_id: int) -> List[Dict[str, Any]]:
        torch.cuda.set_device(int(gpu_id))
        lane_results: List[Dict[str, Any]] = []
        backend = lane_backends[int(gpu_id)]

        while True:
            try:
                sample_index, sample = sample_queue.get_nowait()
            except queue.Empty:
                break

            split = split_map[sample.absolute_path]
            sample_tag = (
                f"{sample.class_name}/"
                f"{Path(sample.sample_name).stem}"
            )
            started_at = time.perf_counter()

            try:
                raw_points = read_pcd_points(sample.absolute_path)
                (
                    patch_1024,
                    seed_xyz,
                    patch_centroid,
                    patch_furthest,
                    statistics,
                ) = build_normality_patches_for_one_cloud_tensor(
                    raw_points=raw_points,
                    generator_args=generator_args,
                    backend=backend,
                    patch_size=PATCH_POINTS,
                    up_rate=UPSAMPLING_RATE,
                    debug_max_patches_per_cloud=max_patches_per_cloud,
                    inference_batch_size=64,
                )

                row: Dict[str, Any] = {
                    "dataset": registry.dataset_name,
                    "class_name": sample.class_name,
                    "sample_name": sample.sample_name,
                    "sample_path": sample.relative_path,
                    "split": split,
                    "status": "ok",
                    "gpu_id": int(gpu_id),
                    "runtime_seconds": float(
                        time.perf_counter() - started_at
                    ),
                }
                row.update(statistics)

                lane_results.append(
                    {
                        "sample_index": int(sample_index),
                        "status": "ok",
                        "split": split,
                        "sample": sample,
                        "patch_1024": patch_1024,
                        "seed_xyz": seed_xyz,
                        "patch_centroid": patch_centroid,
                        "patch_furthest": patch_furthest,
                        "row": row,
                    }
                )

            except Exception as error:
                lane_results.append(
                    {
                        "sample_index": int(sample_index),
                        "status": "error",
                        "row": {
                            "dataset": registry.dataset_name,
                            "class_name": sample.class_name,
                            "sample_name": sample.sample_name,
                            "sample_path": sample.relative_path,
                            "split": split,
                            "status": "error",
                            "gpu_id": int(gpu_id),
                            "runtime_seconds": float(
                                time.perf_counter() - started_at
                            ),
                            "error": repr(error),
                            "traceback": traceback.format_exc(),
                        },
                    }
                )
            finally:
                sample_queue.task_done()

        return lane_results

    try:
        for gpu_id in gpu_ids:
            lane_backends[int(gpu_id)] = PrebuiltSparseFrozenBackend(
                checkpoint_path=candidate_checkpoint,
                gpu_id=int(gpu_id),
                seed=seed,
                refine_iterations=0,
                test_step_size=0.0,
                model_args=generator_args,
            )

        with ThreadPoolExecutor(
            max_workers=len(gpu_ids),
            thread_name_prefix="normality-gpu",
        ) as executor:
            futures = [
                executor.submit(run_gpu_lane, int(gpu_id))
                for gpu_id in gpu_ids
            ]
            for future in futures:
                for result in future.result():
                    sample_index = int(result["sample_index"])
                    if sample_index in results_by_index:
                        raise NormalityDataError(
                            f"duplicate sample result index: {sample_index}"
                        )
                    results_by_index[sample_index] = result

    finally:
        lane_backends.clear()
        torch.cuda.empty_cache()

    if len(results_by_index) != len(samples):
        raise NormalityDataError(
            "sample result count mismatch: "
            f"{len(results_by_index)} != {len(samples)}"
        )

    for sample_index in range(len(samples)):
        result = results_by_index[int(sample_index)]

        if result["status"] == "error":
            failure_rows.append(result["row"])
            continue

        sample = result["sample"]
        append_to_split_buffer(
            split_buffers=split_buffers,
            split=result["split"],
            patch_1024=result["patch_1024"],
            seed_xyz=result["seed_xyz"],
            patch_centroid=result["patch_centroid"],
            patch_furthest=result["patch_furthest"],
            class_name=sample.class_name,
            sample_name=sample.sample_name,
        )
        sample_rows.append(result["row"])

    shapes: Dict[str, Any] = {}

    for split in ("train", "val"):
        data = materialize_split_buffer(
            split_buffers[split],
            patch_size=PATCH_POINTS,
        )

        filename = (
            TRAIN_H5_NAME
            if split == "train"
            else VALIDATION_H5_NAME
        )

        write_normality_h5(
            output_root / filename,
            data,
        )

        shapes[split] = {
            key: list(value.shape)
            for key, value in data.items()
            if isinstance(value, np.ndarray)
        }

    write_csv(
        output_root / "sample_manifest.csv",
        sample_rows,
    )
    write_csv(
        output_root / "failed_samples.csv",
        failure_rows,
    )

    summary.update(
        {
            "successful_sample_count": len(sample_rows),
            "failed_sample_count": len(failure_rows),
            "shapes": shapes,
        }
    )

    (
        output_root / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    if failure_rows:
        raise NormalityDataError(
            f"{len(failure_rows)} samples failed; "
            "see failed_samples.csv"
        )

    return summary




def build_prebuilt_sparse_normality_data(
    public_config: Mapping[str, Any],
    overwrite: bool = False,
    validate_only: bool = False,
) -> Dict[str, Any]:
    source_summary = (
        validate_prebuilt_sparse_patches_source(
            public_config
        )
    )

    tasks = prebuilt_sparse_build_tasks(
        public_config
    )

    build_contract = (
        prebuilt_sparse_build_contract(
            public_config
        )
    )

    build_fingerprint = (
        prebuilt_sparse_stable_hash(
            build_contract
        )
    )

    output_root = Path(
        public_config["output_root"]
    ).resolve()

    train_output = (
        prebuilt_sparse_output_path(
            output_root,
            "train",
        )
    )

    validation_output = (
        prebuilt_sparse_output_path(
            output_root,
            "validation",
        )
    )

    summary: Dict[str, Any] = {
        **source_summary,
        "dataset": public_config[
            "dataset_name"
        ],
        "canonical_baseline": (
            "anomaly_shapenet"
        ),
        "candidate_checkpoint": str(
            public_config[
                "candidate_checkpoint"
            ]
        ),
        "selected_checkpoint_sha256": (
            public_config[
                "candidate_checkpoint_sha256"
            ]
        ),
        "gpu_ids": list(
            public_config["gpu_ids"]
        ),
        "output_root": str(
            output_root
        ),
        "train_output": str(
            train_output
        ),
        "validation_output": str(
            validation_output
        ),
        "template_task_count": len(
            tasks
        ),
        "build_fingerprint": (
            build_fingerprint
        ),
        "build_contract": (
            build_contract
        ),
        "validate_only": bool(
            validate_only
        ),
    }

    if validate_only:
        return summary

    formal_paths = (
        train_output,
        validation_output,
        output_root
        / "sample_manifest.csv",
        output_root
        / "summary.json",
    )

    if overwrite:
        if output_root.exists():
            shutil.rmtree(
                output_root
            )

    else:
        existing_formal_paths = [
            str(path)
            for path in formal_paths
            if path.exists()
        ]

        if existing_formal_paths:
            raise FileExistsError(
                "Refuse to overwrite existing formal "
                "normality outputs: {}".format(
                    existing_formal_paths
                )
            )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = (
        prebuilt_sparse_run_template_workers(
            public_config=public_config,
            tasks=tasks,
            force_regenerate=False,
        )
    )

    if len(results) != len(tasks):
        raise NormalityDataError(
            "Expected {} template results, got {}".format(
                len(tasks),
                len(results),
            )
        )

    allowed_statuses = {
        "success",
        "skipped_verified",
    }

    bad_results = [
        result
        for result in results
        if result.get("status")
        not in allowed_statuses
    ]

    if bad_results:
        raise NormalityDataError(
            "Unexpected template results: {}".format(
                bad_results
            )
        )

    source = public_config[
        "source"
    ]

    train_source_h5, _ = (
        resolve_required_source_file(
            source,
            "train_h5",
            "train_sha256",
        )
    )

    validation_source_h5, _ = (
        resolve_required_source_file(
            source,
            "validation_h5",
            "validation_sha256",
        )
    )

    train_count = int(
        source_summary[
            "train_row_count"
        ]
    )

    validation_count = int(
        source_summary[
            "validation_row_count"
        ]
    )

    prebuilt_sparse_write_split_h5(
        output_path=train_output,
        source_h5=train_source_h5,
        tasks=tasks,
        split="train",
        expected_count=train_count,
        build_fingerprint=(
            build_fingerprint
        ),
        build_contract=(
            build_contract
        ),
    )

    prebuilt_sparse_write_split_h5(
        output_path=validation_output,
        source_h5=validation_source_h5,
        tasks=tasks,
        split="validation",
        expected_count=validation_count,
        build_fingerprint=(
            build_fingerprint
        ),
        build_contract=(
            build_contract
        ),
    )

    train_validation = (
        validate_prebuilt_sparse_output_h5(
            output_path=train_output,
            source_h5=train_source_h5,
            split="train",
            expected_count=train_count,
            build_fingerprint=(
                build_fingerprint
            ),
        )
    )

    validation_validation = (
        validate_prebuilt_sparse_output_h5(
            output_path=validation_output,
            source_h5=(
                validation_source_h5
            ),
            split="validation",
            expected_count=(
                validation_count
            ),
            build_fingerprint=(
                build_fingerprint
            ),
        )
    )

    write_csv(
        output_root
        / "sample_manifest.csv",
        results,
    )

    result_status_counts = {
        status: sum(
            result.get("status")
            == status
            for result in results
        )
        for status in sorted(
            allowed_statuses
        )
    }

    summary.update(
        {
            "validate_only": False,
            "successful_template_count": len(
                results
            ),
            "result_status_counts": (
                result_status_counts
            ),
            "train_output_validation": (
                train_validation
            ),
            "validation_output_validation": (
                validation_validation
            ),
        }
    )

    summary_path = (
        output_root
        / "summary.json"
    )

    temporary_summary = (
        summary_path.with_name(
            ".{}.tmp-{}-{}".format(
                summary_path.name,
                os.getpid(),
                time.time_ns(),
            )
        )
    )

    try:
        temporary_summary.write_text(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )

        os.replace(
            temporary_summary,
            summary_path,
        )

    finally:
        try:
            temporary_summary.unlink()
        except FileNotFoundError:
            pass

    return summary




def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    args = parse_args(argv)

    public_config = load_public_build_config(
        Path(args.config)
    )

    source_mode = public_config[
        "source_mode"
    ]

    if source_mode == "normal_clouds":
        summary = build_normality_data(
            config_path=public_config[
                "dataset_config"
            ],
            candidate_checkpoint=public_config[
                "candidate_checkpoint"
            ],
            gpu_ids=public_config[
                "gpu_ids"
            ],
            classes=public_config[
                "classes"
            ],
            max_samples=int(
                args.max_samples
            ),
            max_patches_per_cloud=int(
                args.max_patches_per_sample
            ),
            overwrite=bool(
                args.overwrite
            ),
            validate_only=bool(
                args.validate_only
            ),
        )

    elif source_mode == "prebuilt_sparse_patches":
        if int(args.max_samples) != 0:
            raise NormalityDataError(
                "--max-samples is not supported for "
                "prebuilt_sparse_patches because the "
                "canonical output must preserve every "
                "source H5 row"
            )

        if int(
            args.max_patches_per_sample
        ) != 0:
            raise NormalityDataError(
                "--max-patches-per-sample is not "
                "supported for prebuilt_sparse_patches "
                "because each template must preserve "
                "all 256 source patches"
            )

        summary = (
            build_prebuilt_sparse_normality_data(
                public_config=public_config,
                overwrite=bool(
                    args.overwrite
                ),
                validate_only=bool(
                    args.validate_only
                ),
            )
        )

    else:
        raise NormalityDataError(
            "Unsupported source mode: {}".format(
                source_mode
            )
        )

    summary["public_config"] = str(
        public_config[
            "config_path"
        ]
    )

    summary["source_mode"] = (
        source_mode
    )

    summary[
        "selected_checkpoint_sha256"
    ] = public_config[
        "candidate_checkpoint_sha256"
    ]

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    )

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
