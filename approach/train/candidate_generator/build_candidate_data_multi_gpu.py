from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import queue
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import h5py
import numpy as np
import torch
from tqdm import tqdm

from approach.train.candidate_generator.build_candidate_data import (
    INPUT_KEY,
    TARGET_KEY,
    TRAIN_H5_NAME,
    VALIDATION_H5_NAME,
    CandidateDataError,
    build_candidate_pairs_for_cloud,
    filter_samples,
    generator_arguments,
    group_samples,
    load_config,
    read_pcd_points,
    repository_root,
    resolve_repository_path,
    split_samples_by_class,
    validate_stage,
    write_csv,
)
from approach.train.datasets.registry import (
    build_dataset_registry,
)


def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build candidate refinement data with "
            "one persistent process per GPU."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--gpus",
        default="0,1,2,3,4",
        type=str,
    )
    parser.add_argument(
        "--classes",
        default="",
        type=str,
    )
    parser.add_argument(
        "--max_samples",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--max_patches_per_cloud",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args(argv)


def parse_gpu_ids(value: str) -> List[int]:
    ids = [
        int(item.strip())
        for item in value.split(",")
        if item.strip()
    ]

    if not ids:
        raise CandidateDataError(
            "No GPU was selected."
        )

    if len(ids) != len(set(ids)):
        raise CandidateDataError(
            f"Duplicate GPU ids: {ids}"
        )

    if any(gpu_id < 0 for gpu_id in ids):
        raise CandidateDataError(
            f"Negative GPU id: {ids}"
        )

    return ids


def parse_classes(value: str) -> Optional[List[str]]:
    names = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]

    return names or None


def worker_main(
    gpu_id: int,
    task_queue: Any,
    result_queue: Any,
    cache_root: str,
    seed: int,
    max_patches_per_cloud: int,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    try:
        torch.cuda.set_device(gpu_id)

        device = torch.device(
            f"cuda:{gpu_id}"
        )

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        generator_args = generator_arguments()

        result_queue.put(
            {
                "kind": "worker_ready",
                "gpu_id": gpu_id,
            }
        )
    except Exception as error:
        result_queue.put(
            {
                "kind": "worker_init_error",
                "gpu_id": gpu_id,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
        )
        return

    cache_path_root = Path(cache_root)

    while True:
        task = task_queue.get()

        if task is None:
            break

        sample_index = int(
            task["sample_index"]
        )

        started = time.perf_counter()

        try:
            raw_points = read_pcd_points(
                Path(task["absolute_path"])
            )

            candidate, target, statistics = (
                build_candidate_pairs_for_cloud(
                    raw_points=raw_points,
                    generator_args=generator_args,
                    device=device,
                    gt_center_mode="seed",
                    debug_max_patches_per_cloud=(
                        max_patches_per_cloud
                    ),
                )
            )

            candidate_path = (
                cache_path_root
                / f"{sample_index:06d}_candidate.npy"
            )

            target_path = (
                cache_path_root
                / f"{sample_index:06d}_target.npy"
            )

            np.save(
                candidate_path,
                candidate,
                allow_pickle=False,
            )

            np.save(
                target_path,
                target,
                allow_pickle=False,
            )

            result_queue.put(
                {
                    "kind": "sample_success",
                    "sample_index": sample_index,
                    "gpu_id": gpu_id,
                    "candidate_path": str(
                        candidate_path
                    ),
                    "target_path": str(
                        target_path
                    ),
                    "runtime_seconds": round(
                        time.perf_counter()
                        - started,
                        6,
                    ),
                    "statistics": statistics,
                }
            )

        except Exception as error:
            result_queue.put(
                {
                    "kind": "sample_error",
                    "sample_index": sample_index,
                    "gpu_id": gpu_id,
                    "runtime_seconds": round(
                        time.perf_counter()
                        - started,
                        6,
                    ),
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )

        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def write_h5_streamed(
    path: Path,
    split: str,
    ordered_results: Sequence[Mapping[str, Any]],
) -> int:
    rows = [
        row
        for row in ordered_results
        if row["split"] == split
    ]

    total = sum(
        int(row["statistics"]["patch_pairs"])
        for row in rows
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with h5py.File(path, "w") as handle:
        candidate_ds = handle.create_dataset(
            INPUT_KEY,
            shape=(total, 1024, 3),
            dtype=np.float32,
        )

        target_ds = handle.create_dataset(
            TARGET_KEY,
            shape=(total, 1024, 3),
            dtype=np.float32,
        )

        offset = 0

        for row in rows:
            candidate = np.load(
                row["candidate_path"],
                mmap_mode="r",
                allow_pickle=False,
            )

            target = np.load(
                row["target_path"],
                mmap_mode="r",
                allow_pickle=False,
            )

            count = int(candidate.shape[0])
            end = offset + count

            if candidate.shape != target.shape:
                raise RuntimeError(
                    "Cached candidate/target mismatch: "
                    f"{candidate.shape} vs {target.shape}"
                )

            candidate_ds[offset:end] = candidate
            target_ds[offset:end] = target

            offset = end

    return total


def build(
    config_path: Path,
    gpu_ids: Sequence[int],
    selected_classes: Optional[Sequence[str]],
    max_samples: int,
    max_patches_per_cloud: int,
    overwrite: bool,
) -> Dict[str, Any]:
    root = repository_root()
    config_path = config_path.resolve()
    config = load_config(config_path)
    stage = validate_stage(config)

    registry = build_dataset_registry(
        config_path,
        repository_root=root,
    )

    samples = filter_samples(
        registry,
        selected_classes,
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

    output_root = resolve_repository_path(
        root,
        str(stage["output_root"]),
    )

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output exists: {output_root}"
            )

        shutil.rmtree(output_root)

    output_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    cache_root = (
        output_root
        / "_sample_cache"
    )

    cache_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    if not torch.cuda.is_available():
        raise CandidateDataError(
            "CUDA is unavailable."
        )

    visible_count = int(
        torch.cuda.device_count()
    )

    invalid = [
        gpu_id
        for gpu_id in gpu_ids
        if gpu_id >= visible_count
    ]

    if invalid:
        raise CandidateDataError(
            f"Invalid GPU ids {invalid}; "
            f"visible count={visible_count}"
        )

    tasks: List[Dict[str, Any]] = []

    for sample_index, sample in enumerate(samples):
        tasks.append(
            {
                "sample_index": sample_index,
                "absolute_path": str(
                    sample.absolute_path
                ),
                "relative_path": (
                    sample.relative_path
                ),
                "class_name": sample.class_name,
                "sample_name": sample.sample_name,
                "split": split_map[
                    sample.absolute_path
                ],
            }
        )

    context = mp.get_context("spawn")
    task_queue = context.Queue()
    result_queue = context.Queue()

    workers = [
        context.Process(
            target=worker_main,
            args=(
                gpu_id,
                task_queue,
                result_queue,
                str(cache_root),
                seed,
                max_patches_per_cloud,
            ),
            name=f"candidate-gpu-{gpu_id}",
        )
        for gpu_id in gpu_ids
    ]

    for worker in workers:
        worker.start()

    ready = set()

    while len(ready) < len(workers):
        message = result_queue.get(
            timeout=120
        )

        if message["kind"] == "worker_ready":
            ready.add(
                int(message["gpu_id"])
            )
            print(
                f"WORKER_READY_GPU="
                f"{message['gpu_id']}",
                flush=True,
            )
            continue

        if message["kind"] == "worker_init_error":
            raise RuntimeError(
                "Worker initialization failed:\n"
                + message["traceback"]
            )

        raise RuntimeError(
            f"Unexpected startup message: {message}"
        )

    for task in tasks:
        task_queue.put(task)

    for _ in workers:
        task_queue.put(None)

    successes: Dict[int, Dict[str, Any]] = {}
    failures: Dict[int, Dict[str, Any]] = {}

    progress = tqdm(
        total=len(tasks),
        desc=f"candidate-data:{registry.dataset_name}:5gpu",
    )

    while len(successes) + len(failures) < len(tasks):
        try:
            message = result_queue.get(
                timeout=60
            )
        except queue.Empty:
            alive = [
                worker.is_alive()
                for worker in workers
            ]

            if not any(alive):
                raise RuntimeError(
                    "All GPU workers exited before "
                    "all samples completed."
                )

            continue

        kind = message["kind"]

        if kind == "sample_success":
            sample_index = int(
                message["sample_index"]
            )
            successes[sample_index] = message
            progress.update(1)
            progress.set_postfix(
                gpu=message["gpu_id"],
                sample=sample_index,
            )

        elif kind == "sample_error":
            sample_index = int(
                message["sample_index"]
            )
            failures[sample_index] = message
            progress.update(1)
            progress.set_postfix(
                gpu=message["gpu_id"],
                failed=sample_index,
            )

        elif kind == "worker_init_error":
            raise RuntimeError(
                "Worker initialization failed:\n"
                + message["traceback"]
            )

    progress.close()

    for worker in workers:
        worker.join(timeout=60)

    for worker in workers:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=10)

        if worker.exitcode not in (0, None):
            raise RuntimeError(
                f"Worker {worker.name} exited "
                f"with code {worker.exitcode}"
            )

    failed_rows: List[Dict[str, Any]] = []

    for sample_index in sorted(failures):
        task = tasks[sample_index]
        failure = failures[sample_index]

        failed_rows.append(
            {
                "dataset": registry.dataset_name,
                "class_name": task["class_name"],
                "sample_name": task["sample_name"],
                "sample_path": task["relative_path"],
                "split": task["split"],
                "gpu_id": failure["gpu_id"],
                "runtime_seconds": (
                    failure["runtime_seconds"]
                ),
                "status": "error",
                "error": failure["error"],
                "traceback": failure["traceback"],
            }
        )

    if failed_rows:
        write_csv(
            output_root / "failed_samples.csv",
            failed_rows,
        )

        raise CandidateDataError(
            f"{len(failed_rows)} samples failed"
        )

    ordered_results: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    patch_rows: List[Dict[str, Any]] = []

    for sample_index, task in enumerate(tasks):
        result = dict(successes[sample_index])
        result.update(task)
        ordered_results.append(result)

        statistics = result["statistics"]

        sample_row: Dict[str, Any] = {
            "dataset": registry.dataset_name,
            "class_name": task["class_name"],
            "sample_name": task["sample_name"],
            "sample_path": task["relative_path"],
            "split": task["split"],
            "gpu_id": result["gpu_id"],
            "runtime_seconds": (
                result["runtime_seconds"]
            ),
            "status": "ok",
        }

        sample_row.update(statistics)
        sample_rows.append(sample_row)

        for patch_index in range(
            int(statistics["patch_pairs"])
        ):
            patch_rows.append(
                {
                    "dataset": registry.dataset_name,
                    "class_name": task["class_name"],
                    "sample_name": task["sample_name"],
                    "sample_path": task["relative_path"],
                    "split": task["split"],
                    "patch_index": patch_index,
                    "gpu_id": result["gpu_id"],
                }
            )

    train_count = write_h5_streamed(
        output_root / TRAIN_H5_NAME,
        "train",
        ordered_results,
    )

    validation_count = write_h5_streamed(
        output_root / VALIDATION_H5_NAME,
        "validation",
        ordered_results,
    )

    write_csv(
        output_root / "sample_manifest.csv",
        sample_rows,
    )

    write_csv(
        output_root / "patch_manifest.csv",
        patch_rows,
    )

    write_csv(
        output_root / "failed_samples.csv",
        [],
    )

    summary = {
        "dataset": registry.dataset_name,
        "class_count": len(grouped),
        "sample_count": len(samples),
        "registry_sample_count": (
            registry.sample_count
        ),
        "successful_sample_count": len(sample_rows),
        "failed_sample_count": 0,
        "patch_count": len(patch_rows),
        "output_root": str(
            output_root.relative_to(root)
        ),
        "input_key": INPUT_KEY,
        "target_key": TARGET_KEY,
        "train_h5": TRAIN_H5_NAME,
        "validation_h5": VALIDATION_H5_NAME,
        "validation_ratio": validation_ratio,
        "seed": seed,
        "patch_points": 1024,
        "gpu_ids": list(gpu_ids),
        "worker_count": len(gpu_ids),
        "cpu_threads_per_worker": 1,
        "knn_backend": (
            "gradpu_extract_knn_patch_cuda"
        ),
        "h5_compression": "none",
        "generator_arguments": {
            "num_points": 256,
            "up_rate": 4,
            "patch_rate": 3,
        },
        "shapes": {
            "train": {
                INPUT_KEY: [
                    train_count,
                    1024,
                    3,
                ],
                TARGET_KEY: [
                    train_count,
                    1024,
                    3,
                ],
            },
            "validation": {
                INPUT_KEY: [
                    validation_count,
                    1024,
                    3,
                ],
                TARGET_KEY: [
                    validation_count,
                    1024,
                    3,
                ],
            },
        },
    }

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

    shutil.rmtree(cache_root)

    return summary


def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    args = parse_args(argv)

    summary = build(
        config_path=Path(args.config),
        gpu_ids=parse_gpu_ids(args.gpus),
        selected_classes=parse_classes(
            args.classes
        ),
        max_samples=args.max_samples,
        max_patches_per_cloud=(
            args.max_patches_per_cloud
        ),
        overwrite=args.overwrite,
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            sort_keys=True,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
