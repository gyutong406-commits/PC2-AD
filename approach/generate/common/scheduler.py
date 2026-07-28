#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dynamic multi-GPU scheduler for unified PC2-AD generation.

One persistent worker is created for each configured physical GPU. Workers
atomically claim complete samples from the current dataset SQLite queue.
Resources remain resident per worker, datasets are processed independently,
and failed or stale tasks are safely requeued according to the configured
retry contract.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib.util
import json
import multiprocessing as mp
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import uuid
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from .config_loader import load_generation_config
except ImportError:
    from config_loader import load_generation_config
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple


OOM_EXIT_CODE = 42
LOCK_EXIT_CODE = 43
CONFIG_EXIT_CODE = 44
FATAL_CUDA_EXIT_CODE = 45


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_utc(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except Exception:
        return None


def connect_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=60.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=60000")
    return conn


def db_event(
    db: Path,
    event_type: str,
    message: str,
    task_id: Optional[int] = None,
    gpu_id: Optional[int] = None,
) -> None:
    conn = connect_db(db)
    try:
        conn.execute(
            "INSERT INTO events(created_at,task_id,gpu_id,event_type,message) "
            "VALUES(?,?,?,?,?)",
            (utc_now(), task_id, gpu_id, event_type, message),
        )
    finally:
        conn.close()


def recover_stale_tasks(db: Path, stale_minutes: int) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=int(stale_minutes))
    conn = connect_db(db)
    recovered = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute("SELECT id,heartbeat_at,started_at FROM tasks WHERE status='running'").fetchall()
        for row in rows:
            stamp = parse_utc(row["heartbeat_at"]) or parse_utc(row["started_at"])
            if stamp is None or stamp < cutoff:
                conn.execute(
                    """
                    UPDATE tasks SET status='pending',assigned_gpu=NULL,worker_pid=NULL,
                        claim_token=NULL,started_at=NULL,heartbeat_at=NULL,updated_at=?,
                        last_error=COALESCE(last_error,'') || ?
                    WHERE id=? AND status='running'
                    """,
                    (utc_now(), "\nRecovered stale running task; old claim invalidated.", int(row["id"])),
                )
                recovered += 1
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return recovered



def recover_worker_tasks(db: Path, gpu_id: int, worker_pid: int, reason: str) -> int:
    conn = connect_db(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            "SELECT id,attempts,max_retries FROM tasks WHERE status='running' AND assigned_gpu=? AND worker_pid=?",
            (int(gpu_id), int(worker_pid)),
        ).fetchall()
        count = 0
        for row in rows:
            new_status = "pending" if int(row["attempts"]) < int(row["max_retries"]) else "failed"
            conn.execute(
                """
                UPDATE tasks SET status=?,assigned_gpu=NULL,worker_pid=NULL,claim_token=NULL,
                    heartbeat_at=NULL,finished_at=?,updated_at=?,
                    last_error=COALESCE(last_error,'') || ?
                WHERE id=?
                """,
                (new_status, utc_now(), utc_now(), "\nWorker exited: %s" % reason, int(row["id"])),
            )
            count += 1
        conn.execute("COMMIT")
        return count
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()



def acquire_task(db: Path, gpu_id: int, worker_pid: int) -> Optional[Dict[str, Any]]:
    conn = connect_db(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            """
            SELECT * FROM tasks
            WHERE status='pending' AND attempts < max_retries
            ORDER BY estimated_cost DESC, id ASC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        now = utc_now()
        claim_token = uuid.uuid4().hex
        updated = conn.execute(
            """
            UPDATE tasks SET status='running',assigned_gpu=?,worker_pid=?,claim_token=?,
                attempts=attempts+1,started_at=?,heartbeat_at=?,updated_at=?,
                finished_at=NULL,last_error=NULL
            WHERE id=? AND status='pending'
            """,
            (int(gpu_id), int(worker_pid), claim_token, now, now, now, int(row["id"])),
        ).rowcount
        if updated != 1:
            conn.execute("ROLLBACK")
            return None
        claimed = conn.execute("SELECT * FROM tasks WHERE id=?", (int(row["id"]),)).fetchone()
        conn.execute("COMMIT")
        return dict(claimed)
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()



def queue_state(db: Path) -> Dict[str, int]:
    conn = connect_db(db)
    try:
        counts = {str(k): int(v) for k, v in conn.execute(
            "SELECT status,COUNT(*) FROM tasks GROUP BY status"
        ).fetchall()}
    finally:
        conn.close()
    for key in ("pending", "running", "done", "failed"):
        counts.setdefault(key, 0)
    return counts


def heartbeat_loop(
    db: Path,
    task_id: int,
    gpu_id: int,
    worker_pid: int,
    claim_token: str,
    stop_event: threading.Event,
    interval_seconds: int,
) -> None:
    while not stop_event.wait(float(interval_seconds)):
        conn = connect_db(db)
        try:
            conn.execute(
                """
                UPDATE tasks SET heartbeat_at=?,updated_at=?
                WHERE id=? AND status='running' AND assigned_gpu=? AND worker_pid=? AND claim_token=?
                """,
                (utc_now(), utc_now(), int(task_id), int(gpu_id), int(worker_pid), str(claim_token)),
            )
        finally:
            conn.close()



def finish_task(
    db: Path,
    task_id: int,
    gpu_id: int,
    worker_pid: int,
    claim_token: str,
    status: str,
    runtime_seconds: float,
    cache_path: Optional[str] = None,
    final_output_path: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    if status not in ("done", "failed", "pending"):
        raise ValueError("Invalid finish status: %s" % status)
    conn = connect_db(db)
    try:
        updated = conn.execute(
            """
            UPDATE tasks SET status=?,assigned_gpu=NULL,worker_pid=NULL,claim_token=NULL,
                heartbeat_at=NULL,finished_at=?,updated_at=?,runtime_seconds=?,
                cache_path=?,final_output_path=?,last_error=?
            WHERE id=? AND assigned_gpu=? AND worker_pid=? AND claim_token=?
            """,
            (
                status, utc_now(), utc_now(), float(runtime_seconds), cache_path,
                final_output_path, error, int(task_id), int(gpu_id), int(worker_pid), str(claim_token),
            ),
        ).rowcount
        if updated != 1:
            raise RuntimeError("Task claim changed before finish; refusing stale commit")
    finally:
        conn.close()



def requeue_or_fail(
    db: Path,
    task: Mapping[str, Any],
    gpu_id: int,
    worker_pid: int,
    runtime_seconds: float,
    error: str,
) -> str:
    status = "pending" if int(task["attempts"]) < int(task["max_retries"]) else "failed"
    finish_task(
        db=db,
        task_id=int(task["id"]),
        gpu_id=gpu_id,
        worker_pid=worker_pid,
        claim_token=str(task["claim_token"]),
        status=status,
        runtime_seconds=runtime_seconds,
        error=error,
    )
    return status



def claim_is_current(db: Path, task: Mapping[str, Any], gpu_id: int, worker_pid: int) -> bool:
    conn = connect_db(db)
    try:
        row = conn.execute(
            "SELECT status,assigned_gpu,worker_pid,claim_token FROM tasks WHERE id=?",
            (int(task["id"]),),
        ).fetchone()
    finally:
        conn.close()
    return bool(
        row is not None
        and str(row["status"]) == "running"
        and int(row["assigned_gpu"]) == int(gpu_id)
        and int(row["worker_pid"]) == int(worker_pid)
        and str(row["claim_token"]) == str(task["claim_token"])
    )


def assert_claim_current(db: Path, task: Mapping[str, Any], gpu_id: int, worker_pid: int) -> None:
    if not claim_is_current(db, task, gpu_id, worker_pid):
        raise RuntimeError("Task claim token is no longer current; refusing to write cache/output")


def sample_lock_path(lock_dir: Path, task: Mapping[str, Any]) -> Path:
    payload = f"{task['class_name']}\n{task['input_path']}".encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()[:20]
    safe_stem = str(task["sample_stem"]).replace(os.sep, "_")
    return lock_dir / "samples" / f"{safe_stem}__{digest}.lock"


def is_fatal_cuda_exception(exc: BaseException) -> bool:
    text = ("%s\n%s" % (type(exc).__name__, str(exc))).lower()
    markers = (
        "illegal memory access",
        "device-side assert",
        "device side assert",
        "unspecified launch failure",
        "cublas_status_execution_failed",
        "cublas execution failed",
        "cuda error: an illegal memory access",
    )
    return any(marker in text for marker in markers)


def query_gpu_free_mib(physical_gpu: int) -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id=%d" % int(physical_gpu),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    line = result.stdout.strip().splitlines()[0].strip()
    return int(float(line))


def wait_for_gpu_memory(
    physical_gpu: int,
    required_mib: int,
    poll_seconds: int,
    label: str,
) -> None:
    while True:
        try:
            free_mib = query_gpu_free_mib(physical_gpu)
        except Exception as exc:
            print("[WAIT_GPU] gpu=%d nvidia-smi error=%s" % (physical_gpu, exc), flush=True)
            time.sleep(float(poll_seconds))
            continue
        if free_mib >= int(required_mib):
            print(
                "[GPU_READY] gpu=%d phase=%s free=%dMiB required=%dMiB"
                % (physical_gpu, label, free_mib, required_mib),
                flush=True,
            )
            return
        print(
            "[WAIT_GPU] gpu=%d phase=%s free=%dMiB required=%dMiB"
            % (physical_gpu, label, free_mib, required_mib),
            flush=True,
        )
        time.sleep(float(poll_seconds))


def parse_gpu_list(raw: str) -> List[int]:
    values = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError("Invalid --gpus: %s" % raw)
    return values


def parse_affinity(raw: str, gpu_count: int) -> List[Set[int]]:
    groups = [x.strip() for x in raw.split(";")]
    if len(groups) != gpu_count:
        raise ValueError(
            "--cpu_affinity must contain %d semicolon-separated groups, got %d"
            % (gpu_count, len(groups))
        )
    parsed: List[Set[int]] = []
    for group in groups:
        cpus: Set[int] = set()
        for token in [x.strip() for x in group.split(",") if x.strip()]:
            if "-" in token:
                left, right = token.split("-", 1)
                start, end = int(left), int(right)
                if end < start:
                    raise ValueError("Bad CPU range: %s" % token)
                cpus.update(range(start, end + 1))
            else:
                cpus.add(int(token))
        if not cpus:
            raise ValueError("Empty CPU affinity group")
        parsed.append(cpus)
    return parsed


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot import %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TeeStream:
    def __init__(self, primary, log_handle):
        self.primary = primary
        self.log_handle = log_handle

    def write(self, text):
        self.primary.write(text)
        self.primary.flush()
        self.log_handle.write(text)
        self.log_handle.flush()
        return len(text)

    def flush(self):
        self.primary.flush()
        self.log_handle.flush()

    def isatty(self):
        return False


def build_pipeline_args(pipeline_module, cfg: Mapping[str, Any]):
    argv = [
        "pipeline_dynamic_worker",
        "--plan_csv", str(cfg["plan_csv"]),
        "--summary_dir", str(cfg["pipeline_summary_dir"]),
        "--classes", "all",
        "--gpus", "0",
        "--candidate_module_path", str(cfg["candidate_module_path"]),
        "--geometry_module_path", str(cfg["geometry_module_path"]),
        "--candidate_checkpoint", str(cfg["candidate_checkpoint"]),
        "--gradpu_root", str(cfg["gradpu_root"]),
        "--gradpu_dataset", str(cfg["gradpu_dataset"]),
        "--normality_checkpoint", str(cfg["normality_checkpoint"]),
        "--feature_bank_directory", str(cfg["feature_bank_directory"]),
        "--threshold_json", str(cfg["threshold_json"]),
        "--distance_summary_csv", str(cfg["distance_summary_csv"]),
        "--seed", str(cfg["seed"]),
        "--candidate_scheduler", "dynamic",
        "--candidate_chunks_per_gpu", "1",
        "--candidate_prepare_backend", "reference",
        "--candidate_fps_block_size", str(cfg["candidate_fps_block_size"]),
        "--candidate_fps_batch_blocks", str(cfg["candidate_fps_batch_blocks"]),
        "--candidate_morton_bits", str(cfg["candidate_morton_bits"]),
        "--candidate_patch_batch_size", str(cfg["candidate_patch_batch_size"]),
        "--candidate_knn_jobs", str(cfg["candidate_knn_jobs"]),
        "--candidate_knn_query_chunk_size", str(cfg["candidate_knn_query_chunk_size"]),
        "--geometry_backend", str(cfg["geometry_backend"]),
        "--near_alpha", str(cfg["near_alpha"]),
        "--far_alpha", str(cfg["far_alpha"]),
        "--dedup_alpha", str(cfg["dedup_alpha"]),
        "--region_voxel_alpha", str(cfg["region_voxel_alpha"]),
        "--refill_near_alpha", str(cfg["refill_near_alpha"]),
        "--refill_far_alpha", str(cfg["refill_far_alpha"]),
        "--normality_device", "cuda:0",
        "--normality_knn_k", str(cfg["normality_knn_k"]),
        "--normality_patch_size", str(cfg["normality_patch_size"]),
        "--normality_query_chunk_size", str(cfg["normality_query_chunk_size"]),
        "--normality_batch_size", str(cfg["normality_batch_size"]),
        "--normality_knn_jobs", str(cfg["normality_knn_jobs"]),
        "--replacement_backend", str(cfg["replacement_backend"]),
        "--replacement_device", "cuda:0",
        "--replacement_anchor_chunk_size", str(cfg["replacement_anchor_chunk_size"]),
        "--min_rank_gap_improve", str(cfg["min_rank_gap_improve"]),
        "--max_swap_count_per_sample", str(cfg["max_swap_count_per_sample"]),
        "--safe_candidate_anchor_d_gap", str(cfg["safe_candidate_anchor_d_gap"]),
        "--max_candidate_anchor_d_gap", str(cfg["max_candidate_anchor_d_gap"]),
        "--strong_min_rank_gap_improve", str(cfg["strong_min_rank_gap_improve"]),
        "--strong_min_rank_gap_ratio", str(cfg["strong_min_rank_gap_ratio"]),
        "--max_candidate_rank_gap_ratio", str(cfg["max_candidate_rank_gap_ratio"]),
        "--verify_atol", str(cfg["verify_atol"]),
        "--no_pipeline",
        "--progress_mode", str(cfg["progress_mode"]),
        "--keep_round_cache",
        "--no_rebuild_global_pair_csv",
        "--runner_module_path", str(Path(__file__).resolve()),
    ]
    argv.append(
        "--normality_double_buffer"
        if bool(cfg["normality_double_buffer"])
        else "--no_normality_double_buffer"
    )
    old_argv = list(sys.argv)
    try:
        sys.argv = argv
        args = pipeline_module.parse_args()
    finally:
        sys.argv = old_argv
    pipeline_module.validate_args(args)
    return args


def is_oom_exception(exc: BaseException) -> bool:
    text = ("%s\n%s" % (type(exc).__name__, str(exc))).lower()
    return "out of memory" in text or "cuda error: out of memory" in text


def task_retry_profile(task: Mapping[str, Any], cfg: Mapping[str, Any]) -> Dict[str, int]:
    """Return the OOM tier for the currently claimed task.

    attempts is incremented at claim time.  Smaller block/patch/query sizes reduce
    peak memory; the algorithmic target counts and K values remain unchanged.
    """
    retry_index = max(0, int(task["attempts"]) - 1)
    factor = 2 ** min(retry_index, 2)
    return {
        # Block size changes the spatial partition and therefore the selected
        # points.  Keep it fixed across retries.  Reducing only the number of
        # equal-shape blocks processed in one CUDA call lowers peak memory
        # without changing the deterministic block-FPS result.
        "candidate_fps_block_size": int(cfg["candidate_fps_block_size"]),
        "candidate_fps_batch_blocks": max(1, int(cfg["candidate_fps_batch_blocks"]) // factor),
        "candidate_patch_batch_size": max(64, int(cfg["candidate_patch_batch_size"]) // factor),
        "normality_query_chunk_size": max(512, int(cfg["normality_query_chunk_size"]) // factor),
        "normality_batch_size": max(64, int(cfg["normality_batch_size"]) // factor),
        "replacement_anchor_chunk_size": max(32768, int(cfg["replacement_anchor_chunk_size"]) // factor),
    }


def ensure_exact_stage_or_finalize(
    pipeline_module,
    state: Dict[str, Any],
    row: Mapping[str, Any],
    args,
    stage_round: int,
) -> Tuple[str, Optional[str]]:
    """Return (action, final_output_path).

    action is one of: cached, finalized, process.
    """
    resume = int(state["resume_from_round"])
    planned = int(state["planned_rounds"])

    if resume >= int(stage_round):
        # The requested cache already exists.  If this is the final planned round,
        # commit final outputs in case the previous process died after cache save.
        if int(stage_round) == planned:
            pipeline_module.finalize_upsample_task(state=state, args=args)
            return "finalized", str(state["paths"]["pcd"])
        return "cached", None

    if int(state["next_round_id"]) != int(stage_round):
        raise RuntimeError(
            "Previous-round cache missing: requested stage=%d, resume_from_round=%d, "
            "next_round_id=%d" % (
                int(stage_round),
                resume,
                int(state["next_round_id"]),
            )
        )
    return "process", None


def worker_main(
    physical_gpu: int,
    cpu_set: Sequence[int],
    cfg: Dict[str, Any],
) -> None:
    # These must be set before importing torch or the generation pipeline module.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(physical_gpu))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"

    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(int(x) for x in cpu_set))

    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / ("gpu%d_worker.log" % int(physical_gpu))

    lock_dir = Path(cfg["lock_dir"])
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ("real3dad_gpu%d.lock" % int(physical_gpu))
    lock_handle = lock_path.open("a+")

    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        tee_out = TeeStream(sys.__stdout__, log_handle)
        tee_err = TeeStream(sys.__stderr__, log_handle)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            print(
                "[WORKER_BOOT] physical_gpu=%d pid=%d cpus=%s"
                % (physical_gpu, os.getpid(), sorted(cpu_set)),
                flush=True,
            )
            print("[GPU_LOCK_WAIT] %s" % lock_path, flush=True)
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            print("[GPU_LOCK_ACQUIRED] %s" % lock_path, flush=True)

            wait_for_gpu_memory(
                physical_gpu=physical_gpu,
                required_mib=int(cfg["min_free_before_load_mib"]),
                poll_seconds=int(cfg["poll_seconds"]),
                label="before_model_load",
            )

            pipeline_path = Path(cfg["pipeline_path"])
            pipeline_module = import_module(
                pipeline_path,
                "pipeline_dynamic_gpu%d_pid%d" % (physical_gpu, os.getpid()),
            )
            args = build_pipeline_args(pipeline_module, cfg)
            pipeline_module.set_seed(int(args.seed))
            pipeline_module.validate_torch_device(args.replacement_device, require_cuda=True)

            plan_path = Path(cfg["plan_csv"])
            summary_dir = Path(cfg["pipeline_summary_dir"])
            summary_dir.mkdir(parents=True, exist_ok=True)
            gradpu_root = Path(args.gradpu_root).expanduser().resolve()
            candidate_module_path = Path(args.candidate_module_path).expanduser().resolve()
            geometry_module_path = Path(args.geometry_module_path).expanduser().resolve()
            candidate_checkpoint = Path(args.candidate_checkpoint).expanduser().resolve()

            normality_resource_info = pipeline_module.validate_normality_resources(
                b2_ckpt=Path(args.normality_checkpoint).expanduser().resolve(),
                bank_dir=Path(args.feature_bank_directory).expanduser().resolve(),
                threshold_json=Path(args.threshold_json).expanduser().resolve(),
                distance_summary_csv=Path(args.distance_summary_csv).expanduser().resolve(),
                expected_classes=cfg["dataset_classes"],
            )
            global_fingerprint, build_contract = pipeline_module.build_global_fingerprint(
                args=args,
                plan_csv=plan_path,
                candidate_module_path=candidate_module_path,
                geometry_module_path=geometry_module_path,
                candidate_checkpoint=candidate_checkpoint,
                normality_resource_info=normality_resource_info,
            )

            worker_cfg_path = log_dir / ("gpu%d_worker_config.json" % physical_gpu)
            worker_cfg_path.write_text(
                json.dumps(
                    {
                        "physical_gpu": physical_gpu,
                        "visible_cuda_device": 0,
                        "pid": os.getpid(),
                        "cpu_affinity": sorted(cpu_set),
                        "global_fingerprint": global_fingerprint,
                        "build_contract": build_contract,
                        "runner_config": cfg,
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )

            print("[RESOURCE_LOAD] importing formal Candidate Generator direct runtime and score-guided replacement modules", flush=True)
            candidate_module = pipeline_module.import_expected_module(candidate_module_path)
            geometry_module = pipeline_module.import_expected_module(geometry_module_path)
            normality_scorer = pipeline_module.build_chunked_normality_scorer(geometry_module, args)
            worker_pool = candidate_module.create_gpufirst_runtime(
                gradpu_root=gradpu_root,
                ckpt_path=candidate_checkpoint,
                dataset_name=args.gradpu_dataset,
                device="cuda:0",
                fps_block_size=int(args.candidate_fps_block_size),
                fps_batch_blocks=int(args.candidate_fps_batch_blocks),
                patch_batch_size=int(args.candidate_patch_batch_size),
                knn_jobs=int(args.candidate_knn_jobs),
                knn_query_chunk_size=int(args.candidate_knn_query_chunk_size),
                morton_bits=int(args.candidate_morton_bits),
            )
            fps_select = worker_pool.fps_select_numpy
            print(
                "[WORKER_READY] physical_gpu=%d pid=%d fingerprint=%s"
                % (physical_gpu, os.getpid(), global_fingerprint),
                flush=True,
            )

            try:
                while True:
                    state_counts = queue_state(Path(cfg["scheduler_db"]))
                    if state_counts["pending"] == 0 and state_counts["running"] == 0:
                        print("[QUEUE_EMPTY] gpu=%d %s" % (physical_gpu, state_counts), flush=True)
                        break
                    if state_counts["pending"] == 0:
                        print("[QUEUE_WAIT] gpu=%d %s" % (physical_gpu, state_counts), flush=True)
                        time.sleep(float(cfg["poll_seconds"]))
                        continue

                    # Only wait for memory when work is actually pending.  This avoids
                    # a worker hanging forever below the threshold after the queue has
                    # already completed.
                    wait_for_gpu_memory(
                        physical_gpu=physical_gpu,
                        required_mib=int(cfg["min_free_before_task_mib"]),
                        poll_seconds=int(cfg["poll_seconds"]),
                        label="before_task",
                    )
                    task = acquire_task(
                        db=Path(cfg["scheduler_db"]),
                        gpu_id=physical_gpu,
                        worker_pid=os.getpid(),
                    )
                    if task is None:
                        # Another GPU may have claimed the last pending task while this
                        # worker was checking memory.
                        time.sleep(1.0)
                        continue

                    task_id = int(task["id"])
                    raw_row = json.loads(str(task["row_json"]))
                    if str(raw_row.get("dataset_id", "")) != str(cfg["dataset_id"]):
                        error = "Task dataset mismatch: task=%r scheduler=%r" % (
                            raw_row.get("dataset_id"), cfg["dataset_id"]
                        )
                        requeue_or_fail(
                            Path(cfg["scheduler_db"]), task, physical_gpu, os.getpid(), 0.0, error
                        )
                        print("[TASK_ERROR] %s" % error, flush=True)
                        continue
                    row = pipeline_module.validate_plan_row(raw_row)

                    task_started = time.perf_counter()
                    # Start heartbeat immediately after the claim, before waiting on
                    # the sample lock.  A duplicate stale-recovery claimant therefore
                    # cannot itself become stale while blocked on the live owner.
                    heartbeat_stop = threading.Event()
                    heartbeat = threading.Thread(
                        target=heartbeat_loop,
                        args=(
                            Path(cfg["scheduler_db"]),
                            task_id,
                            physical_gpu,
                            os.getpid(),
                            str(task["claim_token"]),
                            heartbeat_stop,
                            int(cfg["heartbeat_seconds"]),
                        ),
                        daemon=True,
                    )
                    heartbeat.start()
                    per_sample_lock_path = sample_lock_path(Path(cfg["lock_dir"]), task)
                    per_sample_lock_path.parent.mkdir(parents=True, exist_ok=True)
                    per_sample_lock_handle = per_sample_lock_path.open("a+")
                    print(f"[SAMPLE_LOCK_WAIT] {per_sample_lock_path}", flush=True)
                    fcntl.flock(per_sample_lock_handle.fileno(), fcntl.LOCK_EX)
                    print(f"[SAMPLE_LOCK_ACQUIRED] {per_sample_lock_path}", flush=True)
                    if not claim_is_current(Path(cfg["scheduler_db"]), task, physical_gpu, os.getpid()):
                        heartbeat_stop.set()
                        heartbeat.join(timeout=5.0)
                        fcntl.flock(per_sample_lock_handle.fileno(), fcntl.LOCK_UN)
                        per_sample_lock_handle.close()
                        print(f"[STALE_CLAIM_SKIP] task={task_id}", flush=True)
                        continue

                    retry = task_retry_profile(task, cfg)
                    args.candidate_fps_block_size = int(retry["candidate_fps_block_size"])
                    args.candidate_patch_batch_size = int(retry["candidate_patch_batch_size"])
                    args.normality_query_chunk_size = int(retry["normality_query_chunk_size"])
                    args.normality_batch_size = int(retry["normality_batch_size"])
                    args.replacement_anchor_chunk_size = int(retry["replacement_anchor_chunk_size"])
                    worker_pool.fps_block_size = int(retry["candidate_fps_block_size"])
                    worker_pool.fps_batch_blocks = int(retry["candidate_fps_batch_blocks"])
                    worker_pool.patch_batch_size = int(retry["candidate_patch_batch_size"])
                    normality_scorer.query_chunk_size = int(retry["normality_query_chunk_size"])
                    normality_scorer.batch_size = int(retry["normality_batch_size"])

                    print(
                        "[TASK_START] id=%d gpu=%d attempt=%d/%d cost=%d "
                        "%s/%s stage=%d g25_block=%d g25_block_batch=%d "
                        "g25_patch=%d normality=%d/%d geometry_module=%d"
                        % (
                            task_id,
                            physical_gpu,
                            int(task["attempts"]),
                            int(task["max_retries"]),
                            int(task["estimated_cost"]),
                            task["class_name"],
                            task["sample_name"],
                            int(cfg["stage_round"]),
                            int(retry["candidate_fps_block_size"]),
                            int(retry["candidate_fps_batch_blocks"]),
                            int(retry["candidate_patch_batch_size"]),
                            int(retry["normality_query_chunk_size"]),
                            int(retry["normality_batch_size"]),
                            int(retry["replacement_anchor_chunk_size"]),
                        ),
                        flush=True,
                    )
                    db_event(
                        Path(cfg["scheduler_db"]),
                        "task_start",
                        "%s/%s attempt=%d" % (
                            task["class_name"], task["sample_name"], int(task["attempts"])
                        ),
                        task_id=task_id,
                        gpu_id=physical_gpu,
                    )

                    try:
                        # Force is intentionally stage-1-only.  It is performed once on
                        # the first attempt, before initialize_upsample_task, so retries
                        # can reuse a cache saved immediately before a process crash.
                        if (
                            bool(cfg["force_stage"])
                            and int(cfg["stage_round"]) == 1
                            and int(task["attempts"]) == 1
                        ):
                            paths = pipeline_module.output_paths_from_row(row)
                            pipeline_module.remove_sample_outputs(paths)
                            pipeline_module.remove_sample_cache(pipeline_module.sample_cache_dir(summary_dir, row))
                            pipeline_module.remove_sample_logs(pipeline_module.sample_log_dir(summary_dir, row))

                        assert_claim_current(Path(cfg["scheduler_db"]), task, physical_gpu, os.getpid())
                        initialized = pipeline_module.initialize_upsample_task(
                            row=row,
                            args=args,
                            summary_dir=summary_dir,
                            global_fingerprint=global_fingerprint,
                        )
                        if "record" in initialized:
                            record = initialized["record"]
                            runtime = time.perf_counter() - task_started
                            finish_task(
                                Path(cfg["scheduler_db"]), task_id, physical_gpu, os.getpid(),
                                str(task["claim_token"]), "done", runtime,
                                cache_path=str(pipeline_module.sample_cache_dir(summary_dir, row)),
                                final_output_path=str(row["output_pcd_absolute_path"]),
                            )
                            print(
                                "[TASK_DONE] id=%d status=%s runtime=%.2fs"
                                % (task_id, record.get("status"), runtime),
                                flush=True,
                            )
                            continue

                        state = initialized["state"]
                        state["claim_guard"] = lambda: assert_claim_current(
                            Path(cfg["scheduler_db"]), task, physical_gpu, os.getpid()
                        )
                        action, final_path = ensure_exact_stage_or_finalize(
                            pipeline_module=pipeline_module,
                            state=state,
                            row=row,
                            args=args,
                            stage_round=int(cfg["stage_round"]),
                        )

                        if action == "process":
                            prepared = pipeline_module.produce_candidate_round(
                                state=state,
                                args=args,
                                candidate_module=candidate_module,
                                geometry_module=geometry_module,
                                worker_pool=worker_pool,
                                fps_select=fps_select,
                                prefetched=False,
                            )
                            if int(prepared["round_id"]) != int(cfg["stage_round"]):
                                raise RuntimeError(
                                    "Prepared wrong round: got=%s expected=%s"
                                    % (prepared["round_id"], cfg["stage_round"])
                                )
                            assert_claim_current(Path(cfg["scheduler_db"]), task, physical_gpu, os.getpid())
                            pipeline_module.consume_prepared_round(
                                state=state,
                                prepared=prepared,
                                args=args,
                                candidate_module=candidate_module,
                                geometry_module=geometry_module,
                                normality_scorer=normality_scorer,
                            )

                            # Strictly re-open and validate the just-written cache.
                            pipeline_module.validate_round_cache(
                                row=row,
                                round_id=int(cfg["stage_round"]),
                                cache_dir=pipeline_module.sample_cache_dir(summary_dir, row),
                                original_points=state["original_points"],
                                global_fingerprint=global_fingerprint,
                                input_signature=state["input_signature"],
                                atol=float(args.verify_atol),
                            )

                            if int(cfg["stage_round"]) == int(state["planned_rounds"]):
                                assert_claim_current(Path(cfg["scheduler_db"]), task, physical_gpu, os.getpid())
                                pipeline_module.finalize_upsample_task(state=state, args=args)
                                final_path = str(state["paths"]["pcd"])
                                action = "processed_and_finalized"
                            else:
                                action = "processed_and_cached"

                        runtime = time.perf_counter() - task_started
                        cache_path = str(pipeline_module.sample_cache_dir(summary_dir, row))
                        finish_task(
                            Path(cfg["scheduler_db"]),
                            task_id,
                            physical_gpu,
                            os.getpid(),
                            str(task["claim_token"]),
                            "done",
                            runtime,
                            cache_path=cache_path,
                            final_output_path=final_path,
                        )
                        db_event(
                            Path(cfg["scheduler_db"]),
                            "task_done",
                            "%s/%s action=%s runtime=%.2f"
                            % (task["class_name"], task["sample_name"], action, runtime),
                            task_id=task_id,
                            gpu_id=physical_gpu,
                        )
                        print(
                            "[TASK_DONE] id=%d gpu=%d %s/%s action=%s runtime=%.2fs"
                            % (
                                task_id,
                                physical_gpu,
                                task["class_name"],
                                task["sample_name"],
                                action,
                                runtime,
                            ),
                            flush=True,
                        )
                    except BaseException as exc:
                        runtime = time.perf_counter() - task_started
                        error_text = "%s: %s\n%s" % (
                            type(exc).__name__,
                            str(exc),
                            traceback.format_exc(),
                        )
                        next_status = requeue_or_fail(
                            Path(cfg["scheduler_db"]),
                            task,
                            physical_gpu,
                            os.getpid(),
                            runtime,
                            error_text,
                        )
                        oom = is_oom_exception(exc)
                        fatal_cuda = is_fatal_cuda_exception(exc)
                        db_event(
                            Path(cfg["scheduler_db"]),
                            "task_oom" if oom else ("task_fatal_cuda" if fatal_cuda else "task_error"),
                            "%s/%s next_status=%s error=%s"
                            % (task["class_name"], task["sample_name"], next_status, exc),
                            task_id=task_id,
                            gpu_id=physical_gpu,
                        )
                        print(
                            "[TASK_%s] id=%d gpu=%d next_status=%s error=%s"
                            % ("OOM" if oom else ("FATAL_CUDA" if fatal_cuda else "ERROR"), task_id, physical_gpu, next_status, exc),
                            flush=True,
                        )
                        if oom or fatal_cuda:
                            # The supervisor restarts this GPU worker, rebuilding all CUDA
                            # resources in a clean process.  The task is retried with a
                            # smaller query chunk and batch according to attempts.
                            heartbeat_stop.set()
                            heartbeat.join(timeout=5.0)
                            try:
                                candidate_module.stop_gpufirst_runtime(worker_pool)
                            except Exception:
                                pass
                            os._exit(OOM_EXIT_CODE if oom else FATAL_CUDA_EXIT_CODE)
                    finally:
                        heartbeat_stop.set()
                        heartbeat.join(timeout=5.0)
                        try:
                            fcntl.flock(per_sample_lock_handle.fileno(), fcntl.LOCK_UN)
                            per_sample_lock_handle.close()
                        except Exception:
                            pass
                        try:
                            pipeline_module.cleanup_consumer_memory(args)
                        except Exception:
                            pass
            finally:
                try:
                    candidate_module.stop_gpufirst_runtime(worker_pool)
                except Exception:
                    pass
                try:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
                print("[WORKER_EXIT] physical_gpu=%d pid=%d" % (physical_gpu, os.getpid()), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run PC2-AD resolution alignment")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--scheduler_db", type=Path, default=None)
    p.add_argument("--plan_csv", type=Path, default=None)
    p.add_argument("--stage_round", type=int, choices=[1], default=1)
    p.add_argument("--pipeline_summary_dir", type=Path, default=None)
    p.add_argument("--log_dir", type=Path, default=None)
    p.add_argument("--gpus", default="0,1,2,3,4")
    p.add_argument(
        "--cpu_affinity",
        default="0-5,48-53;6-11,54-59;12-17,60-65;18-23,66-71;24-29,72-77",
    )
    p.add_argument("--lock_dir", type=Path, default=None)
    p.add_argument("--min_free_before_load_mib", type=int, default=20000)
    p.add_argument("--min_free_before_task_mib", type=int, default=18000)
    p.add_argument("--poll_seconds", type=int, default=15)
    p.add_argument("--heartbeat_seconds", type=int, default=30)
    p.add_argument("--stale_minutes", type=int, default=20)
    p.add_argument("--restart_delay_seconds", type=int, default=20)
    p.add_argument("--force_stage", action="store_true")

    p.add_argument(
        "--pipeline_path",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--candidate_module_path",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--geometry_module_path",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--candidate_checkpoint",
        type=Path,
        default=None,
    )
    p.add_argument("--candidate_fps_block_size", type=int, default=4096)
    p.add_argument("--candidate_fps_batch_blocks", type=int, default=16)
    p.add_argument("--candidate_morton_bits", type=int, default=10)
    p.add_argument("--candidate_patch_batch_size", type=int, default=512)
    p.add_argument("--candidate_knn_jobs", type=int, default=6)
    p.add_argument("--candidate_knn_query_chunk_size", type=int, default=1024)
    p.add_argument("--geometry_backend", choices=["reference", "stateful"], default="stateful")
    p.add_argument("--normality_knn_jobs", type=int, default=6)
    p.add_argument("--normality_query_chunk_size", type=int, default=4096)
    p.add_argument("--normality_batch_size", type=int, default=512)
    p.add_argument("--replacement_anchor_chunk_size", type=int, default=131072)
    p.add_argument("--progress_mode", choices=["plain", "off"], default="plain")
    return p.parse_args()


def apply_generation_config(args: argparse.Namespace) -> argparse.Namespace:
    loaded = load_generation_config(args.config)

    # Explicit command-line values take precedence over dataset/runtime config.
    option_to_attribute = {
        "--scheduler_db": "scheduler_db",
        "--plan_csv": "plan_csv",
        "--stage_round": "stage_round",
        "--pipeline_summary_dir": "pipeline_summary_dir",
        "--log_dir": "log_dir",
        "--gpus": "gpus",
        "--cpu_affinity": "cpu_affinity",
        "--lock_dir": "lock_dir",
        "--min_free_before_load_mib": "min_free_before_load_mib",
        "--min_free_before_task_mib": "min_free_before_task_mib",
        "--poll_seconds": "poll_seconds",
        "--heartbeat_seconds": "heartbeat_seconds",
        "--stale_minutes": "stale_minutes",
        "--restart_delay_seconds": "restart_delay_seconds",
        "--pipeline_path": "pipeline_path",
        "--candidate_module_path": "candidate_module_path",
        "--geometry_module_path": "geometry_module_path",
        "--candidate_checkpoint": "candidate_checkpoint",
        "--candidate_fps_block_size": "candidate_fps_block_size",
        "--candidate_fps_batch_blocks": "candidate_fps_batch_blocks",
        "--candidate_morton_bits": "candidate_morton_bits",
        "--candidate_patch_batch_size": "candidate_patch_batch_size",
        "--candidate_knn_jobs": "candidate_knn_jobs",
        "--candidate_knn_query_chunk_size": "candidate_knn_query_chunk_size",
        "--geometry_backend": "geometry_backend",
        "--normality_knn_jobs": "normality_knn_jobs",
        "--normality_query_chunk_size": "normality_query_chunk_size",
        "--normality_batch_size": "normality_batch_size",
        "--replacement_anchor_chunk_size": "replacement_anchor_chunk_size",
        "--progress_mode": "progress_mode",
    }

    argv = sys.argv[1:]
    cli_overrides = {}

    for option, attribute in option_to_attribute.items():
        supplied = any(
            value == option or value.startswith(option + "=")
            for value in argv
        )
        if supplied:
            cli_overrides[attribute] = getattr(args, attribute)

    args.expected_dataset_id = loaded["dataset_id"]
    args.config = loaded["config_path"]
    args.plan_csv = loaded["plan_csv"]
    args.scheduler_db = (
        args.scheduler_db
        if args.scheduler_db is not None
        else loaded["workspace"]["queue_db"]
    )
    args.pipeline_summary_dir = loaded["workspace"]["summary_root"]
    args.log_dir = loaded["workspace"]["log_root"]
    args.lock_dir = loaded["workspace"]["root"] / "locks"

    args.pipeline_path = loaded["modules"]["pipeline"]
    args.candidate_module_path = loaded["modules"]["candidate_generator"]
    args.geometry_module_path = loaded["modules"]["geometry_normality"]

    args.candidate_checkpoint = loaded["resources"]["candidate_checkpoint"]
    args.normality_checkpoint = loaded["resources"]["normality_checkpoint"]
    args.feature_bank_directory = loaded["resources"]["feature_bank_directory"]
    args.threshold_json = loaded["resources"]["thresholds"]
    args.distance_summary_csv = loaded["resources"]["distance_summary"]

    args.gradpu_root = (
        Path(__file__).resolve().parents[1] / "vendor" / "gradpu"
    )

    args.stage_round = 1
    args.seed = int(loaded["seed"])
    args.gpus = loaded["gpus_csv"]
    args.cpu_affinity = loaded["cpu_affinity_csv"]

    candidate = loaded["candidate_generation"]
    args.gradpu_dataset = str(candidate["gradpu_dataset"])
    args.candidate_fps_block_size = int(candidate["fps_block_size"])
    args.candidate_fps_batch_blocks = int(candidate["fps_batch_blocks"])
    args.candidate_morton_bits = int(candidate["morton_bits"])
    args.candidate_patch_batch_size = int(candidate["patch_batch_size"])
    args.candidate_knn_jobs = int(candidate["knn_jobs"])
    args.candidate_knn_query_chunk_size = int(
        candidate["knn_query_chunk_size"]
    )

    geometry = loaded["geometry"]
    args.geometry_backend = str(geometry["backend"])
    args.near_alpha = float(geometry["near_alpha"])
    args.far_alpha = float(geometry["far_alpha"])
    args.dedup_alpha = float(geometry["dedup_alpha"])
    args.region_voxel_alpha = float(geometry["region_voxel_alpha"])
    args.refill_near_alpha = float(geometry["refill_near_alpha"])
    args.refill_far_alpha = float(geometry["refill_far_alpha"])

    normality = loaded["normality"]
    args.normality_knn_jobs = int(normality["knn_jobs"])
    args.normality_query_chunk_size = int(normality["query_chunk_size"])
    args.normality_batch_size = int(normality["batch_size"])
    args.normality_double_buffer = bool(normality["double_buffer"])
    args.normality_knn_k = int(normality["knn_k"])
    args.normality_patch_size = int(normality["patch_size"])

    replacement = loaded["replacement"]
    args.replacement_backend = str(replacement["backend"])
    args.replacement_anchor_chunk_size = int(
        replacement["anchor_chunk_size"]
    )
    args.min_rank_gap_improve = int(
        replacement["min_rank_gap_improve"]
    )
    args.max_swap_count_per_sample = int(
        replacement["max_swap_count_per_sample"]
    )
    args.safe_candidate_anchor_d_gap = float(
        replacement["safe_candidate_anchor_d_gap"]
    )
    args.max_candidate_anchor_d_gap = float(
        replacement["max_candidate_anchor_d_gap"]
    )
    args.strong_min_rank_gap_improve = int(
        replacement["strong_min_rank_gap_improve"]
    )
    args.strong_min_rank_gap_ratio = float(
        replacement["strong_min_rank_gap_ratio"]
    )
    args.max_candidate_rank_gap_ratio = float(
        replacement["max_candidate_rank_gap_ratio"]
    )

    args.verify_atol = float(loaded["verification"]["atol"])
    args.progress_mode = str(loaded["progress_mode"])

    scheduler = loaded["scheduler"]
    args.min_free_before_load_mib = int(
        scheduler["min_free_before_load_mib"]
    )
    args.min_free_before_task_mib = int(
        scheduler["min_free_before_task_mib"]
    )
    args.poll_seconds = int(scheduler["poll_seconds"])
    args.heartbeat_seconds = int(scheduler["heartbeat_seconds"])
    args.stale_minutes = int(scheduler["stale_minutes"])
    args.restart_delay_seconds = int(
        scheduler["restart_delay_seconds"]
    )

    for attribute, value in cli_overrides.items():
        setattr(args, attribute, value)

    return args


def validate_config(args: argparse.Namespace) -> Tuple[List[int], List[Set[int]]]:
    if not args.scheduler_db.is_file():
        raise FileNotFoundError("Scheduler DB not found: %s" % args.scheduler_db)
    for path, label in (
        (args.plan_csv, "plan_csv"),
        (args.pipeline_path, "pipeline_path"),
        (args.candidate_module_path, "candidate_module_path"),
        (args.geometry_module_path, "geometry_module_path"),
        (args.candidate_checkpoint, "candidate_checkpoint"),
    ):
        if not path.is_file():
            raise FileNotFoundError("%s not found: %s" % (label, path))
    if args.force_stage and int(args.stage_round) != 1:
        raise ValueError("--force_stage is only allowed for --stage_round 1")
    gpus = parse_gpu_list(args.gpus)
    affinity = parse_affinity(args.cpu_affinity, len(gpus))
    if any(value < 1 for value in (
        int(args.candidate_fps_batch_blocks), int(args.candidate_patch_batch_size),
        int(args.candidate_knn_jobs), int(args.candidate_knn_query_chunk_size),
        int(args.normality_knn_jobs), int(args.normality_query_chunk_size),
        int(args.normality_batch_size), int(args.replacement_anchor_chunk_size),
    )):
        raise ValueError("All formal batch/chunk/job parameters must be >= 1")
    if str(args.geometry_backend) not in {"reference", "stateful"}:
        raise ValueError("--geometry_backend must be reference or stateful")
    if int(args.candidate_fps_block_size) < 2:
        raise ValueError("--candidate_fps_block_size must be >= 2")
    if not 1 <= int(args.candidate_morton_bits) <= 20:
        raise ValueError("--candidate_morton_bits must be in [1,20]")

    conn = connect_db(args.scheduler_db)
    try:
        meta = dict(conn.execute("SELECT key,value FROM metadata").fetchall())
        class_rows = conn.execute(
            "SELECT class_name,MIN(id) FROM tasks "
            "GROUP BY class_name ORDER BY MIN(id)"
        ).fetchall()
    finally:
        conn.close()
    db_stage = int(meta.get("stage_round", -1))
    if db_stage != int(args.stage_round):
        raise ValueError(
            "Queue stage mismatch: database=%d command=%d" % (db_stage, args.stage_round)
        )
    dataset_id = str(meta.get("dataset_id", "")).strip()
    if not dataset_id:
        raise ValueError("Queue metadata lacks dataset_id")
    if dataset_id != str(args.expected_dataset_id):
        raise ValueError(
            "Queue dataset mismatch: database=%s config=%s"
            % (dataset_id, args.expected_dataset_id)
        )
    db_plan_text = str(meta.get("plan_csv", "")).strip()
    if not db_plan_text:
        raise ValueError("Queue metadata lacks plan_csv")
    db_plan = Path(db_plan_text).expanduser().resolve()
    if db_plan != args.plan_csv:
        raise ValueError(
            "Queue plan mismatch: database=%s command=%s" % (db_plan, args.plan_csv)
        )
    args.dataset_id = dataset_id
    args.dataset_classes = [str(row[0]) for row in class_rows]
    if not args.dataset_classes:
        raise ValueError("Queue contains no dataset classes")
    return gpus, affinity


def parent_main() -> int:
    args = apply_generation_config(parse_args())
    args.scheduler_db = args.scheduler_db.expanduser().resolve()
    args.plan_csv = args.plan_csv.expanduser().resolve()
    args.pipeline_summary_dir = args.pipeline_summary_dir.expanduser().resolve()
    args.log_dir = args.log_dir.expanduser().resolve()
    args.lock_dir = args.lock_dir.expanduser().resolve()
    args.pipeline_path = args.pipeline_path.expanduser().resolve()
    args.candidate_module_path = args.candidate_module_path.expanduser().resolve()
    args.geometry_module_path = args.geometry_module_path.expanduser().resolve()
    args.candidate_checkpoint = args.candidate_checkpoint.expanduser().resolve()

    gpus, affinity = validate_config(args)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.pipeline_summary_dir.mkdir(parents=True, exist_ok=True)
    args.lock_dir.mkdir(parents=True, exist_ok=True)

    recovered = recover_stale_tasks(args.scheduler_db, int(args.stale_minutes))
    if recovered:
        print("[RECOVER] stale tasks returned to pending: %d" % recovered, flush=True)

    cfg = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}

    print("===== DYNAMIC STAGE SCHEDULER =====", flush=True)
    print("config             = %s" % args.config, flush=True)
    print("scheduler_db       = %s" % args.scheduler_db, flush=True)
    print("plan_csv           = %s" % args.plan_csv, flush=True)
    print("dataset_id         = %s" % args.dataset_id, flush=True)
    print("stage_round        = %d" % args.stage_round, flush=True)
    print("geometry_backend   = %s" % args.geometry_backend, flush=True)
    print("pipeline_summary_dir = %s" % args.pipeline_summary_dir, flush=True)
    print("gpus               = %s" % gpus, flush=True)
    for gpu, cpus in zip(gpus, affinity):
        print("  gpu%d -> cpus %s" % (gpu, sorted(cpus)), flush=True)
    print("initial_queue       = %s" % queue_state(args.scheduler_db), flush=True)

    ctx = mp.get_context("spawn")
    workers: Dict[int, mp.Process] = {}
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True
        print("[SIGNAL] parent received %s; terminating workers" % signum, flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def launch(gpu: int, cpus: Set[int]) -> mp.Process:
        p = ctx.Process(
            target=worker_main,
            args=(gpu, sorted(cpus), cfg),
            name="pc2ad-gpu%d" % gpu,
        )
        p.daemon = False
        p.start()
        print("[WORKER_LAUNCHED] gpu=%d pid=%d" % (gpu, p.pid), flush=True)
        db_event(args.scheduler_db, "worker_launch", "pid=%d" % p.pid, gpu_id=gpu)
        return p

    for gpu, cpus in zip(gpus, affinity):
        workers[gpu] = launch(gpu, cpus)

    try:
        while workers and not stopping:
            time.sleep(5.0)
            counts = queue_state(args.scheduler_db)
            for gpu in list(workers.keys()):
                proc = workers[gpu]
                if proc.is_alive():
                    continue
                proc.join(timeout=1.0)
                exitcode = int(proc.exitcode or 0)
                recovered_count = recover_worker_tasks(
                    args.scheduler_db,
                    gpu_id=gpu,
                    worker_pid=int(proc.pid or -1),
                    reason="exitcode=%d" % exitcode,
                )
                print(
                    "[WORKER_STOPPED] gpu=%d pid=%s exitcode=%d recovered_tasks=%d"
                    % (gpu, proc.pid, exitcode, recovered_count),
                    flush=True,
                )
                db_event(
                    args.scheduler_db,
                    "worker_exit",
                    "pid=%s exitcode=%d recovered_tasks=%d" % (
                        proc.pid, exitcode, recovered_count
                    ),
                    gpu_id=gpu,
                )

                counts = queue_state(args.scheduler_db)
                if counts["pending"] > 0 or counts["running"] > 0:
                    if exitcode == LOCK_EXIT_CODE:
                        print("[LOCK_BUSY] gpu=%d will not be restarted by this scheduler" % gpu)
                        del workers[gpu]
                    else:
                        time.sleep(float(args.restart_delay_seconds))
                        workers[gpu] = launch(gpu, affinity[gpus.index(gpu)])
                else:
                    del workers[gpu]

            if counts["pending"] == 0 and counts["running"] == 0:
                # Workers will observe the empty queue and exit.  Do not launch more.
                pass
    finally:
        if stopping:
            for proc in workers.values():
                if proc.is_alive():
                    proc.terminate()
            for proc in workers.values():
                proc.join(timeout=20.0)
                if proc.is_alive():
                    proc.kill()
            # Running rows are safely recoverable on the next launch.

    final_counts = queue_state(args.scheduler_db)
    print("[FINAL_QUEUE] %s" % final_counts, flush=True)
    if stopping:
        return 130
    if final_counts["failed"] > 0:
        return 2
    return 0 if final_counts["pending"] == 0 and final_counts["running"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(parent_main())
