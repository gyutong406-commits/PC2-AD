#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect a Real3D-AD dynamic-stage SQLite queue and optionally verify caches."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


def connect_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=60000")
    return conn


def parse_int_list(value: Any) -> List[int]:
    parsed = ast.literal_eval(str(value))
    return [int(x) for x in parsed]


def sample_key(row: Mapping[str, Any]) -> str:
    digest = hashlib.sha1(str(row["input_path"]).encode("utf-8")).hexdigest()[:12]
    stem = str(row["sample_stem"]).replace("/", "_")
    return "%s__%s" % (stem, digest)


def cache_paths(summary_dir: Path, row: Mapping[str, Any], stage_round: int) -> Dict[str, Path]:
    base = summary_dir / "round_cache" / str(row["class_name"]) / sample_key(row)
    prefix = "round_%02d" % int(stage_round)
    return {
        "base": base,
        "points": base / (prefix + "_points.npy"),
        "mask": base / (prefix + "_mask.npy"),
        "round": base / (prefix + "_round_ids.npy"),
        "source": base / (prefix + "_source_index.npy"),
        "state": base / (prefix + "_state.json"),
    }


def verify_cache(
    row: Mapping[str, Any],
    summary_dir: Path,
    stage_round: int,
) -> Tuple[bool, str, str]:
    paths = cache_paths(summary_dir, row, stage_round)
    missing = [name for name in ("points", "mask", "round", "source", "state") if not paths[name].is_file()]
    if missing:
        return False, "missing:%s" % ",".join(missing), str(paths["base"])
    try:
        points = np.load(paths["points"], mmap_mode="r", allow_pickle=False)
        mask = np.load(paths["mask"], mmap_mode="r", allow_pickle=False)
        round_ids = np.load(paths["round"], mmap_mode="r", allow_pickle=False)
        source = np.load(paths["source"], mmap_mode="r", allow_pickle=False)
        state = json.loads(paths["state"].read_text(encoding="utf-8"))

        targets = parse_int_list(row["round_targets"])
        adds = parse_int_list(row["round_add_counts"])
        target = int(targets[stage_round - 1])
        original = int(row["original_points"])

        if points.shape != (target, 3):
            raise RuntimeError("points_shape=%r expected=(%d,3)" % (points.shape, target))
        if not np.isfinite(np.asarray(points)).all():
            raise RuntimeError("points_nonfinite")
        for name, arr in (("mask", mask), ("round", round_ids), ("source", source)):
            if arr.ndim != 1 or len(arr) != target:
                raise RuntimeError("%s_shape=%r expected=(%d,)" % (name, arr.shape, target))
        if not np.all(np.asarray(mask[:original]) == 1):
            raise RuntimeError("mask_original_not_1")
        if not np.all(np.asarray(mask[original:]) == 0):
            raise RuntimeError("mask_generated_not_0")
        if not np.all(np.asarray(round_ids[:original]) == 0):
            raise RuntimeError("round_original_not_0")
        for rid in range(1, stage_round + 1):
            actual = int(np.count_nonzero(np.asarray(round_ids) == rid))
            expected = int(adds[rid - 1])
            if actual != expected:
                raise RuntimeError("round%d_count=%d expected=%d" % (rid, actual, expected))
        expected_source = np.arange(original, dtype=source.dtype)
        if not np.array_equal(np.asarray(source[:original]), expected_source):
            raise RuntimeError("source_original_not_arange")
        if not np.all(np.asarray(source[original:]) == -1):
            raise RuntimeError("source_generated_not_minus1")
        if state.get("status") != "complete":
            raise RuntimeError("state_status=%r" % state.get("status"))
        if int(state.get("round_id", -1)) != int(stage_round):
            raise RuntimeError("state_round_id=%r" % state.get("round_id"))
        if int(state.get("points_count", -1)) != target:
            raise RuntimeError("state_points_count=%r expected=%d" % (state.get("points_count"), target))
        if not str(state.get("build_fingerprint", "")):
            raise RuntimeError("state_missing_build_fingerprint")
        return True, "ok", str(paths["base"])
    except Exception as exc:
        return False, "%s:%s" % (type(exc).__name__, exc), str(paths["base"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Show dynamic stage queue status")
    p.add_argument("--scheduler_db", required=True, type=Path)
    p.add_argument("--pipeline_summary_dir", type=Path)
    p.add_argument("--verify_cache", action="store_true")
    p.add_argument("--write_csv", type=Path)
    p.add_argument(
        "--mark_invalid_pending",
        action="store_true",
        help="With --verify_cache, return invalid done tasks to pending if retries remain.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    db = args.scheduler_db.expanduser().resolve()
    if not db.is_file():
        print("[ERROR] DB not found: %s" % db, file=sys.stderr)
        return 2
    if args.verify_cache and args.pipeline_summary_dir is None:
        print("[ERROR] --verify_cache requires --pipeline_summary_dir", file=sys.stderr)
        return 2

    conn = connect_db(db)
    meta = dict(conn.execute("SELECT key,value FROM metadata").fetchall())
    rows = [dict(r) for r in conn.execute("SELECT * FROM tasks ORDER BY estimated_cost DESC,id ASC").fetchall()]

    counts: Dict[str, int] = {str(k): int(v) for k, v in conn.execute(
        "SELECT status,COUNT(*) FROM tasks GROUP BY status"
    ).fetchall()}
    for key in ("pending", "running", "done", "failed"):
        counts.setdefault(key, 0)

    print("===== STAGE STATUS =====")
    print("scheduler_db = %s" % db)
    print("stage_round  = %s" % meta.get("stage_round"))
    print("plan_csv     = %s" % meta.get("plan_csv"))
    print("total        = %d" % len(rows))
    print("pending      = %d" % counts["pending"])
    print("running      = %d" % counts["running"])
    print("done         = %d" % counts["done"])
    print("failed       = %d" % counts["failed"])

    running = [r for r in rows if r["status"] == "running"]
    if running:
        print("\n===== RUNNING =====")
        for r in sorted(running, key=lambda x: int(x["assigned_gpu"] or -1)):
            print(
                "GPU%s pid=%s attempt=%s cost=%s %s/%s heartbeat=%s"
                % (
                    r["assigned_gpu"], r["worker_pid"], r["attempts"],
                    r["estimated_cost"], r["class_name"], r["sample_name"],
                    r["heartbeat_at"],
                )
            )

    failed = [r for r in rows if r["status"] == "failed"]
    if failed:
        print("\n===== FAILED =====")
        for r in failed[:20]:
            first_line = str(r.get("last_error") or "").splitlines()[0]
            print("%s/%s attempts=%s error=%s" % (
                r["class_name"], r["sample_name"], r["attempts"], first_line
            ))
        if len(failed) > 20:
            print("... and %d more" % (len(failed) - 20))

    audit_rows: List[Dict[str, Any]] = []
    invalid_task_ids: List[int] = []
    if args.verify_cache:
        stage_round = int(meta["stage_round"])
        summary_dir = args.pipeline_summary_dir.expanduser().resolve()
        candidates = [r for r in rows if r["status"] == "done"]
        ok_count = 0
        for index, task in enumerate(candidates, start=1):
            row = json.loads(task["row_json"])
            ok, reason, path = verify_cache(row, summary_dir, stage_round)
            ok_count += int(ok)
            if not ok:
                invalid_task_ids.append(int(task["id"]))
            audit_rows.append({
                "task_id": int(task["id"]),
                "class_name": task["class_name"],
                "sample_name": task["sample_name"],
                "stage_round": stage_round,
                "cache_ok": bool(ok),
                "cache_reason": reason,
                "cache_path": path,
            })
            print(
                "[VERIFY] %d/%d %s/%s => %s"
                % (index, len(candidates), task["class_name"], task["sample_name"], "ok" if ok else reason),
                flush=True,
            )
        print("\ncache_verified_ok      = %d" % ok_count)
        print("cache_verified_invalid = %d" % len(invalid_task_ids))

        if args.mark_invalid_pending and invalid_task_ids:
            now = pd.Timestamp.utcnow().isoformat()
            conn.execute("BEGIN IMMEDIATE")
            for task_id in invalid_task_ids:
                row = conn.execute("SELECT attempts,max_retries FROM tasks WHERE id=?", (task_id,)).fetchone()
                status = "pending" if int(row["attempts"]) < int(row["max_retries"]) else "failed"
                conn.execute(
                    """
                    UPDATE tasks SET status=?,assigned_gpu=NULL,worker_pid=NULL,
                        heartbeat_at=NULL,finished_at=NULL,updated_at=?,
                        last_error=COALESCE(last_error,'') || '\nCache verification failed.'
                    WHERE id=?
                    """,
                    (status, now, task_id),
                )
            conn.execute("COMMIT")
            print("invalid tasks updated in DB")

    conn.close()

    if args.write_csv:
        output = args.write_csv.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if audit_rows:
            pd.DataFrame(audit_rows).to_csv(output, index=False, encoding="utf-8-sig")
        else:
            pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
        print("csv = %s" % output)

    return 2 if counts["failed"] > 0 or invalid_task_ids else 0


if __name__ == "__main__":
    raise SystemExit(main())
