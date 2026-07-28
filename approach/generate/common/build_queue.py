#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a dataset-isolated SQLite queue for PC2-AD generation.

Tasks are adapted from the selected dataset plan, retain plan order and exact
target point counts, and record dataset, plan, configuration, and stage
identity in queue metadata.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

try:
    from .plan_adapter import adapt_plan, resolve_path
except ImportError:
    from plan_adapter import adapt_plan, resolve_path


REQUIRED_COLUMNS = [
    "dataset_id",
    "class_name",
    "sample_name",
    "sample_stem",
    "input_path",
    "relative_path",
    "original_points",
    "target_points",
    "delta_points",
    "target_original_ratio",
    "processing_mode",
    "planned_rounds",
    "round_input_counts",
    "round_targets",
    "round_add_counts",
    "output_pcd_relative_path",
    "output_pcd_absolute_path",
    "mask_relative_path",
    "mask_absolute_path",
    "round_relative_path",
    "round_absolute_path",
    "source_index_relative_path",
    "source_index_absolute_path",
    "meta_relative_path",
    "meta_absolute_path",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_int_list(value: Any, field: str) -> List[int]:
    try:
        parsed = ast.literal_eval(str(value))
    except Exception as exc:
        raise ValueError("Cannot parse %s=%r: %s" % (field, value, exc))
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("%s must be a list, got %r" % (field, type(parsed)))
    return [int(x) for x in parsed]


def task_key(row: pd.Series) -> str:
    payload = "%s\n%s" % (str(row["class_name"]), str(row["input_path"]))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def estimated_stage_cost(row: pd.Series, stage_round: int) -> int:
    idx = stage_round - 1
    inputs = parse_int_list(row["round_input_counts"], "round_input_counts")
    targets = parse_int_list(row["round_targets"], "round_targets")
    adds = parse_int_list(row["round_add_counts"], "round_add_counts")
    if not (len(inputs) == len(targets) == len(adds) == int(row["planned_rounds"])):
        raise ValueError(
            "Round-list lengths do not match planned_rounds for %s/%s"
            % (row["class_name"], row["sample_name"])
        )
    return int(inputs[idx]) + int(targets[idx]) + int(adds[idx])


def connect_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=60.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=60000")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_key TEXT NOT NULL UNIQUE,
            class_name TEXT NOT NULL,
            sample_name TEXT NOT NULL,
            sample_stem TEXT NOT NULL,
            input_path TEXT NOT NULL,
            stage_round INTEGER NOT NULL,
            planned_rounds INTEGER NOT NULL,
            estimated_cost INTEGER NOT NULL,
            row_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK(status IN ('pending','running','done','failed')),
            assigned_gpu INTEGER,
            worker_pid INTEGER,
            claim_token TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            max_retries INTEGER NOT NULL DEFAULT 3,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            heartbeat_at TEXT,
            finished_at TEXT,
            last_error TEXT,
            cache_path TEXT,
            final_output_path TEXT,
            runtime_seconds REAL
        );

        CREATE INDEX IF NOT EXISTS idx_tasks_status_cost
            ON tasks(status, estimated_cost DESC, id ASC);
        CREATE INDEX IF NOT EXISTS idx_tasks_gpu_status
            ON tasks(assigned_gpu, status);

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            task_id INTEGER,
            gpu_id INTEGER,
            event_type TEXT NOT NULL,
            message TEXT,
            FOREIGN KEY(task_id) REFERENCES tasks(id)
        );
        """
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(tasks)").fetchall()}
    if "claim_token" not in columns:
        conn.execute("ALTER TABLE tasks ADD COLUMN claim_token TEXT")
    conn.commit()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a stage-specific SQLite task queue")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--stage_round", required=True, type=int, choices=[1])
    p.add_argument("--scheduler_db", required=True, type=Path)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing database and rebuild every selected task as pending.",
    )
    p.add_argument(
        "--preserve_status",
        action="store_true",
        help="Upsert plan data while preserving existing task status/attempts.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config, df = adapt_plan(config_path)
    plan = resolve_path(config["plan"]["path"])
    db = args.scheduler_db.expanduser().resolve()
    if args.max_retries < 1:
        print("[ERROR] --max_retries must be >= 1", file=sys.stderr)
        return 2
    if args.reset and db.exists():
        db.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(db) + suffix)
            if sidecar.exists():
                sidecar.unlink()
    elif db.exists() and not args.preserve_status:
        print(
            "[ERROR] Database already exists. Use --reset to rebuild or "
            "--preserve_status to refresh plan fields without losing progress: %s" % db,
            file=sys.stderr,
        )
        return 2

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print("[ERROR] Missing plan columns: %s" % missing, file=sys.stderr)
        return 2

    df = df[df["processing_mode"].astype(str) == "resolution_alignment"].copy()
    df["planned_rounds"] = df["planned_rounds"].astype(int)
    df = df[df["planned_rounds"] >= int(args.stage_round)].copy()
    df = df.drop_duplicates(
        subset=["class_name", "sample_name", "input_path"], keep="first"
    ).reset_index(drop=True)

    if df.empty:
        print("[ERROR] No tasks selected for stage round %d" % args.stage_round)
        return 2

    db.parent.mkdir(parents=True, exist_ok=True)
    conn = connect_db(db)
    create_schema(conn)

    now = utc_now()
    metadata: Dict[str, str] = {
        "plan_csv": str(plan),
        "dataset_id": str(config["dataset_id"]),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "plan_sha256": sha256_file(plan),
        "stage_round": str(int(args.stage_round)),
        "selected_rows": str(len(df)),
        "created_or_refreshed_at": now,
        "scheduler_version": "pc2ad_resolution_alignment",
    }
    for key, value in metadata.items():
        conn.execute(
            "INSERT INTO metadata(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    selected_cols = list(REQUIRED_COLUMNS)
    inserted = 0
    refreshed = 0

    for _, row in df.iterrows():
        cost = estimated_stage_cost(row, int(args.stage_round))
        key = task_key(row)
        row_dict: Dict[str, Any] = {}
        for col in selected_cols:
            value = row[col]
            if isinstance(value, (list, tuple)):
                value = [int(item) for item in value]
            elif pd.isna(value):
                value = None
            elif hasattr(value, "item"):
                try:
                    value = value.item()
                except Exception:
                    pass
            row_dict[col] = value
        row_json = json.dumps(row_dict, ensure_ascii=False, sort_keys=True)

        existing = conn.execute(
            "SELECT id FROM tasks WHERE task_key=?", (key,)
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO tasks(
                    task_key,class_name,sample_name,sample_stem,input_path,
                    stage_round,planned_rounds,estimated_cost,row_json,
                    status,attempts,max_retries,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,'pending',0,?,?,?)
                """,
                (
                    key,
                    str(row["class_name"]),
                    str(row["sample_name"]),
                    str(row["sample_stem"]),
                    str(row["input_path"]),
                    int(args.stage_round),
                    int(row["planned_rounds"]),
                    int(cost),
                    row_json,
                    int(args.max_retries),
                    now,
                    now,
                ),
            )
            inserted += 1
        else:
            if args.preserve_status:
                conn.execute(
                    """
                    UPDATE tasks SET
                        class_name=?,sample_name=?,sample_stem=?,input_path=?,
                        stage_round=?,planned_rounds=?,estimated_cost=?,row_json=?,
                        max_retries=?,updated_at=?
                    WHERE task_key=?
                    """,
                    (
                        str(row["class_name"]),
                        str(row["sample_name"]),
                        str(row["sample_stem"]),
                        str(row["input_path"]),
                        int(args.stage_round),
                        int(row["planned_rounds"]),
                        int(cost),
                        row_json,
                        int(args.max_retries),
                        now,
                        key,
                    ),
                )
            refreshed += 1

    conn.commit()

    counts = dict(
        conn.execute("SELECT status,COUNT(*) FROM tasks GROUP BY status").fetchall()
    )
    class_counts = conn.execute(
        "SELECT class_name,COUNT(*) FROM tasks GROUP BY class_name ORDER BY class_name"
    ).fetchall()
    round_counts = conn.execute(
        "SELECT planned_rounds,COUNT(*) FROM tasks GROUP BY planned_rounds ORDER BY planned_rounds"
    ).fetchall()
    total_cost = conn.execute("SELECT COALESCE(SUM(estimated_cost),0) FROM tasks").fetchone()[0]
    conn.close()

    print("===== STAGE QUEUE CREATED =====")
    print("plan           = %s" % plan)
    print("scheduler_db   = %s" % db)
    print("stage_round    = %d" % args.stage_round)
    print("selected_tasks = %d" % len(df))
    print("inserted       = %d" % inserted)
    print("refreshed      = %d" % refreshed)
    print("total_cost     = %d" % int(total_cost))
    print("status_counts  = %s" % counts)
    print("class_counts:")
    for name, count in class_counts:
        print("  %-12s %d" % (name, count))
    print("planned_rounds:")
    for planned, count in round_counts:
        print("  %d -> %d" % (planned, count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
