"""Audit formal Anomaly-ShapeNet data-preparation outputs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from ..common.audit_core import audit_sample
from ..common.plan_schema import read_plan_csv


def audit_plan(plan_csv: Path) -> List[Dict[str, Any]]:
    rows = read_plan_csv(plan_csv)
    results: List[Dict[str, Any]] = []
    for row in rows:
        result = dict(row)
        result.update(audit_sample(row))
        results.append(result)
    return results


def write_results(results: List[Dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in results for key in row})
    with (output_dir / "audit_all.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    counts = Counter(row["scan_status"] for row in results)
    verdict = {
        "total": len(results),
        "status_counts": dict(counts),
        "passed": counts.get("complete", 0) == len(results),
    }
    (output_dir / "verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan_csv", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    args = parser.parse_args()
    results = audit_plan(args.plan_csv)
    write_results(results, args.output_dir)
    failed = [row for row in results if row["scan_status"] != "complete"]
    print(f"AUDIT_TOTAL={len(results)}")
    print(f"AUDIT_FAILED={len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
