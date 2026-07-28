#!/usr/bin/env python3
"""Audit a PC2-AD checkout for common public-release blockers.

The audit is read-only. It reports tracked backup files, machine-specific paths,
large tracked files, missing vendored license evidence, syntax failures in
repository Python and shell entry points, and the current Git worktree state.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


BACKUP_PATTERNS = (
    re.compile(r"(^|/)_migration_snapshot(/|$)"),
    re.compile(r"(^|/)_pre_edit_backup(/|$)"),
    re.compile(r"\.bak(?:_|$)"),
    re.compile(r"\.before(?:_|$)"),
)
TEXT_SUFFIXES = {
    ".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".toml",
    ".csv", ".ini", ".cfg", ".rst",
}
MACHINE_PATH_PREFIX = "/" + "data" + "/" + "gyt"
MACHINE_PATH_PATTERN = re.compile(
    re.escape(MACHINE_PATH_PREFIX) + r"(?:/|\b)"
)


def run(root: Path, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command), cwd=root, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False,
    )


def tracked_files(root: Path) -> List[Path]:
    result = run(root, ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    if result.returncode != 0:
        return sorted(path.relative_to(root) for path in root.rglob("*") if path.is_file())
    return sorted({Path(item) for item in result.stdout.split("\0") if item})


def shell_files(files: Iterable[Path]) -> List[Path]:
    return [path for path in files if path.suffix == ".sh"]


def python_files(files: Iterable[Path]) -> List[Path]:
    return [path for path in files if path.suffix == ".py"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = (args.output or root / "results/manifests/public_release_audit.json").expanduser()
    if not output.is_absolute():
        output = (root / output).resolve()

    files = tracked_files(root)
    backup_files = [str(path) for path in files if any(pattern.search(path.as_posix()) for pattern in BACKUP_PATTERNS)]
    large_files = []
    machine_paths: List[Dict[str, Any]] = []
    for relative in files:
        path = root / relative
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size >= 50 * 1024 * 1024:
            large_files.append({"path": str(relative), "size_bytes": size})
        if path.suffix.lower() not in TEXT_SUFFIXES or size > 5 * 1024 * 1024:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            if MACHINE_PATH_PATTERN.search(line):
                machine_paths.append(
                    {"path": str(relative), "line": line_number, "text": line.strip()[:300]}
                )

    license_checks = {
        "repository": (root / "LICENSE").is_file(),
        "gradpu": (root / "approach/generate/vendor/gradpu/LICENSE").is_file(),
    }
    required_license_components = ["repository", "gradpu"]

    optional_components = {
        "reg2inv": Path("downstream/reg2inv"),
        "mc3dad": Path("downstream/mc3dad"),
        "fpfh": Path("downstream/fpfh"),
    }
    for component, component_root in optional_components.items():
        included = any(
            relative == component_root or component_root in relative.parents
            for relative in files
        )
        if included:
            license_checks[component] = any(
                (root / component_root).glob("**/LICENSE*")
            )
            required_license_components.append(component)

    python_failures = []
    for relative in python_files(files):
        try:
            source = (root / relative).read_text(encoding="utf-8")
            compile(source, str(relative), "exec")
        except Exception as exc:
            python_failures.append({"path": str(relative), "error": repr(exc)})

    shell_failures = []
    for relative in shell_files(files):
        result = run(root, ["bash", "-n", str(relative)])
        if result.returncode != 0:
            shell_failures.append({"path": str(relative), "error": result.stderr[-2000:]})

    git_status_result = run(root, ["git", "status", "--short", "--branch"])
    report = {
        "repository_root": str(root),
        "tracked_file_count": len(files),
        "git_available": git_status_result.returncode == 0,
        "git_status": git_status_result.stdout.splitlines(),
        "backup_files": backup_files,
        "large_tracked_files": large_files,
        "machine_specific_path_occurrences": machine_paths,
        "license_evidence": license_checks,
        "python_syntax_failures": python_failures,
        "shell_syntax_failures": shell_failures,
        "blocking_issues": [],
    }
    blockers = report["blocking_issues"]
    if backup_files:
        blockers.append("tracked backup or migration-snapshot files")
    if large_files:
        blockers.append("tracked files at least 50 MiB")
    if python_failures or shell_failures:
        blockers.append("source syntax failures")
    for component in required_license_components:
        if not license_checks[component]:
            blockers.append(f"missing license evidence: {component}")
    if machine_paths:
        blockers.append("machine-specific absolute paths require review")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "tracked_files": len(files),
        "blockers": blockers,
        "machine_path_occurrences": len(machine_paths),
    }, indent=2, ensure_ascii=False))
    return 1 if args.strict and blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
