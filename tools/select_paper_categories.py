from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "results/visualization/selected_samples.csv"
OUTPUT_DIR = ROOT / "results/visualization/paper"
OUTPUT_CSV = OUTPUT_DIR / "paper_selection.csv"
OUTPUT_LOG = OUTPUT_DIR / "paper_selection.log"

TARGETS = {
    "anomaly_shapenet_pcd": 8,
    "anomaly_shapenet_new_pcd": 6,
    "real3d_ad": 6,
}


def family_name(class_name: str) -> str:
    return re.sub(r"\d+$", "", class_name)


def read_rows() -> List[Dict[str, str]]:
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def choose_for_dataset(rows: List[Dict[str, str]], target: int) -> List[Dict[str, str]]:
    rows = [r for r in rows if r["sample_type"] == "anomaly"]

    rows = sorted(
        rows,
        key=lambda r: (
            -int(r["anomaly_count"]),
            r["class_name"],
            r["sample_stem"],
        ),
    )

    chosen = []
    chosen_classes = set()
    chosen_families = set()

    # 第一轮：每个 family 最多先取 1 个，保证多样性
    for row in rows:
        cls = row["class_name"]
        fam = family_name(cls)
        if cls in chosen_classes:
            continue
        if fam in chosen_families:
            continue
        chosen.append(row)
        chosen_classes.add(cls)
        chosen_families.add(fam)
        if len(chosen) == target:
            return chosen

    # 第二轮：如果还不够，再按 anomaly_count 高低补齐
    for row in rows:
        cls = row["class_name"]
        if cls in chosen_classes:
            continue
        chosen.append(row)
        chosen_classes.add(cls)
        if len(chosen) == target:
            return chosen

    if len(chosen) != target:
        raise RuntimeError(
            "Dataset selection failed: "
            f"target={target}, selected={len(chosen)}"
        )

    return chosen


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = read_rows()
    selected = []
    log_lines = []

    for dataset_name, target in TARGETS.items():
        dataset_rows = [r for r in all_rows if r["dataset"] == dataset_name]
        chosen = choose_for_dataset(dataset_rows, target)
        selected.extend(chosen)

        log_lines.append(f"===== {dataset_name} =====")
        log_lines.append(f"target={target}")
        for row in chosen:
            log_lines.append(
                f"{row['class_name']} | "
                f"{row['sample_stem']} | "
                f"anomaly_count={row['anomaly_count']} | "
                f"family={family_name(row['class_name'])}"
            )
        log_lines.append("")

    selected = sorted(
        selected,
        key=lambda r: (
            r["dataset"],
            r["class_name"],
        ),
    )

    fieldnames = [
        "dataset",
        "class_name",
        "sample_stem",
        "sample_type",
        "anomaly_count",
        "gt_length",
        "gt_shape",
        "gt_dtype",
        "gt_unique",
        "mask_length",
        "mask_shape",
        "mask_dtype",
        "mask_unique",
        "test_input",
        "test_output",
        "gt_projected",
        "is_input_point",
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    log_lines.append("===== SUMMARY =====")
    log_lines.append(f"selected_total={len(selected)}")
    log_lines.append(f"output_csv={OUTPUT_CSV}")
    log_lines.append("status=PASS")

    OUTPUT_LOG.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    print(f"CSV={OUTPUT_CSV}")
    print(f"LOG={OUTPUT_LOG}")
    print(f"SELECTED={len(selected)}")
    print("STATUS=PASS")


if __name__ == "__main__":
    main()