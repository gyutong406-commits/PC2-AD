from __future__ import annotations
from pathlib import Path
import csv
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "anomaly_shapenet_pcd": ROOT / "data/anomaly_shapenet/pcd",
    "anomaly_shapenet_new_pcd": ROOT / "data/anomaly_shapenet/new_pcd",
    "real3d_ad": ROOT / "data/real3d_ad",
}

OUTPUT_DIR = ROOT / "results/visualization"
CSV_PATH = OUTPUT_DIR / "selected_samples.csv"
LOG_PATH = OUTPUT_DIR / "selection_audit.log"


def inspect_class(dataset_name: str, class_dir: Path) -> list[dict]:
    input_dir = class_dir / "test_input"
    output_dir = class_dir / "test_output"
    gt_dir = class_dir / "gt_projected"
    mask_dir = class_dir / "is_input_point"

    rows = []

    for input_path in sorted(input_dir.glob("*.pcd")):
        stem = input_path.stem

        output_path = output_dir / f"{stem}.pcd"
        gt_path = gt_dir / f"{stem}.npy"
        mask_path = mask_dir / f"{stem}.npy"

        if not output_path.is_file():
            raise FileNotFoundError(output_path)
        if not gt_path.is_file():
            raise FileNotFoundError(gt_path)
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        gt = np.asarray(np.load(gt_path)).reshape(-1)
        mask = np.asarray(np.load(mask_path)).reshape(-1)

        if not np.isfinite(gt).all():
            raise ValueError(f"GT contains NaN/Inf: {gt_path}")
        if not np.isfinite(mask).all():
            raise ValueError(f"Mask contains NaN/Inf: {mask_path}")

        anomaly_count = int(np.count_nonzero(gt > 0))

        rows.append(
            {
                "dataset": dataset_name,
                "class_name": class_dir.name,
                "sample_stem": stem,
                "sample_type": (
                    "normal" if anomaly_count == 0 else "anomaly"
                ),
                "anomaly_count": anomaly_count,
                "gt_length": int(gt.size),
                "gt_shape": str(tuple(np.load(gt_path).shape)),
                "gt_dtype": str(gt.dtype),
                "gt_unique": ",".join(
                    map(str, np.unique(gt).tolist())
                ),
                "mask_length": int(mask.size),
                "mask_shape": str(tuple(np.load(mask_path).shape)),
                "mask_dtype": str(mask.dtype),
                "mask_unique": ",".join(
                    map(str, np.unique(mask).tolist())
                ),
                "test_input": str(input_path),
                "test_output": str(output_path),
                "gt_projected": str(gt_path),
                "is_input_point": str(mask_path),
            }
        )

    return rows


def choose_samples(rows: list[dict]) -> list[dict]:
    normal_rows = [row for row in rows if row["sample_type"] == "normal"]
    anomaly_rows = [row for row in rows if row["sample_type"] == "anomaly"]

    if not normal_rows:
        raise RuntimeError(
            f"No normal sample: {rows[0]['dataset']}/{rows[0]['class_name']}"
        )

    if not anomaly_rows:
        raise RuntimeError(
            f"No anomaly sample: {rows[0]['dataset']}/{rows[0]['class_name']}"
        )

    # 正常样本固定按文件名排序取第一个。
    normal = sorted(
        normal_rows,
        key=lambda row: row["sample_stem"],
    )[0]

    # 异常样本优先选择异常 GT 点数最多者；
    # 若相同，则按文件名稳定排序。
    anomaly = sorted(
        anomaly_rows,
        key=lambda row: (
            -row["anomaly_count"],
            row["sample_stem"],
        ),
    )[0]

    return [normal, anomaly]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    selected = []
    audit_lines = []

    for dataset_name, dataset_root in DATASETS.items():
        if not dataset_root.is_dir():
            raise FileNotFoundError(dataset_root)

        class_dirs = sorted(
            path
            for path in dataset_root.iterdir()
            if path.is_dir()
            and (path / "test_input").is_dir()
        )

        audit_lines.append(
            f"===== DATASET {dataset_name}: {len(class_dirs)} classes ====="
        )

        for class_dir in class_dirs:
            rows = inspect_class(dataset_name, class_dir)
            chosen = choose_samples(rows)
            selected.extend(chosen)

            normal, anomaly = chosen

            audit_lines.append(
                f"{class_dir.name}: "
                f"normal={normal['sample_stem']} "
                f"(gt={normal['anomaly_count']}/{normal['gt_length']}), "
                f"anomaly={anomaly['sample_stem']} "
                f"(gt={anomaly['anomaly_count']}/{anomaly['gt_length']})"
            )

    fieldnames = list(selected[0].keys())

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    dataset_count = len(DATASETS)
    class_count = len(selected) // 2
    sample_count = len(selected)

    audit_lines.extend(
        [
            "",
            "===== SUMMARY =====",
            f"datasets={dataset_count}",
            f"classes={class_count}",
            f"selected_samples={sample_count}",
            f"normal_samples={class_count}",
            f"anomaly_samples={class_count}",
            f"csv={CSV_PATH}",
            f"status=PASS",
        ]
    )

    LOG_PATH.write_text(
        "\n".join(audit_lines) + "\n",
        encoding="utf-8",
    )

    print(f"CSV={CSV_PATH}")
    print(f"LOG={LOG_PATH}")
    print(f"CLASSES={class_count}")
    print(f"SELECTED={sample_count}")
    print("STATUS=PASS")


if __name__ == "__main__":
    main()