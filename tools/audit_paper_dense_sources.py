from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SELECTION_CSV = (
    PROJECT_ROOT
    / "results/visualization/paper/paper_selection.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/visualization/paper/dense_source_audit"
)

AUDIT_CSV = OUTPUT_DIR / "dense_source_audit.csv"
AUDIT_LOG = OUTPUT_DIR / "dense_source_audit.log"


ANOMALY_SHAPENET_ROOT = Path(
    os.environ.get(
        "PC2AD_ANOMALY_SHAPENET_SOURCE_ROOT",
        PROJECT_ROOT / "data" / "sources" / "anomaly_shapenet",
    )
).expanduser().resolve()

REAL3D_ROOT = Path(
    os.environ.get(
        "PC2AD_REAL3D_AD_SOURCE_ROOT",
        PROJECT_ROOT / "data" / "sources" / "real3d_ad",
    )
).expanduser().resolve()


def point_count(path: Path) -> int:
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"无法读取有效 XYZ 点云：{path}, shape={points.shape}"
        )

    return int(points.shape[0])


def load_npy_vector(path: Path) -> np.ndarray:
    array = np.asarray(np.load(path)).reshape(-1)
    return array


def load_dense_gt(path: Path) -> Tuple[np.ndarray, int, str]:
    raw = np.asarray(np.loadtxt(path))

    if raw.ndim == 0:
        point_rows = 1
    else:
        point_rows = int(raw.shape[0])

    return raw, point_rows, str(raw.shape)


def dense_paths(
    dataset: str,
    class_name: str,
    sample_stem: str,
) -> Tuple[Path, Path]:
    if dataset == "anomaly_shapenet_pcd":
        class_root = ANOMALY_SHAPENET_ROOT / "pcd" / class_name
        dense_test = class_root / "test" / f"{sample_stem}.pcd"
        dense_gt = class_root / "GT" / f"{sample_stem}.txt"
        return dense_test, dense_gt

    if dataset == "anomaly_shapenet_new_pcd":
        class_root = ANOMALY_SHAPENET_ROOT / "new_pcd" / class_name
        dense_test = class_root / "test" / f"{sample_stem}.pcd"
        dense_gt = class_root / "GT" / f"{sample_stem}.txt"
        return dense_test, dense_gt

    if dataset == "real3d_ad":
        class_root = REAL3D_ROOT / class_name
        dense_test = class_root / "test" / f"{sample_stem}.pcd"
        dense_gt = class_root / "gt" / f"{sample_stem}.txt"
        return dense_test, dense_gt

    raise ValueError(f"未知数据集：{dataset}")


def short_unique(array: np.ndarray) -> str:
    values = np.unique(array)

    if len(values) > 20:
        return ",".join(map(str, values[:20])) + ",..."

    return ",".join(map(str, values))


def audit_one(row: Dict[str, str]) -> Dict[str, object]:
    dataset = row["dataset"].strip()
    class_name = row["class_name"].strip()
    sample_stem = row["sample_stem"].strip()

    test_input = Path(row["test_input"].strip())
    test_output = Path(row["test_output"].strip())
    gt_projected = Path(row["gt_projected"].strip())
    is_input_point = Path(row["is_input_point"].strip())

    dense_test, dense_gt = dense_paths(
        dataset=dataset,
        class_name=class_name,
        sample_stem=sample_stem,
    )

    required_paths = {
        "test_input": test_input,
        "test_output": test_output,
        "gt_projected": gt_projected,
        "is_input_point": is_input_point,
        "dense_test": dense_test,
        "dense_gt": dense_gt,
    }

    missing = [
        name
        for name, path in required_paths.items()
        if not path.is_file()
    ]

    result: Dict[str, object] = {
        "dataset": dataset,
        "class_name": class_name,
        "sample_stem": sample_stem,
        "test_input": str(test_input),
        "test_output": str(test_output),
        "gt_projected": str(gt_projected),
        "is_input_point": str(is_input_point),
        "dense_test": str(dense_test),
        "dense_gt": str(dense_gt),
        "input_points": "",
        "output_points": "",
        "gt_projected_length": "",
        "is_input_point_length": "",
        "dense_points": "",
        "dense_gt_rows": "",
        "dense_gt_shape": "",
        "dense_gt_unique": "",
        "input_gt_match": False,
        "output_mask_match": False,
        "dense_gt_match": False,
        "input_mask_one_count": "",
        "generated_mask_zero_count": "",
        "missing_files": "|".join(missing),
        "error": "",
        "status": "FAIL",
    }

    if missing:
        result["error"] = "缺少必要文件"
        return result

    try:
        input_points = point_count(test_input)
        output_points = point_count(test_output)

        projected_gt = load_npy_vector(gt_projected)
        output_mask = load_npy_vector(is_input_point)

        dense_points = point_count(dense_test)
        dense_gt_raw, dense_gt_rows, dense_gt_shape = load_dense_gt(
            dense_gt
        )

        input_gt_match = input_points == len(projected_gt)
        output_mask_match = output_points == len(output_mask)
        dense_gt_match = dense_points == dense_gt_rows

        mask_one_count = int(np.count_nonzero(output_mask == 1))
        mask_zero_count = int(np.count_nonzero(output_mask == 0))

        original_count_match = mask_one_count == input_points
        mask_partition_match = (
            mask_one_count + mask_zero_count == output_points
        )

        result.update(
            {
                "input_points": input_points,
                "output_points": output_points,
                "gt_projected_length": len(projected_gt),
                "is_input_point_length": len(output_mask),
                "dense_points": dense_points,
                "dense_gt_rows": dense_gt_rows,
                "dense_gt_shape": dense_gt_shape,
                "dense_gt_unique": short_unique(dense_gt_raw),
                "input_gt_match": input_gt_match,
                "output_mask_match": output_mask_match,
                "dense_gt_match": dense_gt_match,
                "input_mask_one_count": mask_one_count,
                "generated_mask_zero_count": mask_zero_count,
            }
        )

        checks = [
            input_gt_match,
            output_mask_match,
            dense_gt_match,
            original_count_match,
            mask_partition_match,
        ]

        if all(checks):
            result["status"] = "PASS"
        else:
            failed: List[str] = []

            if not input_gt_match:
                failed.append("test_input与gt_projected长度不一致")

            if not output_mask_match:
                failed.append("test_output与is_input_point长度不一致")

            if not dense_gt_match:
                failed.append("原始密集点云与密集GT长度不一致")

            if not original_count_match:
                failed.append("is_input_point中1的数量与input点数不一致")

            if not mask_partition_match:
                failed.append("is_input_point的0/1数量和与output点数不一致")

            result["error"] = "|".join(failed)

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with SELECTION_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    results = [audit_one(row) for row in rows]

    fieldnames = [
        "dataset",
        "class_name",
        "sample_stem",
        "status",
        "input_points",
        "gt_projected_length",
        "input_gt_match",
        "output_points",
        "is_input_point_length",
        "output_mask_match",
        "input_mask_one_count",
        "generated_mask_zero_count",
        "dense_points",
        "dense_gt_rows",
        "dense_gt_shape",
        "dense_gt_unique",
        "dense_gt_match",
        "test_input",
        "test_output",
        "gt_projected",
        "is_input_point",
        "dense_test",
        "dense_gt",
        "missing_files",
        "error",
    ]

    with AUDIT_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    passed = sum(row["status"] == "PASS" for row in results)
    failed = len(results) - passed

    dataset_counts: Dict[str, int] = {}
    for row in results:
        dataset = str(row["dataset"])
        dataset_counts[dataset] = dataset_counts.get(dataset, 0) + 1

    log_lines = [
        "===== PAPER DENSE SOURCE AUDIT =====",
        f"SELECTION_CSV={SELECTION_CSV}",
        f"TOTAL={len(results)}",
        f"PASSED={passed}",
        f"FAILED={failed}",
    ]

    for dataset, count in sorted(dataset_counts.items()):
        log_lines.append(f"DATASET_{dataset}={count}")

    log_lines.append("")

    for row in results:
        log_lines.append(
            "{status} | {dataset} | {class_name} | {sample_stem} | "
            "input={input_points}/{gt_projected_length} | "
            "output={output_points}/{is_input_point_length} | "
            "dense={dense_points}/{dense_gt_rows} | "
            "dense_gt_shape={dense_gt_shape} | "
            "error={error}".format(**row)
        )

    log_lines.extend(
        [
            "",
            f"AUDIT_CSV={AUDIT_CSV}",
            f"STATUS={'PASS' if failed == 0 and len(results) == 20 else 'FAIL'}",
        ]
    )

    AUDIT_LOG.write_text(
        "\n".join(log_lines) + "\n",
        encoding="utf-8",
    )

    print(AUDIT_LOG.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()