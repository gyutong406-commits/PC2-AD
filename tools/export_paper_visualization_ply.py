from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
import open3d as o3d


ROOT = Path(__file__).resolve().parents[1]

SELECTION_CSV = (
    ROOT
    / "results/visualization/paper/paper_selection.csv"
)

OUTPUT_ROOT = (
    ROOT
    / "results/visualization/paper/cloudcompare"
)

AUDIT_DIR = (
    ROOT
    / "results/visualization/paper/audit"
)

AUDIT_CSV = AUDIT_DIR / "ply_audit.csv"
AUDIT_LOG = AUDIT_DIR / "ply_audit.log"
README_PATH = OUTPUT_ROOT / "README.txt"


# ---------------------------------------------------------
# 最终锁定配色
# ---------------------------------------------------------

BLUE = np.array([0, 114, 178], dtype=np.float64) / 255.0
YELLOW = np.array([240, 228, 66], dtype=np.float64) / 255.0
GREEN = np.array([0, 158, 115], dtype=np.float64) / 255.0
RED = np.array([213, 94, 0], dtype=np.float64) / 255.0


def read_points(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Invalid point-cloud shape: {path}, shape={points.shape}"
        )

    if points.shape[0] == 0:
        raise ValueError(f"Empty point cloud: {path}")

    if not np.isfinite(points).all():
        raise ValueError(f"NaN/Inf found in point cloud: {path}")

    return points


def read_array(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)

    array = np.asarray(np.load(path)).reshape(-1)

    if array.size == 0:
        raise ValueError(f"Empty array: {path}")

    if not np.isfinite(array).all():
        raise ValueError(f"NaN/Inf found in array: {path}")

    return array


def repeat_color(color: np.ndarray, count: int) -> np.ndarray:
    return np.repeat(color[None, :], count, axis=0)


def write_colored_ply(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray,
) -> None:
    if points.shape != colors.shape:
        raise ValueError(
            f"Point/color shape mismatch: "
            f"points={points.shape}, colors={colors.shape}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    success = o3d.io.write_point_cloud(
        str(path),
        cloud,
        write_ascii=False,
        compressed=False,
        print_progress=False,
    )

    if not success or not path.is_file():
        raise RuntimeError(f"Failed to write PLY: {path}")


def process_row(row: Dict[str, str]) -> Dict[str, str]:
    dataset = row["dataset"]
    class_name = row["class_name"]
    sample_stem = row["sample_stem"]

    input_path = Path(row["test_input"])
    output_path = Path(row["test_output"])
    gt_path = Path(row["gt_projected"])
    mask_path = Path(row["is_input_point"])

    input_points = read_points(input_path)
    output_points = read_points(output_path)
    gt = read_array(gt_path)
    is_input_point = read_array(mask_path)

    input_count = int(input_points.shape[0])
    output_count = int(output_points.shape[0])

    if gt.shape[0] != input_count:
        raise ValueError(
            f"GT length mismatch: {dataset}/{class_name}/{sample_stem}, "
            f"gt={gt.shape[0]}, input={input_count}"
        )

    if is_input_point.shape[0] != output_count:
        raise ValueError(
            f"Mask length mismatch: {dataset}/{class_name}/{sample_stem}, "
            f"mask={is_input_point.shape[0]}, output={output_count}"
        )

    input_mask = is_input_point > 0
    generated_mask = ~input_mask
    anomaly_mask = gt > 0
    normal_mask = ~anomaly_mask

    original_count = int(input_mask.sum())
    generated_count = int(generated_mask.sum())
    anomaly_count = int(anomaly_mask.sum())
    normal_count = int(normal_mask.sum())

    if original_count != input_count:
        raise ValueError(
            f"Input-mask count mismatch: "
            f"{dataset}/{class_name}/{sample_stem}, "
            f"mask_input={original_count}, input={input_count}"
        )

    if generated_count != output_count - input_count:
        raise ValueError(
            f"Generated count mismatch: "
            f"{dataset}/{class_name}/{sample_stem}"
        )

    prefix_match = bool(
        output_count >= input_count
        and np.allclose(
            output_points[:input_count],
            input_points,
            rtol=0.0,
            atol=1e-7,
        )
    )

    if not prefix_match:
        raise ValueError(
            f"Output prefix does not match input: "
            f"{dataset}/{class_name}/{sample_stem}"
        )

    sample_dir = (
        OUTPUT_ROOT
        / dataset
        / class_name
        / sample_stem
    )

    # 01：Input，全蓝
    input_colors = repeat_color(BLUE, input_count)

    # 02：Output 统一颜色，全蓝
    output_uniform_colors = repeat_color(BLUE, output_count)

    # 03：Output 区分来源
    # 原始输入点蓝色，新增点黄色
    output_source_colors = repeat_color(YELLOW, output_count)
    output_source_colors[input_mask] = BLUE

    # 04：GT
    # 正常点绿色，异常点红色
    gt_colors = repeat_color(GREEN, input_count)
    gt_colors[anomaly_mask] = RED

    file_input = sample_dir / "01_input.ply"
    file_output_uniform = sample_dir / "02_output_uniform.ply"
    file_output_yellow = sample_dir / "03_output_generated_yellow.ply"
    file_gt = sample_dir / "04_gt.ply"

    write_colored_ply(
        file_input,
        input_points,
        input_colors,
    )

    write_colored_ply(
        file_output_uniform,
        output_points,
        output_uniform_colors,
    )

    write_colored_ply(
        file_output_yellow,
        output_points,
        output_source_colors,
    )

    write_colored_ply(
        file_gt,
        input_points,
        gt_colors,
    )

    return {
        "dataset": dataset,
        "class_name": class_name,
        "sample_stem": sample_stem,
        "input_points": str(input_count),
        "output_points": str(output_count),
        "original_output_points": str(original_count),
        "generated_output_points": str(generated_count),
        "gt_normal_points": str(normal_count),
        "gt_anomaly_points": str(anomaly_count),
        "prefix_match": str(prefix_match),
        "ply_count": "4",
        "output_directory": str(sample_dir),
        "status": "PASS",
    }


def write_readme() -> None:
    text = """PC2-AD paper visualization files

Each selected anomaly sample contains four PLY files:

01_input.ply
  All test_input points are blue.
  RGB: 0, 114, 178
  HEX: #0072B2

02_output_uniform.ply
  All test_output points are blue.
  RGB: 0, 114, 178
  HEX: #0072B2

03_output_generated_yellow.ply
  Original observed/input points are blue.
  RGB: 0, 114, 178
  HEX: #0072B2

  PC2-AD generated points are yellow.
  RGB: 240, 228, 66
  HEX: #F0E442

04_gt.ply
  Normal observed points are green.
  RGB: 0, 158, 115
  HEX: #009E73

  Anomalous observed points are red.
  RGB: 213, 94, 0
  HEX: #D55E00

Ground truth is defined only on observed test_input points.
Generated points are not assigned fabricated ground-truth labels.
"""
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    if not SELECTION_CSV.is_file():
        raise FileNotFoundError(SELECTION_CSV)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    with SELECTION_CSV.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 20:
        raise RuntimeError(
            f"Expected 20 selected samples, found {len(rows)}"
        )

    audit_rows: List[Dict[str, str]] = []
    failures: List[str] = []

    for index, row in enumerate(rows, start=1):
        identity = (
            f"{row['dataset']}/"
            f"{row['class_name']}/"
            f"{row['sample_stem']}"
        )

        try:
            audit = process_row(row)
            audit_rows.append(audit)
            print(f"[{index:02d}/20] PASS {identity}")
        except Exception as exc:
            failures.append(f"{identity}: {exc}")
            print(f"[{index:02d}/20] FAIL {identity}: {exc}")

    fieldnames = [
        "dataset",
        "class_name",
        "sample_stem",
        "input_points",
        "output_points",
        "original_output_points",
        "generated_output_points",
        "gt_normal_points",
        "gt_anomaly_points",
        "prefix_match",
        "ply_count",
        "output_directory",
        "status",
    ]

    with AUDIT_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit_rows)

    write_readme()

    actual_ply_count = len(list(OUTPUT_ROOT.rglob("*.ply")))

    log_lines = [
        "===== PC2-AD PAPER VISUALIZATION PLY AUDIT =====",
        f"selection_csv={SELECTION_CSV}",
        f"class_count={len(audit_rows)}",
        f"ply_count={actual_ply_count}",
        f"failed={len(failures)}",
        "",
    ]

    if failures:
        log_lines.append("===== FAILURES =====")
        log_lines.extend(failures)
        log_lines.append("")
        log_lines.append("STATUS=FAIL")
    else:
        expected_ply_count = 20 * 4

        if actual_ply_count != expected_ply_count:
            log_lines.append(
                f"Expected {expected_ply_count} PLY files, "
                f"found {actual_ply_count}"
            )
            log_lines.append("STATUS=FAIL")
            failures.append("PLY count mismatch")
        else:
            log_lines.append("STATUS=PASS")

    AUDIT_LOG.write_text(
        "\n".join(log_lines) + "\n",
        encoding="utf-8",
    )

    print("")
    print(f"OUTPUT={OUTPUT_ROOT}")
    print(f"AUDIT_CSV={AUDIT_CSV}")
    print(f"AUDIT_LOG={AUDIT_LOG}")
    print(f"CLASS_COUNT={len(audit_rows)}")
    print(f"PLY_COUNT={actual_ply_count}")
    print(f"FAILED={len(failures)}")

    if failures:
        print("STATUS=FAIL")
        raise SystemExit(1)

    print("STATUS=PASS")


if __name__ == "__main__":
    main()