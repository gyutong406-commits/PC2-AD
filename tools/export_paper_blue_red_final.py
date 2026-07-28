from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d

try:
    from scipy.spatial import cKDTree
except ImportError as exc:
    raise RuntimeError(
        "缺少 scipy，无法进行 GT 最近邻投影。"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SELECTION_CSV = (
    PROJECT_ROOT
    / "results/visualization/paper/paper_selection.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results/visualization/paper/blue_red_final"
)

CLOUD_DIR = OUTPUT_ROOT / "cloudcompare"
AUDIT_DIR = OUTPUT_ROOT / "audit"
AUDIT_CSV = AUDIT_DIR / "blue_red_export_audit.csv"
AUDIT_LOG = AUDIT_DIR / "blue_red_export_audit.log"
README_PATH = OUTPUT_ROOT / "README.txt"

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

# 从参考图片中确认的最终统一颜色。
NORMAL_RGB = np.asarray([2, 1, 183], dtype=np.uint8)
ANOMALY_RGB = np.asarray([163, 38, 45], dtype=np.uint8)

PRESERVED_POINT_TOLERANCE = 1.0e-5

PLY_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
)

AUDIT_FIELDS = [
    "order",
    "dataset",
    "class_name",
    "sample_stem",
    "status",
    "input_points",
    "output_points",
    "gt_points",
    "generated_points",
    "input_anomaly_points",
    "output_anomaly_points",
    "generated_anomaly_points",
    "gt_anomaly_points",
    "gt_delimiter",
    "preserved_max_distance",
    "generated_nn_mean",
    "generated_nn_p95",
    "generated_nn_max",
    "input_ply",
    "output_ply",
    "gt_ply",
    "error",
]


def read_point_cloud(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"点云必须是 N×3：{path}, shape={points.shape}"
        )

    if len(points) == 0:
        raise ValueError(f"点云为空：{path}")

    if not np.isfinite(points).all():
        raise ValueError(f"点云包含 NaN 或 Inf：{path}")

    return points


def read_binary_vector(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)

    values = np.asarray(np.load(path)).reshape(-1)

    if len(values) == 0:
        raise ValueError(f"标签或掩码为空：{path}")

    unique_values = set(np.unique(values).tolist())

    if not unique_values.issubset({0, 1, False, True}):
        raise ValueError(
            f"要求二值 0/1：{path}, unique={sorted(unique_values)}"
        )

    return (values > 0).astype(np.uint8)


def get_gt_path(
    dataset: str,
    class_name: str,
    sample_stem: str,
) -> Path:
    if dataset == "anomaly_shapenet_pcd":
        return (
            ANOMALY_SHAPENET_ROOT
            / "pcd"
            / class_name
            / "GT"
            / f"{sample_stem}.txt"
        )

    if dataset == "anomaly_shapenet_new_pcd":
        return (
            ANOMALY_SHAPENET_ROOT
            / "new_pcd"
            / class_name
            / "GT"
            / f"{sample_stem}.txt"
        )

    if dataset == "real3d_ad":
        return (
            REAL3D_ROOT
            / class_name
            / "gt"
            / f"{sample_stem}.txt"
        )

    raise ValueError(f"未知数据集：{dataset}")


def detect_delimiter(path: Path) -> Tuple[object, str]:
    with path.open("r", encoding="utf-8", errors="replace") as file:
        for line in file:
            stripped = line.strip()

            if not stripped:
                continue

            if "," in stripped:
                return ",", "comma"

            return None, "whitespace"

    raise ValueError(f"GT 文件为空：{path}")


def read_gt_file(
    path: Path,
) -> Tuple[np.ndarray, np.ndarray, str]:
    if not path.is_file():
        raise FileNotFoundError(path)

    delimiter, delimiter_name = detect_delimiter(path)

    data = np.asarray(
        np.loadtxt(
            path,
            delimiter=delimiter,
            dtype=np.float64,
        )
    )

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError(
            f"GT 必须至少包含 X,Y,Z,label 四列："
            f"{path}, shape={data.shape}"
        )

    xyz = np.asarray(data[:, :3], dtype=np.float64)
    raw_labels = np.asarray(data[:, 3]).reshape(-1)

    if len(xyz) == 0:
        raise ValueError(f"GT 文件无点：{path}")

    if not np.isfinite(xyz).all():
        raise ValueError(f"GT XYZ 包含 NaN 或 Inf：{path}")

    if not np.isfinite(raw_labels).all():
        raise ValueError(f"GT 标签包含 NaN 或 Inf：{path}")

    labels = (raw_labels > 0.5).astype(np.uint8)

    return xyz, labels, delimiter_name


def labels_to_colors(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).reshape(-1)

    colors = np.repeat(
        NORMAL_RGB.reshape(1, 3),
        len(labels),
        axis=0,
    )

    colors[labels > 0] = ANOMALY_RGB

    return np.asarray(colors, dtype=np.uint8)


def write_binary_ply(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray,
) -> None:
    points = np.asarray(points)
    colors = np.asarray(colors)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"PLY 点坐标必须是 N×3：shape={points.shape}"
        )

    if colors.shape != (len(points), 3):
        raise ValueError(
            f"PLY 颜色形状错误：points={points.shape}, "
            f"colors={colors.shape}"
        )

    allowed_colors = {
        tuple(NORMAL_RGB.tolist()),
        tuple(ANOMALY_RGB.tolist()),
    }

    actual_colors = {
        tuple(row.tolist())
        for row in np.unique(colors, axis=0)
    }

    if not actual_colors.issubset(allowed_colors):
        raise ValueError(
            f"出现未授权颜色：{actual_colors}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    vertices = np.empty(len(points), dtype=PLY_DTYPE)

    vertices["x"] = points[:, 0].astype(np.float32)
    vertices["y"] = points[:, 1].astype(np.float32)
    vertices["z"] = points[:, 2].astype(np.float32)
    vertices["red"] = colors[:, 0]
    vertices["green"] = colors[:, 1]
    vertices["blue"] = colors[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment PC2-AD paper blue-red visualization\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    with path.open("wb") as file:
        file.write(header)
        vertices.tofile(file)

    expected_size = len(header) + vertices.nbytes
    actual_size = path.stat().st_size

    if actual_size != expected_size:
        raise IOError(
            f"PLY 文件大小异常：{path}, "
            f"expected={expected_size}, actual={actual_size}"
        )


def nearest_gt_labels(
    gt_xyz: np.ndarray,
    gt_labels: np.ndarray,
    query_xyz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(query_xyz) == 0:
        return (
            np.empty((0,), dtype=np.uint8),
            np.empty((0,), dtype=np.float64),
        )

    tree = cKDTree(gt_xyz)

    try:
        distances, indices = tree.query(
            query_xyz,
            k=1,
            workers=-1,
        )
    except TypeError:
        distances, indices = tree.query(
            query_xyz,
            k=1,
        )

    distances = np.asarray(distances).reshape(-1)
    indices = np.asarray(indices).reshape(-1)

    projected_labels = gt_labels[indices].astype(np.uint8)

    return projected_labels, distances


def safe_distance_stats(
    distances: np.ndarray,
) -> Tuple[float, float, float]:
    distances = np.asarray(distances).reshape(-1)

    if len(distances) == 0:
        return 0.0, 0.0, 0.0

    return (
        float(np.mean(distances)),
        float(np.percentile(distances, 95)),
        float(np.max(distances)),
    )


def process_one(
    order: int,
    row: Dict[str, str],
) -> Dict[str, object]:
    result: Dict[str, object] = {
        field: ""
        for field in AUDIT_FIELDS
    }

    dataset = row["dataset"].strip()
    class_name = row["class_name"].strip()
    sample_stem = row["sample_stem"].strip()

    result.update(
        {
            "order": order,
            "dataset": dataset,
            "class_name": class_name,
            "sample_stem": sample_stem,
            "status": "FAIL",
        }
    )

    try:
        test_input_path = Path(row["test_input"].strip())
        test_output_path = Path(row["test_output"].strip())
        projected_gt_path = Path(row["gt_projected"].strip())
        input_mask_path = Path(row["is_input_point"].strip())
        gt_path = get_gt_path(
            dataset,
            class_name,
            sample_stem,
        )

        input_xyz = read_point_cloud(test_input_path)
        output_xyz = read_point_cloud(test_output_path)

        projected_gt = read_binary_vector(projected_gt_path)
        is_input_point = read_binary_vector(input_mask_path)

        gt_xyz, gt_labels, gt_delimiter = read_gt_file(gt_path)

        if len(input_xyz) != len(projected_gt):
            raise ValueError(
                "test_input 点数与 gt_projected 长度不一致："
                f"{len(input_xyz)} != {len(projected_gt)}"
            )

        if len(output_xyz) != len(is_input_point):
            raise ValueError(
                "test_output 点数与 is_input_point 长度不一致："
                f"{len(output_xyz)} != {len(is_input_point)}"
            )

        input_positions = np.flatnonzero(is_input_point == 1)
        generated_positions = np.flatnonzero(is_input_point == 0)

        if len(input_positions) != len(input_xyz):
            raise ValueError(
                "is_input_point 中输入点数量不正确："
                f"{len(input_positions)} != {len(input_xyz)}"
            )

        output_input_xyz = output_xyz[input_positions]

        preserved_distances = np.linalg.norm(
            output_input_xyz - input_xyz,
            axis=1,
        )

        preserved_max_distance = float(
            np.max(preserved_distances)
        )

        if preserved_max_distance > PRESERVED_POINT_TOLERANCE:
            raise ValueError(
                "test_output 中输入点顺序或坐标未保持："
                f"max_distance={preserved_max_distance:.9g}"
            )

        # Input：test_input + gt_projected。
        input_labels = projected_gt.copy()

        # Output：
        # 原始输入点严格继承 gt_projected；
        # 新增点通过 GT XYZ 最近邻投影标签。
        output_labels = np.zeros(
            len(output_xyz),
            dtype=np.uint8,
        )

        output_labels[input_positions] = projected_gt

        generated_labels, generated_distances = nearest_gt_labels(
            gt_xyz=gt_xyz,
            gt_labels=gt_labels,
            query_xyz=output_xyz[generated_positions],
        )

        output_labels[generated_positions] = generated_labels

        generated_nn_mean, generated_nn_p95, generated_nn_max = (
            safe_distance_stats(generated_distances)
        )

        input_colors = labels_to_colors(input_labels)
        output_colors = labels_to_colors(output_labels)
        gt_colors = labels_to_colors(gt_labels)

        sample_dir = (
            CLOUD_DIR
            / (
                f"{order:02d}_"
                f"{dataset}__{class_name}__{sample_stem}"
            )
        )

        input_ply = sample_dir / "01_input_blue_red.ply"
        output_ply = sample_dir / "02_output_blue_red.ply"
        gt_ply = sample_dir / "03_gt_blue_red.ply"

        write_binary_ply(
            input_ply,
            input_xyz,
            input_colors,
        )

        write_binary_ply(
            output_ply,
            output_xyz,
            output_colors,
        )

        write_binary_ply(
            gt_ply,
            gt_xyz,
            gt_colors,
        )

        result.update(
            {
                "status": "PASS",
                "input_points": len(input_xyz),
                "output_points": len(output_xyz),
                "gt_points": len(gt_xyz),
                "generated_points": len(generated_positions),
                "input_anomaly_points": int(
                    np.count_nonzero(input_labels)
                ),
                "output_anomaly_points": int(
                    np.count_nonzero(output_labels)
                ),
                "generated_anomaly_points": int(
                    np.count_nonzero(generated_labels)
                ),
                "gt_anomaly_points": int(
                    np.count_nonzero(gt_labels)
                ),
                "gt_delimiter": gt_delimiter,
                "preserved_max_distance": (
                    f"{preserved_max_distance:.12g}"
                ),
                "generated_nn_mean": (
                    f"{generated_nn_mean:.12g}"
                ),
                "generated_nn_p95": (
                    f"{generated_nn_p95:.12g}"
                ),
                "generated_nn_max": (
                    f"{generated_nn_max:.12g}"
                ),
                "input_ply": str(input_ply),
                "output_ply": str(output_ply),
                "gt_ply": str(gt_ply),
                "error": "",
            }
        )

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def write_readme() -> None:
    content = f"""PC2-AD paper visualization: final blue-red version

Color definition
----------------
Normal:
  RGB = ({NORMAL_RGB[0]}, {NORMAL_RGB[1]}, {NORMAL_RGB[2]})
  HEX = #0201B7

Anomaly:
  RGB = ({ANOMALY_RGB[0]}, {ANOMALY_RGB[1]}, {ANOMALY_RGB[2]})
  HEX = #A3262D

Per-class files
---------------
01_input_blue_red.ply
  Geometry: PC2-AD test_input
  Label: gt_projected

02_output_blue_red.ply
  Geometry: PC2-AD test_output
  Preserved input points: gt_projected
  Generated points: nearest-neighbor projection from GT XYZ

03_gt_blue_red.ply
  Geometry: first three columns of original GT text
  Label: fourth column of original GT text

Important
---------
The projected labels on generated Output points are used only for
qualitative visualization. They are not used for point-level evaluation.
"""

    README_PATH.write_text(
        content,
        encoding="utf-8",
    )


def main() -> None:
    if not SELECTION_CSV.is_file():
        raise FileNotFoundError(SELECTION_CSV)

    if CLOUD_DIR.exists():
        shutil.rmtree(CLOUD_DIR)

    if AUDIT_DIR.exists():
        shutil.rmtree(AUDIT_DIR)

    CLOUD_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        SELECTION_CSV,
        OUTPUT_ROOT / "paper_selection.csv",
    )

    write_readme()

    with SELECTION_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 20:
        raise ValueError(
            f"paper_selection.csv 必须正好包含 20 个样本，"
            f"当前为 {len(rows)}"
        )

    results: List[Dict[str, object]] = []

    for order, row in enumerate(rows, start=1):
        key = (
            f"{row['dataset']} | "
            f"{row['class_name']} | "
            f"{row['sample_stem']}"
        )

        print(
            f"[{order:02d}/20] START | {key}",
            flush=True,
        )

        result = process_one(order, row)
        results.append(result)

        print(
            f"[{order:02d}/20] "
            f"{result['status']} | {key} | "
            f"{result['error']}",
            flush=True,
        )

    with AUDIT_CSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=AUDIT_FIELDS,
        )
        writer.writeheader()
        writer.writerows(results)

    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    failed = len(results) - passed
    ply_count = len(list(CLOUD_DIR.rglob("*.ply")))

    dataset_counts: Dict[str, int] = {}
    dataset_passed: Dict[str, int] = {}

    for result in results:
        dataset = str(result["dataset"])

        dataset_counts[dataset] = (
            dataset_counts.get(dataset, 0) + 1
        )

        if result["status"] == "PASS":
            dataset_passed[dataset] = (
                dataset_passed.get(dataset, 0) + 1
            )

    final_pass = (
        len(results) == 20
        and passed == 20
        and failed == 0
        and ply_count == 60
    )

    log_lines = [
        "===== FINAL BLUE-RED PLY EXPORT =====",
        f"SELECTION_CSV={SELECTION_CSV}",
        f"OUTPUT_ROOT={OUTPUT_ROOT}",
        "NORMAL_RGB=2,1,183",
        "NORMAL_HEX=#0201B7",
        "ANOMALY_RGB=163,38,45",
        "ANOMALY_HEX=#A3262D",
        f"TOTAL_SAMPLES={len(results)}",
        f"PASSED={passed}",
        f"FAILED={failed}",
        f"PLY_COUNT={ply_count}",
        "",
    ]

    for dataset in sorted(dataset_counts):
        log_lines.append(
            f"{dataset}="
            f"{dataset_passed.get(dataset, 0)}"
            f"/{dataset_counts[dataset]}"
        )

    log_lines.append("")

    for result in results:
        log_lines.append(
            "{status} | {order} | {dataset} | "
            "{class_name} | {sample_stem} | "
            "input={input_points} | "
            "output={output_points} | "
            "gt={gt_points} | "
            "generated={generated_points} | "
            "input_anomaly={input_anomaly_points} | "
            "output_anomaly={output_anomaly_points} | "
            "gt_anomaly={gt_anomaly_points} | "
            "error={error}".format(**result)
        )

    log_lines.extend(
        [
            "",
            f"AUDIT_CSV={AUDIT_CSV}",
            f"STATUS={'PASS' if final_pass else 'FAIL'}",
        ]
    )

    AUDIT_LOG.write_text(
        "\n".join(log_lines) + "\n",
        encoding="utf-8",
    )

    print("")
    print(AUDIT_LOG.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()