from __future__ import annotations

import csv
import html
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    ROOT
    / "results"
    / "visualization"
    / "selected_samples.csv"
)

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "visualization"
)

INDEX_PATH = OUTPUT_ROOT / "index.html"
PLOTLY_JS_PATH = OUTPUT_ROOT / "plotly.min.js"
AUDIT_LOG_PATH = OUTPUT_ROOT / "render_audit.log"

MAX_INPUT_DISPLAY = 18000
MAX_OUTPUT_INPUT_DISPLAY = 6000
MAX_GENERATED_DISPLAY = 12000

NORMAL_COLOR = "#2E86DE"
ANOMALY_COLOR = "#E74C3C"
GENERATED_COLOR = "#AAB2BD"

CAMERA = {
    "eye": {
        "x": 1.45,
        "y": 1.45,
        "z": 1.15,
    }
}


def read_pcd(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)

    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(
        pcd.points,
        dtype=np.float32,
    )

    if (
        points.ndim != 2
        or points.shape[1] != 3
        or points.shape[0] == 0
    ):
        raise ValueError(
            f"Invalid point cloud shape {points.shape}: {path}"
        )

    if not np.isfinite(points).all():
        raise ValueError(
            f"Point cloud contains NaN/Inf: {path}"
        )

    return points


def read_array(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)

    array = np.asarray(np.load(path)).reshape(-1)

    if not np.isfinite(array).all():
        raise ValueError(
            f"Array contains NaN/Inf: {path}"
        )

    return array


def evenly_sample_indices(
    indices: np.ndarray,
    limit: int,
) -> np.ndarray:
    indices = np.asarray(
        indices,
        dtype=np.int64,
    ).reshape(-1)

    if indices.size <= limit:
        return indices

    positions = np.linspace(
        0,
        indices.size - 1,
        num=limit,
        dtype=np.int64,
    )

    return indices[positions]


def sample_binary_labels(
    labels: np.ndarray,
    limit: int,
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels).reshape(-1)

    anomaly_indices = np.flatnonzero(labels > 0)
    normal_indices = np.flatnonzero(labels <= 0)

    if labels.size <= limit:
        return normal_indices, anomaly_indices

    anomaly_limit = min(
        anomaly_indices.size,
        max(1, limit // 3),
    )

    selected_anomaly = evenly_sample_indices(
        anomaly_indices,
        anomaly_limit,
    )

    remaining = max(
        0,
        limit - selected_anomaly.size,
    )

    selected_normal = evenly_sample_indices(
        normal_indices,
        remaining,
    )

    return selected_normal, selected_anomaly


def scatter_trace(
    points: np.ndarray,
    name: str,
    color: str,
    size: float,
    showlegend: bool,
    legendgroup: str,
    opacity: float = 1.0,
) -> go.Scatter3d:
    return go.Scatter3d(
        x=points[:, 0] if points.size else [],
        y=points[:, 1] if points.size else [],
        z=points[:, 2] if points.size else [],
        mode="markers",
        name=name,
        legendgroup=legendgroup,
        showlegend=showlegend,
        marker={
            "size": size,
            "color": color,
            "opacity": opacity,
        },
        hoverinfo="skip",
    )


def add_input_panel(
    figure: go.Figure,
    points: np.ndarray,
    gt: np.ndarray,
    row: int,
    col: int,
    showlegend: bool,
) -> None:
    normal_idx, anomaly_idx = sample_binary_labels(
        gt,
        MAX_INPUT_DISPLAY,
    )

    figure.add_trace(
        scatter_trace(
            points[normal_idx],
            name="Normal input point",
            color=NORMAL_COLOR,
            size=2.2,
            showlegend=showlegend,
            legendgroup="normal_input",
            opacity=0.90,
        ),
        row=row,
        col=col,
    )

    figure.add_trace(
        scatter_trace(
            points[anomaly_idx],
            name="Anomalous input point",
            color=ANOMALY_COLOR,
            size=4.0,
            showlegend=showlegend,
            legendgroup="anomaly_input",
            opacity=1.0,
        ),
        row=row,
        col=col,
    )


def add_gt_panel(
    figure: go.Figure,
    points: np.ndarray,
    gt: np.ndarray,
    row: int,
    col: int,
) -> None:
    normal_idx, anomaly_idx = sample_binary_labels(
        gt,
        MAX_INPUT_DISPLAY,
    )

    figure.add_trace(
        scatter_trace(
            points[normal_idx],
            name="GT normal",
            color="#B0B7C3",
            size=2.2,
            showlegend=False,
            legendgroup="gt_normal",
            opacity=0.75,
        ),
        row=row,
        col=col,
    )

    figure.add_trace(
        scatter_trace(
            points[anomaly_idx],
            name="GT anomaly",
            color=ANOMALY_COLOR,
            size=4.4,
            showlegend=False,
            legendgroup="gt_anomaly",
            opacity=1.0,
        ),
        row=row,
        col=col,
    )


def add_output_panel(
    figure: go.Figure,
    output_points: np.ndarray,
    output_mask: np.ndarray,
    gt: np.ndarray,
    row: int,
    col: int,
    showlegend: bool,
) -> None:
    input_positions = np.flatnonzero(
        output_mask > 0
    )
    generated_positions = np.flatnonzero(
        output_mask <= 0
    )

    if input_positions.size != gt.size:
        raise ValueError(
            "Input-mask count does not match GT length: "
            f"mask_input={input_positions.size}, "
            f"gt={gt.size}"
        )

    input_labels = np.asarray(gt).reshape(-1)

    normal_local, anomaly_local = sample_binary_labels(
        input_labels,
        MAX_OUTPUT_INPUT_DISPLAY,
    )

    normal_positions = input_positions[normal_local]
    anomaly_positions = input_positions[anomaly_local]

    generated_positions = evenly_sample_indices(
        generated_positions,
        MAX_GENERATED_DISPLAY,
    )

    figure.add_trace(
        scatter_trace(
            output_points[generated_positions],
            name="PC²-AD generated point",
            color=GENERATED_COLOR,
            size=1.8,
            showlegend=showlegend,
            legendgroup="generated",
            opacity=0.55,
        ),
        row=row,
        col=col,
    )

    figure.add_trace(
        scatter_trace(
            output_points[normal_positions],
            name="Normal input point",
            color=NORMAL_COLOR,
            size=2.4,
            showlegend=False,
            legendgroup="normal_input",
            opacity=0.95,
        ),
        row=row,
        col=col,
    )

    figure.add_trace(
        scatter_trace(
            output_points[anomaly_positions],
            name="Anomalous input point",
            color=ANOMALY_COLOR,
            size=4.2,
            showlegend=False,
            legendgroup="anomaly_input",
            opacity=1.0,
        ),
        row=row,
        col=col,
    )


def validate_sample(
    input_points: np.ndarray,
    output_points: np.ndarray,
    gt: np.ndarray,
    output_mask: np.ndarray,
    row_data: Dict[str, str],
) -> None:
    if input_points.shape[0] != gt.size:
        raise ValueError(
            f"test_input/GT mismatch for "
            f"{row_data['dataset']}/"
            f"{row_data['class_name']}/"
            f"{row_data['sample_stem']}: "
            f"{input_points.shape[0]} != {gt.size}"
        )

    if output_points.shape[0] != output_mask.size:
        raise ValueError(
            f"test_output/mask mismatch for "
            f"{row_data['dataset']}/"
            f"{row_data['class_name']}/"
            f"{row_data['sample_stem']}: "
            f"{output_points.shape[0]} != "
            f"{output_mask.size}"
        )

    input_count = int(
        np.count_nonzero(output_mask > 0)
    )

    if input_count != input_points.shape[0]:
        raise ValueError(
            f"is_input_point count mismatch for "
            f"{row_data['dataset']}/"
            f"{row_data['class_name']}/"
            f"{row_data['sample_stem']}: "
            f"{input_count} != "
            f"{input_points.shape[0]}"
        )


def load_sample(
    row_data: Dict[str, str],
) -> Dict[str, object]:
    input_path = Path(row_data["test_input"])
    output_path = Path(row_data["test_output"])
    gt_path = Path(row_data["gt_projected"])
    mask_path = Path(row_data["is_input_point"])

    input_points = read_pcd(input_path)
    output_points = read_pcd(output_path)
    gt = read_array(gt_path)
    output_mask = read_array(mask_path)

    validate_sample(
        input_points,
        output_points,
        gt,
        output_mask,
        row_data,
    )

    return {
        "row": row_data,
        "input_points": input_points,
        "output_points": output_points,
        "gt": gt,
        "output_mask": output_mask,
    }


def configure_scenes(
    figure: go.Figure,
) -> None:
    common_scene = {
        "aspectmode": "data",
        "camera": CAMERA,
        "xaxis": {
            "visible": False,
            "showgrid": False,
            "zeroline": False,
        },
        "yaxis": {
            "visible": False,
            "showgrid": False,
            "zeroline": False,
        },
        "zaxis": {
            "visible": False,
            "showgrid": False,
            "zeroline": False,
        },
        "bgcolor": "#FFFFFF",
    }

    for index in range(1, 7):
        scene_name = (
            "scene"
            if index == 1
            else f"scene{index}"
        )

        figure.layout[scene_name].update(
            common_scene
        )


def render_class_page(
    dataset_name: str,
    class_name: str,
    normal_row: Dict[str, str],
    anomaly_row: Dict[str, str],
) -> Tuple[Path, List[str]]:
    normal = load_sample(normal_row)
    anomaly = load_sample(anomaly_row)

    subplot_titles = [
        "Normal · test_input",
        "Normal · test_output",
        "Normal · GT",
        "Anomaly · test_input",
        "Anomaly · test_output",
        "Anomaly · GT",
    ]

    figure = make_subplots(
        rows=2,
        cols=3,
        specs=[
            [
                {"type": "scene"},
                {"type": "scene"},
                {"type": "scene"},
            ],
            [
                {"type": "scene"},
                {"type": "scene"},
                {"type": "scene"},
            ],
        ],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.015,
        vertical_spacing=0.08,
    )

    add_input_panel(
        figure,
        normal["input_points"],
        normal["gt"],
        row=1,
        col=1,
        showlegend=True,
    )

    add_output_panel(
        figure,
        normal["output_points"],
        normal["output_mask"],
        normal["gt"],
        row=1,
        col=2,
        showlegend=True,
    )

    add_gt_panel(
        figure,
        normal["input_points"],
        normal["gt"],
        row=1,
        col=3,
    )

    add_input_panel(
        figure,
        anomaly["input_points"],
        anomaly["gt"],
        row=2,
        col=1,
        showlegend=False,
    )

    add_output_panel(
        figure,
        anomaly["output_points"],
        anomaly["output_mask"],
        anomaly["gt"],
        row=2,
        col=2,
        showlegend=False,
    )

    add_gt_panel(
        figure,
        anomaly["input_points"],
        anomaly["gt"],
        row=2,
        col=3,
    )

    configure_scenes(figure)

    normal_stem = normal_row["sample_stem"]
    anomaly_stem = anomaly_row["sample_stem"]
    anomaly_count = int(
        np.count_nonzero(
            np.asarray(anomaly["gt"]) > 0
        )
    )

    figure.update_layout(
        title={
            "text": (
                f"PC²-AD Visualization — "
                f"{dataset_name} / {class_name}"
            ),
            "x": 0.5,
            "xanchor": "center",
        },
        height=980,
        margin={
            "l": 5,
            "r": 5,
            "t": 95,
            "b": 10,
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": 1.03,
            "yanchor": "bottom",
        },
    )

    figure_html = figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
            "modeBarButtonsToRemove": [
                "select2d",
                "lasso2d",
            ],
        },
    )

    dataset_dir = OUTPUT_ROOT / dataset_name
    dataset_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = dataset_dir / f"{class_name}.html"

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(dataset_name)} / {html.escape(class_name)}</title>
<script src="../plotly.min.js"></script>
<style>
body {{
    margin: 0;
    background: #f4f6f8;
    color: #202124;
    font-family: Arial, Helvetica, sans-serif;
}}
header {{
    padding: 14px 22px;
    background: #ffffff;
    border-bottom: 1px solid #dfe3e8;
}}
header a {{
    color: #1a73e8;
    text-decoration: none;
}}
.meta {{
    margin-top: 7px;
    color: #5f6368;
    font-size: 13px;
}}
.viewer {{
    margin: 12px;
    background: #ffffff;
    border: 1px solid #dfe3e8;
}}
</style>
</head>
<body>
<header>
<a href="../index.html">← Back to index</a>
<div class="meta">
Dataset: {html.escape(dataset_name)}
&nbsp;|&nbsp;
Class: {html.escape(class_name)}
&nbsp;|&nbsp;
Normal sample: {html.escape(normal_stem)}
&nbsp;|&nbsp;
Anomaly sample: {html.escape(anomaly_stem)}
&nbsp;|&nbsp;
Anomalous GT points: {anomaly_count}
</div>
</header>
<div class="viewer">
{figure_html}
</div>
</body>
</html>
"""

    output_path.write_text(
        page,
        encoding="utf-8",
    )

    audit_lines = [
        (
            f"{dataset_name}/{class_name}: "
            f"normal={normal_stem}, "
            f"anomaly={anomaly_stem}, "
            f"anomaly_gt={anomaly_count}, "
            f"html={output_path}"
        )
    ]

    return output_path, audit_lines


def read_selected_rows() -> List[Dict[str, str]]:
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(INPUT_CSV)

    with INPUT_CSV.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 128:
        raise ValueError(
            f"Expected 128 selected rows, got {len(rows)}"
        )

    return rows


def build_index(
    generated_pages: Dict[str, List[Tuple[str, Path]]],
) -> None:
    sections = []

    for dataset_name in sorted(generated_pages):
        links = []

        for class_name, page_path in sorted(
            generated_pages[dataset_name]
        ):
            relative_path = page_path.relative_to(
                OUTPUT_ROOT
            )

            links.append(
                f'<a class="card" href="{html.escape(str(relative_path))}">'
                f"{html.escape(class_name)}"
                f"</a>"
            )

        sections.append(
            f"""
<section>
<h2>{html.escape(dataset_name)}</h2>
<div class="grid">
{''.join(links)}
</div>
</section>
"""
        )

    index_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PC²-AD Visualization Index</title>
<style>
body {{
    margin: 0;
    background: #f4f6f8;
    color: #202124;
    font-family: Arial, Helvetica, sans-serif;
}}
header {{
    padding: 24px 32px;
    background: #ffffff;
    border-bottom: 1px solid #dfe3e8;
}}
main {{
    padding: 20px 32px 40px 32px;
}}
section {{
    margin-bottom: 30px;
}}
h1, h2 {{
    margin-top: 0;
}}
.description {{
    color: #5f6368;
    line-height: 1.5;
}}
.grid {{
    display: grid;
    grid-template-columns:
        repeat(auto-fill, minmax(150px, 1fr));
    gap: 10px;
}}
.card {{
    padding: 13px 15px;
    background: #ffffff;
    border: 1px solid #dfe3e8;
    border-radius: 6px;
    color: #1a73e8;
    text-decoration: none;
}}
.card:hover {{
    border-color: #1a73e8;
    box-shadow: 0 1px 4px rgba(0,0,0,0.12);
}}
</style>
</head>
<body>
<header>
<h1>PC²-AD Point-Cloud Visualization</h1>
<div class="description">
64 classes · one normal sample and one anomalous sample per class ·
test_input / test_output / projected GT
</div>
</header>
<main>
{''.join(sections)}
</main>
</body>
</html>
"""

    INDEX_PATH.write_text(
        index_html,
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOTLY_JS_PATH.write_text(
        get_plotlyjs(),
        encoding="utf-8",
    )

    rows = read_selected_rows()

    grouped: Dict[
        Tuple[str, str],
        Dict[str, Dict[str, str]],
    ] = defaultdict(dict)

    for row in rows:
        key = (
            row["dataset"],
            row["class_name"],
        )

        sample_type = row["sample_type"]

        if sample_type in grouped[key]:
            raise ValueError(
                f"Duplicate sample type for {key}: "
                f"{sample_type}"
            )

        grouped[key][sample_type] = row

    if len(grouped) != 64:
        raise ValueError(
            f"Expected 64 classes, got {len(grouped)}"
        )

    generated_pages: Dict[
        str,
        List[Tuple[str, Path]],
    ] = defaultdict(list)

    audit_lines = [
        "===== PC2-AD VISUALIZATION RENDER AUDIT =====",
        f"input_csv={INPUT_CSV}",
        f"classes={len(grouped)}",
        "",
    ]

    for (
        dataset_name,
        class_name,
    ), sample_rows in sorted(grouped.items()):
        if set(sample_rows) != {
            "normal",
            "anomaly",
        }:
            raise ValueError(
                f"Missing normal/anomaly sample: "
                f"{dataset_name}/{class_name}"
            )

        page_path, class_audit = render_class_page(
            dataset_name=dataset_name,
            class_name=class_name,
            normal_row=sample_rows["normal"],
            anomaly_row=sample_rows["anomaly"],
        )

        generated_pages[dataset_name].append(
            (class_name, page_path)
        )

        audit_lines.extend(class_audit)

        print(
            f"[PASS] {dataset_name}/{class_name}"
        )

    build_index(generated_pages)

    html_count = sum(
        len(pages)
        for pages in generated_pages.values()
    )

    audit_lines.extend(
        [
            "",
            "===== SUMMARY =====",
            f"dataset_count={len(generated_pages)}",
            f"class_html_count={html_count}",
            f"index={INDEX_PATH}",
            f"plotly_js={PLOTLY_JS_PATH}",
            "status=PASS",
        ]
    )

    AUDIT_LOG_PATH.write_text(
        "\n".join(audit_lines) + "\n",
        encoding="utf-8",
    )

    print(f"INDEX={INDEX_PATH}")
    print(f"LOG={AUDIT_LOG_PATH}")
    print(f"CLASS_HTML={html_count}")
    print("STATUS=PASS")


if __name__ == "__main__":
    main()