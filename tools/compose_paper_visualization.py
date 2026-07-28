from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "results" / "visualization" / "paper" / "blue_red_final"

# 已经完成“只保留蓝红点、统一高度”的 60 张图
PANEL_ROOT = (
    ROOT
    / "figure_colored_points_only"
    / "normalized_panels"
)

OUTPUT_DIR = (
    ROOT
    / "figure_colored_points_only_whitebg_labeled"
)

OUTPUT_PNG = (
    OUTPUT_DIR
    / "pc2ad_visualization_6x10_whitebg_labeled.png"
)

OUTPUT_PDF = (
    OUTPUT_DIR
    / "pc2ad_visualization_6x10_whitebg_labeled.pdf"
)

OUTPUT_LOG = (
    OUTPUT_DIR
    / "compose_whitebg_labeled.log"
)

PANEL_FILES = [
    "input.png",
    "output.png",
    "gt.png",
]

ROW_LABELS = [
    "Original",
    "Output",
    "GT",
]

BACKGROUND = (255, 255, 255)
TEXT_COLOR = (0, 0, 0)

# 左侧旋转行标签区域
LEFT_LABEL_WIDTH = 380

# 每组类别名称区域的高度
TITLE_HEIGHT = 280

# 两个十类组之间的白色距离
GROUP_GAP = 160

# 小图之间的白色间距
COLUMN_GAP = 8
ROW_GAP = 8

# 整张图四周留白
OUTER_PAD_LEFT = 30
OUTER_PAD_RIGHT = 30
OUTER_PAD_TOP = 24
OUTER_PAD_BOTTOM = 24

# 类别名字体会在这个范围内自动适应
CLASS_FONT_MAX_SIZE = 144
CLASS_FONT_MIN_SIZE = 92

# 左侧旋转文字字体
ROW_FONT_SIZE = 124

# 文字与标题单元格左右边缘的距离
TITLE_HORIZONTAL_PADDING = 14


def folder_sort_key(path: Path) -> Tuple[int, str]:
    """
    按目录开头的 01、02、...、20 排序。
    """
    prefix = path.name.split("_", 1)[0]

    try:
        return int(prefix), path.name
    except ValueError:
        return 10**9, path.name


def parse_folder_name(folder_name: str) -> Dict[str, str]:
    """
    解析目录名：

    01_anomaly_shapenet_new_pcd__cap2__cap2_bending0
    """

    first_split = folder_name.split("_", 1)

    if len(first_split) != 2:
        raise ValueError(
            f"目录名格式错误：{folder_name}"
        )

    order_text, remaining = first_split
    parts = remaining.split("__")

    if len(parts) != 3:
        raise ValueError(
            f"目录名格式错误：{folder_name}"
        )

    dataset, class_name, sample_stem = parts

    return {
        "order": order_text,
        "dataset": dataset,
        "class_name": class_name,
        "sample_stem": sample_stem,
    }


def font_candidates() -> List[Path]:
    """
    优先使用接近论文 Times New Roman 的衬线粗体。
    """

    return [
        Path(
            "/usr/share/fonts/truetype/msttcorefonts/"
            "timesbd.ttf"
        ),
        Path(
            "/usr/share/fonts/truetype/msttcorefonts/"
            "Times_New_Roman_Bold.ttf"
        ),
        Path(
            "/usr/share/fonts/truetype/liberation2/"
            "LiberationSerif-Bold.ttf"
        ),
        Path(
            "/usr/share/fonts/truetype/liberation/"
            "LiberationSerif-Bold.ttf"
        ),
        Path(
            "/usr/share/fonts/truetype/dejavu/"
            "DejaVuSerif-Bold.ttf"
        ),
        Path(
            "/usr/share/fonts/truetype/dejavu/"
            "DejaVuSans-Bold.ttf"
        ),
    ]


def load_font(size: int) -> ImageFont.ImageFont:
    for path in font_candidates():
        if path.is_file():
            return ImageFont.truetype(
                str(path),
                size=size,
            )

    return ImageFont.load_default()


ROW_FONT = load_font(ROW_FONT_SIZE)


def read_panel(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(path)

    return Image.open(path).convert("RGB")


def black_to_white(image: Image.Image) -> Image.Image:
    """
    将标准化小图里的纯黑背景改为纯白。

    蓝色 #0201B7 和红色 #A3262D 保持不变。
    """

    array = np.asarray(
        image.convert("RGB")
    ).copy()

    black_mask = (
        (array[:, :, 0] == 0)
        & (array[:, :, 1] == 0)
        & (array[:, :, 2] == 0)
    )

    array[black_mask] = np.asarray(
        BACKGROUND,
        dtype=np.uint8,
    )

    return Image.fromarray(
        array,
        mode="RGB",
    )


def pad_panel_to_size(
    image: Image.Image,
    width: int,
    height: int,
) -> Image.Image:
    """
    若小图尺寸存在轻微差异，只补白边，不缩放、不裁剪。
    """

    if image.width > width or image.height > height:
        raise ValueError(
            "目标画布小于输入图："
            f"image={image.size}, "
            f"target={(width, height)}"
        )

    canvas = Image.new(
        "RGB",
        (width, height),
        BACKGROUND,
    )

    x = (width - image.width) // 2
    y = (height - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas


def display_class_name(class_name: str) -> str:
    """
    例如：
    cap2        -> Cap2
    microphone1 -> Microphone1
    """

    text = class_name.replace("_", " ").strip()

    if not text:
        return class_name

    return text[0].upper() + text[1:]


def text_size(
    text: str,
    font: ImageFont.ImageFont,
) -> Tuple[int, int]:
    dummy = Image.new(
        "RGB",
        (10, 10),
        BACKGROUND,
    )

    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    return (
        bbox[2] - bbox[0],
        bbox[3] - bbox[1],
    )


def fit_class_font(
    text: str,
    available_width: int,
    available_height: int,
) -> ImageFont.ImageFont:
    """
    从 48 px 开始尝试。

    长类名会自动缩小，但不会低于 24 px。
    """

    for size in range(
        CLASS_FONT_MAX_SIZE,
        CLASS_FONT_MIN_SIZE - 1,
        -1,
    ):
        font = load_font(size)
        width, height = text_size(text, font)

        if (
            width <= available_width
            and height <= available_height
        ):
            return font

    return load_font(CLASS_FONT_MIN_SIZE)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
) -> None:
    left, top, right, bottom = box

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    x = (
        left
        + (right - left - text_width) // 2
        - bbox[0]
    )

    y = (
        top
        + (bottom - top - text_height) // 2
        - bbox[1]
    )

    draw.text(
        (x, y),
        text,
        fill=TEXT_COLOR,
        font=font,
    )


def draw_rotated_centered_text(
    canvas: Image.Image,
    box: Tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    angle: int = 90,
) -> None:
    """
    绘制旋转 90° 的左侧标签。

    angle=90：
    与参考论文图类似，文字从下向上阅读。
    """

    left, top, right, bottom = box

    temporary_draw = ImageDraw.Draw(
        Image.new(
            "RGBA",
            (10, 10),
            (255, 255, 255, 0),
        )
    )

    bbox = temporary_draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    padding = 12

    text_layer = Image.new(
        "RGBA",
        (
            text_width + 2 * padding,
            text_height + 2 * padding,
        ),
        (255, 255, 255, 0),
    )

    text_draw = ImageDraw.Draw(text_layer)

    text_draw.text(
        (
            padding - bbox[0],
            padding - bbox[1],
        ),
        text,
        fill=(
            TEXT_COLOR[0],
            TEXT_COLOR[1],
            TEXT_COLOR[2],
            255,
        ),
        font=font,
    )

    rotated = text_layer.rotate(
        angle,
        expand=True,
        resample=Image.Resampling.BICUBIC,
    )

    x = (
        left
        + (right - left - rotated.width) // 2
    )

    y = (
        top
        + (bottom - top - rotated.height) // 2
    )

    canvas.paste(
        rotated,
        (x, y),
        rotated,
    )


def load_all_panels() -> Tuple[
    List[Dict[str, object]],
    int,
    int,
]:
    if not PANEL_ROOT.is_dir():
        raise FileNotFoundError(PANEL_ROOT)

    folders = sorted(
        [
            path
            for path in PANEL_ROOT.iterdir()
            if path.is_dir()
        ],
        key=folder_sort_key,
    )

    if len(folders) != 20:
        raise ValueError(
            f"应有 20 个类别目录，"
            f"当前找到 {len(folders)} 个"
        )

    raw_classes: List[Dict[str, object]] = []
    widths: List[int] = []
    heights: List[int] = []

    for folder in folders:
        metadata = parse_folder_name(
            folder.name
        )

        panels: Dict[str, Image.Image] = {}

        for panel_file in PANEL_FILES:
            image = read_panel(
                folder / panel_file
            )

            image = black_to_white(image)

            panels[panel_file] = image
            widths.append(image.width)
            heights.append(image.height)

        raw_classes.append(
            {
                "folder_name": folder.name,
                "meta": metadata,
                "panels": panels,
            }
        )

    if len(widths) != 60:
        raise ValueError(
            f"应读取 60 张图，"
            f"当前读取 {len(widths)} 张"
        )

    cell_width = max(widths)
    cell_height = max(heights)

    classes: List[Dict[str, object]] = []

    for item in raw_classes:
        normalized_panels: Dict[str, Image.Image] = {}

        for panel_file in PANEL_FILES:
            normalized_panels[panel_file] = (
                pad_panel_to_size(
                    item["panels"][panel_file],
                    cell_width,
                    cell_height,
                )
            )

        classes.append(
            {
                "folder_name": item["folder_name"],
                "meta": item["meta"],
                "panels": normalized_panels,
            }
        )

    return classes, cell_width, cell_height


def draw_group(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    classes: List[Dict[str, object]],
    group_top: int,
    cell_width: int,
    cell_height: int,
) -> None:
    """
    绘制一个 10 类 × 3 行的小组。
    """

    grid_left = (
        OUTER_PAD_LEFT
        + LEFT_LABEL_WIDTH
    )

    title_top = group_top
    title_bottom = (
        title_top
        + TITLE_HEIGHT
    )

    panels_top = title_bottom

    # 顶部类别名称
    for column, item in enumerate(classes):
        x0 = (
            grid_left
            + column
            * (cell_width + COLUMN_GAP)
        )

        x1 = x0 + cell_width

        class_name = display_class_name(
            str(
                item["meta"]["class_name"]
            )
        )

        available_width = (
            cell_width
            - 2 * TITLE_HORIZONTAL_PADDING
        )

        available_height = (
            TITLE_HEIGHT
            - 16
        )

        class_font = fit_class_font(
            class_name,
            available_width,
            available_height,
        )

        draw_centered_text(
            draw,
            (
                x0,
                title_top,
                x1,
                title_bottom,
            ),
            class_name,
            class_font,
        )

    # 左侧行标签和三行点云
    for row_index, row_label in enumerate(
        ROW_LABELS
    ):
        y0 = (
            panels_top
            + row_index
            * (cell_height + ROW_GAP)
        )

        y1 = y0 + cell_height

        draw_rotated_centered_text(
            canvas,
            (
                OUTER_PAD_LEFT,
                y0,
                OUTER_PAD_LEFT
                + LEFT_LABEL_WIDTH,
                y1,
            ),
            row_label,
            ROW_FONT,
            angle=90,
        )

        panel_file = PANEL_FILES[row_index]

        for column, item in enumerate(classes):
            x = (
                grid_left
                + column
                * (cell_width + COLUMN_GAP)
            )

            panel = item["panels"][panel_file]

            canvas.paste(
                panel,
                (x, y0),
            )


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        classes,
        cell_width,
        cell_height,
    ) = load_all_panels()

    grid_width = (
        10 * cell_width
        + 9 * COLUMN_GAP
    )

    group_height = (
        TITLE_HEIGHT
        + 3 * cell_height
        + 2 * ROW_GAP
    )

    canvas_width = (
        OUTER_PAD_LEFT
        + LEFT_LABEL_WIDTH
        + grid_width
        + OUTER_PAD_RIGHT
    )

    canvas_height = (
        OUTER_PAD_TOP
        + group_height
        + GROUP_GAP
        + group_height
        + OUTER_PAD_BOTTOM
    )

    canvas = Image.new(
        "RGB",
        (
            canvas_width,
            canvas_height,
        ),
        BACKGROUND,
    )

    draw = ImageDraw.Draw(canvas)

    # 前 10 类
    first_group_top = OUTER_PAD_TOP

    draw_group(
        canvas=canvas,
        draw=draw,
        classes=classes[:10],
        group_top=first_group_top,
        cell_width=cell_width,
        cell_height=cell_height,
    )

    # 后 10 类
    second_group_top = (
        OUTER_PAD_TOP
        + group_height
        + GROUP_GAP
    )

    draw_group(
        canvas=canvas,
        draw=draw,
        classes=classes[10:],
        group_top=second_group_top,
        cell_width=cell_width,
        cell_height=cell_height,
    )

    canvas.save(
        OUTPUT_PNG,
        format="PNG",
        dpi=(300, 300),
    )

    canvas.save(
        OUTPUT_PDF,
        format="PDF",
        resolution=300.0,
    )

    log_lines = [
        (
            "===== PC2-AD WHITE-BACKGROUND "
            "LARGE-LABEL FIGURE ====="
        ),
        f"PANEL_ROOT={PANEL_ROOT}",
        f"CLASS_COUNT={len(classes)}",
        "IMAGE_COUNT=60",
        f"CELL_WIDTH={cell_width}",
        f"CELL_HEIGHT={cell_height}",
        f"CANVAS_WIDTH={canvas_width}",
        f"CANVAS_HEIGHT={canvas_height}",
        f"LEFT_LABEL_WIDTH={LEFT_LABEL_WIDTH}",
        f"TITLE_HEIGHT={TITLE_HEIGHT}",
        f"CLASS_FONT_MAX_SIZE={CLASS_FONT_MAX_SIZE}",
        f"CLASS_FONT_MIN_SIZE={CLASS_FONT_MIN_SIZE}",
        f"ROW_FONT_SIZE={ROW_FONT_SIZE}",
        f"COLUMN_GAP={COLUMN_GAP}",
        f"ROW_GAP={ROW_GAP}",
        f"GROUP_GAP={GROUP_GAP}",
        "ROW_LABEL_ROTATION=90",
        "ROW_LABELS=Original,Output,GT",
        "",
    ]

    for index, item in enumerate(
        classes,
        start=1,
    ):
        metadata = item["meta"]

        log_lines.append(
            f"{index:02d} | "
            f"dataset={metadata['dataset']} | "
            f"class_name={metadata['class_name']} | "
            f"sample_stem={metadata['sample_stem']}"
        )

    log_lines.extend(
        [
            "",
            f"OUTPUT_PNG={OUTPUT_PNG}",
            f"OUTPUT_PDF={OUTPUT_PDF}",
            "STATUS=PASS",
        ]
    )

    OUTPUT_LOG.write_text(
        "\n".join(log_lines) + "\n",
        encoding="utf-8",
    )

    print(
        OUTPUT_LOG.read_text(
            encoding="utf-8"
        ),
        end="",
    )


if __name__ == "__main__":
    main()