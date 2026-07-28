from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "visualization"
    / "paper"
    / "blue_red_final"
    / "figure_colored_points_only_whitebg_labeled"
    / "pc2ad_visualization_6x10_whitebg_labeled.png"
)

OUTPUT_PATH = INPUT_PATH.with_name(
    "pc2ad_visualization_6x10_whitebg_labeled_strict_crop.png"
)

LOG_PATH = INPUT_PATH.with_name(
    "strict_nonwhite_crop.log"
)


def main() -> None:
    image = Image.open(INPUT_PATH).convert("RGB")
    array = np.asarray(image)

    # 只有 RGB=(255,255,255) 才被认定为白色。
    nonwhite = np.any(array != 255, axis=2)

    # 每一行、每一列是否至少存在一个非白像素。
    rows_with_content = np.any(nonwhite, axis=1)
    cols_with_content = np.any(nonwhite, axis=0)

    row_indices = np.flatnonzero(rows_with_content)
    col_indices = np.flatnonzero(cols_with_content)

    if len(row_indices) == 0 or len(col_indices) == 0:
        raise RuntimeError("整张图片中没有检测到非白色像素")

    # 严格模拟从四个方向向内扫描。
    top = int(row_indices[0])
    bottom = int(row_indices[-1])
    left = int(col_indices[0])
    right = int(col_indices[-1])

    # PIL crop 的右、下边界不包含，因此需要 +1。
    cropped = image.crop(
        (
            left,
            top,
            right + 1,
            bottom + 1,
        )
    )

    cropped.save(
        OUTPUT_PATH,
        format="PNG",
        dpi=(300, 300),
    )

    cropped_array = np.asarray(cropped)
    cropped_nonwhite = np.any(
        cropped_array != 255,
        axis=2,
    )

    # 裁剪后四条最外边必须分别接触至少一个非白像素。
    top_edge_pass = bool(
        np.any(cropped_nonwhite[0, :])
    )
    bottom_edge_pass = bool(
        np.any(cropped_nonwhite[-1, :])
    )
    left_edge_pass = bool(
        np.any(cropped_nonwhite[:, 0])
    )
    right_edge_pass = bool(
        np.any(cropped_nonwhite[:, -1])
    )

    final_pass = all(
        [
            top_edge_pass,
            bottom_edge_pass,
            left_edge_pass,
            right_edge_pass,
        ]
    )

    lines = [
        "===== STRICT FIRST-NONWHITE CROP =====",
        f"INPUT={INPUT_PATH}",
        f"ORIGINAL_WIDTH={image.width}",
        f"ORIGINAL_HEIGHT={image.height}",
        f"TOP_LINE={top}",
        f"BOTTOM_LINE={bottom}",
        f"LEFT_LINE={left}",
        f"RIGHT_LINE={right}",
        (
            "CROP_BOX="
            f"({left},{top},{right + 1},{bottom + 1})"
        ),
        f"OUTPUT_WIDTH={cropped.width}",
        f"OUTPUT_HEIGHT={cropped.height}",
        f"TOP_EDGE_TOUCH={top_edge_pass}",
        f"BOTTOM_EDGE_TOUCH={bottom_edge_pass}",
        f"LEFT_EDGE_TOUCH={left_edge_pass}",
        f"RIGHT_EDGE_TOUCH={right_edge_pass}",
        f"OUTPUT={OUTPUT_PATH}",
        f"STATUS={'PASS' if final_pass else 'FAIL'}",
    ]

    LOG_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(LOG_PATH.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()