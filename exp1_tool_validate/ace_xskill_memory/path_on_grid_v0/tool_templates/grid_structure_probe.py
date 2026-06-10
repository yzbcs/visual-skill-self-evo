#!/usr/bin/env python3
"""Grid structure probe for ACE/XSkill-style visual extraction.

This template turns a grid image into explicit intermediate state:
horizontal grid lines, vertical grid lines, cell dimensions, node dimensions,
and an overlay for manual/model verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _merge_positions(positions: list[int], tolerance: int = 6) -> list[int]:
    if not positions:
        return []
    positions = sorted(int(p) for p in positions)
    groups: list[list[int]] = [[positions[0]]]
    for p in positions[1:]:
        if p - groups[-1][-1] <= tolerance:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [int(round(float(np.mean(g)))) for g in groups]


def _filter_consistent_spacings(lines: list[int], outlier_ratio: float = 0.5) -> list[int]:
    """Remove lines that create spacings inconsistent with the majority.

    If the median spacing is S, any line whose removal makes its spacing
    closer to S is a candidate for removal. Iteratively remove the worst
    outlier until all spacings are within outlier_ratio of the median.
    """
    if len(lines) <= 2:
        return lines

    lines = list(lines)
    while True:
        if len(lines) <= 2:
            break
        spacings = [lines[i+1] - lines[i] for i in range(len(lines) - 1)]
        median_s = float(np.median(spacings))
        if median_s <= 0:
            break
        # Find the spacing most different from median
        worst_idx = -1
        worst_ratio = 0
        for i, s in enumerate(spacings):
            ratio = abs(s - median_s) / median_s
            if ratio > worst_ratio:
                worst_ratio = ratio
                worst_idx = i
        if worst_ratio <= outlier_ratio:
            break
        # Remove the line that contributes to the worst spacing
        # The interior line (between worst_idx and worst_idx+1) is the outlier
        if worst_idx < len(lines) - 2:
            # Check if removing the left or right boundary of the bad spacing
            # improves consistency more
            left_gap = lines[worst_idx] - (lines[worst_idx - 1] if worst_idx > 0 else 0)
            right_gap = (lines[worst_idx + 2] if worst_idx + 2 < len(lines) else lines[-1] + median_s) - lines[worst_idx + 1]
            # Remove the line that's more isolated
            if abs(left_gap - median_s) > abs(right_gap - median_s):
                lines.pop(worst_idx)
            else:
                lines.pop(worst_idx + 1)
        else:
            lines.pop(worst_idx + 1 if worst_idx + 1 < len(lines) else worst_idx)
    return lines


def _projection_lines(gray: np.ndarray) -> tuple[list[int], list[int]]:
    # Grid lines are dark and span much more of the image than icons/text.
    dark = gray < 150
    h, w = dark.shape

    col_score = dark.mean(axis=0)
    row_score = dark.mean(axis=1)

    vertical = np.where(col_score > max(0.32, np.percentile(col_score, 95) * 0.75))[0]
    horizontal = np.where(row_score > max(0.32, np.percentile(row_score, 95) * 0.75))[0]

    h_merged = _merge_positions(horizontal.tolist())
    v_merged = _merge_positions(vertical.tolist())

    return _filter_consistent_spacings(h_merged), _filter_consistent_spacings(v_merged)


def _hough_lines(gray: np.ndarray) -> tuple[list[int], list[int]]:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    h, w = gray.shape
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(30, min(h, w) // 5),
        minLineLength=int(min(h, w) * 0.45),
        maxLineGap=8,
    )

    xs: list[int] = []
    ys: list[int] = []
    if lines is None:
        return ys, xs

    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = map(int, line)
        if abs(x1 - x2) <= 4:
            xs.append((x1 + x2) // 2)
        elif abs(y1 - y2) <= 4:
            ys.append((y1 + y2) // 2)

    return _merge_positions(ys), _merge_positions(xs)


def probe(image_path: Path, out_dir: Path) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ph, pv = _projection_lines(gray)
    hh, hv = _hough_lines(gray)

    # Prefer the method that finds more plausible grid lines.
    horizontal = ph if len(ph) >= len(hh) else hh
    vertical = pv if len(pv) >= len(hv) else hv

    overlay = image.copy()
    for i, y in enumerate(horizontal, start=1):
        cv2.line(overlay, (0, y), (overlay.shape[1] - 1, y), (0, 0, 255), 1)
        cv2.putText(overlay, f"H{i}", (4, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    for i, x in enumerate(vertical, start=1):
        cv2.line(overlay, (x, 0), (x, overlay.shape[0] - 1), (255, 0, 0), 1)
        cv2.putText(overlay, f"V{i}", (max(0, x + 2), 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / "grid_structure_overlay.jpg"
    cv2.imwrite(str(overlay_path), overlay)

    result = {
        "image_path": str(image_path),
        "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "horizontal_grid_lines": horizontal,
        "vertical_grid_lines": vertical,
        "cell_rows": max(0, len(horizontal) - 1),
        "cell_cols": max(0, len(vertical) - 1),
        "node_rows": len(horizontal),
        "node_cols": len(vertical),
        "overlay_path": str(overlay_path),
        "coordinate_policy": "Use cell_rows/cell_cols for square/cell movement; use node_rows/node_cols for point/intersection movement.",
    }

    json_path = out_dir / "grid_structure_probe.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("--out-dir", default="/tmp/grid_structure_probe")
    args = parser.parse_args()

    result = probe(Path(args.image_path), Path(args.out_dir))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
