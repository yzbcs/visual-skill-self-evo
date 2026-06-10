#!/usr/bin/env python3
"""
occupancy_extractor.py — Extract occupancy matrix from grid images.

Uses the grid_structure_probe to find grid lines, then analyzes each cell
to determine if it's occupied (has content) or empty.

Outputs:
  - occupancy_extractor.json: grid dimensions + occupancy_matrix + row/col counts
  - occupancy_overlay.jpg: visual overlay with occupied cells highlighted
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np


def extract_occupancy(image_path: str, probe_result: dict, out_dir: Path,
                      occupied_threshold: float = 0.15) -> dict:
    """Extract occupancy matrix from a grid image using probe line positions.

    For each cell defined by the grid lines, compute the variance of pixel
    values in the cell interior. Cells with high variance (content) are
    occupied; cells with low variance (uniform) are empty.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    h_lines = probe_result["horizontal_grid_lines"]
    v_lines = probe_result["vertical_grid_lines"]
    cell_rows = probe_result["cell_rows"]
    cell_cols = probe_result["cell_cols"]

    # Build occupancy matrix
    occupancy = []
    row_counts = []
    col_counts = [0] * cell_cols

    for r in range(cell_rows):
        row = []
        y1 = h_lines[r]
        y2 = h_lines[r + 1]
        # Use inner region (skip borders)
        margin_y = max(2, int((y2 - y1) * 0.15))
        for c in range(cell_cols):
            x1 = v_lines[c]
            x2 = v_lines[c + 1]
            margin_x = max(2, int((x2 - x1) * 0.15))

            cell = gray[y1 + margin_y:y2 - margin_y, x1 + margin_x:x2 - margin_x]
            if cell.size == 0:
                row.append(False)
                continue

            # Compute variance — occupied cells have higher variance (drawings/objects)
            cell_var = float(np.var(cell))
            cell_mean = float(np.mean(cell))

            # Also check if the cell has non-white content (dark pixels)
            dark_ratio = float(np.mean(cell < 200))

            is_occupied = dark_ratio > occupied_threshold or cell_var > 400
            row.append(is_occupied)
            if is_occupied:
                col_counts[c] += 1

        row_count = sum(row)
        row_counts.append(row_count)
        occupancy.append(row)

    # Build overlay
    overlay = image.copy()
    for r in range(cell_rows):
        for c in range(cell_cols):
            x1 = v_lines[c]
            y1 = h_lines[r]
            x2 = v_lines[c + 1]
            y2 = h_lines[r + 1]
            if occupancy[r][c]:
                cv2.rectangle(overlay, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (0, 200, 0), 2)
                cv2.putText(overlay, "O", (x1 + 4, y1 + 16),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 0), 1)
            else:
                cv2.rectangle(overlay, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (200, 0, 0), 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / "occupancy_overlay.jpg"
    cv2.imwrite(str(overlay_path), overlay)

    result = {
        "image_path": str(image_path),
        "cell_rows": cell_rows,
        "cell_cols": cell_cols,
        "occupancy_matrix": occupancy,
        "row_counts": row_counts,
        "col_counts": col_counts,
        "total_occupied": sum(row_counts),
        "overlay_path": str(overlay_path),
    }

    json_path = out_dir / "occupancy_extractor.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("--probe-json", required=True, help="Path to grid_structure_probe.json")
    parser.add_argument("--out-dir", default="/tmp/occupancy")
    args = parser.parse_args()

    probe = json.loads(Path(args.probe_json).read_text())
    result = extract_occupancy(args.image_path, probe, Path(args.out_dir))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
