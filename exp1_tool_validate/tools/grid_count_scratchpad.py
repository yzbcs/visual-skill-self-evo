"""
Grid/unit-square counting scratchpad prototype.

This is intentionally scoped to clean diagram questions where:
  - the drawing is made of dark line art on a light background
  - unit grid lines are axis-aligned and regularly spaced
  - the target region is a closed polygon drawn on that grid

It is not a general object detector. The output is a visual intermediate state
for verification, plus a measured area in unit-square coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class GridCountResult:
    success: bool
    reason: str
    scratchpad_path: str
    source_path: str
    unit_size_px: float = 0.0
    x_lines: list[int] | None = None
    y_lines: list[int] | None = None
    raw_polygon_px: list[list[int]] | None = None
    snapped_polygon_grid: list[list[int]] | None = None
    area_unit_squares: float | None = None
    rounded_area_unit_squares: int | None = None
    unit_value: float | None = None
    computed_answer: float | None = None
    snap_error_px_mean: float | None = None
    raw_area_unit_squares: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "reason": self.reason,
            "scratchpad_path": self.scratchpad_path,
            "source_path": self.source_path,
            "unit_size_px": self.unit_size_px,
            "x_lines": self.x_lines or [],
            "y_lines": self.y_lines or [],
            "raw_polygon_px": self.raw_polygon_px or [],
            "snapped_polygon_grid": self.snapped_polygon_grid or [],
            "area_unit_squares": self.area_unit_squares,
            "rounded_area_unit_squares": self.rounded_area_unit_squares,
            "unit_value": self.unit_value,
            "computed_answer": self.computed_answer,
            "snap_error_px_mean": self.snap_error_px_mean,
            "raw_area_unit_squares": self.raw_area_unit_squares,
        }


def build_grid_count_scratchpad(
    image_path: str | Path,
    output_path: str | Path | None = None,
    *,
    unit_value: float | None = None,
    dark_threshold: int = 120,
) -> dict[str, Any]:
    image_path = Path(image_path)
    if output_path is None:
        output_path = image_path.with_name(f"{image_path.stem}_grid_count_scratchpad.png")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        result = GridCountResult(False, "image_read_failed", str(output_path), str(image_path))
        _write_failure_scratchpad(image_path, output_path, result.reason)
        return result.to_dict()

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    line_mask = (gray < dark_threshold).astype(np.uint8)

    try:
        x_lines = _find_axis_peaks(line_mask.sum(axis=0))
        y_lines = _find_axis_peaks(line_mask.sum(axis=1))
        unit_size = _estimate_unit_size(x_lines, y_lines)
        if len(x_lines) < 3 or len(y_lines) < 2 or unit_size <= 8:
            raise ValueError(
                f"insufficient grid lines: x={x_lines}, y={y_lines}, unit={unit_size:.2f}"
            )

        contour = _find_outer_shape_contour(line_mask)
        raw_polygon = _approx_polygon(contour)
        if len(raw_polygon) < 3:
            raise ValueError("outer polygon has fewer than 3 vertices")

        x_origin = float(x_lines[0])
        y_origin = _choose_y_origin(raw_polygon, y_lines, unit_size)
        snapped, snap_error = _snap_polygon_to_grid(raw_polygon, x_origin, y_origin, unit_size)
        snapped = _dedupe_consecutive(snapped)
        x_origin, y_origin, snapped = _normalize_grid_coordinates(
            x_origin,
            y_origin,
            unit_size,
            snapped,
        )
        area_units = abs(_polygon_area(snapped))
        rounded_area = int(round(area_units))
        raw_area_units = float(cv2.contourArea(raw_polygon.astype(np.float32))) / (unit_size * unit_size)
        computed_answer = None
        if unit_value is not None:
            computed_answer = rounded_area * float(unit_value)

        if rounded_area <= 0:
            raise ValueError(f"non-positive snapped area: {area_units}")
        if abs(raw_area_units - area_units) > 0.85:
            raise ValueError(
                f"raw/snapped area disagreement: raw={raw_area_units:.2f}, snapped={area_units:.2f}"
            )

        result = GridCountResult(
            success=True,
            reason="ok",
            scratchpad_path=str(output_path),
            source_path=str(image_path),
            unit_size_px=float(unit_size),
            x_lines=[int(x) for x in x_lines],
            y_lines=[int(y) for y in y_lines],
            raw_polygon_px=raw_polygon.astype(int).tolist(),
            snapped_polygon_grid=[[int(x), int(y)] for x, y in snapped],
            area_unit_squares=float(area_units),
            rounded_area_unit_squares=rounded_area,
            unit_value=unit_value,
            computed_answer=computed_answer,
            snap_error_px_mean=float(snap_error),
            raw_area_unit_squares=float(raw_area_units),
        )
        _write_scratchpad(rgb, line_mask, output_path, result, x_origin, y_origin)
        return result.to_dict()
    except Exception as exc:
        result = GridCountResult(False, f"{type(exc).__name__}: {exc}", str(output_path), str(image_path))
        _write_failure_scratchpad(image_path, output_path, result.reason)
        return result.to_dict()


def _find_axis_peaks(projection: np.ndarray, *, min_fraction: float = 0.35) -> list[int]:
    max_value = float(projection.max()) if projection.size else 0.0
    if max_value <= 0:
        return []
    indices = np.where(projection >= max_value * min_fraction)[0]
    if len(indices) == 0:
        return []

    groups: list[tuple[int, int]] = []
    start = prev = int(indices[0])
    for idx in indices[1:]:
        idx = int(idx)
        if idx <= prev + 1:
            prev = idx
        else:
            groups.append((start, prev))
            start = prev = idx
    groups.append((start, prev))

    peaks = []
    for start, end in groups:
        local = projection[start : end + 1].astype(float)
        xs = np.arange(start, end + 1, dtype=float)
        if local.sum() > 0:
            center = int(round(float((xs * local).sum() / local.sum())))
        else:
            center = int(round((start + end) / 2))
        peaks.append(center)
    return peaks


def _estimate_unit_size(x_lines: list[int], y_lines: list[int]) -> float:
    diffs = []
    for lines in (x_lines, y_lines):
        for a, b in zip(lines, lines[1:]):
            diff = b - a
            if diff > 8:
                diffs.append(diff)
    if not diffs:
        return 0.0
    median = float(np.median(diffs))
    near = [d for d in diffs if 0.65 * median <= d <= 1.35 * median]
    return float(np.median(near or diffs))


def _find_outer_shape_contour(line_mask: np.ndarray) -> np.ndarray:
    # Treat dark line art as a barrier. Flood-fill reachable background from the
    # image border; everything not outside is the closed diagram plus its lines.
    barrier = (line_mask > 0).astype(np.uint8) * 255
    h, w = barrier.shape
    free = (barrier == 0).astype(np.uint8) * 255
    flood = free.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 128)
    shape = (flood != 128).astype(np.uint8) * 255
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("no closed outer contour found")
    return max(contours, key=cv2.contourArea)


def _approx_polygon(contour: np.ndarray) -> np.ndarray:
    perimeter = cv2.arcLength(contour, True)
    for eps_fraction in (0.006, 0.01, 0.015, 0.02, 0.03, 0.04):
        approx = cv2.approxPolyDP(contour, eps_fraction * perimeter, True)
        if 3 <= len(approx) <= 20:
            return approx[:, 0, :].astype(np.float32)
    return contour[:, 0, :].astype(np.float32)


def _choose_y_origin(raw_polygon: np.ndarray, y_lines: list[int], unit_size: float) -> float:
    first_line = float(y_lines[0])
    candidates = [first_line - k * unit_size for k in range(-2, 5)]
    best_origin = candidates[0]
    best_error = float("inf")
    y_values = raw_polygon[:, 1]
    for origin in candidates:
        coords = (y_values - origin) / unit_size
        error = np.mean(np.abs(coords - np.round(coords)))
        if error < best_error:
            best_error = float(error)
            best_origin = float(origin)
    return best_origin


def _snap_polygon_to_grid(
    raw_polygon: np.ndarray,
    x_origin: float,
    y_origin: float,
    unit_size: float,
) -> tuple[list[list[int]], float]:
    snapped: list[list[int]] = []
    errors = []
    for x, y in raw_polygon:
        gx = int(round((float(x) - x_origin) / unit_size))
        gy = int(round((float(y) - y_origin) / unit_size))
        snapped.append([gx, gy])
        sx = x_origin + gx * unit_size
        sy = y_origin + gy * unit_size
        errors.append(float(((float(x) - sx) ** 2 + (float(y) - sy) ** 2) ** 0.5))
    return snapped, float(np.mean(errors)) if errors else 0.0


def _dedupe_consecutive(points: list[list[int]]) -> list[list[int]]:
    deduped: list[list[int]] = []
    for point in points:
        if not deduped or point != deduped[-1]:
            deduped.append(point)
    if len(deduped) > 1 and deduped[0] == deduped[-1]:
        deduped.pop()
    return deduped


def _normalize_grid_coordinates(
    x_origin: float,
    y_origin: float,
    unit_size: float,
    points: list[list[int]],
) -> tuple[float, float, list[list[int]]]:
    if not points:
        return x_origin, y_origin, points
    min_x = min(point[0] for point in points)
    min_y = min(point[1] for point in points)
    if min_x == 0 and min_y == 0:
        return x_origin, y_origin, points
    normalized = [[x - min_x, y - min_y] for x, y in points]
    adjusted_x_origin = x_origin + min_x * unit_size
    adjusted_y_origin = y_origin + min_y * unit_size
    return adjusted_x_origin, adjusted_y_origin, normalized


def _polygon_area(points: list[list[int]]) -> float:
    if len(points) < 3:
        return 0.0
    twice = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        twice += x1 * y2 - y1 * x2
    return twice / 2.0


def _write_scratchpad(
    rgb: np.ndarray,
    line_mask: np.ndarray,
    output_path: Path,
    result: GridCountResult,
    x_origin: float,
    y_origin: float,
) -> None:
    original = Image.fromarray(rgb).convert("RGB")
    w, h = original.size

    mask_img = Image.fromarray((line_mask * 255).astype(np.uint8)).convert("RGB")
    annotated = original.copy()
    overlay = Image.new("RGBA", annotated.size, (255, 255, 255, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    unit = float(result.unit_size_px)
    raw_poly = [tuple(p) for p in (result.raw_polygon_px or [])]
    snapped_grid = result.snapped_polygon_grid or []
    snapped_px = [
        (int(round(x_origin + gx * unit)), int(round(y_origin + gy * unit)))
        for gx, gy in snapped_grid
    ]

    for x in result.x_lines or []:
        draw.line([(x, 0), (x, h)], fill=(80, 160, 255), width=1)
    for y in result.y_lines or []:
        draw.line([(0, y), (w, y)], fill=(80, 160, 255), width=1)

    if snapped_px:
        draw_overlay.polygon(snapped_px, fill=(255, 230, 80, 70))
        draw.line(snapped_px + [snapped_px[0]], fill=(220, 40, 40), width=3)
        for idx, ((px, py), (gx, gy)) in enumerate(zip(snapped_px, snapped_grid)):
            r = 4
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(220, 40, 40))
            draw.text((px + 5, py + 5), f"{idx}:({gx},{gy})", fill=(120, 0, 0), font=font)

    if raw_poly:
        draw.line(raw_poly + [raw_poly[0]], fill=(0, 150, 0), width=1)

    annotated = Image.alpha_composite(annotated.convert("RGBA"), overlay).convert("RGB")

    text_panel = _make_text_panel(result, (w, h))
    canvas = Image.new("RGB", (w * 2 + 24, h * 2 + 24), "white")
    canvas.paste(_label(original, "original"), (0, 0))
    canvas.paste(_label(mask_img, "dark-line mask"), (w + 24, 0))
    canvas.paste(_label(annotated, "detected grid + snapped polygon"), (0, h + 24))
    canvas.paste(text_panel, (w + 24, h + 24))
    canvas.save(output_path)


def _make_text_panel(result: GridCountResult, size: tuple[int, int]) -> Image.Image:
    panel = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    lines = [
        "grid_count_scratchpad v0",
        "",
        f"status: {result.reason}",
        f"COUNTED AREA: {result.rounded_area_unit_squares} unit squares",
        f"snapped polygon: {result.snapped_polygon_grid}",
        f"raw area check: {result.raw_area_unit_squares:.2f} unit squares",
        f"grid snap error: {result.snap_error_px_mean:.2f} px",
    ]
    if result.unit_value is not None:
        lines.append(f"unit value from problem: {result.unit_value:g}")
        lines.append(f"COMPUTED ANSWER: {result.computed_answer:g}")
    lines.extend(
        [
            "",
            "Verifier should reject if:",
            "- grid lines do not match the original",
            "- red polygon misses visible boundary",
            "- snapped vertices are not on unit-grid corners",
        ]
    )
    y = 12
    for line in lines:
        draw.text((12, y), line, fill=(20, 20, 20), font=font)
        y += 16
    return panel


def _label(image: Image.Image, text: str) -> Image.Image:
    bar_h = 22
    out = Image.new("RGB", image.size, "white")
    out.paste(image, (0, 0))
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, image.width, bar_h], fill=(30, 30, 30))
    draw.text((8, 6), text, fill="white", font=ImageFont.load_default())
    return out


def _write_failure_scratchpad(image_path: Path, output_path: Path, reason: str) -> None:
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception:
        image = Image.new("RGB", (480, 320), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 52], fill=(120, 0, 0))
    draw.text((10, 10), "grid_count_scratchpad failed", fill="white", font=ImageFont.load_default())
    draw.text((10, 30), reason[:120], fill="white", font=ImageFont.load_default())
    image.save(output_path)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--unit-value", type=float)
    args = parser.parse_args()
    print(json.dumps(build_grid_count_scratchpad(args.image_path, args.output, unit_value=args.unit_value), indent=2))
