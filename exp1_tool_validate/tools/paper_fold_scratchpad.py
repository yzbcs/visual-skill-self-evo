"""
Paper fold hole-unfold tool (Step18b hybrid approach).

Pipeline:
  Phase 1 (CV): Detect fold line + over-detect hole candidates + render numbered scratchpad
  Phase 2 (VLM): VLM selects true holes from numbered candidates
  Phase 3 (Program): Mirror selected holes across fold line, render unfolded pattern
  Phase 4 (Program/VLM): Match unfolded pattern against answer options

This file implements Phase 1 and Phase 3. Phase 2 (VLM selection) and Phase 4
(option matching) are in step18b_paper_folding_hole_pilot.py.

Key design: CV over-detects, VLM filters. VLM only does "select from numbered
candidates", not "describe coordinates" or "solve the problem".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class HoleCandidate:
    """A detected dark region that might be a hole/stamp."""
    id: int            # H1, H2, ... sequential ID
    cx: float          # center x in image coords
    cy: float          # center y in image coords
    shape: str         # "circle" | "square" | "unknown"
    radius: float      # approximate radius
    area: float        # contour area
    circularity: float # shape circularity metric


@dataclass
class FoldLine:
    """Detected fold line."""
    orientation: str   # "vertical" | "horizontal"
    position: float    # pixel position of the fold line
    confidence: float  # detection confidence [0,1]


@dataclass
class CandidateResult:
    """Phase 1 result: fold line + numbered hole candidates + scratchpad path."""
    success: bool
    fold_line: FoldLine | None = None
    candidates: list[HoleCandidate] = field(default_factory=list)
    candidate_scratchpad_path: str | None = None
    image_shape: tuple[int, int] | None = None
    error: str | None = None


@dataclass
class UnfoldResult:
    """Phase 3 result: unfolded hole pattern + scratchpad."""
    success: bool
    selected_ids: list[int] = field(default_factory=list)
    holes_selected: list[HoleCandidate] = field(default_factory=list)
    holes_unfolded: list[HoleCandidate] = field(default_factory=list)
    unfold_scratchpad_path: str | None = None
    error: str | None = None


# ── Phase 1: Fold line detection ────────────────────────────────────────

def detect_fold_line(img: np.ndarray) -> FoldLine | None:
    """
    Detect dashed fold line in the paper image.

    Uses HoughLinesP to find long dashed lines near the image center.
    Returns the strongest vertical or horizontal cluster.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=40, minLineLength=h * 0.3, maxLineGap=15
    )
    if lines is None:
        return None

    vertical_segments: list[tuple[float, float]] = []
    horizontal_segments: list[tuple[float, float]] = []

    for line in lines:
        x1, y1, x2, y2 = line[0]
        length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if length < h * 0.2:
            continue
        if abs(x2 - x1) < 5 and abs(y2 - y1) > h * 0.2:
            vertical_segments.append(((x1 + x2) / 2, length))
        elif abs(y2 - y1) < 5 and abs(x2 - x1) > w * 0.2:
            horizontal_segments.append(((y1 + y2) / 2, length))

    # Cluster segments and find the best fold line candidate
    best: FoldLine | None = None
    best_score = 0.0

    for orientation, segments, dim, total_dim in [
        ("vertical", vertical_segments, w, h),
        ("horizontal", horizontal_segments, h, w),
    ]:
        clusters: dict[int, list[tuple[float, float]]] = {}
        for pos, length in segments:
            key = int(pos / 20)
            clusters.setdefault(key, []).append((pos, length))

        for segs in clusters.values():
            avg_pos = np.mean([s[0] for s in segs])
            total_len = sum(s[1] for s in segs)
            # Fold line should be near the center of the relevant dimension
            center_dist = abs(avg_pos - dim / 2) / dim
            if center_dist < 0.15 and total_len > total_dim * 0.5:
                score = total_len / total_dim
                if score > best_score:
                    best_score = score
                    best = FoldLine(
                        orientation=orientation,
                        position=avg_pos,
                        confidence=min(1.0, score)
                    )

    return best


# ── Phase 1: Hole candidate detection (over-detect) ────────────────────

def detect_hole_candidates(img: np.ndarray) -> list[HoleCandidate]:
    """
    Detect dark blob candidates across the full image using contour analysis.

    Targets medium-sized filled shapes (holes/stamps on paper), ranging from
    small marks to moderate-sized shapes. Excludes huge background regions.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    img_area = h * w

    _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 80 or area > img_area * 0.15:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity > 0.75:
            shape = "circle"
        elif circularity > 0.55:
            shape = "square"
        else:
            shape = "unknown"

        candidates.append(HoleCandidate(
            id=0, cx=cx, cy=cy, shape=shape,
            radius=radius, area=area, circularity=circularity,
        ))

    return candidates


def detect_small_shape_candidates(img: np.ndarray) -> list[HoleCandidate]:
    """
    Detect small-to-medium filled shapes (circles, squares) that could be holes.

    Uses HoughCircles for circles + contour detection for squares.
    Targets shapes in the 5-50px radius range (typical hole size on paper diagrams).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    candidates = []
    seen_positions = set()

    # Method 1: HoughCircles for circular holes
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.5, minDist=20,
        param1=100, param2=25,
        minRadius=5, maxRadius=50,
    )
    if circles is not None:
        for cx, cy, r in circles[0]:
            key = (int(cx) // 20, int(cy) // 20)
            if key in seen_positions:
                continue
            seen_positions.add(key)
            area = np.pi * r * r
            candidates.append(HoleCandidate(
                id=0, cx=cx, cy=cy, shape="circle",
                radius=r, area=area, circularity=0.9,
            ))

    # Method 2: Contour-based detection for all shapes
    _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100 or area > 8000:  # medium-sized only
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if radius < 5 or radius > 50:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        key = (int(cx) // 20, int(cy) // 20)
        if key in seen_positions:
            continue

        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity > 0.75:
            shape = "circle"
        elif circularity > 0.55:
            shape = "square"
        else:
            shape = "unknown"

        seen_positions.add(key)
        candidates.append(HoleCandidate(
            id=0, cx=cx, cy=cy, shape=shape,
            radius=radius, area=area, circularity=circularity,
        ))

    # Sort by position for stable numbering
    candidates.sort(key=lambda c: (c.cy, c.cx))
    for i, c in enumerate(candidates):
        c.id = i + 1

    return candidates


# ── Pre-filter: reduce candidate noise before VLM ───────────────────────

def prefilter_candidates(candidates: list[HoleCandidate],
                         fold_line: FoldLine,
                         img_shape: tuple[int, int]) -> list[HoleCandidate]:
    """
    Filter candidates to keep only blobs from the folded-paper half of the image.

    The image layout for fold+hole questions is:
      - Question diagram (folded paper with holes) occupies ONE side of the fold line
      - Options occupy the OTHER side or a separate region below/right

    Strategy:
      1. Split candidates into two groups by fold line
      2. Pick the side with more dark area (likely the folded-paper side)
      3. Within that side, filter by size (remove text noise)
    """
    h, w = img_shape

    # Split candidates by fold line
    # For fold+hole questions, the question diagram (with holes) is typically
    # in the top/left portion, and options are in the bottom/right portion.
    # Pick the top/left side (smaller coordinate values) as the question region.
    question_side: list[HoleCandidate] = []

    for c in candidates:
        if fold_line.orientation == "vertical":
            # Question diagram is LEFT of fold line
            if c.cx < fold_line.position:
                question_side.append(c)
        else:
            # Question diagram is ABOVE fold line
            if c.cy < fold_line.position:
                question_side.append(c)

    chosen = question_side

    # Size filter within chosen side: keep top-N by area (max 12 for VLM readability)
    chosen.sort(key=lambda c: c.area, reverse=True)
    max_candidates = min(12, len(chosen))

    # Remove very small candidates (bottom 20% by area)
    if chosen:
        area_threshold = chosen[0].area * 0.15
        chosen = [c for c in chosen if c.area >= area_threshold]

    # Cap at max_candidates
    chosen = chosen[:max_candidates]

    # Sort by position for stable numbering
    chosen.sort(key=lambda c: (c.cy, c.cx))

    # Re-number
    for i, c in enumerate(chosen):
        c.id = i + 1

    return chosen


# ── Phase 1: Render numbered candidate scratchpad ──────────────────────

def render_candidate_scratchpad(img: np.ndarray, fold_line: FoldLine,
                                candidates: list[HoleCandidate],
                                output_path: Path) -> str:
    """
    Render the original image with numbered candidate overlays.

    Each candidate gets a colored circle/rectangle + H{n} label.
    The fold line is drawn as a dashed red line.
    This image is shown to VLM for hole selection.
    """
    canvas = img.copy()

    # Draw fold line (red dashed)
    if fold_line.orientation == "vertical":
        for y in range(0, canvas.shape[0], 10):
            cv2.line(canvas, (int(fold_line.position), y),
                     (int(fold_line.position), min(y + 5, canvas.shape[0])),
                     (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "FOLD", (int(fold_line.position) + 8, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        for x in range(0, canvas.shape[1], 10):
            cv2.line(canvas, (x, int(fold_line.position)),
                     (min(x + 5, canvas.shape[1]), int(fold_line.position)),
                     (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "FOLD", (8, int(fold_line.position) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    # Draw each candidate with a label
    for c in candidates:
        cx, cy, r = int(c.cx), int(c.cy), max(int(c.radius), 8)

        # Colored ring around the candidate
        color = (0, 200, 0) if c.shape == "circle" else (200, 200, 0)
        cv2.circle(canvas, (cx, cy), r + 4, color, 2, cv2.LINE_AA)

        # Label box with white background
        label = f"H{c.id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        lx = cx + r + 6
        ly = cy - th // 2
        # Keep label in bounds
        lx = min(lx, canvas.shape[1] - tw - 10)
        ly = max(ly + th, th + 5)

        cv2.rectangle(canvas, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 4),
                      (0, 0, 0), -1)
        cv2.putText(canvas, label, (lx, ly), font, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return str(output_path)


def run_phase1(image_path: str | Path, output_dir: str | Path) -> CandidateResult:
    """
    Phase 1: CV detects fold line + hole candidates, renders numbered scratchpad.

    Returns CandidateResult with all candidates and the scratchpad image path.
    """
    image_path = Path(image_path)
    output_dir = Path(output_dir)

    img = cv2.imread(str(image_path))
    if img is None:
        return CandidateResult(success=False, error=f"Cannot read: {image_path}")

    h, w = img.shape[:2]

    fold_line = detect_fold_line(img)
    if fold_line is None:
        return CandidateResult(success=False, error="No fold line detected")

    candidates = detect_small_shape_candidates(img)
    if not candidates:
        return CandidateResult(
            success=False, error="No hole candidates detected",
            fold_line=fold_line
        )

    # Pre-filter to reduce noise before VLM
    candidates = prefilter_candidates(candidates, fold_line, (h, w))
    if not candidates:
        return CandidateResult(
            success=False, error="No candidates after pre-filter",
            fold_line=fold_line
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_path = output_dir / "candidate_scratchpad.png"
    render_candidate_scratchpad(img, fold_line, candidates, scratch_path)

    return CandidateResult(
        success=True,
        fold_line=fold_line,
        candidates=candidates,
        candidate_scratchpad_path=str(scratch_path),
        image_shape=(h, w),
    )


# ── Phase 3: Mirror simulation ─────────────────────────────────────────

def simulate_unfold(selected: list[HoleCandidate], fold_line: FoldLine,
                    img_shape: tuple[int, int]) -> list[HoleCandidate]:
    """
    Mirror-reflect selected holes across the fold line.

    Returns the selected holes + their mirror copies, each with a new ID.
    """
    h, w = img_shape
    unfolded: list[HoleCandidate] = []

    next_id = 1
    for hole in selected:
        # Original hole (on folded side)
        orig = HoleCandidate(
            id=next_id, cx=hole.cx, cy=hole.cy, shape=hole.shape,
            radius=hole.radius, area=hole.area, circularity=hole.circularity,
        )
        unfolded.append(orig)
        next_id += 1

        # Mirror hole
        if fold_line.orientation == "vertical":
            mirror_cx = 2 * fold_line.position - hole.cx
            mirror_cy = hole.cy
        else:
            mirror_cx = hole.cx
            mirror_cy = 2 * fold_line.position - hole.cy

        if 0 <= mirror_cx <= w and 0 <= mirror_cy <= h:
            mirror = HoleCandidate(
                id=next_id, cx=mirror_cx, cy=mirror_cy, shape=hole.shape,
                radius=hole.radius, area=hole.area, circularity=hole.circularity,
            )
            unfolded.append(mirror)
            next_id += 1

    return unfolded


def render_unfold_scratchpad(fold_line: FoldLine,
                             holes_unfolded: list[HoleCandidate],
                             img_shape: tuple[int, int],
                             output_path: Path) -> str:
    """
    Render the unfolded hole pattern on a white canvas.

    Shows the paper outline, fold line, and all holes (original + mirrored).
    This image is used for option matching.
    """
    h, w = img_shape
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 255

    # Paper outline
    cv2.rectangle(canvas, (5, 5), (w - 5, h - 5), (180, 180, 180), 1)

    # Fold line (gray dashed)
    if fold_line.orientation == "vertical":
        for y in range(0, h, 10):
            cv2.line(canvas, (int(fold_line.position), y),
                     (int(fold_line.position), min(y + 5, h)),
                     (180, 180, 180), 1, cv2.LINE_AA)
    else:
        for x in range(0, w, 10):
            cv2.line(canvas, (x, int(fold_line.position)),
                     (min(x + 5, w), int(fold_line.position)),
                     (180, 180, 180), 1, cv2.LINE_AA)

    # Draw unfolded holes
    for hole in holes_unfolded:
        cx, cy = int(hole.cx), int(hole.cy)
        r = max(int(hole.radius), 5)

        if hole.shape == "circle":
            cv2.circle(canvas, (cx, cy), r, (40, 40, 40), -1, cv2.LINE_AA)
        elif hole.shape == "square":
            cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r),
                          (40, 40, 40), -1)
        else:
            cv2.circle(canvas, (cx, cy), r, (40, 40, 40), -1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return str(output_path)


def run_phase3(selected_ids: list[int], candidates: list[HoleCandidate],
               fold_line: FoldLine, img_shape: tuple[int, int],
               output_dir: str | Path) -> UnfoldResult:
    """
    Phase 3: Mirror selected holes across fold line, render unfolded pattern.
    """
    output_dir = Path(output_dir)

    id_to_candidate = {c.id: c for c in candidates}
    selected = [id_to_candidate[sid] for sid in selected_ids if sid in id_to_candidate]

    if not selected:
        return UnfoldResult(
            success=False,
            error=f"No valid hole IDs in selection: {selected_ids}"
        )

    unfolded = simulate_unfold(selected, fold_line, img_shape)

    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_path = output_dir / "unfold_scratchpad.png"
    render_unfold_scratchpad(fold_line, unfolded, img_shape, scratch_path)

    return UnfoldResult(
        success=True,
        selected_ids=selected_ids,
        holes_selected=selected,
        holes_unfolded=unfolded,
        unfold_scratchpad_path=str(scratch_path),
    )


# ── Serialization helpers ──────────────────────────────────────────────

def candidate_to_dict(c: HoleCandidate) -> dict[str, Any]:
    return {
        "id": c.id, "cx": round(c.cx, 1), "cy": round(c.cy, 1),
        "shape": c.shape, "radius": round(c.radius, 1),
        "area": round(c.area, 1), "circularity": round(c.circularity, 3),
    }


def fold_line_to_dict(fl: FoldLine) -> dict[str, Any]:
    return {
        "orientation": fl.orientation,
        "position": round(fl.position, 1),
        "confidence": round(fl.confidence, 3),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: paper_fold_scratchpad.py <image_path> <output_dir>")
        sys.exit(1)

    result = run_phase1(sys.argv[1], sys.argv[2])
    out: dict[str, Any] = {"success": result.success}
    if result.error:
        out["error"] = result.error
    if result.fold_line:
        out["fold_line"] = fold_line_to_dict(result.fold_line)
    if result.candidates:
        out["n_candidates"] = len(result.candidates)
        out["candidates"] = [candidate_to_dict(c) for c in result.candidates]
    if result.candidate_scratchpad_path:
        out["candidate_scratchpad_path"] = result.candidate_scratchpad_path
    print(json.dumps(out, indent=2))
