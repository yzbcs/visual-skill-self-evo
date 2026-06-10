"""
Simple Visual Transforms for Step21.

Two composite sheet generators:
  1. make_simple_sheet(img) — crop, zoom, contrast, edge detection
  2. make_rotation_sheet(img) — rotations and flips

Plus keyword trigger check for rotation sheet.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

LABEL_FONT_SIZE = 14
GAP = 4
BG_COLOR = "white"
LABEL_BG = "#2C3E50"
LABEL_FG = "white"


def _font(size: int = LABEL_FONT_SIZE):
    try:
        from PIL import ImageFont
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_label(draw: ImageDraw.Draw, text: str, w: int, y: int):
    """Draw a dark label bar at the top of a tile."""
    f = _font(LABEL_FONT_SIZE)
    bbox = draw.textbbox((0, 0), text, font=f)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad = 4
    draw.rectangle([0, y, w, y + th + 2 * pad], fill=LABEL_BG)
    draw.text(((w - tw) // 2, y + pad), text, fill=LABEL_FG, font=f)


def _fit(img: Image.Image, size: int) -> Image.Image:
    """Resize image to fit within size×size, keeping aspect ratio."""
    ratio = min(size / img.width, size / img.height)
    new_w = int(img.width * ratio)
    new_h = int(img.height * ratio)
    return img.resize((new_w, new_h), Image.LANCZOS)


def _paste_centered(canvas: Image.Image, img: Image.Image, x: int, y: int,
                    cell_w: int, cell_h: int):
    """Paste img centered in a cell_w × cell_h cell starting at (x, y)."""
    fitted = _fit(img, min(cell_w, cell_h))
    px = x + (cell_w - fitted.width) // 2
    py = y + (cell_h - fitted.height) // 2
    canvas.paste(fitted, (px, py))


def _auto_crop(img: Image.Image, threshold: int = 240) -> Image.Image:
    """Crop white/light borders from image."""
    gray = img.convert("L")
    arr = np.array(gray)
    mask = arr < threshold
    if not mask.any():
        return img
    rows = mask.any(axis=1)
    cols = mask.any(axis=0)
    rmin, rmax = rows.argmax(), len(rows) - rows[::-1].argmax() - 1
    cmin, cmax = cols.argmax(), len(cols) - cols[::-1].argmax() - 1
    return img.crop((cmin, rmin, cmax + 1, rmax + 1))


def _contrast_enhance(img: Image.Image, factor: float = 2.0) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(factor)


def _edge_detect(img: Image.Image) -> Image.Image:
    gray = img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return edges.convert("RGB")


def _center_crop(img: Image.Image, ratio: float = 0.4) -> Image.Image:
    """Crop center portion of image."""
    w, h = img.size
    cw = int(w * ratio)
    ch = int(h * ratio)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def _quadrant(img: Image.Image, q: int) -> Image.Image:
    """Extract quadrant: 0=TL, 1=TR, 2=BL, 3=BR."""
    w, h = img.size
    hw, hh = w // 2, h // 2
    if q == 0: return img.crop((0, 0, hw, hh))
    if q == 1: return img.crop((hw, 0, w, hh))
    if q == 2: return img.crop((0, hh, hw, h))
    return img.crop((hw, hh, w, h))


# ── Composite Sheets ────────────────────────────────────────────────────

ROTATION_KEYWORDS = [
    "rotate", "turn", "rotation",
    "view", "cube", "opposite",
    "fold", "mirror", "flip",
    "unfold", "reflect",
]


def should_trigger_rotation(question: str) -> bool:
    """Check if question text contains rotation/view keywords."""
    q_lower = question.lower()
    return any(kw in q_lower for kw in ROTATION_KEYWORDS)


def make_simple_sheet(img: Image.Image, cell_size: int = 300) -> Image.Image:
    """
    Build a composite sheet with 6 panels:
      1. Auto-cropped (remove white borders)
      2. Center zoom (40% center)
      3. Top-left quadrant
      4. Top-right quadrant
      5. Bottom-left quadrant
      6. Bottom-right quadrant
      7. Contrast enhanced
      8. Edge detection

    Layout: 2 columns × 4 rows, each cell_size × cell_size.
    """
    panels = [
        ("Auto-Crop", _auto_crop(img)),
        ("Center Zoom", _center_crop(img)),
        ("Top-Left Q", _quadrant(img, 0)),
        ("Top-Right Q", _quadrant(img, 1)),
        ("Bottom-Left Q", _quadrant(img, 2)),
        ("Bottom-Right Q", _quadrant(img, 3)),
        ("Contrast 2x", _contrast_enhance(img)),
        ("Edge Detect", _edge_detect(img)),
    ]

    cols, rows = 2, 4
    label_h = LABEL_FONT_SIZE + 10
    total_w = cols * cell_size + (cols + 1) * GAP
    total_h = rows * (cell_size + label_h) + (rows + 1) * GAP

    canvas = Image.new("RGB", (total_w, total_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    for idx, (label, panel) in enumerate(panels):
        col = idx % cols
        row = idx // cols
        x = GAP + col * (cell_size + GAP)
        y = GAP + row * (cell_size + label_h + GAP)

        # Label bar
        _draw_label(draw, label, cell_size, y)
        # Paste panel
        _paste_centered(canvas, panel, x, y + label_h, cell_size, cell_size)

    return canvas


def make_rotation_sheet(img: Image.Image, cell_size: int = 300) -> Image.Image:
    """
    Build a composite sheet with 6 panels:
      0°, 90°, 180°, 270°, H-Flip, V-Flip

    Layout: 3 columns × 2 rows.
    """
    panels = [
        ("Original 0°", img),
        ("Rotate 90°", img.rotate(90, expand=True)),
        ("Rotate 180°", img.rotate(180, expand=True)),
        ("Rotate 270°", img.rotate(270, expand=True)),
        ("H-Flip", ImageOps.mirror(img)),
        ("V-Flip", ImageOps.flip(img)),
    ]

    cols, rows = 3, 2
    label_h = LABEL_FONT_SIZE + 10
    total_w = cols * cell_size + (cols + 1) * GAP
    total_h = rows * (cell_size + label_h) + (rows + 1) * GAP

    canvas = Image.new("RGB", (total_w, total_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    for idx, (label, panel) in enumerate(panels):
        col = idx % cols
        row = idx // cols
        x = GAP + col * (cell_size + GAP)
        y = GAP + row * (cell_size + label_h + GAP)

        _draw_label(draw, label, cell_size, y)
        _paste_centered(canvas, panel, x, y + label_h, cell_size, cell_size)

    return canvas
