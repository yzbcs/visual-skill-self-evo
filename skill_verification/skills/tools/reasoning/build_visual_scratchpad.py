"""
Build a compact visual scratchpad from one image.

This tool is intentionally generic: it does not try to solve the task.
It creates a single composed image with a few standardized views so the
VLM can inspect structure without being flooded by many separate images.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps


def _resample():
    return getattr(Image, "Resampling", Image).LANCZOS


def _fit_panel(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    panel = Image.new("RGB", size, "white")
    fitted = ImageOps.contain(image, size, method=_resample())
    x = (size[0] - fitted.width) // 2
    y = (size[1] - fitted.height) // 2
    panel.paste(fitted, (x, y))
    return panel


def _label(panel: Image.Image, text: str, bar_h: int = 28) -> Image.Image:
    canvas = Image.new("RGB", (panel.width, panel.height + bar_h), "white")
    canvas.paste(panel, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, bar_h], fill=(34, 34, 34))
    font = ImageFont.load_default()
    draw.text((8, 7), text, fill="white", font=font)
    return canvas


def build_visual_scratchpad(
    image_path: str,
    output_path: str | None = None,
    crop_ratio: float = 0.62,
    panel_size: int = 420,
    gap: int = 14,
    mode: str = "quadrants",
) -> dict:
    """
    Create a compact scratchpad.

    mode="views" creates a 2x2 scratchpad:
      1. original
      2. contrast/sharpness enhanced
      3. edge map
      4. center crop

    mode="quadrants" creates one overview plus four enlarged quadrant crops.

    Returns a dict and writes the composed image to disk.
    """
    src = Image.open(image_path).convert("RGB")
    if output_path is None:
        p = Path(image_path)
        output_path = str(p.with_name(f"{p.stem}_scratchpad.png"))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mode = mode.lower().strip()
    if mode == "quadrants":
        canvas = _make_quadrant_scratchpad(src, panel_size=panel_size, gap=gap)
    else:
        canvas = _make_views_scratchpad(src, crop_ratio=crop_ratio, panel_size=panel_size, gap=gap)

    canvas.save(out)
    return {
        "scratchpad_path": str(out),
        "source_path": str(image_path),
        "size": canvas.size,
        "panel_size": panel_size,
        "crop_ratio": crop_ratio,
        "mode": mode,
    }


def _make_views_scratchpad(src: Image.Image, *, crop_ratio: float, panel_size: int, gap: int) -> Image.Image:
    enhanced = ImageEnhance.Contrast(src).enhance(1.25)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.25)
    enhanced = ImageEnhance.Color(enhanced).enhance(1.10)

    gray = ImageOps.grayscale(src)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = ImageOps.autocontrast(edges).convert("RGB")

    w, h = src.size
    cw = max(1, int(w * crop_ratio))
    ch = max(1, int(h * crop_ratio))
    left = max(0, (w - cw) // 2)
    top = max(0, (h - ch) // 2)
    center = src.crop((left, top, left + cw, top + ch))
    center = ImageOps.contain(center, (panel_size, panel_size), method=_resample())

    panels = [
        _label(_fit_panel(src, (panel_size, panel_size)), "original"),
        _label(_fit_panel(enhanced, (panel_size, panel_size)), "enhanced"),
        _label(_fit_panel(edges, (panel_size, panel_size)), "edges"),
        _label(_fit_panel(center, (panel_size, panel_size)), "center crop"),
    ]

    panel_w = panels[0].width
    panel_h = panels[0].height
    title_h = 34
    canvas_w = panel_w * 2 + gap
    canvas_h = panel_h * 2 + gap + title_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, canvas_w, title_h], fill=(20, 20, 20))
    draw.text((8, 10), "visual scratchpad: original / enhanced / edges / center crop", fill="white", font=font)

    positions = [
        (0, title_h),
        (panel_w + gap, title_h),
        (0, title_h + panel_h + gap),
        (panel_w + gap, title_h + panel_h + gap),
    ]
    for panel, pos in zip(panels, positions):
        canvas.paste(panel, pos)
    return canvas


def _make_quadrant_scratchpad(src: Image.Image, *, panel_size: int, gap: int) -> Image.Image:
    w, h = src.size
    overview_size = (panel_size * 2 + gap, int(panel_size * 1.1))
    overview = _label(_fit_panel(src, overview_size), "overview: whole image")

    boxes = [
        (0, 0, w // 2, h // 2, "top-left zoom"),
        (w // 2, 0, w, h // 2, "top-right zoom"),
        (0, h // 2, w // 2, h, "bottom-left zoom"),
        (w // 2, h // 2, w, h, "bottom-right zoom"),
    ]
    panels = []
    for x1, y1, x2, y2, title in boxes:
        crop = src.crop((x1, y1, x2, y2))
        crop = ImageEnhance.Contrast(crop).enhance(1.18)
        crop = ImageEnhance.Sharpness(crop).enhance(1.20)
        panels.append(_label(_fit_panel(crop, (panel_size, panel_size)), title))

    panel_w = panels[0].width
    panel_h = panels[0].height
    title_h = 34
    canvas_w = panel_w * 2 + gap
    canvas_h = title_h + overview.height + gap + panel_h * 2 + gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, canvas_w, title_h], fill=(20, 20, 20))
    draw.text((8, 10), "visual scratchpad: overview plus quadrant zooms", fill="white", font=font)
    canvas.paste(overview, (0, title_h))

    y0 = title_h + overview.height + gap
    positions = [
        (0, y0),
        (panel_w + gap, y0),
        (0, y0 + panel_h + gap),
        (panel_w + gap, y0 + panel_h + gap),
    ]
    for panel, pos in zip(panels, positions):
        canvas.paste(panel, pos)
    return canvas


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("usage: build_visual_scratchpad.py IMAGE_PATH [OUTPUT_PATH]")
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    print(build_visual_scratchpad(image_path, output_path))
