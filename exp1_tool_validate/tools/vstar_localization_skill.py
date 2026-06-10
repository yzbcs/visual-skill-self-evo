"""
VStar Localization Skill for Step22.

Pipeline:
  1. parse_target_object(text, category) → target description
  2. make_grid_overlay(img, n) → image with grid lines
  3. make_tile_crops(img, n) → list of tile images
  4. localize_target(client, question, tiles, target) → top tile(s)
  5. verify_crop(client, question, crop, target) → confidence
  6. If high confidence: answer with original + verified crop
     Else: fallback baseline
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

# ── 1. Parse Target Object ──────────────────────────────────────────────

def parse_target_object(text: str, category: str) -> dict:
    """
    Extract target objects from VStar question text.

    Returns dict with:
      - primary: the main target object
      - secondary: the reference object (for relative_position)
      - attribute: what to look for (color, material, position, etc.)
    """
    # Remove answer instructions
    q = text.split("Answer with")[0].strip()

    if category == "relative_position":
        # "Is the X on the left or right side of the Y?"
        # "What is the position of X relative to Y?"
        m = re.match(
            r"(?:Is\s+the\s+)?(.+?)(?:\s+on\s+the\s+\w+\s+side\s+of\s+"
            r"|s\s+to\s+the\s+\w+\s+of\s+|\s+relative\s+to\s+)(.+?)[\?\.]?",
            q, re.I
        )
        if m:
            return {
                "primary": m.group(1).strip(),
                "secondary": m.group(2).strip(),
                "attribute": "position",
            }
        # Fallback: split on "of the" / "of"
        parts = re.split(r"\s+of\s+the\s+|\s+of\s+", q, maxsplit=1)
        if len(parts) >= 2:
            return {
                "primary": parts[0].replace("Is the", "").strip(),
                "secondary": parts[1].rstrip("?. ").strip(),
                "attribute": "position",
            }
        return {"primary": q, "secondary": "", "attribute": "position"}

    else:  # direct_attributes
        # "What is the color/material/... of the X?"
        m = re.match(
            r"What\s+is\s+the\s+(\w+(?:\s+\w+)?)\s+of\s+(?:the\s+)?(.+?)[\?\.]?",
            q, re.I
        )
        if m:
            return {
                "primary": m.group(2).strip(),
                "secondary": "",
                "attribute": m.group(1).strip(),
            }
        # "What color/... is the X?"
        m2 = re.match(
            r"What\s+(\w+(?:\s+\w+)?)\s+is\s+(?:the\s+)?(.+?)[\?\.]?",
            q, re.I
        )
        if m2:
            return {
                "primary": m2.group(2).strip(),
                "secondary": "",
                "attribute": m2.group(1).strip(),
            }
        return {"primary": q, "secondary": "", "attribute": "unknown"}


# ── 2. Grid Overlay ─────────────────────────────────────────────────────

def make_grid_overlay(img: Image.Image, n: int = 3) -> Image.Image:
    """Draw n×n grid lines with tile labels on image."""
    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    try:
        font = ImageDraw.Draw(overlay).getfont()
    except Exception:
        font = None

    # Grid lines
    for i in range(1, n):
        x = w * i // n
        draw.line([(x, 0), (x, h)], fill="red", width=2)
        y = h * i // n
        draw.line([(0, y), (w, y)], fill="red", width=2)

    # Tile labels
    for r in range(n):
        for c in range(n):
            label = f"T{r * n + c + 1}"
            cx = c * w // n + 10
            cy = r * h // n + 5
            draw.rectangle([cx, cy, cx + 30, cy + 18], fill="red")
            draw.text((cx + 4, cy + 2), label, fill="white")

    return overlay


# ── 3. Tile Crops ───────────────────────────────────────────────────────

def make_tile_crops(img: Image.Image, n: int = 3) -> list[Image.Image]:
    """Crop image into n×n tiles."""
    w, h = img.size
    tiles = []
    for r in range(n):
        for c in range(n):
            left = c * w // n
            top = r * h // n
            right = (c + 1) * w // n
            bottom = (r + 1) * h // n
            tiles.append(img.crop((left, top, right, bottom)))
    return tiles


# ── 4. Encode helpers ───────────────────────────────────────────────────

def encode_pil(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def encode_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


# ── 5. Localization VLM Call ───────────────────────────────────────────

LOCATE_SYSTEM = (
    "You are a visual localization assistant. "
    "Your ONLY job is to find which tile(s) contain the target object. "
    "DO NOT answer the original question. "
    "Output a JSON object with this exact format:\n"
    '{"found": true/false, "tiles": [1-9], "confidence": "high"/"medium"/"low", '
    '"reason": "brief explanation"}\n'
    "tiles is a list of tile numbers (1-9) where the target object appears. "
    "Use 1-based numbering: T1=top-left, T2=top-center, ..., T9=bottom-right."
)

LOCATE_PROMPT = """\
Find the target object in this 3×3 grid image.

Target object: {target}
{secondary_line}

Each tile is labeled T1 (top-left) through T9 (bottom-right).
Output JSON only. Example: {{"found": true, "tiles": [5], "confidence": "high", "reason": "dog is in center tile"}}"""


def localize_target(client, question: str, grid_img: Image.Image,
                    target_info: dict) -> dict:
    """
    Ask VLM which tile(s) contain the target object.

    Returns parsed JSON dict with found, tiles, confidence, reason.
    """
    secondary_line = ""
    if target_info.get("secondary"):
        secondary_line = f"Reference object: {target_info['secondary']}"

    prompt = LOCATE_PROMPT.format(
        target=target_info["primary"],
        secondary_line=secondary_line,
    )

    grid_b64 = encode_pil(grid_img)
    messages = [
        {"role": "system", "content": LOCATE_SYSTEM},
        {"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{grid_b64}"}},
            {"type": "text", "text": prompt},
        ]},
    ]

    resp = client.chat(messages, temperature=0.0, max_tokens=256)
    text = resp.get("content", "").strip()

    # Parse JSON from response
    result = _parse_json_response(text)
    return result


# ── 6. Crop Verifier ───────────────────────────────────────────────────

VERIFY_SYSTEM = (
    "You are a visual verification assistant. "
    "Your ONLY job is to verify whether this cropped image contains the target object "
    "and whether it provides enough information to answer the question. "
    "Output JSON only:\n"
    '{"contains_target": true/false, "sufficient": true/false, '
    '"confidence": "high"/"medium"/"low", "reason": "brief"}'
)

VERIFY_PROMPT = """\
Target object: {target}
Question: {question}

Does this crop contain the target object? Is it sufficient to answer the question?
Output JSON only."""


def verify_crop(client, question: str, crop_img: Image.Image,
                target_info: dict) -> dict:
    """Verify a crop contains the target and is sufficient."""
    prompt = VERIFY_PROMPT.format(
        target=target_info["primary"],
        question=question[:200],
    )

    crop_b64 = encode_pil(crop_img)
    messages = [
        {"role": "system", "content": VERIFY_SYSTEM},
        {"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
            {"type": "text", "text": prompt},
        ]},
    ]

    resp = client.chat(messages, temperature=0.0, max_tokens=128)
    text = resp.get("content", "").strip()
    return _parse_json_response(text)


# ── 7. JSON Parsing ────────────────────────────────────────────────────

def _parse_json_response(text: str) -> dict:
    """Extract JSON from VLM response, with fallback."""
    # Try to find JSON in response
    json_match = re.search(r'\{[^{}]+\}', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    # Fallback defaults
    return {
        "found": False,
        "tiles": [],
        "confidence": "low",
        "reason": f"parse failed: {text[:100]}",
    }


# ── 8. Full Pipeline ───────────────────────────────────────────────────

def run_localization_pipeline(
    client,
    img: Image.Image,
    question_text: str,
    category: str,
    n_grid: int = 3,
) -> dict:
    """
    Run full localization pipeline for one question.

    Returns dict with:
      - target_info: parsed target objects
      - locate_result: localization VLM output
      - verify_result: crop verification output
      - selected_crop: PIL Image or None
      - confidence: "high" / "medium" / "low"
      - use_crop: bool (whether to use crop for answering)
      - tiles: list of tile images
      - grid_overlay: grid image
    """
    # 1. Parse target
    target_info = parse_target_object(question_text, category)

    # 2. Grid + tiles
    grid_overlay = make_grid_overlay(img, n_grid)
    tiles = make_tile_crops(img, n_grid)

    # 3. Localize
    locate_result = localize_target(client, question_text, grid_overlay, target_info)

    # 4. Determine confidence
    confidence = locate_result.get("confidence", "low")
    found = locate_result.get("found", False)
    tile_nums = locate_result.get("tiles", [])

    # Early exit if not found or low confidence
    if not found or confidence == "low" or not tile_nums:
        return {
            "target_info": target_info,
            "locate_result": locate_result,
            "verify_result": None,
            "selected_crop": None,
            "confidence": confidence,
            "use_crop": False,
            "tiles": tiles,
            "grid_overlay": grid_overlay,
        }

    # 5. Get top crop(s) — take first valid tile
    selected_crop = None
    for tn in tile_nums[:2]:
        idx = tn - 1  # 1-based to 0-based
        if 0 <= idx < len(tiles):
            selected_crop = tiles[idx]
            break

    if selected_crop is None:
        return {
            "target_info": target_info,
            "locate_result": locate_result,
            "verify_result": None,
            "selected_crop": None,
            "confidence": confidence,
            "use_crop": False,
            "tiles": tiles,
            "grid_overlay": grid_overlay,
        }

    # 6. Verify crop
    verify_result = verify_crop(client, question_text, selected_crop, target_info)
    verify_conf = verify_result.get("confidence", "low")
    contains = verify_result.get("contains_target", False)
    sufficient = verify_result.get("sufficient", False)

    # 7. Decision gate: only use crop if high confidence on both
    use_crop = (
        confidence == "high"
        and contains
        and verify_conf in ("high", "medium")
    )

    return {
        "target_info": target_info,
        "locate_result": locate_result,
        "verify_result": verify_result,
        "selected_crop": selected_crop,
        "confidence": confidence if use_crop else "low",
        "use_crop": use_crop,
        "tiles": tiles,
        "grid_overlay": grid_overlay,
    }
