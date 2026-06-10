"""
Visual State Renderer for Step19.

Fixed DSL with 10 primitives. Two operations:
  1. validate_spec()  — check JSON conforms to schema
  2. render_spec()    — render primitives onto a white canvas

No per-question logic. No CV.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# ── DSL Primitive Types ─────────────────────────────────────────────────

PRIMITIVE_TYPES = {
    "point", "line", "box", "polygon", "label",
    "arrow", "relation", "ordered_list", "graph", "transform",
}

# Required keys per primitive type
SCHEMA: dict[str, list[str]] = {
    "point":       ["id", "x", "y"],
    "line":        ["id", "points"],
    "box":         ["id", "x", "y", "w", "h"],
    "polygon":     ["id", "points"],
    "label":       ["id", "text", "x", "y"],
    "arrow":       ["id", "from_id", "to_id"],
    "relation":    ["id", "subject", "relation", "object"],
    "ordered_list": ["id", "items"],
    "graph":       ["id", "nodes", "edges"],
    "transform":   ["id", "source", "operation"],
}

# ── Validation ──────────────────────────────────────────────────────────


def validate_spec(spec: dict) -> tuple[bool, str]:
    """
    Validate a visual-state spec against the DSL schema.

    Returns (is_valid, error_message).
    """
    if not isinstance(spec, dict):
        return False, "Spec must be a JSON object"

    if "primitives" not in spec:
        return False, "Spec must have 'primitives' key"

    primitives = spec["primitives"]
    if not isinstance(primitives, list):
        return False, "'primitives' must be a list"

    all_ids: set[str] = set()
    for i, p in enumerate(primitives):
        if not isinstance(p, dict):
            return False, f"Primitive [{i}] must be an object"

        ptype = p.get("type")
        if ptype not in PRIMITIVE_TYPES:
            return False, (
                f"Primitive [{i}] has invalid type '{ptype}'. "
                f"Allowed: {sorted(PRIMITIVE_TYPES)}"
            )

        # Check required keys
        required = SCHEMA[ptype]
        for key in required:
            if key not in p:
                return False, (
                    f"Primitive [{i}] ({ptype}) missing required key '{key}'"
                )

        # Check id is string
        pid = p.get("id")
        if not isinstance(pid, str):
            return False, f"Primitive [{i}] 'id' must be a string"

        if pid in all_ids:
            return False, f"Duplicate id '{pid}' at primitive [{i}]"
        all_ids.add(pid)

        # Type-specific checks
        if ptype == "point":
            if not isinstance(p.get("x"), (int, float)):
                return False, f"Primitive [{i}] (point) 'x' must be a number"
            if not isinstance(p.get("y"), (int, float)):
                return False, f"Primitive [{i}] (point) 'y' must be a number"

        elif ptype == "box":
            for k in ("x", "y", "w", "h"):
                if not isinstance(p.get(k), (int, float)):
                    return False, f"Primitive [{i}] (box) '{k}' must be a number"

        elif ptype == "polygon":
            pts = p.get("points")
            if not isinstance(pts, list) or len(pts) < 3:
                return False, f"Primitive [{i}] (polygon) 'points' must have >= 3 items"
            for j, pt in enumerate(pts):
                if not isinstance(pt, dict) or "x" not in pt or "y" not in pt:
                    return False, f"Primitive [{i}] (polygon) points[{j}] needs x,y"

        elif ptype == "line":
            pts = p.get("points")
            if not isinstance(pts, list) or len(pts) < 2:
                return False, f"Primitive [{i}] (line) 'points' must have >= 2 items"

        elif ptype == "arrow":
            if not isinstance(p.get("from_id"), str):
                return False, f"Primitive [{i}] (arrow) 'from_id' must be a string"
            if not isinstance(p.get("to_id"), str):
                return False, f"Primitive [{i}] (arrow) 'to_id' must be a string"

        elif ptype == "graph":
            nodes = p.get("nodes")
            edges = p.get("edges")
            if not isinstance(nodes, list):
                return False, f"Primitive [{i}] (graph) 'nodes' must be a list"
            if not isinstance(edges, list):
                return False, f"Primitive [{i}] (graph) 'edges' must be a list"

        elif ptype == "ordered_list":
            items = p.get("items")
            if not isinstance(items, list) or len(items) == 0:
                return False, f"Primitive [{i}] (ordered_list) 'items' must be non-empty list"

        elif ptype == "transform":
            if not isinstance(p.get("source"), str):
                return False, f"Primitive [{i}] (transform) 'source' must be a string"
            if not isinstance(p.get("operation"), str):
                return False, f"Primitive [{i}] (transform) 'operation' must be a string"

    # Check arrow references exist
    for i, p in enumerate(primitives):
        if p.get("type") == "arrow":
            if p["from_id"] not in all_ids:
                return False, f"Primitive [{i}] (arrow) from_id '{p['from_id']}' not found"
            if p["to_id"] not in all_ids:
                return False, f"Primitive [{i}] (arrow) to_id '{p['to_id']}' not found"

    return True, "OK"


# ── Rendering ───────────────────────────────────────────────────────────

# Layout constants
CANVAS_W = 800
CANVAS_H = 800
PADDING = 40
FONT_SIZE = 16
TITLE_FONT_SIZE = 22

# Colors
COLORS = [
    "#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6",
    "#1ABC9C", "#E67E22", "#34495E", "#16A085", "#C0392B",
]


@dataclass
class RenderResult:
    success: bool
    image_path: str = ""
    error: str = ""
    n_primitives: int = 0


def _get_font(size: int = FONT_SIZE) -> Any:
    """Get a font, falling back to default if needed."""
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _resolve_coord(ref: str | dict, id_map: dict[str, dict]) -> tuple[float, float] | None:
    """Resolve a coordinate reference (id or {x,y}) to pixel coords."""
    if isinstance(ref, dict) and "x" in ref and "y" in ref:
        return (ref["x"], ref["y"])
    if isinstance(ref, str) and ref in id_map:
        obj = id_map[ref]
        if "x" in obj and "y" in obj:
            cx, cy = obj["x"], obj["y"]
            if "w" in obj:
                cx += obj.get("w", 0) / 2
            if "h" in obj:
                cy += obj.get("h", 0) / 2
            return (cx, cy)
    return None


def render_spec(spec: dict, output_path: str) -> RenderResult:
    """
    Render a validated visual-state spec to a PNG image.

    Returns RenderResult with image_path on success.
    """
    is_valid, err = validate_spec(spec)
    if not is_valid:
        return RenderResult(success=False, error=err)

    primitives = spec.get("primitives", [])
    title = spec.get("title", "Visual State")

    # Build id -> primitive map for cross-references
    id_map: dict[str, dict] = {}
    for p in primitives:
        id_map[p["id"]] = p

    # Create canvas
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    draw = ImageDraw.Draw(img)
    font = _get_font()
    title_font = _get_font(TITLE_FONT_SIZE)

    # Title
    draw.text((PADDING, 10), title, fill="#2C3E50", font=title_font)

    y_cursor = PADDING + TITLE_FONT_SIZE + 10

    for idx, p in enumerate(primitives):
        ptype = p["type"]
        color = COLORS[idx % len(COLORS)]

        if ptype == "point":
            x, y = p["x"], p["y"]
            r = 6
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)
            label = p.get("label", p["id"])
            draw.text((x + r + 4, y - 8), label, fill="#333", font=font)

        elif ptype == "box":
            x, y, w, h = p["x"], p["y"], p["w"], p["h"]
            draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
            label = p.get("label", p["id"])
            draw.text((x + 4, y + 2), label, fill=color, font=font)

        elif ptype == "line":
            pts = p["points"]
            coords = []
            for pt in pts:
                resolved = _resolve_coord(pt, id_map)
                if resolved:
                    coords.extend(resolved)
            if len(coords) >= 4:
                style = p.get("style", "solid")
                draw.line(coords, fill=color, width=2)

        elif ptype == "polygon":
            pts = p["points"]
            coords = [(pt["x"], pt["y"]) for pt in pts]
            fill_color = p.get("fill", None)
            if fill_color and fill_color.lower() not in ("none", "null", "transparent"):
                draw.polygon(coords, fill=fill_color, outline=color)
            else:
                draw.polygon(coords, outline=color, width=2)
            label = p.get("label", "")
            if label and coords:
                cx = sum(c[0] for c in coords) / len(coords)
                cy = sum(c[1] for c in coords) / len(coords)
                draw.text((cx - 10, cy - 8), label, fill="#333", font=font)

        elif ptype == "label":
            x, y = p["x"], p["y"]
            text = p["text"]
            draw.text((x, y), text, fill=color, font=font)

        elif ptype == "arrow":
            start = _resolve_coord(p["from_id"], id_map)
            end = _resolve_coord(p["to_id"], id_map)
            if start and end:
                draw.line([start[0], start[1], end[0], end[1]],
                          fill=color, width=2)
                # Arrowhead
                import math
                dx, dy = end[0] - start[0], end[1] - start[1]
                length = math.sqrt(dx * dx + dy * dy)
                if length > 0:
                    ux, uy = dx / length, dy / length
                    ax, ay = end[0] - ux * 10, end[1] - uy * 10
                    px, py = -uy * 6, ux * 6
                    draw.polygon([
                        (end[0], end[1]),
                        (ax + px, ay + py),
                        (ax - px, ay - py),
                    ], fill=color)
                label = p.get("label", "")
                if label:
                    mx = (start[0] + end[0]) / 2
                    my = (start[1] + end[1]) / 2
                    draw.text((mx + 4, my - 10), label, fill=color, font=font)

        elif ptype == "relation":
            subject = p["subject"]
            rel = p["relation"]
            obj = p["object"]
            text = f"{subject} --[{rel}]--> {obj}"
            draw.text((PADDING, y_cursor), text, fill=color, font=font)
            y_cursor += FONT_SIZE + 6

        elif ptype == "ordered_list":
            label = p.get("label", p["id"])
            items = p["items"]
            draw.text((PADDING, y_cursor), f"{label}:", fill="#2C3E50", font=font)
            y_cursor += FONT_SIZE + 4
            for j, item in enumerate(items):
                text = f"  {j + 1}. {item}"
                draw.text((PADDING + 20, y_cursor), text, fill="#333", font=font)
                y_cursor += FONT_SIZE + 2
            y_cursor += 6

        elif ptype == "graph":
            nodes = p.get("nodes", [])
            edges = p.get("edges", [])
            label = p.get("label", p["id"])

            # Layout nodes in a circle
            if nodes:
                cx, cy = 400, 450
                radius = min(200, 150 + len(nodes) * 5)
                import math
                node_positions = {}
                for j, node in enumerate(nodes):
                    angle = 2 * math.pi * j / len(nodes) - math.pi / 2
                    nx = cx + radius * math.cos(angle)
                    ny = cy + radius * math.sin(angle)
                    node_positions[node.get("id", str(j))] = (nx, ny)
                    # Draw node circle
                    r = 18
                    draw.ellipse([nx - r, ny - r, nx + r, ny + r],
                                 outline=color, width=2)
                    nlabel = node.get("label", node.get("id", str(j)))
                    draw.text((nx - 6, ny - 8), str(nlabel), fill="#333", font=font)

                # Draw edges
                for edge in edges:
                    src = edge.get("from", edge.get("from_id", ""))
                    dst = edge.get("to", edge.get("to_id", ""))
                    if src in node_positions and dst in node_positions:
                        sp = node_positions[src]
                        dp = node_positions[dst]
                        draw.line([sp[0], sp[1], dp[0], dp[1]],
                                  fill="#999", width=1)
                        elabel = edge.get("label", "")
                        if elabel:
                            mx = (sp[0] + dp[0]) / 2
                            my = (sp[1] + dp[1]) / 2
                            draw.text((mx + 2, my - 10), elabel,
                                      fill="#666", font=font)

        elif ptype == "transform":
            source = p["source"]
            operation = p["operation"]
            params = p.get("params", {})
            text = f"Transform: {source} -> {operation}"
            if params:
                text += f" ({json.dumps(params)})"
            draw.text((PADDING, y_cursor), text, fill=color, font=font)
            y_cursor += FONT_SIZE + 6

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out))
    return RenderResult(
        success=True,
        image_path=str(out),
        n_primitives=len(primitives),
    )
