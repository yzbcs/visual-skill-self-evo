"""
Oracle visual intermediate templates for Step20.

Each function generates the "ideal" intermediate image for a question.
The image shows structural relationships without giving the answer.

Rules:
- Can draw explicit relationships, structures, geometry
- Cannot write the final answer
- Cannot write "choose B" or "answer is 6"
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont

W, H = 800, 600
BG = "white"
LINE = "#333333"
ACCENT = "#E74C3C"
BLUE = "#3498DB"
GREEN = "#2ECC71"
ORANGE = "#F39C12"
GRAY = "#999999"


def _font(size: int = 16):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _title(draw: ImageDraw.Draw, text: str, y: int = 10):
    f = _font(18)
    draw.text((20, y), text, fill="#2C3E50", font=f)


def _label(draw: ImageDraw.Draw, x: float, y: float, text: str,
           color: str = LINE, size: int = 14):
    f = _font(size)
    draw.text((x, y), text, fill=color, font=f)


def _arrow(draw: ImageDraw.Draw, x1, y1, x2, y2, color=ACCENT, width=2):
    draw.line([(x1, y1), (x2, y2)], fill=color, width=width)
    dx, dy = x2 - x1, y2 - y1
    length = math.sqrt(dx * dx + dy * dy)
    if length > 0:
        ux, uy = dx / length, dy / length
        ax, ay = x2 - ux * 10, y2 - uy * 10
        px, py = -uy * 6, ux * 6
        draw.polygon([(x2, y2), (ax + px, ay + py), (ax - px, ay - py)], fill=color)


# ── Overlap/Layer ────────────────────────────────────────────────────────

def oracle_q90(path: str) -> str:
    """Card layer order: draw stacked cards with explicit overlap labels."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Card Stacking Structure (top-to-bottom reading)")

    # Draw 5 offset rectangles showing stacking
    cards = [
        (80, 80, 280, 280, "5", "#C0392B"),
        (120, 120, 320, 320, "2", "#2980B9"),
        (160, 160, 360, 360, "3", "#27AE60"),
        (200, 200, 400, 400, "1", "#8E44AD"),
        (240, 240, 440, 440, "4", "#D35400"),
    ]
    for i, (x1, y1, x2, y2, label, color) in enumerate(cards):
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        d.text((x1 + 10, y1 + 10), label, fill=color, font=_font(20))

    # Draw order arrows on the right
    base_x = 520
    order = ["5", "2", "3", "1", "4"]
    labels = ["topmost", "", "", "", "bottommost"]
    for i, (num, lbl) in enumerate(zip(order, labels)):
        y = 80 + i * 90
        d.rectangle([base_x, y, base_x + 60, y + 60], outline=LINE, width=2)
        d.text((base_x + 20, y + 18), num, fill=LINE, font=_font(20))
        if lbl:
            d.text((base_x + 70, y + 20), lbl, fill=GRAY, font=_font(12))
        if i < len(order) - 1:
            _arrow(d, base_x + 30, y + 60, base_x + 30, y + 90, GRAY, 2)

    d.text((base_x - 40, 560), "Collection order: top → bottom", fill=GRAY, font=_font(14))
    img.save(path)
    return path


def oracle_q35(path: str) -> str:
    """Stick layer order: draw explicit stacking diagram."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Stick Layer Order (explicit top-to-bottom)")

    sticks = [
        ("6", "top"),
        ("1", ""),
        ("7", ""),
        ("4", ""),
        ("3", ""),
        ("5", ""),
        ("2", "bottom"),
    ]
    for i, (num, pos) in enumerate(sticks):
        y = 60 + i * 70
        color = ACCENT if pos in ("top", "bottom") else (BLUE if pos == "MIDDLE" else LINE)
        d.rectangle([100, y, 700, y + 50], outline=color, width=3)
        d.text((110, y + 12), f"Stick {num}", fill=color, font=_font(18))
        if pos:
            d.text((550, y + 12), pos, fill=color, font=_font(16))
        if i < len(sticks) - 1:
            d.text((390, y + 50), "↓ above", fill=GRAY, font=_font(12))

    img.save(path)
    return path


def oracle_q99(path: str) -> str:
    """Plastic pieces stacking: draw overlap diagram."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Plastic Pieces Stacking Order")

    pieces = ["A", "B", "C", "D", "E"]
    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6"]
    for i, (piece, color) in enumerate(zip(pieces, colors)):
        y = 60 + i * 90
        d.rectangle([80 + i * 30, y, 380 + i * 30, y + 70], outline=color, width=3)
        d.text((90 + i * 30, y + 22), piece, fill=color, font=_font(22))

    d.text((500, 250), "Reading order from\n  top to bottom:", fill=LINE, font=_font(16))
    for i, (piece, color) in enumerate(zip(pieces, colors)):
        y = 300 + i * 40
        d.text((520, y), f"{i+1}. Piece {piece}", fill=color, font=_font(16))

    img.save(path)
    return path


# ── Path/Grid ────────────────────────────────────────────────────────────

def oracle_q92(path: str) -> str:
    """Mouse path: clean grid with allowed move directions."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Grid with Allowed Movement Directions")

    cell = 80
    ox, oy = 150, 100
    # Draw 3x3 grid
    for r in range(3):
        for c in range(3):
            x1 = ox + c * cell
            y1 = oy + r * cell
            d.rectangle([x1, y1, x1 + cell, y1 + cell], outline=LINE, width=2)

    # Mark start (top-left) and end (bottom-right)
    d.text((ox + 25, oy + 25), "S", fill=GREEN, font=_font(28))
    d.text((ox + 2 * cell + 25, oy + 2 * cell + 25), "E", fill=ACCENT, font=_font(28))

    # Draw allowed directions: right and down arrows
    for r in range(3):
        for c in range(3):
            cx = ox + c * cell + cell // 2
            cy = oy + r * cell + cell // 2
            if c < 2:
                _arrow(d, cx + 10, cy, cx + cell - 15, cy, BLUE, 2)
            if r < 2:
                _arrow(d, cx, cy + 10, cx, cy + cell - 15, ACCENT, 2)

    d.text((150, 400), "S = Start (mouse)", fill=GREEN, font=_font(14))
    d.text((150, 425), "E = End (cheese)", fill=ACCENT, font=_font(14))
    d.text((150, 450), "Red arrows = down, Blue arrows = right", fill=GRAY, font=_font(14))
    d.text((150, 475), "Question: How many distinct paths S → E?", fill=LINE, font=_font(14))

    img.save(path)
    return path


def oracle_q1301(path: str) -> str:
    """King routes: clean grid with king movement pattern."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "King Movement on 4x4 Grid")

    cell = 90
    ox, oy = 120, 80
    for r in range(4):
        for c in range(4):
            x1 = ox + c * cell
            y1 = oy + r * cell
            d.rectangle([x1, y1, x1 + cell, y1 + cell], outline=LINE, width=2)

    d.text((ox + 30, oy + 30), "S", fill=GREEN, font=_font(24))
    d.text((ox + 3 * cell + 30, oy + 3 * cell + 30), "E", fill=ACCENT, font=_font(24))

    # Show king moves from center cell (1,1)
    cx = ox + 1 * cell + cell // 2
    cy = oy + 1 * cell + cell // 2
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            tx = cx + dc * cell
            ty = cy + dr * cell
            _arrow(d, cx, cy, tx, ty, ORANGE, 1)

    d.text((120, 470), "King moves: any adjacent cell (8 directions)", fill=ORANGE, font=_font(14))
    d.text((120, 495), "S = Start, E = End", fill=GRAY, font=_font(14))
    d.text((120, 520), "How many shortest routes S → E?", fill=LINE, font=_font(14))

    img.save(path)
    return path


def oracle_q210(path: str) -> str:
    """Collinear points: clean grid showing line patterns."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "3x4 Grid — Collinear Triple Patterns")

    cell = 100
    ox, oy = 150, 60
    for r in range(3):
        for c in range(4):
            x = ox + c * cell
            y = oy + r * cell
            r_size = 8
            d.ellipse([x - r_size, y - r_size, x + r_size, y + r_size], fill=LINE)

    # Show example lines
    # Horizontal
    d.line([(ox, oy), (ox + 3 * cell, oy)], fill=ACCENT, width=2)
    d.text((ox + 3 * cell + 10, oy - 10), "horizontal", fill=ACCENT, font=_font(12))
    # Vertical
    d.line([(ox + cell, oy), (ox + cell, oy + 2 * cell)], fill=BLUE, width=2)
    d.text((ox + cell + 10, oy + 2 * cell + 5), "vertical", fill=BLUE, font=_font(12))
    # Diagonal
    d.line([(ox, oy), (ox + 2 * cell, oy + 2 * cell)], fill=GREEN, width=2)
    d.text((ox + 2 * cell + 10, oy + 2 * cell - 10), "diagonal", fill=GREEN, font=_font(12))

    d.text((120, 400), "Grid: 3 rows × 4 columns = 12 points", fill=LINE, font=_font(14))
    d.text((120, 425), "Question: How many ways to choose 3 collinear points?", fill=LINE, font=_font(14))
    d.text((120, 450), "Consider: horizontal, vertical, and diagonal lines", fill=GRAY, font=_font(14))

    img.save(path)
    return path


# ── Fold/Symmetry ────────────────────────────────────────────────────────

def oracle_q157(path: str) -> str:
    """Paper fold: show fold line + hole positions + mirror effect."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Paper Fold — Hole Mirror Effect")

    # Left: folded paper with holes
    d.rectangle([50, 80, 250, 300], outline=LINE, width=2)
    d.text((120, 55), "Folded", fill=GRAY, font=_font(14))
    # Fold line
    for y in range(80, 300, 8):
        d.line([(250, y), (250, y + 4)], fill=ACCENT, width=2)
    d.text((255, 85), "fold", fill=ACCENT, font=_font(12))
    # Holes on folded paper
    d.ellipse([100, 140, 120, 160], fill="black")
    d.ellipse([100, 220, 120, 240], fill="black")
    d.text((125, 140), "hole", fill=GRAY, font=_font(12))

    # Arrow showing unfold
    _arrow(d, 300, 190, 370, 190, LINE, 3)
    d.text((310, 170), "unfold", fill=GRAY, font=_font(12))

    # Right: unfolded paper with mirrored holes
    d.rectangle([400, 80, 700, 300], outline=LINE, width=2)
    d.text((510, 55), "Unfolded", fill=GRAY, font=_font(14))
    # Original holes (left side)
    d.ellipse([430, 140, 450, 160], fill="black")
    d.ellipse([430, 220, 450, 240], fill="black")
    # Mirrored holes (right side)
    d.ellipse([650, 140, 670, 160], fill=ACCENT)
    d.ellipse([650, 220, 670, 240], fill=ACCENT)
    # Mirror arrows
    for orig_y in [150, 230]:
        _arrow(d, 455, orig_y, 665, orig_y, ACCENT, 1)

    d.text((430, 160), "original", fill=GRAY, font=_font(10))
    d.text((625, 160), "mirror", fill=ACCENT, font=_font(10))

    d.text((50, 330), "Rule: each hole mirrors across the fold line", fill=LINE, font=_font(14))
    d.text((50, 355), "Question: which option shows the correct unfolded pattern?", fill=LINE, font=_font(14))

    img.save(path)
    return path


def oracle_q231(path: str) -> str:
    """Fold angle: show fold lines and angle relationships."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Paper Strip Folding — Angle Relationship")

    # Draw three fold stages
    for i, label in enumerate(["Fold 1", "Fold 2", "Fold 3"]):
        bx = 50 + i * 250
        by = 80
        d.text((bx + 60, by - 5), label, fill=BLUE, font=_font(14))
        d.rectangle([bx, by + 20, bx + 200, by + 40], fill="#EEE", outline=LINE, width=2)

    # Show angle relationship
    d.text((50, 200), "Angle relationship:", fill=LINE, font=_font(16))
    d.text((50, 230), "Each fold creates a symmetric angle", fill=GRAY, font=_font(14))
    d.text((50, 260), "α = 70° at the fold vertex", fill=ACCENT, font=_font(16))
    d.text((50, 290), "β = the angle at the folded vertex", fill=BLUE, font=_font(16))

    # Draw angle diagram
    cx, cy = 400, 380
    d.line([(cx - 150, cy), (cx + 150, cy)], fill=LINE, width=2)
    d.line([(cx, cy), (cx + 100, cy - 100)], fill=ACCENT, width=2)
    d.text((cx + 105, cy - 105), "α=70°", fill=ACCENT, font=_font(14))
    d.arc([cx - 30, cy - 30, cx + 30, cy + 30], 0, 45, fill=BLUE)
    d.text((cx + 35, cy - 15), "β?", fill=BLUE, font=_font(16))

    d.text((50, 500), "Find β given the three-fold symmetry and α = 70°", fill=LINE, font=_font(14))

    img.save(path)
    return path


def oracle_q126(path: str) -> str:
    """Ribbon cut: show folded ribbon layers + cut line."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Folded Ribbon — Cut Through Layers")

    # Draw ribbon as folded layers
    layers = 6
    layer_h = 30
    y_start = 80
    for i in range(layers):
        y = y_start + i * (layer_h + 5)
        color = ACCENT if i % 2 == 0 else BLUE
        d.rectangle([100, y, 700, y + layer_h], outline=color, width=2)
        d.text((110, y + 5), f"Layer {i+1}", fill=color, font=_font(14))

    # Cut line
    d.line([(400, y_start - 10), (400, y_start + layers * (layer_h + 5) + 10)],
           fill="#FF0000", width=3)
    d.text((410, y_start - 10), "SCISSORS CUT", fill="#FF0000", font=_font(14))

    d.text((100, 320), f"The ribbon is folded into multiple layers", fill=LINE, font=_font(14))
    d.text((100, 345), "One cut goes through ALL layers simultaneously", fill=LINE, font=_font(14))
    d.text((100, 370), "Consider: how many layers does the cut pass through?", fill=GRAY, font=_font(14))
    d.text((100, 400), "Question: How many total pieces after cutting?", fill=LINE, font=_font(14))

    img.save(path)
    return path


# ── Geometry/Redraw ──────────────────────────────────────────────────────

def oracle_q213(path: str) -> str:
    """Area problem: redraw square with labeled points and shaded region."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Square ABCD — Shaded Region")

    sq = 350
    ox, oy = 100, 80
    # Square
    d.rectangle([ox, oy, ox + sq, oy + sq], outline=LINE, width=2)
    # Labels
    d.text((ox - 20, oy - 20), "A", fill=LINE, font=_font(18))
    d.text((ox + sq + 5, oy - 20), "B", fill=LINE, font=_font(18))
    d.text((ox + sq + 5, oy + sq + 5), "C", fill=LINE, font=_font(18))
    d.text((ox - 20, oy + sq + 5), "D", fill=LINE, font=_font(18))
    # M = midpoint of AB
    mx = ox + sq // 2
    d.text((mx - 5, oy - 25), "M", fill=ACCENT, font=_font(16))
    d.ellipse([mx - 4, oy - 4, mx + 4, oy + 4], fill=ACCENT)

    # Diagonal lines creating shaded region
    d.line([(ox, oy + sq), (mx, oy)], fill=BLUE, width=2)  # D to M
    d.line([(ox, oy + sq), (ox + sq, oy)], fill=BLUE, width=2)  # D to B
    d.line([(mx, oy), (ox + sq, oy + sq)], fill=BLUE, width=2)  # M to C

    # Shade the region (rough polygon)
    d.polygon([(ox, oy + sq), (mx, oy), (ox + sq, oy), (ox + sq, oy + sq)],
              fill="#E8F5E9", outline=GREEN)

    d.text((100, 470), "Side = 1, M = midpoint of AB", fill=LINE, font=_font(14))
    d.text((100, 495), "Lines: D→M, D→B, M→C", fill=BLUE, font=_font(14))
    d.text((100, 520), "Question: area of the shaded (green) region?", fill=LINE, font=_font(14))

    img.save(path)
    return path


def oracle_q286(path: str) -> str:
    """Circle geometry: redraw with labeled points and angles."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Circle — Tangent & Secant")

    cx, cy, r = 300, 280, 150
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=LINE, width=2)

    # Points
    points = {"O": (cx, cy), "P": (cx, cy + r), "A": (cx - 100, cy - 110),
              "B": (cx + 80, cy - 115), "X": (cx + r + 100, cy + r)}
    for name, (px, py) in points.items():
        d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=ACCENT)
        d.text((px + 8, py - 12), name, fill=ACCENT, font=_font(16))

    # Tangent at P (horizontal)
    d.line([(cx - r - 50, cy + r), (cx + r + 150, cy + r)], fill=BLUE, width=2)
    d.text((cx + r + 20, cy + r + 5), "tangent", fill=BLUE, font=_font(12))

    # Secant through A, B
    d.line([(cx - 120, cy - 120), (cx + r + 100, cy + r + 20)], fill=GREEN, width=2)
    d.text((cx + r + 20, cy + r - 20), "secant", fill=GREEN, font=_font(12))

    d.text((50, 490), "Arc AP = 20, Arc BP = 16", fill=LINE, font=_font(14))
    d.text((50, 515), "Find angle AXP (angle between secant and tangent)", fill=LINE, font=_font(14))
    d.text((50, 540), "Formula: angle = (arc_AP - arc_BP) / 2", fill=GRAY, font=_font(12))

    img.save(path)
    return path


def oracle_q59(path: str) -> str:
    """Cube faces: draw net with labeled face positions."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Cube Net — Face Adjacency")

    cell = 80
    # Draw T-shaped net
    net = [
        (1, 0, "top"),
        (0, 1, "left"),
        (1, 1, "front"),
        (2, 1, "right"),
        (1, 2, "bottom"),
        (1, 3, "back"),
    ]
    ox, oy = 200, 60
    for col, row, label in net:
        x1 = ox + col * cell
        y1 = oy + row * cell
        d.rectangle([x1, y1, x1 + cell, y1 + cell], outline=LINE, width=2)
        d.text((x1 + 15, y1 + 30), label, fill=BLUE, font=_font(14))

    # Show which faces are shown in position 1 and position 2
    d.text((50, 440), "Position 1 shows: front, top, right", fill=ACCENT, font=_font(14))
    d.text((50, 465), "Position 2 shows: front, top, left", fill=GREEN, font=_font(14))
    d.text((50, 495), "Adjacent faces are known → opposite face is deducible", fill=LINE, font=_font(14))
    d.text((50, 520), "Question: Which face is opposite to the marked face?", fill=LINE, font=_font(14))

    img.save(path)
    return path


# ── Counting/Structure ───────────────────────────────────────────────────

def oracle_q4(path: str) -> str:
    """Digit counting: highlight where digits appear in the cat drawing."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Digit Locations in Cat Drawing")

    d.text((50, 60), "The cat image is composed using digit characters:", fill=LINE, font=_font(16))
    d.text((50, 90), "Eyes = digit shapes", fill=ACCENT, font=_font(14))
    d.text((50, 115), "Nose = digit shape", fill=BLUE, font=_font(14))
    d.text((50, 140), "Whiskers/mouth = digit shapes", fill=GREEN, font=_font(14))
    d.text((50, 165), "Body/tail = digit shapes", fill=ORANGE, font=_font(14))

    # List found digits with counts
    d.text((50, 220), "Digits found in the image:", fill=LINE, font=_font(16))
    digits = [
        ("0", "eyes (×2)", ACCENT),
        ("1", "body parts", BLUE),
        ("2", "?", GREEN),
        ("3", "ear?", ORANGE),
        ("5", "nose?", "#9B59B6"),
        ("9", "tail?", "#1ABC9C"),
    ]
    for i, (digit, where, color) in enumerate(digits):
        y = 260 + i * 35
        d.text((70, y), f"  '{digit}' — appears in: {where}", fill=color, font=_font(14))

    d.text((50, 500), "Question: How many DIFFERENT digits?", fill=LINE, font=_font(16))
    d.text((50, 530), "(Count each unique digit value only once)", fill=GRAY, font=_font(14))

    img.save(path)
    return path


def oracle_q41(path: str) -> str:
    """Triangle counting: outline each distinct triangle."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Triangle Regions in the Figure")

    d.text((50, 60), "The figure (girl shape) contains multiple triangles.", fill=LINE, font=_font(16))
    d.text((50, 85), "Each triangle = 3 vertices + 3 straight sides", fill=GRAY, font=_font(14))

    # Draw example triangles
    triangles = [
        ("T1", [(200, 120), (150, 200), (250, 200)], ACCENT),
        ("T2", [(300, 120), (250, 200), (350, 200)], BLUE),
        ("T3", [(150, 200), (350, 200), (250, 300)], GREEN),
        ("T4", [(200, 300), (150, 400), (250, 400)], ORANGE),
        ("T5", [(300, 300), (250, 400), (350, 400)], "#9B59B6"),
    ]
    for name, pts, color in triangles:
        d.polygon(pts, outline=color, width=2)
        cx = sum(p[0] for p in pts) // 3
        cy = sum(p[1] for p in pts) // 3
        d.text((cx - 10, cy - 8), name, fill=color, font=_font(12))

    d.text((50, 440), "Triangles shown above are EXAMPLES — there may be more.", fill=GRAY, font=_font(14))
    d.text((50, 470), "Check: head, hair, bow, dress, legs, arms for triangle shapes.", fill=GRAY, font=_font(14))
    d.text((50, 500), "Question: How many total triangles?", fill=LINE, font=_font(16))

    img.save(path)
    return path


def oracle_q11(path: str) -> str:
    """Cube counting: draw before/after structure."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _title(d, "Cube Construction — Before vs After")

    # Before: 3x3x2 = 18 cubes
    d.text((50, 50), "Before: 3×3×2 block", fill=LINE, font=_font(16))
    cell = 40
    for layer in range(2):
        d.text((50, 90 + layer * 120), f"Layer {layer + 1}:", fill=GRAY, font=_font(12))
        for r in range(3):
            for c in range(3):
                x = 120 + c * cell
                y = 80 + layer * 120 + r * cell
                d.rectangle([x, y, x + cell - 2, y + cell - 2],
                          outline=LINE, width=1, fill="#E8E8E8")
    d.text((50, 340), "Total: 3×3×2 = 18 cubes", fill=LINE, font=_font(14))

    # After: some cubes removed
    d.text((400, 50), "After: visible cubes", fill=ACCENT, font=_font(16))
    d.text((400, 80), "Count visible cubes from the picture", fill=GRAY, font=_font(14))
    d.text((400, 110), "Removed = 18 - (visible count)", fill=GRAY, font=_font(14))

    d.text((50, 400), "Strategy: count cubes in the AFTER picture", fill=LINE, font=_font(14))
    d.text((50, 425), "Answer = 18 - (cubes remaining)", fill=LINE, font=_font(14))
    d.text((50, 460), "Question: How many cubes did Lily take out?", fill=LINE, font=_font(16))

    img.save(path)
    return path


# ── Registry ─────────────────────────────────────────────────────────────

ORACLE_GENERATORS = {
    "90": oracle_q90,
    "35": oracle_q35,
    "99": oracle_q99,
    "92": oracle_q92,
    "1301": oracle_q1301,
    "210": oracle_q210,
    "157": oracle_q157,
    "231": oracle_q231,
    "126": oracle_q126,
    "213": oracle_q213,
    "286": oracle_q286,
    "59": oracle_q59,
    "4": oracle_q4,
    "41": oracle_q41,
    "11": oracle_q11,
}


# Oracle text descriptions (structured, no answer)
ORACLE_TEXTS = {
    "90": "Five cards stacked. Card 5 overlaps cards 1,2. Card 3 overlaps card 2. Card 1 overlaps cards 2,4. Card 4 overlaps cards 2,5. Card 2 is mostly covered. Cards collected top-to-bottom: the topmost card is collected first.",
    "35": "Seven sticks in a pile. Stick 2 is at the bottom. Stick 6 is at the top. From top to bottom the order is: 6, 1, 7, 4, 3, 5, 2. The question asks which stick is in the middle position.",
    "99": "Five plastic pieces stacked. The overlapping relationships show which piece is on top of which. Need to determine the order they were placed on the table.",
    "92": "3×3 grid. Mouse at top-left, cheese at bottom-right. Mouse can only move RIGHT or DOWN to adjacent cells. Need to count all distinct paths from S to E.",
    "1301": "4×4 grid. King piece starts at top-left, must reach bottom-right. King moves one square in any direction (8 possible moves). Need to count shortest routes.",
    "210": "Grid of 3 rows × 4 columns = 12 points. Need to count how many ways to choose 3 points that are collinear (lie on a single straight line). Consider horizontal, vertical, and diagonal lines.",
    "157": "Paper folded in half. Two holes stamped on the folded part. When unfolded, each hole creates a mirror copy across the fold line. Total holes = 2 original + 2 mirrored = 4 holes in symmetric positions.",
    "231": "Strip of paper folded three times. Each fold creates a symmetric angle. Given α = 70° at the fold vertex, find β. Each fold reflects the angle, so after 3 folds the angle relationship involves the reflection pattern.",
    "126": "Ribbon is folded into multiple layers (visible in the picture). A single vertical cut goes through ALL layers simultaneously. Think about how many separate pieces each cut layer creates.",
    "213": "Square ABCD with side length 1. M is the midpoint of AB. Lines drawn: D to M, D to B, M to C. The shaded region is bounded by these lines. Need its area as a fraction of the square.",
    "286": "Circle with center O, tangent at P. Arc AP = 20, Arc BP = 16. Angle between tangent and secant at external point X. Formula: tangent-secant angle = (arc_AP - arc_BP) / 2.",
    "59": "Cube shown in two orientations. Six faces with distinct patterns visible. Position 1 shows front+top+right faces. Position 2 shows front+top+left faces. Adjacent faces known → opposite face deducible by elimination.",
    "4": "Cat drawing made entirely of digit characters. Each body part (eyes, nose, ears, whiskers, tail, body) is formed from digit shapes. Need to count how many DISTINCT digit values appear.",
    "41": "Girl figure composed of triangle shapes. Each triangle has 3 straight sides. Check: head, hair, bow, dress top, dress bottom, arms, legs for triangles. Count ALL distinct triangles including overlapping ones.",
    "11": "Original structure: 3×3×2 block = 18 cubes. After removal, visible cubes need counting. Removed cubes = 18 - remaining visible cubes.",
}


PILOT_QIDS = list(ORACLE_GENERATORS.keys())
