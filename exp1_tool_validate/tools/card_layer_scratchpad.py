"""
Card layer-order scratchpad for Q90-style stacked card problems.

Target: images showing N overlapping same-size square cards,
each with a distinct gray-level fill. The tool segments visible
fragments, estimates full square extents, derives pairwise
over/under relations, and produces a candidate topological order.

Pipeline:
  1. K-means segmentation -> N card regions + background
  2. Per-card visible fragment polygon extraction
  3. Full square bbox estimation (all cards are equal squares)
  4. Pairwise overlap: if A's color covers part of B's estimated
     bbox, then A is over B
  5. Topological sort -> candidate collection order
  6. Annotated scratchpad image
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Distinct colors for card visualization (up to 8 cards)
CARD_COLORS = [
    (220, 50, 50),    # red
    (50, 150, 220),   # blue
    (50, 180, 80),    # green
    (220, 160, 30),   # orange
    (150, 60, 200),   # purple
    (30, 190, 180),   # teal
    (200, 80, 160),   # pink
    (120, 120, 120),  # gray
]


@dataclass
class CardInfo:
    """One card's detected information."""
    card_id: int
    cluster_id: int
    gray_center: int
    visible_mask: np.ndarray
    visible_area: int
    fragment_polygon: list[tuple[int, int]]  # visible outline vertices
    estimated_bbox: tuple[int, int, int, int]  # x, y, w, h of full square
    pixel_area: float = 0.0  # visible area relative to full square
    is_outline: bool = False  # True if this cluster is outline/border, not a card fill
    is_white: bool = False  # True if this is a white card detected by boundary, not gray level

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "cluster_id": self.cluster_id,
            "gray_center": int(self.gray_center),
            "visible_area": int(self.visible_area),
            "fragment_polygon": [list(p) for p in self.fragment_polygon],
            "estimated_bbox": list(self.estimated_bbox),
            "pixel_area": round(float(self.pixel_area), 3),
            "is_outline": self.is_outline,
            "is_white": self.is_white,
        }


@dataclass
class LayerOrderResult:
    success: bool
    reason: str
    scratchpad_path: str
    source_path: str
    n_cards: int = 0
    card_side_px: float = 0.0
    cards: list[dict[str, Any]] = field(default_factory=list)
    pairwise_relations: list[dict[str, Any]] = field(default_factory=list)
    """Each: {"upper": card_id, "lower": card_id, "evidence": str, "boundary_px": int}"""
    candidate_order: list[int] = field(default_factory=list)
    """Top-to-bottom card order."""
    order_confidence: str = "unknown"
    """full / partial / ambiguous"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "reason": self.reason,
            "scratchpad_path": self.scratchpad_path,
            "source_path": self.source_path,
            "n_cards": self.n_cards,
            "card_side_px": round(float(self.card_side_px), 1),
            "cards": self.cards,
            "pairwise_relations": self.pairwise_relations,
            "candidate_order": self.candidate_order,
            "order_confidence": self.order_confidence,
        }


def build_card_layer_scratchpad(
    image_path: str | Path,
    output_path: str | Path | None = None,
    *,
    expected_n_cards: int = 5,
    dark_threshold: int = 200,
) -> dict[str, Any]:
    """
    Build a card layer-order scratchpad.

    Steps:
      1. K-means segmentation into k = expected_n_cards + 1 (cards + background).
      2. Identify background cluster (brightest gray center).
      3. For each card cluster, extract visible fragment polygon.
      4. Estimate full square bbox using the "all cards same size" constraint.
      5. Determine pairwise over/under from overlap evidence.
      6. Topological sort to produce candidate order.
      7. Generate annotated scratchpad image.
    """
    image_path = Path(image_path)
    if output_path is None:
        output_path = image_path.with_name(f"{image_path.stem}_card_layer_scratchpad.png")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        result = LayerOrderResult(False, "image_read_failed", str(output_path), str(image_path))
        _write_failure_scratchpad(image_path, output_path, result.reason)
        return result.to_dict()

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    try:
        # Step 1: K-means segmentation
        k = expected_n_cards + 1
        seg, centers = _segment_kmeans(gray, k)
        bg_cluster = int(np.argmax(centers))
        card_clusters = [i for i in range(k) if i != bg_cluster]

        # Sort card clusters by gray center (darkest first)
        card_clusters.sort(key=lambda c: centers[c])

        if len(card_clusters) < expected_n_cards:
            raise ValueError(
                f"only {len(card_clusters)} card clusters found, expected {expected_n_cards}"
            )

        # Step 1b: Detect outline cluster for side estimation exclusion.
        # The outline has small pixel area but large convex hull (thin border).
        # It may contain a real card's fill mixed with border pixels.
        outline_cluster = _detect_outline_cluster(seg, card_clusters, centers, gray.shape)

        # Step 2: Extract per-card visible fragments
        cards: list[CardInfo] = []
        for idx, ci in enumerate(card_clusters[:expected_n_cards]):
            mask = (seg == ci).astype(np.uint8) * 255
            area = int(np.sum(mask > 0))
            polygon = _extract_fragment_polygon(mask)
            cards.append(CardInfo(
                card_id=idx + 1,
                cluster_id=ci,
                gray_center=int(centers[ci]),
                visible_mask=mask,
                visible_area=area,
                fragment_polygon=polygon,
                estimated_bbox=(0, 0, 0, 0),
                is_outline=(ci == outline_cluster),
            ))

        # Step 3: Estimate card side length (exclude outline cluster)
        fill_cards = [c for c in cards if not c.is_outline]
        card_side = _estimate_card_side(fill_cards, gray.shape)
        if card_side < 20:
            raise ValueError(f"card side too small: {card_side:.1f}px")

        # Step 4: Estimate full square bbox for each card
        for card in cards:
            card.estimated_bbox = _estimate_full_bbox(card, card_side, gray.shape)
            bw, bh = card.estimated_bbox[2], card.estimated_bbox[3]
            card.pixel_area = card.visible_area / max(bw * bh, 1)

        # Step 4b: Detect white/near-background card
        # If we have fewer fill cards than expected, a white card may be
        # merged with the background. Find it as background-colored pixels
        # inside the card stack boundary.
        fill_cards = [c for c in cards if not c.is_outline]
        white_card = None
        if len(fill_cards) < expected_n_cards and outline_cluster is not None:
            white_card = _detect_white_card(
                seg, bg_cluster, outline_cluster,
                [c.cluster_id for c in fill_cards],
                gray.shape, card_side,
            )
            if white_card is not None:
                cards.append(white_card)
                fill_cards.append(white_card)

        # Step 5: Determine pairwise over/under relations (exclude outline)
        relations = _derive_pairwise_relations(fill_cards, seg, centers, bg_cluster)

        # Step 6: Topological sort (only fill cards)
        order, confidence = _topological_order(fill_cards, relations)

        result = LayerOrderResult(
            success=True,
            reason="ok",
            scratchpad_path=str(output_path),
            source_path=str(image_path),
            n_cards=len(cards),
            card_side_px=float(card_side),
            cards=[c.to_dict() for c in cards],
            pairwise_relations=relations,
            candidate_order=order,
            order_confidence=confidence,
        )

        _write_scratchpad(rgb, seg, centers, bg_cluster, cards, relations, order, output_path, result)
        return result.to_dict()

    except Exception as exc:
        result = LayerOrderResult(False, f"{type(exc).__name__}: {exc}", str(output_path), str(image_path))
        _write_failure_scratchpad(image_path, output_path, result.reason)
        return result.to_dict()


def _segment_kmeans(gray: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """K-means segmentation on gray image. Returns label map and cluster centers."""
    pixels = gray.reshape(-1, 1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    seg = labels.reshape(gray.shape).astype(np.uint8)
    centers = centers.flatten().astype(int)
    return seg, centers


def _detect_outline_cluster(
    seg: np.ndarray,
    card_clusters: list[int],
    centers: np.ndarray,
    shape: tuple[int, int],
) -> int | None:
    """
    Detect the outline/border cluster: it has small pixel area but
    its convex hull area is much larger (thin border around the card stack).
    """
    img_area = shape[0] * shape[1]
    for ci in card_clusters:
        mask = (seg == ci).astype(np.uint8) * 255
        pixel_area = int(np.sum(mask > 0))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(largest))
        # Outline: hull area >> pixel area (thin ring)
        if hull_area > pixel_area * 5 and pixel_area < img_area * 0.15:
            return ci
    return None


def _extract_fragment_polygon(mask: np.ndarray) -> list[tuple[int, int]]:
    """Extract the visible fragment outline as a polygon."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(largest, True)
    for eps in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(largest, eps * perimeter, True)
        if 3 <= len(approx) <= 12:
            return [(int(p[0][0]), int(p[0][1])) for p in approx]
    return [(int(p[0][0]), int(p[0][1])) for p in largest]


def _detect_white_card(
    seg: np.ndarray,
    bg_cluster: int,
    outline_cluster: int,
    fill_cluster_ids: list[int],
    shape: tuple[int, int],
    card_side: float,
) -> CardInfo | None:
    """
    Detect a white/near-background card hidden inside the card stack.

    Strategy:
      1. Find the card stack boundary from the outline cluster.
      2. Background-colored pixels inside this boundary that are NOT
         part of any detected fill card = the white card's visible area.
    """
    h, w = shape

    # Card stack interior: flood-fill the outline to get the filled region
    outline_mask = (seg == outline_cluster).astype(np.uint8) * 255
    # The outline traces the card edges. Fill the interior.
    # Use the convex hull of the outline as the stack boundary.
    contours, _ = cv2.findContours(outline_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    stack_mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(stack_mask, [cv2.convexHull(largest)], -1, 255, -1)

    # Now find background pixels inside the stack
    bg_mask = (seg == bg_cluster).astype(np.uint8) * 255
    # White card = background inside stack boundary
    white_mask = cv2.bitwise_and(bg_mask, stack_mask)
    white_pixels = int(np.sum(white_mask > 0))

    if white_pixels < 100:
        return None  # Too small to be a card

    # Extract polygon from white card region
    polygon = _extract_fragment_polygon(white_mask)

    # Assign the next card ID
    card_id = len(fill_cluster_ids) + 2  # +1 for outline, +1 for this card

    return CardInfo(
        card_id=card_id,
        cluster_id=bg_cluster,  # same cluster as background
        gray_center=0,  # placeholder, actual color is background-like
        visible_mask=white_mask,
        visible_area=white_pixels,
        fragment_polygon=polygon,
        estimated_bbox=_estimate_full_bbox_from_fragment(white_mask, card_side, shape),
        pixel_area=0.0,
        is_outline=False,
        is_white=True,
    )


def _estimate_full_bbox_from_fragment(
    mask: np.ndarray,
    card_side: float,
    shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Quick bbox estimation from a visible fragment mask."""
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return (0, 0, 0, 0)
    y_min, y_max = int(coords[0].min()), int(coords[0].max())
    x_min, x_max = int(coords[1].min()), int(coords[1].max())
    return (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)


def _estimate_card_side(cards: list[CardInfo], shape: tuple[int, int]) -> float:
    """
    Estimate card side length from visible fragments.

    Uses the card with the largest visible area that has a
    near-square bounding rectangle (top card is most complete).
    """
    best_side = 0.0
    for card in cards:
        mask = card.visible_mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        (_, (rw, rh), _) = rect
        # Only trust fragments with near-square minAreaRect
        aspect = max(rw, rh) / max(min(rw, rh), 1)
        if aspect < 1.5:
            side = max(rw, rh)
            if side > best_side:
                best_side = side

    # Fallback: use the longest dimension across all cards
    if best_side < 20:
        for card in cards:
            coords = np.where(card.visible_mask > 0)
            if len(coords[0]) == 0:
                continue
            bw = coords[1].max() - coords[1].min() + 1
            bh = coords[0].max() - coords[0].min() + 1
            side = max(bw, bh)
            if side > best_side:
                best_side = side

    return best_side


def _estimate_full_bbox(
    card: CardInfo,
    card_side: float,
    shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """
    Estimate the full square bbox for a card given its visible fragment.

    Uses the visible fragment polygon's straight edges as anchors.
    Cards are axis-aligned squares, so we look for horizontal/vertical
    edges in the fragment polygon.
    """
    mask = card.visible_mask
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return (0, 0, 0, 0)

    y_min, y_max = int(coords[0].min()), int(coords[0].max())
    x_min, x_max = int(coords[1].min()), int(coords[1].max())
    bw = x_max - x_min + 1
    bh = y_max - y_min + 1
    side = int(round(card_side))

    # If the visible fragment already spans close to card_side in both dims,
    # this is likely a nearly-complete card
    if bw >= side * 0.9 and bh >= side * 0.9:
        return (x_min, y_min, bw, bh)

    # Find which edges of the visible fragment are actual card edges
    # (not overlap boundaries). An edge is a card edge if it's long
    # and straight in the fragment polygon.
    # For axis-aligned cards, look for long horizontal/vertical polygon edges.
    detected_edges: dict[str, int] = {}
    poly = card.fragment_polygon
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        length = abs(x2 - x1) + abs(y2 - y1)
        if length < 10:
            continue
        # Horizontal edge (top or bottom of card)
        if abs(y2 - y1) < 3 and length > side * 0.3:
            y_val = (y1 + y2) // 2
            if y_val <= y_min + 5:
                detected_edges["top"] = y_val
            elif y_val >= y_max - 5:
                detected_edges["bottom"] = y_val
        # Vertical edge (left or right of card)
        if abs(x2 - x1) < 3 and length > side * 0.3:
            x_val = (x1 + x2) // 2
            if x_val <= x_min + 5:
                detected_edges["left"] = x_val
            elif x_val >= x_max - 5:
                detected_edges["right"] = x_val

    # Build bbox from detected edges, extending where needed
    est_x = detected_edges.get("left", x_min)
    est_y = detected_edges.get("top", y_min)
    est_right = detected_edges.get("right")
    est_bottom = detected_edges.get("bottom")

    # If we have opposing edges, use them directly
    if est_right is not None:
        est_w = est_right - est_x
    else:
        est_w = side
    if est_bottom is not None:
        est_h = est_bottom - est_y
    else:
        est_h = side

    # If we have one horizontal edge but not the other, extend by card_side
    if est_right is None and "left" in detected_edges:
        est_w = side
    if est_bottom is None and "top" in detected_edges:
        est_h = side

    # Clamp to image bounds
    est_w = min(est_w, shape[1] - est_x)
    est_h = min(est_h, shape[0] - est_y)

    return (est_x, est_y, est_w, est_h)


def _derive_pairwise_relations(
    cards: list[CardInfo],
    seg: np.ndarray,
    centers: np.ndarray,
    bg_cluster: int,
) -> list[dict[str, Any]]:
    """
    Derive pairwise over/under relations from overlap evidence.

    For normal cards: if A's cluster color dominates in the overlap
    region of A's and B's estimated bboxes, A is over B.

    For white cards (is_white=True): they share the background cluster.
    Use convex hull logic — if the white card's visible area is inside
    B's convex hull (filling a gap in B's visible area), the white card
    is over B. If B has visible pixels overlapping the white card's
    visible area, B is over the white card.
    """
    h, w = seg.shape
    relations = []

    # Precompute convex hulls for all cards
    hull_masks: dict[int, np.ndarray] = {}
    for card in cards:
        contours, _ = cv2.findContours(
            card.visible_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            largest = max(contours, key=cv2.contourArea)
            hull_mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(hull_mask, [cv2.convexHull(largest)], -1, 255, -1)
            hull_masks[card.card_id] = hull_mask

    for i, card_a in enumerate(cards):
        for j, card_b in enumerate(cards):
            if i == j:
                continue

            if card_a.is_white:
                # White card as "upper": check if white card fills a gap in B
                # White card's visible area inside B's convex hull but NOT
                # overlapping B's actual visible pixels = white covers B there
                b_hull = hull_masks.get(card_b.card_id)
                if b_hull is None:
                    continue
                # White pixels inside B's hull but outside B's visible mask
                white_in_hull = cv2.bitwise_and(card_a.visible_mask, b_hull)
                white_over_b = cv2.bitwise_and(
                    white_in_hull,
                    cv2.bitwise_not(card_b.visible_mask),
                )
                pixels = int(np.sum(white_over_b > 0))
                if pixels > 50:
                    relations.append({
                        "upper": card_a.card_id,
                        "lower": card_b.card_id,
                        "evidence": f"white card {card_a.card_id} fills gap in card {card_b.card_id} hull ({pixels}px)",
                        "boundary_px": pixels,
                    })
            elif card_b.is_white:
                # Non-white card as "upper" over white card:
                # Check if A's visible pixels overlap white card's visible area
                a_over_white = cv2.bitwise_and(
                    card_a.visible_mask, card_b.visible_mask
                )
                pixels = int(np.sum(a_over_white > 0))
                if pixels > 50:
                    relations.append({
                        "upper": card_a.card_id,
                        "lower": card_b.card_id,
                        "evidence": f"card {card_a.card_id} (gray={card_a.gray_center}) visible over white card {card_b.card_id} ({pixels}px)",
                        "boundary_px": pixels,
                    })
            else:
                # Normal pair: check cluster colors in bbox overlap
                ax, ay, aw, ah = card_a.estimated_bbox
                bx, by, bw, bh = card_b.estimated_bbox
                ox1 = max(ax, bx)
                oy1 = max(ay, by)
                ox2 = min(ax + aw, bx + bw)
                oy2 = min(ay + ah, by + bh)
                if ox1 >= ox2 or oy1 >= oy2:
                    continue
                total_overlap = (ox2 - ox1) * (oy2 - oy1)
                overlap_region = seg[oy1:oy2, ox1:ox2]
                a_pixels = int(np.sum(overlap_region == card_a.cluster_id))
                b_pixels = int(np.sum(overlap_region == card_b.cluster_id))
                if a_pixels > b_pixels and a_pixels > 10:
                    relations.append({
                        "upper": card_a.card_id,
                        "lower": card_b.card_id,
                        "evidence": f"card {card_a.card_id} (gray={card_a.gray_center}) over card {card_b.card_id} (gray={card_b.gray_center}) in {a_pixels}/{total_overlap}px",
                        "boundary_px": a_pixels,
                    })

    return relations


def _topological_order(
    cards: list[CardInfo],
    relations: list[dict[str, Any]],
) -> tuple[list[int], str]:
    """
    Derive candidate top-to-bottom order via topological sort.

    Uses evidence-weighted tie-breaking: when multiple cards have
    in-degree 0, the card with the strongest "upper" evidence
    (sum of boundary_px for relations where it is the upper card)
    is processed first. This handles cases where two cards have no
    direct pairwise relation but differ in how strongly they cover
    shared lower cards.

    Returns (order, confidence).
    """
    import heapq

    n = len(cards)
    card_ids = [c.card_id for c in cards]

    adj: dict[int, set[int]] = {cid: set() for cid in card_ids}
    in_degree: dict[int, int] = {cid: 0 for cid in card_ids}

    # Evidence score: sum of boundary_px where this card is "upper"
    evidence: dict[int, float] = {cid: 0.0 for cid in card_ids}
    for rel in relations:
        u, v = rel["upper"], rel["lower"]
        if v not in adj[u]:
            adj[u].add(v)
            in_degree[v] += 1
        evidence[u] += rel.get("boundary_px", 0)

    # Kahn's algorithm with max-heap on evidence (negate for min-heap)
    heap = [(-evidence[cid], cid) for cid in card_ids if in_degree[cid] == 0]
    heapq.heapify(heap)

    order = []
    while heap:
        _, node = heapq.heappop(heap)
        order.append(node)
        for neighbor in adj[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                heapq.heappush(heap, (-evidence[neighbor], neighbor))

    if len(order) < n:
        remaining = [cid for cid in card_ids if cid not in order]
        order.extend(remaining)
        return order, "ambiguous"

    relation_pairs = {(rel["upper"], rel["lower"]) for rel in relations}
    missing = sum(
        1 for i, a in enumerate(order) for b in order[i + 1:]
        if (a, b) not in relation_pairs and (b, a) not in relation_pairs
    )
    total_pairs = n * (n - 1) // 2
    coverage = 1.0 - missing / max(total_pairs, 1)

    if coverage >= 0.9:
        confidence = "full"
    elif coverage >= 0.5:
        confidence = "partial"
    else:
        confidence = "ambiguous"

    return order, confidence


def _write_scratchpad(
    rgb: np.ndarray,
    seg: np.ndarray,
    centers: np.ndarray,
    bg_cluster: int,
    cards: list[CardInfo],
    relations: list[dict[str, Any]],
    order: list[int],
    output_path: Path,
    result: LayerOrderResult,
) -> None:
    """Generate the annotated scratchpad image."""
    original = Image.fromarray(rgb).convert("RGB")
    w, h = original.size
    font = ImageFont.load_default()

    # Panel 1: Segmentation overlay with card IDs
    seg_img = original.copy()
    for card in cards:
        color = CARD_COLORS[card.card_id - 1]
        mask_pil = Image.fromarray(card.visible_mask)
        color_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        color_overlay.paste((*color, 100), mask=mask_pil)
        seg_img = Image.alpha_composite(seg_img.convert("RGBA"), color_overlay).convert("RGB")
        # Draw fragment outline
        poly = card.fragment_polygon
        if len(poly) >= 3:
            draw = ImageDraw.Draw(seg_img)
            draw.line(poly + [poly[0]], fill=color, width=2)
        # Label at centroid of visible fragment
        coords = np.where(card.visible_mask > 0)
        if len(coords[0]) > 0:
            cy = int(coords[0].mean())
            cx = int(coords[1].mean())
            draw = ImageDraw.Draw(seg_img)
            label = f"C{card.card_id}"
            draw.text((cx - 8, cy - 6), label, fill=(0, 0, 0), font=font)
            draw.text((cx - 9, cy - 7), label, fill=(255, 255, 255), font=font)

    # Panel 2: Order visualization — numbered strips top to bottom
    order_h = h
    order_w = w
    order_img = Image.new("RGB", (order_w, order_h), "white")
    draw_order = ImageDraw.Draw(order_img)

    strip_h = max(order_h // (len(order) + 2), 30)
    y_start = (order_h - strip_h * len(order)) // 2

    for i, cid in enumerate(order):
        card = next(c for c in cards if c.card_id == cid)
        color = CARD_COLORS[cid - 1]
        y = y_start + i * strip_h
        x1 = order_w // 4
        x2 = order_w * 3 // 4
        # Colored strip
        draw_order.rectangle([x1, y + 2, x2, y + strip_h - 4], fill=color, outline=(0, 0, 0))
        # Label: position + card info
        rank = i + 1
        label = f"#{rank}: C{cid} (gray={card.gray_center})"
        draw_order.text((x1 + 8, y + strip_h // 2 - 6), label, fill=(255, 255, 255) if sum(color) < 400 else (0, 0, 0), font=font)
        # Arrow
        if i < len(order) - 1:
            ax = x2 + 10
            draw_order.line([(x2 + 5, y + strip_h - 4), (x2 + 5, y + strip_h + 4)], fill=(100, 100, 100), width=2)

    # Title
    draw_order.rectangle([0, 0, order_w, 22], fill=(30, 30, 30))
    draw_order.text((8, 6), f"detected order (top to bottom): {' > '.join(f'C{o}' for o in order)}", fill="white", font=font)

    # Panel 3: Text summary
    text_panel = _make_text_panel(result, (w, h))

    # Assemble 2×2 canvas
    canvas = Image.new("RGB", (w * 2 + 24, h * 2 + 24), "white")
    canvas.paste(_label(original, "original"), (0, 0))
    canvas.paste(_label(seg_img, "segmented cards (color overlay)"), (w + 24, 0))
    canvas.paste(_label(order_img, "detected layer order"), (0, h + 24))
    canvas.paste(text_panel, (w + 24, h + 24))
    canvas.save(output_path)


def _make_text_panel(result: LayerOrderResult, size: tuple[int, int]) -> Image.Image:
    panel = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    lines = [
        "card_layer_scratchpad v0",
        "",
        f"status: {result.reason}",
        f"n_cards: {result.n_cards}",
        f"card_side: {result.card_side_px:.0f}px",
        "",
        "Cards (sorted by gray level):",
    ]
    for card in result.cards:
        outline_tag = " [outline]" if card.get("is_outline") else ""
        lines.append(f"  C{card['card_id']}: gray={card['gray_center']:>3d} vis={card['visible_area']}px ({card['pixel_area']:.1%}){outline_tag}")

    lines.append("")
    lines.append(f"Pairwise relations ({len(result.pairwise_relations)}):")
    for rel in result.pairwise_relations:
        lines.append(f"  C{rel['upper']} over C{rel['lower']}")

    lines.append("")
    lines.append(f"CANDIDATE ORDER (top to bottom):")
    order_str = " > ".join(f"C{o}" for o in result.candidate_order)
    lines.append(f"  {order_str}")
    lines.append(f"  confidence: {result.order_confidence}")

    lines.extend([
        "",
        "Verifier task:",
        "- Read card numbers (1-5) from original image",
        "- Map each C-id to its card number",
        "- Verify the detected order makes sense",
        "- If accepted, output the answer option",
    ])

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
    draw.text((10, 10), "card_layer_scratchpad failed", fill="white", font=ImageFont.load_default())
    draw.text((10, 30), reason[:120], fill="white", font=ImageFont.load_default())
    image.save(output_path)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--n-cards", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(
        build_card_layer_scratchpad(args.image_path, args.output, expected_n_cards=args.n_cards),
        indent=2,
    ))
