"""
Step17: Skill opportunity audit for MathVision-Mini (full 304 questions).

Goal: find skill families where the same visual operation appears 5+ times,
programs can extract structure, and baseline has wrong questions to rescue.

Does NOT run baseline or write new tools. Only classifies questions into
skill families and produces an audit table.

Classification is based on keyword patterns in question text + subject.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
BASELINE_114 = ROOT / "results" / "mathvision_mini_subset" / "full_pilot.jsonl"
BASELINE_304 = ROOT / "results" / "mathvision_mini_full" / "full_pilot.jsonl"
OUTPUT_DIR = ROOT / "results" / "skill_opportunity_audit"


# ── Skill family definitions ──────────────────────────────────────────

class SkillFamily:
    def __init__(self, name: str, description: str, keywords: list[str],
                 anti_keywords: list[str] | None = None,
                 subjects: list[str] | None = None,
                 min_keyword_hits: int = 1):
        self.name = name
        self.description = description
        self.keywords = keywords
        self.anti_keywords = anti_keywords or []
        self.subjects = subjects  # if set, only match within these subjects
        self.min_keyword_hits = min_keyword_hits

    def match(self, question: str, subject: str) -> bool:
        q = question.lower()
        if self.subjects and subject not in self.subjects:
            return False
        hits = sum(1 for kw in self.keywords if kw in q)
        antis = sum(1 for ak in self.anti_keywords if ak in q)
        return hits >= self.min_keyword_hits and antis == 0


FAMILIES = [
    # ── 1. Overlap / layer-order ──────────────────────────────────
    SkillFamily(
        "overlap_layer_order",
        "Overlapping shapes, card/stack ordering, which is on top/middle/bottom",
        keywords=[
            "on top of each other", "on top of one another",
            "stacked", "stack", "pile", "piled",
            "layer", "layers",
            "overlap", "overlapping",
            "collected up", "collected",
            "placed on top", "placed over",
            "which is on top", "which is at the bottom",
            "which is in the middle",
        ],
        anti_keywords=["fold"],
        subjects=["descriptive geometry", "combinatorial geometry", "topology"],
        min_keyword_hits=1,
    ),

    # ── 2. Grid / path counting ──────────────────────────────────
    SkillFamily(
        "grid_path_counting",
        "Count unit squares, grid area, path length on grid, cell counting",
        keywords=[
            "unit square", "grid", "how many square",
            "how many cell", "number of square",
            "1x1 square", "1 × 1",
            "count the square", "count the cell",
            "area of the figure", "area of the shape",
            "how many small square",
        ],
        anti_keywords=["cube", "3d"],
        subjects=["combinatorial geometry", "counting", "metric geometry - area",
                  "metric geometry - length", "arithmetic"],
        min_keyword_hits=1,
    ),

    # ── 3. Graph connectivity / topology ──────────────────────────
    SkillFamily(
        "graph_connectivity",
        "Paths, routes, bridges, Euler paths, connected components in graphs",
        keywords=[
            "path", "route", "bridge", "bridges",
            "connected", "euler", "hamilton",
            "graph", "network", "node", "edge",
            "without lifting", "draw without",
            "traversable",
        ],
        subjects=["graph theory", "topology"],
        min_keyword_hits=1,
    ),

    # ── 4. Piece complement / shape matching ──────────────────────────
    SkillFamily(
        "piece_complement",
        "Which piece fits/completes the shape, puzzle piece, missing part",
        keywords=[
            "which piece", "fits", "complete the",
            "missing piece", "puzzle", "jigsaw",
            "fill the", "fill in the",
            "can be combined", "put together",
            "form the", "form a",
        ],
        subjects=["combinatorial geometry", "descriptive geometry", "topology",
                  "transformation geometry"],
        min_keyword_hits=1,
    ),

    # ── 5. Transformation / rotation / reflection ──────────────────
    SkillFamily(
        "transformation",
        "Rotate, flip, reflect, mirror, symmetry operations on shapes",
        keywords=[
            "rotat", "turn", "flip", "reflect", "mirror",
            "symmetr", "fold", "unfold",
            "transform",
            "after rotation", "after reflection", "after folding",
            "turned around", "turned over",
            "same as", "looks the same",
            "can be turned",
        ],
        subjects=["transformation geometry", "descriptive geometry"],
        min_keyword_hits=1,
    ),

    # ── 6. Table / grid logic with visual transcription ──────────
    SkillFamily(
        "table_grid_logic",
        "Read values from table/grid in image, fill in cells, Latin square",
        keywords=[
            "table", "row", "column",
            "each row", "each column",
            "fill in", "each cell",
            "latin square", "magic square",
            "sudoku",
            "grid with", "grid shown",
        ],
        subjects=["combinatorics", "logic", "arithmetic", "algebra"],
        min_keyword_hits=1,
    ),

    # ── 7. Counting regions / objects ──────────────────────────────
    SkillFamily(
        "counting_regions",
        "Count triangles, rectangles, circles, regions, intersections in diagram",
        keywords=[
            "how many triangle", "how many rectangle",
            "how many square", "how many circle",
            "how many region", "how many part",
            "how many line", "how many segment",
            "number of triangle", "number of rectangle",
            "count the triangle", "count the rectangle",
        ],
        subjects=["counting", "combinatorial geometry", "metric geometry - area"],
        min_keyword_hits=1,
    ),

    # ── 8. Solid geometry / 3D views / nets ──────────────────────
    SkillFamily(
        "solid_geometry_3d",
        "3D views, nets, folding/unfolding, cubes, prisms, pyramids",
        keywords=[
            "cube", "cubes", "prism", "pyramid", "sphere", "cylinder",
            "net", "unfold", "3d", "solid",
            "view from", "front view", "top view", "side view",
            "die", "dice",
            "how many cube", "pile of cube", "tower of cube",
            "fold the", "folded",
            "surface area",
        ],
        subjects=["solid geometry", "descriptive geometry", "combinatorics",
                  "combinatorial geometry"],
        min_keyword_hits=1,
    ),

    # ── 9. Angle / measurement from diagram ──────────────────────
    SkillFamily(
        "angle_measurement",
        "Measure angles, lengths, perimeters from geometric diagrams",
        keywords=[
            "angle", "degree", "perimeter", "length of",
            "how long", "how far", "how wide",
            "circumference", "radius", "diameter",
            "measure",
        ],
        subjects=["metric geometry - angle", "metric geometry - length",
                  "metric geometry - area", "descriptive geometry"],
        min_keyword_hits=1,
    ),

    # ── 10. Pattern / sequence ──────────────────────────────────
    SkillFamily(
        "pattern_sequence",
        "Continue the pattern, find the next in sequence, repeating patterns",
        keywords=[
            "pattern", "sequence", "next", "continue",
            "follow", "follows",
            "nth", "n-th",
            "repeating",
        ],
        subjects=["arithmetic", "algebra", "logic", "counting"],
        min_keyword_hits=1,
    ),

    # ── 11. Combinatorics / counting possibilities ──────────────────
    SkillFamily(
        "combinatorics_counting",
        "How many ways, possibilities, arrangements, selections",
        keywords=[
            "how many way", "how many possibility",
            "in how many", "number of way",
            "combination", "arrangement", "permutation",
            "selection", "choose",
        ],
        subjects=["combinatorics", "counting", "arithmetic"],
        min_keyword_hits=1,
    ),

    # ── 12. Shape decomposition / area calculation ──────────────────
    SkillFamily(
        "shape_area_calculation",
        "Calculate area of composite shapes, shaded regions, geometric figures",
        keywords=[
            "area of", "shaded", "shaded area", "shaded region",
            "calculate the area", "find the area",
            "total area",
        ],
        subjects=["metric geometry - area", "combinatorial geometry",
                  "metric geometry - length", "arithmetic"],
        min_keyword_hits=1,
    ),
]


def load_baseline(path: Path) -> dict[str, dict[str, Any]]:
    """Load baseline results keyed by question_id."""
    results = {}
    if not path.exists():
        return results
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                results[str(row["question_id"])] = row
    return results


def classify_question(question: str, subject: str) -> list[str]:
    """Return list of matching skill family names for a question."""
    matches = []
    for family in FAMILIES:
        if family.match(question, subject):
            matches.append(family.name)
    return matches


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset
    ds = load_from_disk(str(DATA_DIR))
    print(f"Loaded {len(ds)} questions from MathVision-Mini")

    # Load baseline results (try full 304 first, fall back to 114)
    baseline = load_baseline(BASELINE_304)
    baseline_114 = load_baseline(BASELINE_114)
    # Merge: prefer full baseline, fill gaps with 114-subset
    for qid, row in baseline_114.items():
        if qid not in baseline:
            baseline[qid] = row
    print(f"Baseline coverage: {len(baseline)}/{len(ds)}")

    # Classify all questions
    records = []
    family_counts: dict[str, list[dict]] = defaultdict(list)

    for row in ds:
        qid = str(row["id"])
        question = row.get("question", "")
        subject = row.get("subject", "")
        options = row.get("options", [])

        # Clean question text (remove image tags)
        q_clean = re.sub(r"<image\d+>", "", question).strip()

        families = classify_question(q_clean, subject)
        if not families:
            families = ["unclassified"]

        # Baseline info
        bl = baseline.get(qid, {})
        baseline_pred = bl.get("prediction", "?")
        baseline_correct = bl.get("correct", None)

        record = {
            "question_id": qid,
            "subject": subject,
            "question": q_clean[:300],
            "options": options,
            "answer": row.get("answer", ""),
            "level": row.get("level", ""),
            "skill_families": families,
            "baseline_prediction": baseline_pred,
            "baseline_correct": baseline_correct,
            "has_baseline": qid in baseline,
        }
        records.append(record)

        for fam in families:
            family_counts[fam].append(record)

    # Save per-question classification
    detail_path = OUTPUT_DIR / "question_classification.jsonl"
    with open(detail_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build audit table
    audit = []
    for family in FAMILIES:
        members = family_counts.get(family.name, [])
        n_total = len(members)
        if n_total == 0:
            continue

        n_with_baseline = sum(1 for m in members if m["has_baseline"])
        n_baseline_wrong = sum(
            1 for m in members
            if m["has_baseline"] and m["baseline_correct"] is False
        )
        n_baseline_correct = sum(
            1 for m in members
            if m["has_baseline"] and m["baseline_correct"] is True
        )

        qids = sorted(m["question_id"] for m in members)
        wrong_qids = sorted(
            m["question_id"] for m in members
            if m["has_baseline"] and m["baseline_correct"] is False
        )

        # Program extraction feasibility heuristic
        if family.name in ("overlap_layer_order", "grid_path_counting",
                           "graph_connectivity", "counting_regions",
                           "solid_geometry_3d", "table_grid_logic"):
            feasibility = "high"
        elif family.name in ("piece_complement", "transformation",
                             "shape_area_calculation"):
            feasibility = "medium"
        else:
            feasibility = "low"

        # Risk assessment
        if n_baseline_wrong >= 5 and feasibility in ("high", "medium"):
            risk = "low"
            action = "CANDIDATE: pursue skill implementation"
        elif n_baseline_wrong >= 3 and feasibility == "high":
            risk = "medium"
            action = "INVESTIGATE: deeper analysis needed"
        elif n_total >= 5 and n_baseline_wrong >= 2:
            risk = "medium"
            action = "MONITOR: may become viable with better tooling"
        else:
            risk = "high"
            action = "SKIP: insufficient scale or baseline wrong count"

        audit.append({
            "skill_family": family.name,
            "description": family.description,
            "n_candidates": n_total,
            "n_with_baseline": n_with_baseline,
            "n_baseline_correct": n_baseline_correct,
            "n_baseline_wrong": n_baseline_wrong,
            "program_extraction_feasibility": feasibility,
            "expected_risk": risk,
            "recommended_action": action,
            "candidate_qids": qids,
            "baseline_wrong_qids": wrong_qids,
        })

    # Add unclassified
    unclassified = family_counts.get("unclassified", [])
    if unclassified:
        audit.append({
            "skill_family": "unclassified",
            "description": "No skill family matched",
            "n_candidates": len(unclassified),
            "n_with_baseline": sum(1 for m in unclassified if m["has_baseline"]),
            "n_baseline_correct": sum(
                1 for m in unclassified
                if m["has_baseline"] and m["baseline_correct"] is True
            ),
            "n_baseline_wrong": sum(
                1 for m in unclassified
                if m["has_baseline"] and m["baseline_correct"] is False
            ),
            "program_extraction_feasibility": "unknown",
            "expected_risk": "unknown",
            "recommended_action": "REVIEW: check for missed families",
            "candidate_qids": sorted(m["question_id"] for m in unclassified),
            "baseline_wrong_qids": sorted(
                m["question_id"] for m in unclassified
                if m["has_baseline"] and m["baseline_correct"] is False
            ),
        })

    # Sort by n_baseline_wrong descending
    audit.sort(key=lambda x: x["n_baseline_wrong"], reverse=True)

    # Save audit table
    audit_path = OUTPUT_DIR / "audit_table.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    # Print summary
    print(f"\n{'='*80}")
    print(f"SKILL OPPORTUNITY AUDIT — MathVision-Mini ({len(ds)} questions)")
    print(f"Baseline coverage: {len(baseline)}/{len(ds)}")
    print(f"{'='*80}")
    print(f"{'Family':<30} {'N':>4} {'BL ✓':>5} {'BL ✗':>5} {'Feas':>6} {'Risk':>6} {'Action'}")
    print(f"{'-'*30} {'-'*4} {'-'*5} {'-'*5} {'-'*6} {'-'*6} {'-'*20}")
    for row in audit:
        print(
            f"{row['skill_family']:<30} "
            f"{row['n_candidates']:>4} "
            f"{row['n_baseline_correct']:>5} "
            f"{row['n_baseline_wrong']:>5} "
            f"{row['program_extraction_feasibility']:>6} "
            f"{row['expected_risk']:>6} "
            f"{row['recommended_action'][:50]}"
        )

    # Highlight promising families
    print(f"\n{'='*80}")
    print("PROMISING FAMILIES (n_baseline_wrong >= 3, feasibility >= medium):")
    promising = [
        a for a in audit
        if a["n_baseline_wrong"] >= 3
        and a["program_extraction_feasibility"] in ("high", "medium")
    ]
    if not promising:
        print("  None found.")
    for a in promising:
        print(f"\n  {a['skill_family']} ({a['n_candidates']} questions, {a['n_baseline_wrong']} baseline-wrong)")
        print(f"  Feasibility: {a['program_extraction_feasibility']}, Risk: {a['expected_risk']}")
        print(f"  Wrong QIDs: {a['baseline_wrong_qids']}")
        print(f"  Action: {a['recommended_action']}")

    print(f"\nSaved: {audit_path}")
    print(f"Detail: {detail_path}")


if __name__ == "__main__":
    main()
