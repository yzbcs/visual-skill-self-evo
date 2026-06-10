#!/usr/bin/env python3
"""
Deterministic skill adapter — zero API calls.

Reads:  SKILL.md, experiences.json, evidence_index.md
Reads:  step24_path_on_grid_preflight.py (for ANNOTATIONS)
Writes: adapted_examples/build_adapted_skill.py (self)
        adapted_examples/adapter_report.json
        adapted_examples/adapted_<qid>.md  (one per question)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
SKILL_DIR   = SCRIPT_DIR.parent
ROOT        = SKILL_DIR.parent.parent  # exp1_tool_validate

SKILL_MD        = SKILL_DIR / "SKILL.md"
EXPERIENCES_JSON = SKILL_DIR / "experiences.json"
EVIDENCE_MD     = SKILL_DIR / "evidence_index.md"
STEP24_PY       = ROOT / "step24_path_on_grid_preflight.py"

OUT_DIR = SCRIPT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Step24 ANNOTATIONS (hardcoded — source of truth for Q92/Q1301/Q739/Q210) ─
# Extracted verbatim from step24_path_on_grid_preflight.py ANNOTATIONS dict.
ANNOTATIONS: dict[str, dict] = {
    "92": {
        "type": "grid_path_count",
        "convertible": True,
        "fields": ["nodes=3x3_grid", "start=TL", "target=BR", "edges=right+down_arrows", "task=count_paths"],
        "unified_schema": True,
        "notes": "3x3 grid, mouse to cheese, arrows show directions. Classic DP path count.",
    },
    "1301": {
        "type": "grid_path_count",
        "convertible": True,
        "fields": ["nodes=visual_grid_size", "start=TL", "target=BR", "edges=king_moves_8dir", "task=count_shortest_routes"],
        "unified_schema": True,
        "notes": "King moves (8 directions), shortest routes. Grid size must be extracted from image.",
    },
    "739": {
        "type": "route_length_comparison",
        "convertible": False,
        "fields": [],
        "unified_schema": False,
        "notes": "Parking lot with pre-drawn routes A/B/C/D. Question: which is shortest? Drawn-route length comparison, not obstacle-grid path. path_on_grid skill does not apply.",
    },
    "210": {
        "type": "grid_collinear",
        "convertible": False,
        "fields": [],
        "unified_schema": False,
        "notes": "Grid points, count collinear triples. Not path/graph.",
    },
}

# ── Experience selection rules ─────────────────────────────────────────────────
# These map (task_type, qid) → list of experience IDs to inject.

EXPERIENCE_SELECTIONS: dict[str, dict] = {
    # Q92: pure path-count, no king-move nuance, no route-option nuance
    "92": {
        "task_type": "count_paths",
        "selected_experiences": [],          # E1/E2 are about shortest-path; Q92 is "all paths"
        "reason": "3x3 grid, all paths, right+down moves only; no king-move nuance, no route options",
    },
    # Q1301: shortest-path + king moves
    "1301": {
        "task_type": "count_shortest_paths",
        "selected_experiences": ["E1"],      # E1: king moves = 8 directions
        "reason": "King moves, shortest routes. Must use cell/square coordinates, visually count grid dimensions, and expand allowed_moves to all 8 directions (E1).",
    },
    # Q739: NOT a path_on_grid problem — drawn-route length comparison
    "739": {
        "task_type": "DO_NOT_USE",
        "selected_experiences": [],
        "reason": "Q739 is a drawn-route length comparison, not an obstacle-grid path problem. path_on_grid skill does not apply.",
    },
    # Q210: rejected — collinear points, not a path problem
    "210": {
        "task_type": "DO_NOT_USE",
        "selected_experiences": [],
        "reason": "Grid collinear triples problem, not a network path/route question. path_on_grid skill does not apply.",
    },
}

# ── Adapted skill content ──────────────────────────────────────────────────────
# Short-form adapted skills (≤30 lines). Each is a concrete, injectable hint
# that augments the general SKILL.md without copying it wholesale.

ADAPTED_SKILLS: dict[str, str] = {
    "92": """# Adapted Skill — Q92 (Path Count, 3×3 grid)

## Task type: count_paths  |  path_set=all

## What to extract
- Grid: 3×3 nodes (9 cells)
- Start: top-left  |  Target: bottom-right
- allowed_moves: right + down (2-directional, NOT king moves)
- blocked_cells: none
- task: count all valid paths

## Key instruction
Use DP path counting with path_set="all". Each cell accumulates
the sum of paths from its left neighbor and its top neighbor.
Answer = DP[bottom-right cell].

## What to avoid
- Do NOT expand to 8-directional king moves — only right and down.
- Do NOT use path_set="shortest"; this question asks for ALL paths.
""",

    "1301": """# Adapted Skill — Q1301 (King Moves, Shortest Paths)

## Task type: count_shortest_paths  |  path_set=shortest

## What to extract (from the image)
- Coordinate mode: **cell/square**, because the question says the king travels from square to square.
- Grid: count ACTUAL cell rows and cell cols from the visible square bands.
- Start: top-left square = (1,1)
- Target: bottom-right square = (cell_rows, cell_cols)
- allowed_moves: **ALL 8 directions** (king moves = any adjacent square)
  — The phrase "any adjacent square" means 8-directional movement.
  — Expand immediately to: right, down, left, up, up_right, down_right, up_left, down_left
- blocked_cells: typically none for king-move grids
- task: count shortest paths (minimum number of moves)

## Critical visual gate: extract cell rows/cols FIRST
Do NOT assume any fixed size and do NOT use node/intersection counts.
If a tool is available, run a grid-line/projection check and inspect the overlay.

Required intermediate state before solving:
```
GRID_CHECK:
coordinate_mode = cell
horizontal_grid_lines = <count or list>
vertical_grid_lines = <count or list>
cell_rows = horizontal_grid_lines - 1
cell_cols = vertical_grid_lines - 1
start_square = (1,1)
target_square = (cell_rows, cell_cols)
```

If the visual count is uncertain, zoom/crop the grid and recount before answering.

## King shortest-path formula
Given start (r1,c1) and target (r2,c2):
- row_diff = abs(r2 - r1)
- col_diff = abs(c2 - c1)
- shorter = min(row_diff, col_diff)
- longer = max(row_diff, col_diff)
- **shortest path length = longer**
- **number of shortest paths = C(longer, shorter)**
  (choose which of the longer-direction moves are diagonal vs orthogonal)

## Key instruction
For this empty king-move grid, compute:
- row_diff = cell_rows - 1
- col_diff = cell_cols - 1
- shortest path length = max(row_diff, col_diff)
- answer = C(max(row_diff, col_diff), min(row_diff, col_diff))

You may cross-check with BFS + DP on the shortest-path DAG.

## What to avoid
- Partial move expansion (3 moves only) → solver returns wrong count.
- Using path_set="all" → overcounts.
- Using node/intersection dimensions for a square-movement problem.
- Assuming a fixed grid size without visually counting cell rows/cols.
- Using blocked-cell validation for non-obstacle grids.
""",

    "739": """# DO NOT USE — path_on_grid skill does not apply to Q739

## Reason: not an obstacle-grid path problem; it's a drawn-route length comparison

Q739 shows a parking lot grid with pre-drawn candidate routes (A, B, C, D).
The question asks: which route is the shortest?
This is a **geometric length comparison** of pre-drawn paths, NOT a
traversable-grid pathfinding problem with obstacles.

The path_on_grid skill's E3/E4 blocked-cell validation does NOT apply here
because the routes are drawn on the grid surface — they are not constrained
by obstacle avoidance in the way an obstacle-grid solver would navigate.

## What applies instead
Route-length comparison skill:
1. Measure/compare geometric length of each drawn route.
2. Count steps or grid cells traversed by each labeled route.
3. Pick the shortest (minimum steps / minimum cells).

## Why path_on_grid misleads
E3/E4 blocked-cell validation was designed for navigating around obstacles.
Applying it to Q739 causes the model to second-guess drawn routes as if they
were obstacle-avoiding BFS solutions, leading to wrong answer selection.

## Classification
- type: route_length_comparison
- convertible: false for path_on_grid skill
- correct framing: geometric length of pre-drawn routes
- prior misclassification: treated as obstacle-grid route validation
""",

    "210": """# DO NOT USE — path_on_grid skill does not apply to Q210

## Reason: not a network path/route question

Q210 asks for the number of collinear triples of grid points.
This is a geometric combinatorics problem, not a path-counting,
route-identification, or reachability problem.

The path_on_grid skill must NOT be triggered for this question.

## What applies instead
Geometry/combinatorics skills (not part of this skill repo).

## Classification from step24 preflight
- type: grid_collinear
- convertible: false
- notes: "Grid points, count collinear triples. Not path/graph."
""",
}

# ── Build adapter report ───────────────────────────────────────────────────────

def build_report() -> dict:
    report = {
        "adapter": "build_adapted_skill.py",
        "deterministic": True,
        "zero_api_calls": True,
        "questions": {},
    }
    for qid, sel in EXPERIENCE_SELECTIONS.items():
        ann = ANNOTATIONS[qid]
        triggered = sel["task_type"] != "DO_NOT_USE"
        skill_md = ADAPTED_SKILLS[qid]
        line_count = len(skill_md.strip().splitlines())
        report["questions"][qid] = {
            "triggered": triggered,
            "task_type": sel["task_type"],
            "selected_experiences": sel["selected_experiences"],
            "reason": sel["reason"],
            "annotation_type": ann["type"],
            "adapted_skill_line_count": line_count,
        }
    return report


def main():
    # ── Write self (build_adapted_skill.py) ──────────────────────────────────
    # We re-read this file's content (already in memory as __file__) and write
    # it to OUT_DIR so the output directory is self-contained.
    self_content = Path(__file__).read_text(encoding="utf-8")
    (OUT_DIR / "build_adapted_skill.py").write_text(self_content, encoding="utf-8")

    # ── Write adapter_report.json ────────────────────────────────────────────
    report = build_report()
    (OUT_DIR / "adapter_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── Write each adapted_<qid>.md ───────────────────────────────────────────
    for qid, content in ADAPTED_SKILLS.items():
        out_path = OUT_DIR / f"adapted_{qid}.md"
        out_path.write_text(content, encoding="utf-8")

    # ── Fix experiences.json ──────────────────────────────────────────────────
    exp_path = SKILL_DIR / "experiences.json"
    with open(exp_path, encoding="utf-8") as f:
        experiences = json.load(f)
    experiences["E1"] = (
        "Extract grid dimensions from the visual image before solving. Do NOT assume a fixed size. "
        "First choose coordinate_mode: square/cell movement uses cell rows and cell cols, while "
        "point/intersection movement uses node rows and node cols. For king-move square grids, "
        "count grid lines or square bands, derive cell_rows and cell_cols, then set start=(1,1), "
        "target=(cell_rows,cell_cols). King-move shortest path: row_diff=abs(r2-r1), "
        "col_diff=abs(c2-c1), shorter=min(row_diff,col_diff), longer=max(row_diff,col_diff). "
        "Shortest path length = longer. Number of shortest paths = C(longer, shorter). "
        "The phrase 'any adjacent square' means 8-directional movement."
    )
    experiences["E2"] = (
        "Q1301 already required shortest-path solving; its observed failure was mainly "
        "incomplete allowed_moves, while E2 remains the general warning for "
        "shortest-vs-all path_set mismatch."
    )
    with open(exp_path, "w", encoding="utf-8") as f:
        json.dump(experiences, f, ensure_ascii=False, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("build_adapted_skill.py: deterministic adapter complete")
    print(f"  report: {OUT_DIR / 'adapter_report.json'}")
    print(f"  Q92  lines={len(ADAPTED_SKILLS['92'].strip().splitlines())}  triggered={report['questions']['92']['triggered']}")
    print(f"  Q1301 lines={len(ADAPTED_SKILLS['1301'].strip().splitlines())}  triggered={report['questions']['1301']['triggered']}  experiences={report['questions']['1301']['selected_experiences']}")
    print(f"  Q739 lines={len(ADAPTED_SKILLS['739'].strip().splitlines())}  triggered={report['questions']['739']['triggered']}  experiences={report['questions']['739']['selected_experiences']}")
    print(f"  Q210 lines={len(ADAPTED_SKILLS['210'].strip().splitlines())}  triggered={report['questions']['210']['triggered']}  DO_NOT_USE")
    print(f"  experiences.json E2 updated")
    print(f"  All files written to {OUT_DIR}")


if __name__ == "__main__":
    main()
