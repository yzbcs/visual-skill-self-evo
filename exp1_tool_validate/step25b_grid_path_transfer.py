"""
Step25b: Grid Path Extraction — Q92 → Q739 Transfer Test.

Q92: 3x3 grid, right+down, count all paths (answer=6)
Q739: parking grid, blocked cells, shortest path, route comparison (answer=B)

Both use the same GraphIR schema. Q739 adds blocked_cells and path_set=shortest.

For Q739, the extraction needs:
  1. Grid structure + blocked cells
  2. S and F positions
  3. Candidate routes (A/B/C/D) and their lengths
  4. Which route length matches the BFS shortest distance

This is more ambitious than Q92. Failure modes are informative.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
RESULT_DIR = ROOT / "results" / "grid_path_extraction_25b"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.grid_path_solver import solve_count_paths, validate_graphir
from utils.qwen_client import QwenClient

TEST_QIDS = ["92", "739"]

EXTRACTION_SYSTEM = (
    "You are a visual structure extractor. "
    "Your ONLY job is to describe the grid and movement rules as JSON. "
    "Do NOT solve the problem. Do NOT calculate the answer. "
    "Output ONLY valid JSON, no markdown, no explanation."
)

# Two prompt variants: basic grid extraction and extended for route comparison
EXTRACTION_PROMPT_Q92 = """\
Question: {question}

Extract the grid structure as JSON:
{{
  "task": "count_paths",
  "path_set": "all" or "shortest",
  "grid": {{"rows": <int>, "cols": <int>}},
  "start": [<row>, <col>],
  "target": [<row>, <col>],
  "allowed_moves": [<direction strings>],
  "blocked_cells": [],
  "blocked_edges": []
}}

Rules:
- path_set: "all" if counting all paths, "shortest" if asking for minimum/shortest
- start/target: 1-indexed, top-left = [1, 1]
- allowed_moves: directions the piece can move
  Values: "right", "down", "left", "up", "up_right", "down_right", "up_left", "down_left"
- blocked_cells: cells with obstacles (as [row, col] pairs)

Output ONLY the JSON object."""

EXTRACTION_PROMPT_Q739 = """\
Question: {question}

This is a parking lot with cars blocking some cells. Someone moves from S to F.

Extract the grid structure as JSON:
{{
  "task": "shortest_path",
  "path_set": "shortest",
  "grid": {{"rows": <int>, "cols": <int>}},
  "start": [<row>, <col>],
  "target": [<row>, <col>],
  "allowed_moves": ["right", "down", "left", "up"],
  "blocked_cells": [[<r>, <c>], ...],
  "candidate_routes": {{
    "A": [[<r>, <c>], ...],
    "B": [[<r>, <c>], ...],
    "C": [[<r>, <c>], ...],
    "D": [[<r>, <c>], ...]
  }}
}}

Rules:
- start/target: S and F positions, 1-indexed, top-left = [1, 1]
- blocked_cells: every cell occupied by a car
- candidate_routes: for each labeled route (A/B/C/D), list the cell coordinates it passes through in order
- Count the number of cells in each route to determine its length

Output ONLY the JSON object."""


def extract_json(text: str) -> dict | None:
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def route_length(route_cells: list) -> int:
    """Count steps in a route (number of cells - 1)."""
    return max(0, len(route_cells) - 1)


def check_q739(spec: dict) -> dict:
    """
    For Q739: compute shortest path via BFS and compare candidate route lengths.
    """
    rows = spec["grid"]["rows"]
    cols = spec["grid"]["cols"]
    sr, sc = spec["start"]
    tr, tc = spec["target"]
    blocked = set(tuple(c) for c in spec.get("blocked_cells", []))
    moves = spec.get("allowed_moves", ["right", "down", "left", "up"])

    move_vectors = {
        "right": (0, 1), "down": (1, 0), "left": (0, -1), "up": (-1, 0),
        "up_right": (-1, 1), "down_right": (1, 1),
        "up_left": (-1, -1), "down_left": (1, -1),
    }

    # BFS shortest distance
    from collections import deque
    dist = {}
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            dist[(r, c)] = float("inf")
    dist[(sr, sc)] = 0
    queue = deque([(sr, sc)])
    while queue:
        r, c = queue.popleft()
        for move in moves:
            dr, dc = move_vectors.get(move, (0, 0))
            nr, nc = r + dr, c + dc
            if 1 <= nr <= rows and 1 <= nc <= cols and (nr, nc) not in blocked:
                if dist[(nr, nc)] == float("inf"):
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    queue.append((nr, nc))

    shortest = dist.get((tr, tc), float("inf"))

    # Compute candidate route lengths
    candidates = spec.get("candidate_routes", {})
    route_lens = {}
    for name, cells in candidates.items():
        route_lens[name] = route_length(cells)

    # Find which route matches shortest
    best = None
    for name, length in route_lens.items():
        if length == shortest:
            best = name
            break

    # If no exact match, find minimum route
    if best is None and route_lens:
        best = min(route_lens, key=route_lens.get)

    return {
        "bfs_shortest": shortest if shortest != float("inf") else None,
        "route_lengths": route_lens,
        "predicted_route": best,
    }


def load_question(qid: str) -> dict | None:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row.get("id", "")) == qid:
            return row
    return None


def save_image(row: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = row.get("decoded_image") or row.get("image")
    if hasattr(img, "save"):
        img.save(str(path))


def run_extraction(qid: str, client: QwenClient, prompt: str, n_rounds: int = 3):
    row = load_question(qid)
    if row is None:
        print(f"Q{qid}: NOT FOUND")
        return None

    gt = str(row.get("answer", ""))
    question = re.sub(r"<image\d+>", "", row.get("question", "")).strip()
    q_dir = RESULT_DIR / qid
    q_dir.mkdir(parents=True, exist_ok=True)
    orig_path = q_dir / "original.jpg"
    if not orig_path.exists():
        save_image(row, orig_path)
    orig_b64 = base64.b64encode(orig_path.read_bytes()).decode()

    prompt_text = prompt.replace("{question}", question[:500])

    results = []
    for rnd in range(1, n_rounds + 1):
        print(f"\n  Round {rnd}/{n_rounds}...")

        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
            ]},
        ]
        resp = client.chat(messages, temperature=0.0, max_tokens=512,
                           extra_payload={"enable_thinking": False})
        content = resp.get("content", "")
        full_text = (resp.get("reasoning_content", "") + "\n" + content).strip()

        spec = extract_json(full_text)
        if spec is None:
            print(f"    JSON parse FAILED. Raw: {content[:200]}")
            results.append({"round": rnd, "json_valid": False, "raw": content[:200]})
            continue

        # Save extraction
        (q_dir / f"extraction_r{rnd}.json").write_text(
            json.dumps(spec, indent=2), encoding="utf-8")

        # Validate basic structure
        valid, err = validate_graphir(spec)
        if not valid:
            # Q739 might have extra fields, check core fields
            has_grid = "grid" in spec and "rows" in spec.get("grid", {})
            has_start = "start" in spec
            has_target = "target" in spec
            if not (has_grid and has_start and has_target):
                print(f"    Validation FAILED: {err}")
                results.append({"round": rnd, "json_valid": False, "spec": spec,
                                "error": err, "raw": content[:200]})
                continue

        # Solve
        if qid == "92":
            solver = solve_count_paths(spec)
            solver_answer = str(solver.get("answer", ""))
            matches = solver_answer == gt
            print(f"    grid={spec['grid']}, start={spec['start']}, target={spec['target']}, "
                  f"moves={spec.get('allowed_moves')}, path_set={spec.get('path_set','all')}")
            print(f"    solver={solver_answer}, gt={gt}, {'MATCH' if matches else 'MISMATCH'}")
            results.append({"round": rnd, "json_valid": True, "spec": spec,
                            "solver_answer": solver_answer, "matches_gt": matches,
                            "path_set": spec.get("path_set", "all")})

        elif qid == "739":
            check = check_q739(spec)
            predicted = check.get("predicted_route")
            matches = predicted == gt
            print(f"    grid={spec['grid']}, start={spec['start']}, target={spec['target']}")
            print(f"    blocked={len(spec.get('blocked_cells', []))} cells, "
                  f"routes={check['route_lengths']}")
            print(f"    bfs_shortest={check['bfs_shortest']}, predicted={predicted}, "
                  f"gt={gt}, {'MATCH' if matches else 'MISMATCH'}")
            results.append({"round": rnd, "json_valid": True, "spec": spec,
                            "check": check, "predicted": predicted,
                            "matches_gt": matches})

    valid_n = sum(1 for r in results if r.get("json_valid"))
    match_n = sum(1 for r in results if r.get("matches_gt"))
    print(f"\n  Q{qid} summary: {valid_n}/{n_rounds} valid, {match_n}/{n_rounds} match GT")
    return {"qid": qid, "gt": gt, "valid_n": valid_n, "match_n": match_n,
            "n_rounds": n_rounds, "results": results}


def main():
    client = QwenClient(model="qwen3-vl-flash")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("STEP25b: Q92 → Q739 TRANSFER TEST")
    print("=" * 60)

    all_results = {}

    print(f"\n{'#'*60}")
    print("Q92 (train — validated)")
    print(f"{'#'*60}")
    all_results["92"] = run_extraction("92", client, EXTRACTION_PROMPT_Q92)

    print(f"\n{'#'*60}")
    print("Q739 (holdout — transfer)")
    print(f"{'#'*60}")
    all_results["739"] = run_extraction("739", client, EXTRACTION_PROMPT_Q739)

    # Verdict
    print(f"\n{'='*60}")
    print("VERDICT")
    print(f"{'='*60}")

    q92 = all_results.get("92", {})
    q739 = all_results.get("739", {})

    q92_match = q92.get("match_n", 0) if q92 else 0
    q739_valid = q739.get("valid_n", 0) if q739 else 0
    q739_match = q739.get("match_n", 0) if q739 else 0

    print(f"Q92:  {q92_match}/3 solver matches GT")
    print(f"Q739: {q739_valid}/3 valid JSON, {q739_match}/3 match GT")

    if q92_match >= 2 and q739_match >= 2:
        verdict = "PASS: extraction transfers from Q92 to Q739"
    elif q92_match >= 2 and q739_valid >= 2 and q739_match == 0:
        verdict = "PARTIAL: JSON valid but solver/answer wrong — check extraction details"
    elif q92_match >= 2 and q739_valid == 0:
        verdict = "FAIL: Q739 extraction completely fails"
    else:
        verdict = "UNSTABLE: Q92 itself not stable"

    print(f"\n{verdict}")

    out_path = RESULT_DIR / "step25b_summary.json"
    out_path.write_text(json.dumps({
        "verdict": verdict,
        "q92_match": q92_match,
        "q739_valid": q739_valid,
        "q739_match": q739_match,
        "results": all_results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
