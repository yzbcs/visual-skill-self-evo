"""
Step25a: grid_path_count Extraction Probe.

Test whether VLM can extract GraphIR JSON from path/grid images.
Two questions:
  Q92 (train): 3x3 grid, mouse→cheese, right+down arrows, answer=6
  Q1301 (holdout): 4x4 grid, king moves, answer=4

Pipeline:
  1. VLM sees image → outputs GraphIR JSON
  2. Validate JSON structure
  3. Solver computes answer from GraphIR
  4. Compare solver answer to ground truth

This tests EXTRACTION quality, not reasoning.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path

from datasets import load_from_disk
from PIL import Image

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
RESULT_DIR = ROOT / "results" / "grid_path_extraction_25a"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.grid_path_solver import solve_count_paths, validate_graphir
from utils.qwen_client import QwenClient

TEST_QIDS = ["92", "1301"]

# ── Extraction Prompt ───────────────────────────────────────────────────

EXTRACTION_SYSTEM = (
    "You are a visual structure extractor. "
    "Your ONLY job is to describe the grid and movement rules as JSON. "
    "Do NOT solve the problem. Do NOT calculate the answer. "
    "Output ONLY valid JSON, no markdown, no explanation."
)

EXTRACTION_PROMPT = """\
Analyze this grid/path image and extract its structure as JSON.

Question: {question}

Required JSON schema:
{
  "task": "count_paths",
  "path_set": "all" or "shortest",
  "grid": {"rows": <int>, "cols": <int>},
  "start": [<row>, <col>],
  "target": [<row>, <col>],
  "allowed_moves": [<list of direction strings>],
  "blocked_cells": [],
  "blocked_edges": []
}

Rules:
- path_set: "all" if question asks for all/total paths; "shortest" if it asks for shortest/minimum/fewest moves
- rows/cols: number of cells in the grid
- start/target: 1-indexed [row, col], top-left = [1, 1]
- allowed_moves: ALL directions the piece can move (e.g. king = 8 directions, not 3)
  Possible values: "right", "down", "left", "up", "up_right", "down_right", "up_left", "down_left"
- blocked_cells: cells that cannot be entered
- blocked_edges: edges that cannot be traversed

Look at the image carefully. Identify:
1. How many rows and columns the grid has
2. Where the start and target positions are
3. Which directions the arrows point (allowed moves)
4. Any blocked cells or missing edges

Output ONLY the JSON object."""


def load_question(qid: str) -> dict | None:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row.get("id", "")) == qid:
            return row
    return None


def save_image(row: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = row.get("decoded_image") or row.get("image")
    if hasattr(img, "save"):
        img.save(str(path))
    elif isinstance(img, bytes):
        path.write_bytes(img)
    return path


def extract_json(text: str) -> dict | None:
    """Extract JSON from VLM response."""
    # Try to find JSON in response
    # Remove markdown code blocks if present
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    # Try nested
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    return None


def run_extraction(qid: str, client: QwenClient, n_rounds: int = 3):
    """Run extraction probe for one question across multiple rounds."""
    row = load_question(qid)
    if row is None:
        print(f"Q{qid}: NOT FOUND")
        return None

    gt_answer = str(row.get("answer", ""))
    question = row.get("question", "")
    q_clean = re.sub(r"<image\d+>", "", question).strip()

    q_dir = RESULT_DIR / qid
    q_dir.mkdir(parents=True, exist_ok=True)
    orig_path = q_dir / "original.jpg"
    if not orig_path.exists():
        save_image(row, orig_path)

    orig_b64 = base64.b64encode(orig_path.read_bytes()).decode()

    extraction_prompt = EXTRACTION_PROMPT.replace("{question}", q_clean[:500])

    results = []
    for rnd in range(1, n_rounds + 1):
        print(f"\n  Round {rnd}/{n_rounds}...")

        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": extraction_prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
            ]},
        ]

        resp = client.chat(messages, temperature=0.0, max_tokens=512,
                           extra_payload={"enable_thinking": False})
        content = resp.get("content", "")
        reasoning = resp.get("reasoning_content", "")
        full_text = (reasoning + "\n" + content).strip()

        # Extract JSON
        spec = extract_json(full_text)

        if spec is None:
            print(f"    JSON parse FAILED")
            print(f"    Raw: {content[:200]}")
            results.append({
                "round": rnd, "json_valid": False, "spec": None,
                "solver_answer": None, "matches_gt": False,
                "raw_content": content, "error": "json_parse_failed",
            })
            continue

        # Validate
        valid, err = validate_graphir(spec)
        if not valid:
            print(f"    Validation FAILED: {err}")
            results.append({
                "round": rnd, "json_valid": False, "spec": spec,
                "solver_answer": None, "matches_gt": False,
                "raw_content": content, "error": err,
            })
            continue

        # Solve
        solver_result = solve_count_paths(spec)
        solver_answer = str(solver_result.get("answer", ""))
        matches = solver_answer == gt_answer

        # Save extraction
        (q_dir / f"extraction_r{rnd}.json").write_text(
            json.dumps(spec, indent=2), encoding="utf-8")

        print(f"    spec: {spec['grid']['rows']}x{spec['grid']['cols']}, "
              f"start={spec['start']}, target={spec['target']}, "
              f"moves={spec['allowed_moves']}")
        print(f"    solver: {solver_answer}, gt: {gt_answer}, "
              f"{'MATCH' if matches else 'MISMATCH'}")

        results.append({
            "round": rnd, "json_valid": True, "spec": spec,
            "solver_answer": solver_answer, "matches_gt": matches,
            "raw_content": content, "error": None,
            "solver_result": {k: v for k, v in solver_result.items()
                              if k != "grid_dp"},
        })

    # Summary
    valid_n = sum(1 for r in results if r["json_valid"])
    match_n = sum(1 for r in results if r["matches_gt"])
    print(f"\n  Q{qid} summary: {valid_n}/{n_rounds} valid JSON, "
          f"{match_n}/{n_rounds} solver matches GT")

    return {
        "qid": qid, "gt_answer": gt_answer, "question": question[:200],
        "valid_n": valid_n, "match_n": match_n, "n_rounds": n_rounds,
        "results": results,
    }


def main():
    client = QwenClient(model="qwen3-vl-flash")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for qid in TEST_QIDS:
        print(f"\n{'#'*60}")
        print(f"Q{qid}")
        print(f"{'#'*60}")
        all_results[qid] = run_extraction(qid, client, n_rounds=3)

    # Final verdict
    print(f"\n{'='*60}")
    print("STEP25a VERDICT")
    print(f"{'='*60}")

    q92 = all_results.get("92", {})
    q1301 = all_results.get("1301", {})

    q92_match = q92.get("match_n", 0) if q92 else 0
    q1301_match = q1301.get("match_n", 0) if q1301 else 0

    print(f"Q92 (train):   {q92_match}/3 extractions → correct answer")
    print(f"Q1301 (holdout): {q1301_match}/3 extractions → correct answer")

    if q92_match >= 2 and q1301_match >= 2:
        verdict = "PASS: extraction stable on both train and holdout"
    elif q92_match >= 2 and q1301_match == 0:
        verdict = "PARTIAL: train works but holdout fails, no transfer"
    elif q92_match == 0:
        verdict = "FAIL: extraction doesn't work even on train"
    else:
        verdict = f"MARGINAL: train={q92_match}/3, holdout={q1301_match}/3"

    print(f"\nVerdict: {verdict}")

    # Save
    out = {
        "verdict": verdict,
        "q92_match": q92_match,
        "q1301_match": q1301_match,
        "results": all_results,
    }
    out_path = RESULT_DIR / "step25a_summary.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
