#!/usr/bin/env python3
# TEXT-ONLY SANITY TEST — not real visual questions
# This script generates text-ablation prompts only (no images).
# For real visual ablation with MathVision images, see visual_ablation_preview/.

"""
Ablation harness for path_on_grid skill transfer.

Generates prompts for 4 groups × 4 questions = 16 prompt variants.
Default --dry-run only generates prompts_preview.json and samples.json.
Pass --run to actually call the model API (not implemented in this预案).
"""

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to this file's location)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent.parent.parent.resolve()
SKILL_PATH = REPO_ROOT / "ace_xskill_memory" / "path_on_grid_v0" / "SKILL.md"
ADAPTED_DIR = REPO_ROOT / "ace_xskill_memory" / "path_on_grid_v0" / "adapted_examples"
ABLAION_DIR = Path(__file__).parent.resolve()

# ---------------------------------------------------------------------------
# Fixed sample list
# ---------------------------------------------------------------------------
SAMPLES = [
    # Q92 — positive: path count, adapted skill should apply
    {"qid": "92",  "group": "A"},
    {"qid": "92",  "group": "B"},
    {"qid": "92",  "group": "C"},
    {"qid": "92",  "group": "D"},
    # Q1301 — positive: king shortest paths,检验 E1 (8-direction king moves)
    {"qid": "1301", "group": "A"},
    {"qid": "1301", "group": "B"},
    {"qid": "1301", "group": "C"},
    {"qid": "1301", "group": "D"},
    # Q739 — positive: route-option,检验 E3/E4 (start/target gate + per-route validation)
    {"qid": "739",  "group": "A"},
    {"qid": "739",  "group": "B"},
    {"qid": "739",  "group": "C"},
    {"qid": "739",  "group": "D"},
    # Q210 — negative: should NOT trigger path_on_grid skill
    {"qid": "210",  "group": "A"},
    {"qid": "210",  "group": "B"},
    {"qid": "210",  "group": "C"},
    {"qid": "210",  "group": "D"},
]

# ---------------------------------------------------------------------------
# Synthetic question text (reconstructed from adapted skill annotations)
# ---------------------------------------------------------------------------
QUESTIONS = {
    "92": (
        "A 3×3 grid has a mouse at the top-left corner and cheese at the "
        "bottom-right corner. The mouse can only move right or down. "
        "How many distinct valid paths can the mouse take to reach the cheese?"
    ),
    "1301": (
        "A 4×4 grid has a king at the top-left corner and a princess at the "
        "bottom-right corner. The king can move to any adjacent square "
        "(including diagonals) in one step. What is the minimum number of moves "
        "required for the king to reach the princess, and how many distinct "
        "shortest paths achieve this minimum?"
    ),
    "739": (
        "In a parking lot grid, a car must travel from start S to finish F "
        "while avoiding parked cars (blocked cells). Four candidate routes are "
        "labeled A, B, C, and D. Each route is shown as a sequence of grid "
        "coordinates. Which route is the shortest valid path from S to F?"
    ),
    "210": (
        "A rectangular grid of points is given. How many triples of collinear "
        "points can be selected from this grid? (Three points are collinear if "
        "they lie on the same straight line.)"
    ),
}

# ---------------------------------------------------------------------------
# Adapted skill file mapping
# ---------------------------------------------------------------------------
ADAPTED_MAP = {
    "92":   "adapted_92.md",
    "1301": "adapted_1301.md",
    "739":  "adapted_739.md",
    "210":  "adapted_210.md",
}

# ---------------------------------------------------------------------------
# Irrelevant skill card (does NOT contain E1-E5)
# ---------------------------------------------------------------------------
IRRELEVANT_SKILL = """# Skill: Stacking Order / Arrangement

## When to Use
Trigger this skill when the question asks about:
- Determining the order of items in a stack or pile
- Which item is on top / at the bottom / in the middle
- Physical arrangement or stacking sequence
- Layer ordering based on visual overlap

## Workflow
1. Identify all items mentioned in the problem.
2. Note any explicit ordering constraints (e.g., "A is on top of B").
3. Infer implied ordering from visual overlap in diagrams.
4. Deduce the complete stack order from bottom to top.

## Example
"If circle is on top of square, and square is on top of triangle,
then from bottom to top: triangle → square → circle."
"""

# ---------------------------------------------------------------------------
# DO_NOT_USE text for Q210 (C group)
# ---------------------------------------------------------------------------
DO_NOT_USE_Q210 = """[DO NOT APPLY path_on_grid SKILL]

The path_on_grid skill does NOT apply to Q210. Q210 is a geometric
combinatorics problem about counting collinear point triples, not a
path/route/navigation problem. Use geometry/combinatorics reasoning instead.
"""

# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def build_base_prompt(question: str, group: str, skill_injected: str, selected_experiences: list) -> str:
    """Build the full prompt text for a given group."""
    
    # Answer-first policy for all groups
    if group in ("A", "B", "C", "D"):
        answer_line = "ANSWER: <your answer here>"
    else:
        answer_line = "ANSWER: <your answer here>"

    if group == "A":
        # Baseline: answer-first + short reason, NO skill injected
        prompt = f"""{question}

Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.
{answer_line}
Reason: <short justification>"""

    elif group == "B":
        # Global skill: full SKILL.md injected
        prompt = f"""{question}

Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.

---
[Skill Reference]
{skill_injected}
---
{answer_line}
Reason: <short justification>"""

    elif group == "C":
        # Adapted relevant skill injected
        prompt = f"""{question}

Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.

---
[Skill Reference]
{skill_injected}
---
{answer_line}
Reason: <short justification>"""

    elif group == "D":
        # Irrelevant skill injected (no E1-E5)
        prompt = f"""{question}

Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.

---
[Skill Reference — unrelated domain]
{skill_injected}
---
{answer_line}
Reason: <short justification>"""

    return prompt


def load_skill_file(path: Path) -> str:
    if not path.exists():
        return f"[SKILL FILE NOT FOUND: {path}]"
    return path.read_text(encoding="utf-8")


def build_single_prompt(record: dict) -> dict:
    qid = record["qid"]
    group = record["group"]
    question = QUESTIONS.get(qid, f"[Unknown question Q{qid}]")

    selected_experiences = []
    skill_injected = ""
    skill_source = ""

    if group == "A":
        # No skill
        skill_injected = ""
        skill_source = "none"
        selected_experiences = []

    elif group == "B":
        # Full SKILL.md
        skill_injected = load_skill_file(SKILL_PATH)
        skill_source = "SKILL.md"
        selected_experiences = []

    elif group == "C":
        # Adapted relevant skill
        if qid == "210":
            # Q210: DO NOT USE path_on_grid
            skill_injected = DO_NOT_USE_Q210
            skill_source = "DO_NOT_USE"
            selected_experiences = []
        else:
            adapted_file = ADAPTED_DIR / ADAPTED_MAP[qid]
            skill_injected = load_skill_file(adapted_file)
            skill_source = ADAPTED_MAP[qid]
            # Selected experiences based on which E is tested
            if qid == "1301":
                selected_experiences = ["E1"]
            elif qid == "739":
                selected_experiences = ["E3", "E4"]
            elif qid == "92":
                selected_experiences = []
            else:
                selected_experiences = []

    elif group == "D":
        # Irrelevant skill (stacking_order)
        skill_injected = IRRELEVANT_SKILL
        skill_source = "irrelevant_stacking_order_skill.md"
        selected_experiences = []

    prompt_text = build_base_prompt(question, group, skill_injected, selected_experiences)

    return {
        "qid": qid,
        "group": group,
        "question": question,
        "skill_injected": skill_source,
        "selected_experiences": selected_experiences,
        "prompt_text": prompt_text,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build ablation prompts for path_on_grid skill transfer.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually call the model API (not implemented; this is a dry-run预案).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Generate prompts_preview.json and samples.json only (default).",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Ablation Harness — path_on_grid skill transfer")
    print("=" * 60)
    print(f"Repo root: {REPO_ROOT}")
    print(f"SKILL.md:  {SKILL_PATH} ({'EXISTS' if SKILL_PATH.exists() else 'MISSING'})")
    print(f"Adapted dir: {ADAPTED_DIR}")
    print(f"Output dir: {ABLAION_DIR}")
    print()

    # Build all 16 prompts
    prompts = []
    for record in SAMPLES:
        p = build_single_prompt(record)
        prompts.append(p)
        print(f"  Q{p['qid']} group={p['group']}: skill={p['skill_injected']} experiences={p['selected_experiences']}")

    # Write samples.json
    samples_path = ABLAION_DIR / "samples.json"
    with samples_path.open("w", encoding="utf-8") as f:
        json.dump(SAMPLES, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {samples_path} ({len(SAMPLES)} records)")

    # Write prompts_preview.json
    preview_path = ABLAION_DIR / "prompts_preview.json"
    with preview_path.open("w", encoding="utf-8") as f:
        json.dump(prompts, f, ensure_ascii=False, indent=2)
    print(f"Wrote {preview_path} ({len(prompts)} prompts)")

    # Validate JSON parseability
    try:
        with preview_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        print(f"Validation: prompts_preview.json parses OK ({len(loaded)} records)")
    except json.JSONDecodeError as e:
        print(f"ERROR: prompts_preview.json is not valid JSON: {e}")
        sys.exit(1)

    if args.run:
        print("\n[--run specified but API call not implemented — aborting]")
        sys.exit(1)
    else:
        print("\n[dry-run complete — no API calls made]")
        print("Next steps:")
        print("  1. Review prompts_preview.json")
        print("  2. Implement API call logic in this script")
        print("  3. Run with --run to execute")


if __name__ == "__main__":
    main()
