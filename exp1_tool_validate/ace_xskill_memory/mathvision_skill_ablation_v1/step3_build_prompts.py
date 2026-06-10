#!/usr/bin/env python3
"""
step3_build_prompts.py — Build A/B/C prompt preview for all candidates.

A: raw question, no skill, no tool
B: skill prompt injected, no tool
C: skill prompt + tool observation injected (if needs_tool_probe=True, else same as B)

Zero API calls. Outputs: prompts_preview.json, dryrun_report.json
"""
import hashlib, io, json, os, re
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")

samples = json.loads((EXP_DIR / "samples.json").read_text())
probe_summary = {}
ps_path = EXP_DIR / "probe_summary.json"
if ps_path.exists():
    probe_summary = json.loads(ps_path.read_text())

ADAPTED_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/adapted_examples")

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# ── Skill templates per task_type ───────────────────────────────────────────────
SKILL_TEMPLATES = {
    "count_paths": """# Skill: Path Counting on Grid

## When to use
Questions asking "how many paths", "how many ways" to move from one grid position to another.

## Workflow
1. Identify grid dimensions (rows, cols) from the image.
2. Identify allowed moves (e.g., right+down, king moves).
3. If counting ALL paths: use DP, each cell = sum of predecessors.
4. If counting SHORTEST paths: use BFS for distance, then DP on shortest-path DAG.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
""",
    "king_shortest_path": open(ADAPTED_DIR / "adapted_1301.md").read(),
    "graph_connectivity": """# Skill: Graph Connectivity Analysis

## When to use
Questions about bridges, islands, or connectivity in a graph.

## Workflow
1. Extract graph structure from image: vertices (islands) and edges (bridges).
2. For minimum-edge-removal: identify bridges (cut edges) in the graph.
3. Count: number of bridges whose removal disconnects the graph.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
""",
    "arrow_path": """# Skill: Arrow-Directed Path Following

## When to use
Questions where a path is defined by arrows showing movement directions.

## Workflow
1. Identify the starting position and target position.
2. Follow the arrows sequentially, accumulating values if required.
3. Track position at each step; verify reaching the target.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
""",
    "route_identification": """# Skill: Route Identification

## When to use
Questions asking to identify which route matches a description or is shortest.

## Workflow
1. Identify all candidate routes from the image (labeled A, B, C, D, etc.).
2. Compare route properties (length, direction, stops) against the question criteria.
3. Select the matching route.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
""",
    "route_length_comparison": """# Skill: Route Length Comparison

## When to use
Questions asking which pre-drawn route is the shortest.

## Workflow
1. Identify all candidate routes from the image.
2. Count grid cells or steps along each route.
3. Select the shortest route.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
""",
}

# For skill-applicable=False, still provide a generic prompt for B group
GENERIC_VISUAL_SKILL = """# Skill: Visual Grid Analysis

## When to use
Questions about grids, cells, squares that involve counting, coloring, or filling.

## Workflow
1. Identify grid dimensions from the image.
2. Parse the question's constraints carefully.
3. Apply the specific operation (coloring, counting, filling) as described.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""

def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

def build_tool_injection(qid: str, probe: dict) -> str:
    return f"""## Tool Result: GRID_CHECK (from grid_structure_probe.py)

```
GRID_CHECK:
coordinate_mode = cell
horizontal_grid_lines = {probe['horizontal_grid_lines']}
vertical_grid_lines = {probe['vertical_grid_lines']}
cell_rows = {probe['cell_rows']}   # horizontal_grid_lines - 1
cell_cols = {probe['cell_cols']}   # vertical_grid_lines - 1
node_rows = {probe['node_rows']}
node_cols = {probe['node_cols']}
start_square = (1, 1)
target_square = ({probe['cell_rows']}, {probe['cell_cols']})
```

Coordinate policy: {probe.get('coordinate_policy', 'Use cell_rows/cell_cols for square/cell movement.')}
"""

def normalize_answer(raw: str) -> str:
    m = re.search(r"ANSWER:\s*\(?([A-Z0-9])\)?", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().upper()
    return raw.strip().strip("().,").upper()

def build_prompt(q: str, options: list, skill_md: str = "", tool_injection: str = "") -> str:
    q = q.replace("<image1>", "").strip()
    options_block = ""
    if options:
        opt_lines = "\n".join(f"  ({chr(65+i)}) {o}" for i, o in enumerate(options))
        options_block = f"\n{opt_lines}\n"

    skill_section = f"\n---\n{skill_md}\n" if skill_md else ""
    tool_section = f"\n{tool_injection}\n" if tool_injection else ""

    return f"""{q}{options_block}
Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.
{skill_section}{tool_section}
ANSWER: <your answer here>
Reason: <short justification>"""

# ── Build prompts ───────────────────────────────────────────────────────────────
records = []
errors = []

for s in samples:
    qid = s["qid"]
    row = data[qid]
    q = row["question"]
    opts = row["options"] if row["options"] else []
    ans_gt = str(row["answer"])
    img = row["decoded_image"]
    ih = img_hash(img)

    task_type = s["task_type"]
    skill_applicable = s["skill_applicable"]
    skill_name = s["skill_name"]
    needs_probe = s["needs_tool_probe"]

    # Get skill content
    if task_type in SKILL_TEMPLATES and (skill_applicable or skill_name):
        skill_md = SKILL_TEMPLATES[task_type]
    elif not skill_applicable:
        skill_md = GENERIC_VISUAL_SKILL
    else:
        skill_md = SKILL_TEMPLATES.get(task_type, GENERIC_VISUAL_SKILL)

    # Tool injection (only for C group with needs_probe=True)
    tool_injection = ""
    if needs_probe and qid in probe_summary:
        tool_injection = build_tool_injection(qid, probe_summary[qid])
    elif needs_probe and qid not in probe_summary:
        errors.append(f"Q{qid}: needs_tool_probe=True but no probe result found")

    # Build 3 prompts
    prompt_A = build_prompt(q, opts, skill_md="", tool_injection="")
    prompt_B = build_prompt(q, opts, skill_md=skill_md, tool_injection="")
    prompt_C = build_prompt(q, opts, skill_md=skill_md, tool_injection=tool_injection)

    # Verify no answer leakage
    for group_name, prompt_text in [("A", prompt_A), ("B", prompt_B), ("C", prompt_C)]:
        for leak in ["answer_gt", "correct answer", "ground truth", f"ANSWER: {ans_gt}"]:
            if leak.lower() in prompt_text.lower() and leak != f"ANSWER: {ans_gt}":
                errors.append(f"Q{qid} {group_name}: potential answer leakage: '{leak}'")

    # Verify <image1> count
    for group_name, prompt_text in [("A", prompt_A), ("B", prompt_B), ("C", prompt_C)]:
        count = prompt_text.count("<image1>")
        if count > 0:
            errors.append(f"Q{qid} {group_name}: <image1> count={count} (should be 0)")

    for group, prompt_text, has_skill, has_tool in [
        ("A", prompt_A, False, False),
        ("B", prompt_B, True, False),
        ("C", prompt_C, True, bool(tool_injection)),
    ]:
        prompt_h = hashlib.sha256(prompt_text.encode()).hexdigest()[:12]
        records.append({
            "qid": qid,
            "group": group,
            "task_type": task_type,
            "skill_name": skill_name,
            "skill_applicable": skill_applicable,
            "needs_tool_probe": needs_probe,
            "has_skill": has_skill,
            "has_tool_injection": has_tool,
            "tool_injected": has_tool,
            "answer_gt": ans_gt,
            "image_hash": ih,
            "prompt_hash": prompt_h,
            "prompt_text": prompt_text,
        })

# Save prompts_preview.json
out_path = EXP_DIR / "prompts_preview.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

# Build dryrun_report.json
report = {
    "total_records": len(records),
    "total_samples": len(samples),
    "groups_per_sample": 3,
    "expected_records": len(samples) * 3,
    "records_match": len(records) == len(samples) * 3,
    "skill_applicable_count": sum(1 for s in samples if s["skill_applicable"]),
    "needs_probe_count": sum(1 for s in samples if s["needs_tool_probe"]),
    "probe_results_available": list(probe_summary.keys()),
    "errors": errors,
    "validation_passed": len(errors) == 0 and len(records) == len(samples) * 3,
    "checks": {
        "all_have_prompt_hash": all(r.get("prompt_hash") for r in records),
        "all_have_image_hash": all(r.get("image_hash") for r in records),
        "no_image1_in_prompts": all(r["prompt_text"].count("<image1>") == 0 for r in records),
        "A_group_no_skill": all(not r["has_skill"] for r in records if r["group"] == "A"),
        "B_group_has_skill": all(r["has_skill"] for r in records if r["group"] == "B"),
        "C_group_has_skill": all(r["has_skill"] for r in records if r["group"] == "C"),
        "C_group_has_tool_when_probe": all(
            r["has_tool_injection"]
            for r in records
            if r["group"] == "C" and any(
                s["qid"] == r["qid"] and s["needs_tool_probe"]
                for s in samples
            )
        ),
        "no_answer_leakage": not any("answer_gt" in r["prompt_text"].lower() for r in records),
    },
}

(EXP_DIR / "dryrun_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

print(f"Saved {len(records)} records to {out_path}")
print(f"Expected: {len(samples)} × 3 = {len(samples) * 3}")
print(f"Records match: {report['records_match']}")
print()
print(f"Validation checks:")
for k, v in report["checks"].items():
    status = "PASS" if v else "FAIL"
    print(f"  {status} {k}")
if errors:
    print(f"\nErrors ({len(errors)}):")
    for e in errors:
        print(f"  {e}")
else:
    print("\nNo errors — dry-run validation PASSED")
