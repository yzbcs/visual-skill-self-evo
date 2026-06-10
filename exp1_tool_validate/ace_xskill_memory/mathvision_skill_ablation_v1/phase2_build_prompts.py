#!/usr/bin/env python3
"""
phase2_build_prompts.py — Dynamic probe + prompt builder for Phase 2.

For each candidate with needs_tool_probe=True:
  1. Save image to probe/<qid>/input.jpg
  2. Run grid_structure_probe.py dynamically
  3. Read probe JSON and inject into C group prompt

Zero API calls. Outputs:
  - phase2_prompts_preview.json
  - phase2_dryrun_report.json
"""
import hashlib, io, json, os, re, subprocess, sys
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")
PROBE_SCRIPT = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/tool_templates/grid_structure_probe.py")
SKILLS_DIR = EXP_DIR / "skills"
PROBE_DIR = EXP_DIR / "probe_phase2"

samples = json.loads((EXP_DIR / "phase2_samples.json").read_text())

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# ── Skill content per task_type ──────────────────────────────────────────────────
SKILL_MAP = {
    "king_shortest_path":     SKILLS_DIR / "grid_square_shortest_path_v1.md",
    "grid_path_following":    SKILLS_DIR / "grid_square_shortest_path_v1.md",
    "grid_move_optimization": SKILLS_DIR / "grid_square_shortest_path_v1.md",
    "arrow_path":             None,  # will use inline template
    "graph_coloring_path":    None,  # will use inline template
}

ARROW_PATH_SKILL = """# Skill: Arrow-Directed Path Following

## When to use
Questions where a path is defined by arrows showing movement directions.

## Workflow
1. Identify the starting position and target position.
2. Follow the arrows sequentially, accumulating values if required.
3. Track position at each step; verify reaching the target.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""

GRAPH_COLORING_PATH_SKILL = """# Skill: Graph Connectivity + Path Constraint

## When to use
Questions that combine graph coloring with connectivity constraints (can X reach Y?).

## Workflow
1. Identify the graph structure (nodes, edges) from the image.
2. Parse the coloring/labeling constraint.
3. Determine which colorings preserve connectivity between specified nodes.
4. Count valid configurations.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""

GENERIC_GRID_SKILL = """# Skill: Visual Grid Analysis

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

def get_skill_content(task_type: str, skill_name: str, skill_applicable: bool) -> str:
    if skill_applicable:
        skill_path = SKILL_MAP.get(task_type)
        if skill_path and skill_path.exists():
            return skill_path.read_text()
        if task_type == "arrow_path":
            return ARROW_PATH_SKILL
        if task_type == "graph_coloring_path":
            return GRAPH_COLORING_PATH_SKILL
    return GENERIC_GRID_SKILL

def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

def run_probe(qid: str, img: Image.Image) -> dict | None:
    """Dynamically run grid_structure_probe on the image."""
    qdir = PROBE_DIR / qid
    qdir.mkdir(parents=True, exist_ok=True)
    img_path = qdir / "input.jpg"
    img.save(str(img_path), format="JPEG")

    result = subprocess.run(
        [sys.executable, str(PROBE_SCRIPT), str(img_path), "--out-dir", str(qdir)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"  Q{qid}: PROBE FAILED — {result.stderr[:200]}")
        return None

    probe_json_path = qdir / "grid_structure_probe.json"
    if not probe_json_path.exists():
        print(f"  Q{qid}: probe JSON not found after run")
        return None

    return json.loads(probe_json_path.read_text())

def build_tool_injection(probe: dict) -> str:
    """Build tool injection from dynamic probe result."""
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

# ── Run probes dynamically ──────────────────────────────────────────────────────
print("Running dynamic grid probes...")
probe_results = {}
for s in samples:
    if not s["needs_tool_probe"]:
        continue
    qid = s["qid"]
    img = data[qid]["decoded_image"]
    probe = run_probe(qid, img)
    if probe:
        probe_results[qid] = probe
        print(f"  Q{qid}: cell_rows={probe['cell_rows']}, cell_cols={probe['cell_cols']}, "
              f"node_rows={probe['node_rows']}, node_cols={probe['node_cols']}")

print(f"\nProbe results: {len(probe_results)}/{sum(1 for s in samples if s['needs_tool_probe'])} successful\n")

# ── Build A/B/C prompts ──────────────────────────────────────────────────────────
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
    role = s["role"]

    skill_md = get_skill_content(task_type, skill_name, skill_applicable)

    # Dynamic tool injection
    tool_injection = ""
    if needs_probe and qid in probe_results:
        tool_injection = build_tool_injection(probe_results[qid])
    elif needs_probe:
        errors.append(f"Q{qid}: needs_tool_probe=True but no dynamic probe result")

    prompt_A = build_prompt(q, opts, skill_md="", tool_injection="")
    prompt_B = build_prompt(q, opts, skill_md=skill_md, tool_injection="")
    prompt_C = build_prompt(q, opts, skill_md=skill_md, tool_injection=tool_injection)

    # Verify no answer leakage
    for gname, ptext in [("A", prompt_A), ("B", prompt_B), ("C", prompt_C)]:
        for leak in ["answer_gt", "correct answer", "ground truth"]:
            if leak.lower() in ptext.lower():
                errors.append(f"Q{qid} {gname}: leakage: '{leak}'")
        count = ptext.count("<image1>")
        if count > 0:
            errors.append(f"Q{qid} {gname}: <image1> count={count}")

    for group, ptext, has_skill, has_tool in [
        ("A", prompt_A, False, False),
        ("B", prompt_B, True, False),
        ("C", prompt_C, True, bool(tool_injection)),
    ]:
        ph = hashlib.sha256(ptext.encode()).hexdigest()[:12]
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
            "role": role,
            "answer_gt": ans_gt,
            "image_hash": ih,
            "prompt_hash": ph,
            "prompt_text": ptext,
        })

# Save
out_path = EXP_DIR / "phase2_prompts_preview.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

# Verify skill files clean
print("=== Skill file leakage check ===")
for sf in SKILLS_DIR.glob("*.md"):
    content = sf.read_text()
    for pattern in ["Q1301", "Q92", "GT=", "answer=", "correct answer", "ground truth", "4×4", "4x4", "3×3", "3x3"]:
        if pattern.lower() in content.lower():
            errors.append(f"Skill file {sf.name}: contains '{pattern}'")

# Dry-run report
report = {
    "total_records": len(records),
    "total_samples": len(samples),
    "expected_records": len(samples) * 3,
    "records_match": len(records) == len(samples) * 3,
    "errors": errors,
    "validation_passed": len(errors) == 0 and len(records) == len(samples) * 3,
    "probe_results": {qid: {"cell_rows": p["cell_rows"], "cell_cols": p["cell_cols"],
                            "node_rows": p["node_rows"], "node_cols": p["node_cols"]}
                      for qid, p in probe_results.items()},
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
            if r["group"] == "C" and any(s["qid"] == r["qid"] and s["needs_tool_probe"] for s in samples)
        ),
        "no_answer_leakage": not any("answer_gt" in r["prompt_text"].lower() for r in records),
        "all_tool_from_dynamic_probe": all(
            qid in probe_results
            for r in records
            if r["has_tool_injection"]
            for qid in [r["qid"]]
        ),
    },
}

(EXP_DIR / "phase2_dryrun_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

print(f"\nSaved {len(records)} records to {out_path}")
print(f"Expected: {len(samples)} × 3 = {len(samples) * 3}")
for k, v in report["checks"].items():
    print(f"  {'PASS' if v else 'FAIL'} {k}")
if errors:
    print(f"\nErrors ({len(errors)}):")
    for e in errors:
        print(f"  {e}")
else:
    print("\nNo errors — Phase 2 dry-run PASSED")
