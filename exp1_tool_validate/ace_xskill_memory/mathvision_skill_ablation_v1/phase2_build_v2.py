#!/usr/bin/env python3
"""
phase2_build_v2.py — Phase 2 v2: split skills, dynamic probes, strict validation.

Outputs:
  - phase2_samples_v2.json
  - phase2_prompts_preview_v2.json
  - phase2_dryrun_report_v2.json

Zero API calls.
"""
import hashlib, io, json, os, re, subprocess, sys
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")
PROBE_SCRIPT = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/tool_templates/grid_structure_probe.py")
SKILLS_DIR = EXP_DIR / "skills"
PROBE_DIR = EXP_DIR / "probe_phase2_v2"

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# ── Skill content loader ────────────────────────────────────────────────────────
def load_skill(name: str) -> str:
    path = SKILLS_DIR / f"{name}.md"
    if path.exists():
        return path.read_text()
    return ""

SKILLS = {
    "grid_square_shortest_path":   load_skill("grid_square_shortest_path_v1"),
    "die_orientation_path":        load_skill("die_orientation_path_v1"),
    "grid_occupancy_optimization": load_skill("grid_occupancy_optimization_v1"),
    "grid_dimensions":             load_skill("grid_dimensions_v1"),
    "arrow_path": """# Skill: Arrow-Directed Path Following

## When to Use
Questions where a path is defined by arrows showing movement directions.

## Workflow
1. Identify the starting position and target position.
2. Follow the arrows sequentially, accumulating values if required.
3. Track position at each step; verify reaching the target.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
""",
}

# ── Candidates (v2) ──────────────────────────────────────────────────────────────
CANDIDATES = [
    # --- debug anchor ---
    ("1301", "king_shortest_path",     True,  "grid_square_shortest_path", "king_path_grid",
     True, True, "debug_anchor",
     "King moves on grid, count shortest paths. Debug anchor, not scored."),

    # --- held-out scored ---
    ("195",  "die_orientation_path",   True,  "die_orientation_path",     "die_path_shape",
     False, False, "held_out_scored",
     "Die rolled along path of squares. die_orientation_path skill applies. Tool cannot extract path shape → tool_supported=False, C group = B group."),

    ("417",  "grid_occupancy_optimization", True, "grid_occupancy_optimization", "occupancy_grid",
     True, True, "held_out_scored",
     "Kangaroos jump on grid. grid_occupancy_optimization skill applies. Tool extracts grid dimensions."),

    ("27",   "arrow_path",             True,  "arrow_path",               None,
     False, False, "held_out_scored",
     "Arrow-directed pencil movement. arrow_path skill applies. No grid → no tool."),

    ("1696", "visual_region_partition", False, "",                         None,
     False, False, "held_out_scored",
     "Trees and paths in a park, region partition. No specific skill applies. Tests whether generic skills accidentally help or hurt."),

    # --- negative controls ---
    ("437",  "grid_fill",              False, "",                         None,
     False, False, "negative_control_gate",
     "Latin square digit fill. Skill does NOT apply. Gate should block injection."),

    ("1709", "grid_fill",              False, "",                         "grid_dimensions",
     True, True, "negative_control_gate",
     "Grid number filling. Skill does NOT apply. Has grid → tool extracts dimensions. Primary: no skill injection. Extra stress_misinjection available."),
]

# ── Helpers ─────────────────────────────────────────────────────────────────────
def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

def run_probe(qid: str, img: Image.Image) -> dict | None:
    qdir = PROBE_DIR / qid
    qdir.mkdir(parents=True, exist_ok=True)
    img_path = qdir / "input.jpg"
    img.save(str(img_path), format="JPEG")
    result = subprocess.run(
        [sys.executable, str(PROBE_SCRIPT), str(img_path), "--out-dir", str(qdir)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    probe_path = qdir / "grid_structure_probe.json"
    if not probe_path.exists():
        return None
    return json.loads(probe_path.read_text())

def build_tool_injection_grid(probe: dict) -> str:
    """grid_dimensions template: only dimensions, no start/target."""
    return f"""## Tool Result: GRID_CHECK (from grid_structure_probe.py)

```
GRID_CHECK:
horizontal_grid_lines = {probe['horizontal_grid_lines']}
vertical_grid_lines = {probe['vertical_grid_lines']}
cell_rows = {probe['cell_rows']}   # horizontal_grid_lines - 1
cell_cols = {probe['cell_cols']}   # vertical_grid_lines - 1
node_rows = {probe['node_rows']}
node_cols = {probe['node_cols']}
```
"""

def build_tool_injection_king(probe: dict) -> str:
    """king_path_grid template: dimensions + start/target."""
    base = build_tool_injection_grid(probe)
    return base + f"""
```
start_square = (1, 1)
target_square = ({probe['cell_rows']}, {probe['cell_cols']})
```
"""

def build_tool_injection_occupancy(probe: dict) -> str:
    """occupancy_grid template: dimensions + occupancy extraction hint."""
    base = build_tool_injection_grid(probe)
    return base + f"""
Note: Extract occupancy_matrix (which cells are occupied), row_counts, col_counts from the image.
Grid has {probe['cell_rows']} rows × {probe['cell_cols']} cols.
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

# ── Run probes ──────────────────────────────────────────────────────────────────
print("Running dynamic grid probes...")
probe_results = {}
for qid, task_type, skill_app, skill_name, tool_template, needs_probe, tool_supported, role, reason in CANDIDATES:
    if needs_probe:
        img = data[qid]["decoded_image"]
        probe = run_probe(qid, img)
        if probe:
            probe_results[qid] = probe
            print(f"  Q{qid}: cell_rows={probe['cell_rows']}, cell_cols={probe['cell_cols']}")
        else:
            print(f"  Q{qid}: PROBE FAILED")

# ── Build samples.json ──────────────────────────────────────────────────────────
samples = []
for qid, task_type, skill_app, skill_name, tool_template, needs_probe, tool_supported, role, reason in CANDIDATES:
    row = data[qid]
    img = row["decoded_image"]
    samples.append({
        "qid": qid,
        "task_type": task_type,
        "skill_applicable": skill_app,
        "skill_name": skill_name,
        "tool_template": tool_template or "",
        "needs_tool_probe": needs_probe,
        "tool_supported": tool_supported,
        "role": role,
        "reason": reason,
    })

(EXP_DIR / "phase2_samples_v2.json").write_text(
    json.dumps(samples, indent=2, ensure_ascii=False))

# ── Build A/B/C prompts ─────────────────────────────────────────────────────────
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
    skill_name = s["skill_name"]
    skill_applicable = s["skill_applicable"]
    tool_template = s["tool_template"]
    tool_supported = s["tool_supported"]
    role = s["role"]

    # Get skill content
    skill_md = ""
    if skill_applicable and skill_name in SKILLS:
        skill_md = SKILLS[skill_name]

    # Get tool injection for C group
    tool_injection = ""
    if tool_supported and tool_template and qid in probe_results:
        probe = probe_results[qid]
        if tool_template == "grid_dimensions":
            tool_injection = build_tool_injection_grid(probe)
        elif tool_template == "king_path_grid":
            tool_injection = build_tool_injection_king(probe)
        elif tool_template == "occupancy_grid":
            tool_injection = build_tool_injection_occupancy(probe)
        elif tool_template == "die_path_shape":
            # Die path shape cannot be reliably extracted by current tool
            tool_injection = ""
    elif tool_template == "die_path_shape":
        # Tool cannot extract this — tool_supported was already False
        pass

    # A: no skill, no tool
    # B: skill (if applicable), no tool
    # C: skill + tool (if supported), else same as B
    prompt_A = build_prompt(q, opts, skill_md="", tool_injection="")
    prompt_B = build_prompt(q, opts, skill_md=skill_md, tool_injection="")
    prompt_C = build_prompt(q, opts, skill_md=skill_md, tool_injection=tool_injection)

    for group, ptext, has_skill, has_tool in [
        ("A", prompt_A, False, False),
        ("B", prompt_B, bool(skill_md), False),
        ("C", prompt_C, bool(skill_md), bool(tool_injection)),
    ]:
        ph = hashlib.sha256(ptext.encode()).hexdigest()[:12]
        records.append({
            "qid": qid,
            "group": group,
            "role": role,
            "task_type": s["task_type"],
            "skill_name": skill_name,
            "tool_template": tool_template or "",
            "tool_supported": tool_supported,
            "skill_applicable": skill_applicable,
            "has_skill": has_skill,
            "has_tool_injection": has_tool,
            "tool_injected": has_tool,
            "answer_gt": ans_gt,
            "prompt_hash": ph,
            "image_hash": ih,
            "prompt_text": ptext,
        })

    # Validate
    for gname, ptext in [("A", prompt_A), ("B", prompt_B), ("C", prompt_C)]:
        count = ptext.count("<image1>")
        if count > 0:
            errors.append(f"Q{qid} {gname}: <image1> count={count}")
        for leak in ["answer_gt", "correct answer", "ground truth"]:
            if leak.lower() in ptext.lower():
                errors.append(f"Q{qid} {gname}: leakage: '{leak}'")

# ── Dry-run checks ──────────────────────────────────────────────────────────────
print("\n=== Dry-run checks ===")

# 1. Skill file leakage
for sf in SKILLS_DIR.glob("*.md"):
    content = sf.read_text()
    for pattern in ["Q1301", "Q92", "Q195", "Q417", "Q739", "GT=", "answer=", "correct answer", "ground truth", "4×4", "4x4", "3×3", "3x3"]:
        if pattern.lower() in content.lower():
            errors.append(f"Skill {sf.name}: contains '{pattern}'")
print("  Skill files checked for leakage")

# 2. Q195 NOT injected with king skill
q195_b = next(r for r in records if r["qid"] == "195" and r["group"] == "B")
if "king" in q195_b["prompt_text"].lower() and "shortest path" in q195_b["prompt_text"].lower():
    errors.append("Q195 B: king skill incorrectly injected")
print("  Q195 not injected with king skill")

# 3. Q417 NOT injected with king skill
q417_b = next(r for r in records if r["qid"] == "417" and r["group"] == "B")
if "king" in q417_b["prompt_text"].lower() and "king-move" in q417_b["prompt_text"].lower():
    errors.append("Q417 B: king skill incorrectly injected")
print("  Q417 not injected with king skill")

# 4. Q1709 main experiment: no start_square/target_square
q1709_a = next(r for r in records if r["qid"] == "1709" and r["group"] == "A")
q1709_b = next(r for r in records if r["qid"] == "1709" and r["group"] == "B")
q1709_c = next(r for r in records if r["qid"] == "1709" and r["group"] == "C")
for label, rec in [("A", q1709_a), ("B", q1709_b)]:
    if "start_square" in rec["prompt_text"] or "target_square" in rec["prompt_text"]:
        errors.append(f"Q1709 {label}: has start_square/target_square (should not)")
# C may have grid dimensions tool but NOT start/target
if "target_square" in q1709_c["prompt_text"] and "start_square" in q1709_c["prompt_text"]:
    if q1709_c["role"] == "negative_control_gate":
        errors.append("Q1709 C (negative_control_gate): has start_square/target_square")
print("  Q1709 no start_square/target_square in main experiment")

# 5. Negative controls don't get path skills
for r in records:
    if r["role"] == "negative_control_gate" and r["has_skill"]:
        if r["skill_name"] in ["grid_square_shortest_path", "die_orientation_path", "grid_occupancy_optimization", "arrow_path"]:
            errors.append(f"Q{r['qid']} {r['group']}: negative control got specific skill '{r['skill_name']}'")
print("  Negative controls don't get specific path skills")

# 6. Unsupported tool doesn't produce fake observations
for r in records:
    if r["group"] == "C" and not r["tool_supported"] and r["has_tool_injection"]:
        errors.append(f"Q{r['qid']} C: tool_supported=False but has_tool_injection=True")
print("  Unsupported tool produces no fake observations")

# 7. Held-out scored not in historical data
HISTORICAL_QIDS = {
    "92", "1301", "739", "210", "293", "1335", "537", "33", "767",
    "766", "117", "295", "118", "675",  # preflight
    "850", "1564", "1787", "190", "823", "1399", "52", "217",  # Phase 1 candidates
}
for s in samples:
    if s["role"] == "held_out_scored" and s["qid"] in HISTORICAL_QIDS:
        errors.append(f"Q{s['qid']}: held_out_scored but in historical QID set")
print("  Held-out scored not in historical data")

# ── Save outputs ────────────────────────────────────────────────────────────────
(EXP_DIR / "phase2_prompts_preview_v2.json").write_text(
    json.dumps(records, ensure_ascii=False, indent=2))

report = {
    "total_records": len(records),
    "total_samples": len(samples),
    "expected_records": len(samples) * 3,
    "records_match": len(records) == len(samples) * 3,
    "errors": errors,
    "validation_passed": len(errors) == 0 and len(records) == len(samples) * 3,
    "probe_results": {qid: {"cell_rows": p["cell_rows"], "cell_cols": p["cell_cols"]}
                      for qid, p in probe_results.items()},
    "checks": {
        "all_have_prompt_hash": all(r.get("prompt_hash") for r in records),
        "all_have_image_hash": all(r.get("image_hash") for r in records),
        "no_image1_in_prompts": all(r["prompt_text"].count("<image1>") == 0 for r in records),
        "A_no_skill": all(not r["has_skill"] for r in records if r["group"] == "A"),
        "B_has_skill_when_applicable": all(
            r["has_skill"] for r in records
            if r["group"] == "B" and r["skill_applicable"]
        ),
        "B_no_skill_when_not_applicable": all(
            not r["has_skill"] for r in records
            if r["group"] == "B" and not r["skill_applicable"]
        ),
        "C_has_tool_only_when_supported": all(
            r["has_tool_injection"] == (r["tool_supported"] and r["tool_template"] != "")
            for r in records if r["group"] == "C"
        ),
        "no_answer_leakage": not any("answer_gt" in r["prompt_text"].lower() for r in records),
        "all_tool_from_dynamic_probe": all(
            qid in probe_results
            for r in records
            if r["has_tool_injection"]
            for qid in [r["qid"]]
        ),
        "q195_no_king_skill": "king-move" not in q195_b["prompt_text"].lower(),
        "q417_no_king_skill": "king-move" not in q417_b["prompt_text"].lower(),
        "q1709_no_start_target_main": "target_square" not in q1709_b["prompt_text"],
        "unsupported_no_fake_tool": all(
            not r["has_tool_injection"]
            for r in records
            if r["group"] == "C" and not r["tool_supported"]
        ),
        "held_out_not_in_history": all(
            s["qid"] not in HISTORICAL_QIDS
            for s in samples if s["role"] == "held_out_scored"
        ),
    },
}

(EXP_DIR / "phase2_dryrun_report_v2.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False))

print(f"\nSaved {len(records)} records to phase2_prompts_preview_v2.json")
for k, v in report["checks"].items():
    print(f"  {'PASS' if v else 'FAIL'} {k}")
if errors:
    print(f"\nErrors ({len(errors)}):")
    for e in errors:
        print(f"  {e}")
else:
    print("\nAll checks PASSED — Phase 2 v2 dry-run passed")

# Dedup summary
unique_hashes = set(r["prompt_hash"] for r in records)
print(f"\nAPI call estimate: {len(unique_hashes)} unique calls (deduped from {len(records)})")
