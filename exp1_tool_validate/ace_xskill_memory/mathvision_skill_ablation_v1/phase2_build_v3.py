#!/usr/bin/env python3
"""
phase2_build_v3.py — Phase 2 V3: development anchors, true held-out, stress misinjection.

Roles:
  - debug_anchor: Q1301 (not scored, regression test)
  - development_anchor: Q195/Q417/Q27 (used to write skills, not scored for held-out)
  - held_out_scored: truly unseen questions
  - negative_control_gate: grid but NOT path, skill should not apply
  - stress_misinjection: Q1709 C forced grid_dimensions injection (separate tracking)

Zero API calls.
"""
import hashlib, io, json, os, re, subprocess, sys
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")
PROBE_SCRIPT = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/tool_templates/grid_structure_probe.py")
OCC_SCRIPT = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/tool_templates/occupancy_extractor.py")
SKILLS_DIR = EXP_DIR / "skills"
PROBE_DIR = EXP_DIR / "probe_phase2_v3"

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# ── Skill content ────────────────────────────────────────────────────────────────
SKILLS = {}
for sf in SKILLS_DIR.glob("*.md"):
    SKILLS[sf.stem.replace("_v1", "")] = sf.read_text()

ARROW_PATH_SKILL = """# Skill: Arrow-Directed Path Following

## When to Use
Questions where a path is defined by arrows showing movement directions.

## Workflow
1. Identify the starting position and target position.
2. Follow the arrows sequentially, accumulating values if required.
3. Track position at each step; verify reaching the target.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""
SKILLS["arrow_path"] = ARROW_PATH_SKILL

# ── Candidates V3 ────────────────────────────────────────────────────────────────
CANDIDATES = [
    # --- debug anchor ---
    ("1301", "king_shortest_path",        True,  "grid_square_shortest_path",
     "king_path_grid",     True, True, "debug_anchor",
     "King moves on grid. Regression test, not scored."),

    # --- development anchors (used to write skills, not scored) ---
    ("195",  "die_orientation_path",       True,  "die_orientation_path",
     "die_path_shape",     False, False, "development_anchor",
     "Die rolling path. Development anchor, not scored."),

    ("417",  "grid_occupancy_optimization", True, "grid_occupancy_optimization",
     "occupancy_grid",     True, True, "development_anchor",
     "Kangaroo grid jumping. Development anchor, not scored."),

    ("27",   "arrow_path",                 True,  "arrow_path",
     None,                 False, False, "development_anchor",
     "Arrow-directed movement. Development anchor, not scored."),

    # --- held-out scored (truly unseen) ---
    ("29",   "grid_counting",              True,  "grid_dimensions",
     "grid_dimensions",    True, True, "held_out_scored",
     "5x5 grid with missing squares. Tests grid structure extraction on counting task."),

    ("526",  "grid_optimization",          True,  "grid_dimensions",
     "grid_dimensions",    True, True, "held_out_scored",
     "Grid painting optimization (max grey squares, no 2x2). Tests grid extraction."),

    ("1781", "graph_structure",            True,  "graph_connectivity",
     None,                 False, False, "held_out_scored",
     "Cities and roads, count missing roads. Tests visual structure extraction for graphs."),

    ("819",  "constrained_path",           True,  "arrow_path",
     None,                 False, False, "held_out_scored",
     "Right-turn-only path from A to B. Tests visual path planning with constraints."),

    # --- negative controls ---
    ("1813", "grid_fill",                  False, "",
     None,                 False, False, "negative_control_gate",
     "Latin square card placement. Skill does NOT apply. Gate should block."),

    ("418",  "grid_counting_simple",       False, "",
     None,                 False, False, "negative_control_gate",
     "Chocolate tablet counting. Skill does NOT apply."),

    # --- stress misinjection (Q1709 C variant) ---
    ("1709", "grid_fill_stress",           False, "",
     "grid_dimensions",    True, True, "stress_misinjection",
     "Grid number filling. Primary: no skill. C group: forced grid_dimensions injection. Tracked separately, not in main score."),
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
        print(f"  Q{qid}: PROBE FAILED")
        return None
    probe_path = qdir / "grid_structure_probe.json"
    return json.loads(probe_path.read_text()) if probe_path.exists() else None

def run_occupancy(qid: str, img: Image.Image, probe: dict) -> dict | None:
    qdir = PROBE_DIR / qid
    img_path = qdir / "input.jpg"
    sys.path.insert(0, str(OCC_SCRIPT.parent))
    from occupancy_extractor import extract_occupancy
    return extract_occupancy(str(img_path), probe, qdir)

def build_tool_grid(probe: dict) -> str:
    return f"""## Tool Result: GRID_CHECK (from grid_structure_probe.py)

```
GRID_CHECK:
horizontal_grid_lines = {probe['horizontal_grid_lines']}
vertical_grid_lines = {probe['vertical_grid_lines']}
cell_rows = {probe['cell_rows']}
cell_cols = {probe['cell_cols']}
node_rows = {probe['node_rows']}
node_cols = {probe['node_cols']}
```
"""

def build_tool_king(probe: dict) -> str:
    return build_tool_grid(probe) + f"""
```
start_square = (1, 1)
target_square = ({probe['cell_rows']}, {probe['cell_cols']})
```
"""

def build_tool_occupancy(probe: dict, occ: dict) -> str:
    occ_str = "\n".join(
        "  " + " ".join("1" if c else "0" for c in row)
        for row in occ["occupancy_matrix"]
    )
    return build_tool_grid(probe) + f"""
```
occupancy_matrix:
{occ_str}
row_counts = {occ['row_counts']}
col_counts = {occ['col_counts']}
total_occupied = {occ['total_occupied']}
```
"""

def build_prompt(q, options, skill_md="", tool_injection=""):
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
print("Running dynamic probes...")
probe_results = {}
occ_results = {}
for qid, task_type, skill_app, skill_name, tool_tmpl, needs_probe, tool_supported, role, reason in CANDIDATES:
    if needs_probe:
        img = data[qid]["decoded_image"]
        probe = run_probe(qid, img)
        if probe:
            probe_results[qid] = probe
            print(f"  Q{qid}: cell_rows={probe['cell_rows']}, cell_cols={probe['cell_cols']}")
        if tool_tmpl == "occupancy_grid" and probe:
            occ = run_occupancy(qid, img, probe)
            if occ:
                occ_results[qid] = occ
                print(f"  Q{qid}: occupancy extracted, {occ['total_occupied']} occupied cells")

# ── Build samples ────────────────────────────────────────────────────────────────
samples = []
for qid, task_type, skill_app, skill_name, tool_tmpl, needs_probe, tool_supported, role, reason in CANDIDATES:
    samples.append({
        "qid": qid, "task_type": task_type,
        "skill_applicable": skill_app, "skill_name": skill_name,
        "tool_template": tool_tmpl or "",
        "needs_tool_probe": needs_probe, "tool_supported": tool_supported,
        "role": role, "reason": reason,
    })
(EXP_DIR / "phase2_samples_v3.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False))

# ── Build prompts ────────────────────────────────────────────────────────────────
records = []
errors = []

# History check sets
HISTORICAL = {
    "92","1301","739","210","293","1335","537","33","767","766",
    "117","295","118","675","850","1564","1787","190","823",
    "1399","52","217","195","417","27","1696","437","1709",
}

for s in samples:
    qid = s["qid"]
    row = data[qid]
    q = row["question"]
    opts = row["options"] if row["options"] else []
    ans_gt = str(row["answer"])
    img = row["decoded_image"]
    ih = img_hash(img)
    skill_name = s["skill_name"]
    skill_app = s["skill_applicable"]
    tool_tmpl = s["tool_template"]
    tool_supported = s["tool_supported"]
    role = s["role"]

    skill_md = SKILLS.get(skill_name.replace("_v1", ""), "") if skill_app else ""

    # Tool injection for C group
    tool_injection = ""
    if tool_supported and tool_tmpl and qid in probe_results:
        probe = probe_results[qid]
        if tool_tmpl == "grid_dimensions":
            tool_injection = build_tool_grid(probe)
        elif tool_tmpl == "king_path_grid":
            tool_injection = build_tool_king(probe)
        elif tool_tmpl == "occupancy_grid":
            occ = occ_results.get(qid)
            if occ:
                tool_injection = build_tool_occupancy(probe, occ)
            else:
                tool_injection = build_tool_grid(probe)

    prompt_A = build_prompt(q, opts)
    prompt_B = build_prompt(q, opts, skill_md=skill_md)
    prompt_C = build_prompt(q, opts, skill_md=skill_md, tool_injection=tool_injection)

    for group, ptext, has_skill, has_tool in [
        ("A", prompt_A, False, False),
        ("B", prompt_B, bool(skill_md), False),
        ("C", prompt_C, bool(skill_md), bool(tool_injection)),
    ]:
        ph = hashlib.sha256(ptext.encode()).hexdigest()[:12]
        records.append({
            "qid": qid, "group": group, "role": role,
            "task_type": s["task_type"], "skill_name": skill_name,
            "tool_template": tool_tmpl or "",
            "tool_supported": tool_supported,
            "skill_applicable": skill_app,
            "has_skill": has_skill, "has_tool_injection": has_tool,
            "tool_injected": has_tool,
            "answer_gt": ans_gt, "prompt_hash": ph,
            "image_hash": ih, "prompt_text": ptext,
        })

    # Validate
    for gname, ptext in [("A", prompt_A), ("B", prompt_B), ("C", prompt_C)]:
        if ptext.count("<image1>") > 0:
            errors.append(f"Q{qid} {gname}: <image1> found")
        for leak in ["answer_gt", "correct answer", "ground truth"]:
            if leak.lower() in ptext.lower():
                errors.append(f"Q{qid} {gname}: leakage '{leak}'")

# ── Dry-run checks ──────────────────────────────────────────────────────────────
print("\n=== Dry-run checks ===")

# 1. Skill files clean
for sf in SKILLS_DIR.glob("*.md"):
    content = sf.read_text()
    for pat in ["Q1301","Q92","Q195","Q417","Q739","GT=","answer=","correct answer","ground truth","4×4","4x4","3×3","3x3"]:
        if pat.lower() in content.lower():
            errors.append(f"Skill {sf.name}: contains '{pat}'")
print("  Skill files checked")

# 2. Q195 not king skill
q195_b = next(r for r in records if r["qid"]=="195" and r["group"]=="B")
if "king-move" in q195_b["prompt_text"].lower():
    errors.append("Q195 B: king skill leaked")
print("  Q195 no king skill")

# 3. Q417 not king skill
q417_b = next(r for r in records if r["qid"]=="417" and r["group"]=="B")
if "king-move" in q417_b["prompt_text"].lower():
    errors.append("Q417 B: king skill leaked")
print("  Q417 no king skill")

# 4. Q1709 main (A/B) no start_square/target_square
q1709_b = next(r for r in records if r["qid"]=="1709" and r["group"]=="B")
if "start_square" in q1709_b["prompt_text"] or "target_square" in q1709_b["prompt_text"]:
    errors.append("Q1709 B: has start/target")
print("  Q1709 main no start/target")

# 5. Q1709 C is stress_misinjection only
q1709_c = next(r for r in records if r["qid"]=="1709" and r["group"]=="C")
if q1709_c["role"] != "stress_misinjection":
    errors.append("Q1709 C should be stress_misinjection")
print("  Q1709 C is stress_misinjection")

# 6. Negative controls don't get path skills
for r in records:
    if r["role"] == "negative_control_gate" and r["has_skill"]:
        errors.append(f"Q{r['qid']} {r['group']}: negative control got skill")
print("  Negative controls no path skills")

# 7. Unsupported no fake tool
for r in records:
    if r["group"]=="C" and not r["tool_supported"] and r["has_tool_injection"]:
        errors.append(f"Q{r['qid']} C: unsupported has tool")
print("  Unsupported no fake tool")

# 8. Held-out not in history
for s in samples:
    if s["role"] == "held_out_scored" and s["qid"] in HISTORICAL:
        errors.append(f"Q{s['qid']}: held_out in history")
print("  Held-out not in history")

# 9. Q417 C has real occupancy matrix
q417_c = next(r for r in records if r["qid"]=="417" and r["group"]=="C")
if "occupancy_matrix" not in q417_c["prompt_text"] and q417_c["has_tool_injection"]:
    errors.append("Q417 C: occupancy_matrix not in tool injection")
print("  Q417 C has occupancy_matrix")

# ── Save ─────────────────────────────────────────────────────────────────────────
(EXP_DIR / "phase2_prompts_preview_v3.json").write_text(
    json.dumps(records, ensure_ascii=False, indent=2))

unique_hashes = len(set(r["prompt_hash"] for r in records))

report = {
    "total_records": len(records),
    "total_samples": len(samples),
    "expected": len(samples) * 3,
    "unique_api_calls": unique_hashes,
    "errors": errors,
    "validation_passed": len(errors) == 0 and len(records) == len(samples) * 3,
    "probe_results": {q: {"cell_rows": p["cell_rows"], "cell_cols": p["cell_cols"]}
                      for q, p in probe_results.items()},
    "occupancy_results": {q: {"total_occupied": o["total_occupied"],
                               "row_counts": o["row_counts"], "col_counts": o["col_counts"]}
                          for q, o in occ_results.items()},
    "roles": {
        "debug_anchor": [s["qid"] for s in samples if s["role"]=="debug_anchor"],
        "development_anchor": [s["qid"] for s in samples if s["role"]=="development_anchor"],
        "held_out_scored": [s["qid"] for s in samples if s["role"]=="held_out_scored"],
        "negative_control_gate": [s["qid"] for s in samples if s["role"]=="negative_control_gate"],
        "stress_misinjection": [s["qid"] for s in samples if s["role"]=="stress_misinjection"],
    },
}

(EXP_DIR / "phase2_dryrun_report_v3.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False))

print(f"\n{len(records)} records, {unique_hashes} unique API calls")
if errors:
    print(f"\nErrors ({len(errors)}):")
    for e in errors: print(f"  {e}")
else:
    print("\nAll checks PASSED")
