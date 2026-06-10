#!/usr/bin/env python3
"""
step1_screen_candidates.py — Screen MathVision mini for grid/path candidates.

Outputs: samples.json (10-20 records) in the experiment directory.
Zero API calls.
"""
import hashlib, io, json, os
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")
EXP_DIR.mkdir(parents=True, exist_ok=True)

PROBE_TOOL = "/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/tool_templates/grid_structure_probe.py"

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# ── Manual curation of candidates ──────────────────────────────────────────────
# Each entry: (qid, task_type, skill_applicable, skill_name, needs_tool_probe, reason)
CANDIDATES = [
    # --- path_on_grid skill applicable ---
    ("92",    "count_paths",            True,  "path_on_grid", True,
     "Mouse-to-cheese on 3x3 grid with right+down arrows. Classic DP path count. Need grid structure for verification."),
    ("1301",  "king_shortest_path",     True,  "path_on_grid", True,
     "King moves (8-dir) on grid, count shortest paths. Need to extract cell rows/cols from image."),
    ("295",   "graph_connectivity",     True,  "path_on_grid", False,
     "Island-bridge graph, count minimum bridges to remove for disconnect. Topological, no grid probe needed."),
    ("1335",  "arrow_path",             True,  "path_on_grid", False,
     "Arrow-directed path from A to B with number accumulation. Route-following, not grid structure."),
    ("537",   "arrow_path",             True,  "path_on_grid", False,
     "Cycle path with arrow directions. Route-following on a visual path, not grid structure."),
    ("33",    "arrow_path",             True,  "path_on_grid", False,
     "Ant walks along arrows through numbered cells. Arrow-directed path, no grid probe needed."),
    ("767",   "route_identification",   True,  "path_on_grid", False,
     "Bus route identification on town plan. Visual route comparison, not grid structure."),
    # --- route_length_comparison (DO_NOT_USE path_on_grid) ---
    ("739",   "route_length_comparison", False, "route_length_comparison", False,
     "Parking lot with pre-drawn routes. Drawn-route length comparison, not obstacle-grid path. path_on_grid does NOT apply (NEG_E4)."),
    # --- negative controls (skill NOT applicable) ---
    ("210",   "grid_geometry",          False, "", False,
     "Grid points, count collinear triples. Combinatorial geometry, not path/route."),
    ("293",   "chess_coloring",         False, "", False,
     "Chess-board square coloring with knight moves. Coloring constraint, not path counting."),
    ("78",    "line_following",         False, "", False,
     "Dog follows black line to bone. Visual path tracing, not grid path."),
    ("52",    "labyrinth",              False, "", False,
     "Labyrinth navigation. Visual maze, not grid-based path counting."),
    ("766",   "grid_traversal",         False, "", True,
     "Visit every square on a board. Hamiltonian path variant, not shortest-path counting."),
    ("850",   "chess_new_piece",        False, "", False,
     "New chess piece (Kangaroo) movement. Piece design question, not grid path."),
    ("1564",  "grid_fill",              False, "", True,
     "Fill grid with letters under adjacency constraint. Constraint satisfaction, not path."),
    ("1787",  "grid_painting",          False, "", True,
     "Grid cell painting with adjacency counting. Visual counting, not path."),
    ("190",   "grid_move_color",        False, "", False,
     "4x4 table cell movement with color change. Movement logic, not path counting."),
    ("823",   "grid_stacking",          False, "", True,
     "Stacking cubes on 4x4 grid. 3D stacking count, not path."),
    ("1399",  "grid_coloring",          False, "", False,
     "Coloring 3x3 cells under row/column constraints. Latin-square variant, not path."),
]

def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

def img_save(img: Image.Image, path: Path):
    img.save(str(path), format="JPEG")

records = []
for qid, task_type, skill_app, skill_name, needs_probe, reason in CANDIDATES:
    if qid not in data:
        print(f"  WARNING: Q{qid} not in dataset, skipping")
        continue
    row = data[qid]
    q = row["question"]
    opts = row["options"] if row["options"] else []
    ans = str(row["answer"])
    img = row["decoded_image"]
    ih = img_hash(img)

    records.append({
        "qid": qid,
        "question": q.replace("<image1>", "").strip(),
        "options": opts,
        "answer_gt": ans,
        "image_hash": ih,
        "task_type": task_type,
        "skill_applicable": skill_app,
        "skill_name": skill_name,
        "needs_tool_probe": needs_probe,
        "reason": reason,
    })

out_path = EXP_DIR / "samples.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print(f"Saved {len(records)} candidates to {out_path}")
print()
for r in records:
    probe_mark = "[PROBE]" if r["needs_tool_probe"] else "       "
    skill_mark = "[SKILL]" if r["skill_applicable"] else "       "
    print(f"  Q{r['qid']:>5} {skill_mark} {probe_mark} | {r['task_type']:<25} | GT={r['answer_gt']:>6}")
print()
print(f"skill_applicable=True: {sum(1 for r in records if r['skill_applicable'])}")
print(f"needs_tool_probe=True: {sum(1 for r in records if r['needs_tool_probe'])}")
print(f"total: {len(records)}")
