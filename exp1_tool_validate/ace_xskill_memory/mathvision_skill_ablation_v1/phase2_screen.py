#!/usr/bin/env python3
"""
step4_phase2_screen.py — Screen Phase 2 held-out test set.

Roles:
  - debug_anchor: Q1301 (not scored, regression test)
  - held_out_scored: questions NOT involved in skill writing
  - negative_control: grid-related but NOT path counting

Zero API calls. Outputs: phase2_samples.json
"""
import hashlib, io, json
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# ── Manual curation ──────────────────────────────────────────────────────────────
CANDIDATES = [
    # --- debug anchor (not scored) ---
    ("1301", "king_shortest_path", True,  "grid_square_shortest_path", True,
     "debug_anchor",
     "King moves on grid, count shortest paths. Used to develop skill; regression test only."),

    # --- held-out scored ---
    ("195",  "grid_path_following",    True,  "grid_square_shortest_path", True,
     "held_out_scored",
     "Die rolled along path of 12 squares in a grid layout. Grid probe can extract path shape. Tests whether grid structure extraction helps path-following questions."),

    ("417",  "grid_move_optimization", True,  "grid_square_shortest_path", True,
     "held_out_scored",
     "Kangaroos jump to empty squares on a grid. Grid probe can extract dimensions. Tests whether grid structure helps movement optimization."),

    ("27",   "arrow_path",             True,  "path_on_grid",             False,
     "held_out_scored",
     "Pencil moves along a line following arrows. Arrow-directed path, no grid probe needed. Tests skill-only prompt for non-probe path questions."),

    ("118",  "graph_coloring_path",    True,  "path_on_grid",             False,
     "held_out_scored",
     "Color houses so bee can walk from A to B. Graph connectivity + path constraint. Tests skill on connectivity questions."),

    # --- negative controls ---
    ("437",  "grid_fill",              False, "",                         False,
     "negative_control",
     "Latin square: digits 1-3 in cells with row/column constraints. Grid operation, NOT path counting. Skill should NOT help."),

    ("1709", "grid_fill",              False, "",                         True,
     "negative_control",
     "Fill grid boxes with numbers so row/column sums equal. Grid filling, NOT path counting. Skill should NOT help. Has probe to test if tool misleads."),
]

def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

records = []
for qid, task_type, skill_app, skill_name, needs_probe, role, reason in CANDIDATES:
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
        "role": role,
    })

out_path = EXP_DIR / "phase2_samples.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print(f"Saved {len(records)} Phase 2 candidates to {out_path}")
print()
for r in records:
    probe_mark = "[PROBE]" if r["needs_tool_probe"] else "       "
    print(f"  Q{r['qid']:>5} [{r['role']:<20}] {probe_mark} | {r['task_type']:<25} | GT={r['answer_gt']:>6}")
print()
print(f"Roles:")
print(f"  debug_anchor:      {sum(1 for r in records if r['role'] == 'debug_anchor')}")
print(f"  held_out_scored:   {sum(1 for r in records if r['role'] == 'held_out_scored')}")
print(f"  negative_control:  {sum(1 for r in records if r['role'] == 'negative_control')}")
print(f"  needs_tool_probe:  {sum(1 for r in records if r['needs_tool_probe'])}")
