#!/usr/bin/env python3
"""
step2_run_probes.py — Run grid_structure_probe.py on all needs_tool_probe=True candidates.

Saves per-qid: input.jpg, grid_structure_probe.json, grid_structure_overlay.jpg
Zero API calls.
"""
import json, os, sys
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")
PROBE_SCRIPT = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/tool_templates/grid_structure_probe.py")
PROBE_DIR = EXP_DIR / "probe"

samples = json.loads((EXP_DIR / "samples.json").read_text())

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

probe_results = {}
for s in samples:
    if not s["needs_tool_probe"]:
        continue
    qid = s["qid"]
    qdir = PROBE_DIR / qid
    qdir.mkdir(parents=True, exist_ok=True)

    # Save input image
    img = data[qid]["decoded_image"]
    img_path = qdir / "input.jpg"
    img.save(str(img_path), format="JPEG")

    # Run probe
    import subprocess
    result = subprocess.run(
        [sys.executable, str(PROBE_SCRIPT), str(img_path), "--out-dir", str(qdir)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"  Q{qid}: PROBE FAILED — {result.stderr[:200]}")
        continue

    probe_json = json.loads((qdir / "grid_structure_probe.json").read_text())
    probe_results[qid] = probe_json
    print(f"  Q{qid}: cell_rows={probe_json['cell_rows']}, cell_cols={probe_json['cell_cols']}, "
          f"node_rows={probe_json['node_rows']}, node_cols={probe_json['node_cols']}")

print(f"\nProbe results saved for {len(probe_results)} questions")
# Save summary
(EXP_DIR / "probe_summary.json").write_text(json.dumps(probe_results, indent=2, ensure_ascii=False))
print(f"Summary: {EXP_DIR / 'probe_summary.json'}")
