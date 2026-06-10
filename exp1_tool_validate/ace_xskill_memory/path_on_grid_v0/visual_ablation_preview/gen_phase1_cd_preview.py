#!/usr/bin/env python3
"""
Generate visual_prompts_preview.json (dry-run, no API calls)
Only 4 records: Q1301 C/D, Q739 C/D
"""
import os, json, hashlib
from datasets import load_from_disk

OUT_DIR = "/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/visual_ablation_preview"

ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

ADAPTED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adapted_examples")
adapted_1301 = open(f"{ADAPTED_DIR}/adapted_1301.md").read()
adapted_739   = open(f"{ADAPTED_DIR}/adapted_739.md").read()

IRRELEVANT_SKILL = """[Skill Reference — unrelated domain]
# Skill: Stacking Order / Arrangement

## When to Use
Trigger this skill when the question asks about:
- Determining the order of items in a stack or pile
- Which item is on top / at the bottom / in the middle
- Physical arrangement or stacking sequence
- Layer ordering based on visual overlap

## Workflow
1. Identify all items mentioned in the problem.
2. Note any explicit ordering constraints (e.g., "A is on top of B").
3. Build a directed graph of above/below relationships.
4. Topological sort to determine final stacking order.
5. Answer the question about position in the stack.

## Example
"If circle is on top of square, and square is on top of triangle,
then from bottom to top: triangle → square → circle."

## Output Policy
ANSWER: <your answer here>
Reason: <short explanation>
"""

def img_hash(img) -> str:
    import io
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

def build_prompt(q: str, options: list, skill_md: str) -> str:
    # Strip <image1> placeholder since image is sent separately via API
    q = q.replace("<image1>", "").strip()
    options_block = ""
    if options:
        opt_lines = "\n".join(f"  ({chr(65+i)}) {o}" for i, o in enumerate(options))
        options_block = f"\n{opt_lines}\n"
    elif "route" in q.lower() and ("a)" in q.lower() or "(A)" in q.lower()):
        pass

    return f"""{q}{options_block}
Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.

---
{skill_md}

ANSWER: <your answer here>
Reason: <short justification>"""

targets = [
    {"qid": "1301", "group": "C", "skill": adapted_1301},
    {"qid": "1301", "group": "D", "skill": IRRELEVANT_SKILL},
    {"qid": "739",  "group": "C", "skill": adapted_739},
    {"qid": "739",  "group": "D", "skill": IRRELEVANT_SKILL},
]

records = []
for t in targets:
    qid, group, skill_md = t["qid"], t["group"], t["skill"]
    row = data[qid]
    q = row["question"]
    opts = row["options"] if row["options"] else []
    ans_gt = row["answer"]
    img = row["decoded_image"]
    img_h = img_hash(img)
    prompt_text = build_prompt(q, opts, skill_md)

    skill_source = "adapted" if group == "C" else "irrelevant"
    selected_experiences = ["E1"] if qid == "1301" and group == "C" else (["NEG_E4"] if qid == "739" and group == "C" else [])

    prompt_h = hashlib.sha256(prompt_text.encode()).hexdigest()[:12]
    records.append({
        "qid": qid,
        "group": group,
        "question": q,
        "options": opts,
        "answer": ans_gt,
        "image_hash": img_h,
        "prompt_hash": prompt_h,
        "skill_injected": f"adapted_{qid}.md" if group == "C" else "irrelevant_stacking_order_skill.md",
        "selected_experiences": selected_experiences,
        "skill_source": skill_source,
        "prompt_text": prompt_text,
    })

out_path = f"{OUT_DIR}/visual_prompts_preview.json"
with open(out_path, "w") as f:
    json.dump(records, f, indent=2)

print(f"Saved {len(records)} records to {out_path}")
print(f"Line count: ")
import subprocess
subprocess.run(["wc", "-l", out_path])