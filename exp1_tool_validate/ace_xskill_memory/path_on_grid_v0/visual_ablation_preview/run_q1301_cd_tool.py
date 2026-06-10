#!/usr/bin/env python3
"""
Q1301 C vs D — tool-injected experiment.

C: adapted_1301.md WITH tool-generated GRID_CHECK injected (from grid_structure_probe.py)
D: adapted_1301.md WITHOUT tool injection (same prompt as before)

Only Q1301, 2 API calls, --run flag required.
"""
import os, json, hashlib, base64, re, argparse
from datetime import datetime
from pathlib import Path

from datasets import load_from_disk
from PIL import Image
import io

OUT_DIR = "/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/path_on_grid_v0/visual_ablation_preview"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load MathVision ──────────────────────────────────────────────────────────
ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# ── Skill content ─────────────────────────────────────────────────────────────
ADAPTED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adapted_examples")
adapted_1301 = open(f"{ADAPTED_DIR}/adapted_1301.md").read()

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

# ── Tool probe result for Q1301 ────────────────────────────────────────────────
GRID_PROBE_RESULT = {
    "image_path": "/tmp/q1301_image.jpg",
    "image_size": {"width": 229, "height": 281},
    "horizontal_grid_lines": [18, 68, 116, 166, 216, 265],
    "vertical_grid_lines": [18, 68, 116, 166, 216],
    "cell_rows": 5,
    "cell_cols": 4,
    "node_rows": 6,
    "node_cols": 5,
    "overlay_path": "/tmp/q1301_grid_probe/grid_structure_overlay.jpg",
    "coordinate_policy": "Use cell_rows/cell_cols for square/cell movement; use node_rows/node_cols for point/intersection movement.",
}


def build_grid_check_injection(probe_result: dict) -> str:
    return f"""## Tool Result: GRID_CHECK (from grid_structure_probe.py)

```
GRID_CHECK:
coordinate_mode = cell
horizontal_grid_lines = {probe_result['horizontal_grid_lines']}
vertical_grid_lines = {probe_result['vertical_grid_lines']}
cell_rows = {probe_result['cell_rows']}   # horizontal_grid_lines - 1
cell_cols = {probe_result['cell_cols']}   # vertical_grid_lines - 1
node_rows = {probe_result['node_rows']}
node_cols = {probe_result['node_cols']}
start_square = (1, 1)
target_square = ({probe_result['cell_rows']}, {probe_result['cell_cols']})
overlay_image = {probe_result['overlay_path']}
```

Coordinate policy: {probe_result['coordinate_policy']}
"""


def img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def normalize_answer(raw: str) -> str:
    m = re.search(r"ANSWER:\s*\(?([A-Z0-9])\)?", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().upper()
    return raw.strip().strip("().,，").upper()


def build_prompt(q: str, options: list, skill_md: str, extra_injection: str = "") -> str:
    q = q.replace("<image1>", "").strip()
    options_block = ""
    if options:
        opt_lines = "\n".join(f"  ({chr(65+i)}) {o}" for i, o in enumerate(options))
        options_block = f"\n{opt_lines}\n"

    return f"""{q}{options_block}
Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.

---
{skill_md}
{extra_injection}
ANSWER: <your answer here>
Reason: <short justification>"""


def build_targets():
    qid = "1301"
    row = data[qid]
    q = row["question"]
    opts = row["options"] if row["options"] else []
    ans_gt = row["answer"]
    img = row["decoded_image"]
    img_b64 = img_to_b64(img)
    img_h = img_hash(img)

    grid_injection = build_grid_check_injection(GRID_PROBE_RESULT)

    # C: adapted skill + tool injection
    prompt_C = build_prompt(q, opts, adapted_1301, extra_injection=grid_injection)
    prompt_h_C = hashlib.sha256(prompt_C.encode()).hexdigest()[:12]

    # D: adapted skill WITHOUT tool injection
    prompt_D = build_prompt(q, opts, adapted_1301, extra_injection="")
    prompt_h_D = hashlib.sha256(prompt_D.encode()).hexdigest()[:12]

    return [
        {
            "qid": qid, "group": "C",
            "prompt_text": prompt_C, "prompt_hash": prompt_h_C,
            "img_b64": img_b64, "img_hash": img_h,
            "ans_gt": ans_gt,
            "tool_injected": True,
        },
        {
            "qid": qid, "group": "D",
            "prompt_text": prompt_D, "prompt_hash": prompt_h_D,
            "img_b64": img_b64, "img_hash": img_h,
            "ans_gt": ans_gt,
            "tool_injected": False,
        },
    ]


def run_api_calls(targets):
    results = []
    import openai
    client = openai.OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    for t in targets:
        messages = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{t['img_b64']}"}},
                {"type": "text", "text": t["prompt_text"]},
            ]}
        ]
        resp = client.chat.completions.create(
            model="qwen3.5-35b-a3b",
            messages=messages,
            max_tokens=512,
            temperature=0.7,
            top_p=0.8,
        )
        raw = resp.choices[0].message.content
        usage = resp.usage.total_tokens if resp.usage else 0

        parsed = None
        m = re.search(r"ANSWER:\s*(.+)", raw, re.IGNORECASE)
        if m:
            parsed = m.group(1).strip()

        normalized = normalize_answer(raw) if raw else None
        correct = (normalized == str(t["ans_gt"]).strip().upper()) if normalized else False

        results.append({
            "qid": t["qid"],
            "group": t["group"],
            "answer_gt": t["ans_gt"],
            "raw_response": raw,
            "parsed_answer": parsed,
            "normalized_answer": normalized,
            "correct": correct,
            "model": "qwen3.5-35b-a3b",
            "prompt_hash": t["prompt_hash"],
            "image_hash": t["img_hash"],
            "tool_injected": t["tool_injected"],
            "usage_tokens": usage,
        })
        print(f"Q{t['qid']} {t['group']}: GT={t['ans_gt']} | parsed={parsed} | correct={correct} | tool_injected={t['tool_injected']} | tokens={usage}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"{OUT_DIR}/results_q1301_tool_{timestamp}.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved {len(results)} results to {out_path}")
    return len(results)


def run_tests():
    assert normalize_answer("ANSWER: (B)") == "B"
    assert normalize_answer("B.") == "B"
    assert normalize_answer("ANSWER: 4") == "4"
    assert normalize_answer("(B),") == "B"
    assert normalize_answer("ANSWER: A") == "A"
    assert normalize_answer("ANSWER: (b).") == "B"
    print("All normalize_answer tests passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Q1301 C vs D tool-injection experiment.")
    parser.add_argument("--run", action="store_true", help="Actually call the model API.")
    args = parser.parse_args()

    run_tests()

    targets = build_targets()
    print(f"\n[dry-run: would process Q1301 C (tool_injected=True) and Q1301 D (tool_injected=False)]")

    if args.run:
        print(f"\n[--run specified: calling API for 2 targets]")
        run_api_calls(targets)
    else:
        print("[dry-run mode — no API calls made]")
        for t in targets:
            print(f"  Would process Q{t['qid']} group={t['group']} tool_injected={t['tool_injected']}")
            print(f"    prompt_hash={t['prompt_hash']}")
