#!/usr/bin/env python3
"""
Phase 1 C vs D gate experiment: Q1301 and Q739
4 API calls total, max_tokens=512

Default (no --run flag): dry-run, no API calls.
--run: actually call the model API.
"""
import os, json, hashlib, base64, re, argparse
from datetime import datetime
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

def img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()

def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

def normalize_answer(raw: str) -> str:
    """Strip ANSWER: prefix, parentheses, punctuation, whitespace; always uppercase."""
    m = re.search(r"ANSWER:\s*\(?([A-Z0-9])\)?", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().upper()
    return raw.strip().strip("().,，").upper()

def build_prompt(q: str, options: list, skill_md: str) -> str:
    q = q.replace("<image1>", "").strip()
    options_block = ""
    if options:
        opt_lines = "\n".join(f"  ({chr(65+i)}) {o}" for i, o in enumerate(options))
        options_block = f"\n{opt_lines}\n"
    elif "route" in q.lower() and ("a)" in q.lower() or "(A)" in q.lower()):
        pass  # options already in question text

    return f"""{q}{options_block}
Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.

---
{skill_md}

ANSWER: <your answer here>
Reason: <short justification>"""

# ── Build calls ─────────────────────────────────────────────────────────────────
targets = [
    {"qid": "1301", "group": "C", "skill": adapted_1301},
    {"qid": "1301", "group": "D", "skill": IRRELEVANT_SKILL},
    {"qid": "739",  "group": "C", "skill": adapted_739},
    {"qid": "739",  "group": "D", "skill": IRRELEVANT_SKILL},
]

def select_targets(qid: str | None = None, group: str | None = None):
    selected = targets
    if qid:
        selected = [t for t in selected if t["qid"] == qid]
    if group:
        selected = [t for t in selected if t["group"] == group]
    if not selected:
        raise ValueError(f"No targets selected for qid={qid!r}, group={group!r}")
    return selected


def run_api_calls(selected_targets):
    """Actually call the model API (only when --run is specified)."""
    results = []

    for t in selected_targets:
        qid, group, skill_md = t["qid"], t["group"], t["skill"]
        row = data[qid]
        q = row["question"]
        opts = row["options"] if row["options"] else []
        ans_gt = row["answer"]

        # Build prompt
        prompt_text = build_prompt(q, opts, skill_md)

        # Image
        img = row["decoded_image"]
        img_b64 = img_to_b64(img)
        img_h = img_hash(img)

        # Call API
        import openai
        client = openai.OpenAI(
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        messages = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt_text},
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

        # Parse answer — look for ANSWER: <val>
        parsed = None
        m = re.search(r"ANSWER:\s*(.+)", raw, re.IGNORECASE)
        if m:
            parsed = m.group(1).strip()

        normalized = normalize_answer(raw) if raw else None
        correct = (normalized == str(ans_gt).strip().upper()) if normalized else False

        skill_source = "adapted" if group == "C" else "irrelevant"
        results.append({
            "qid": qid,
            "group": group,
            "answer_gt": ans_gt,
            "raw_response": raw,
            "parsed_answer": parsed,
            "normalized_answer": normalized,
            "correct": correct,
            "model": "qwen3.5-35b-a3b",
            "prompt_hash": hashlib.sha256(prompt_text.encode()).hexdigest()[:12],
            "image_hash": img_h,
            "skill_source": skill_source,
            "usage_tokens": usage,
        })
        print(f"Q{qid} {group}: GT={ans_gt} | parsed={parsed} | correct={correct} | tokens={usage}")

    # Save with timestamp to avoid overwriting
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"{OUT_DIR}/results_phase1_cd_{timestamp}.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved {len(results)} results to {out_path}")
    return len(results)

# ── Unit tests ──────────────────────────────────────────────────────────────────
def run_tests():
    assert normalize_answer("ANSWER: (B)") == "B", f"parentheses, got {normalize_answer('ANSWER: (B)')}"
    assert normalize_answer("B.") == "B", f"trailing period, got {normalize_answer('B.')}"
    assert normalize_answer("ANSWER: 4") == "4", f"numeric answer, got {normalize_answer('ANSWER: 4')}"
    assert normalize_answer("(B),") == "B", f"parentheses + comma, got {normalize_answer('(B),')}"
    assert normalize_answer("ANSWER: A") == "A", f"uppercase, got {normalize_answer('ANSWER: A')}"
    assert normalize_answer("ANSWER: (b).") == "B", f"lowercase in parentheses, got {normalize_answer('ANSWER: (b).')}"
    print("All normalize_answer tests passed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 C vs D gate experiment.")
    parser.add_argument("--run", action="store_true", help="Actually call the model API.")
    parser.add_argument("--qid", choices=["1301", "739"], help="Optionally run only one question.")
    parser.add_argument("--group", choices=["C", "D"], help="Optionally run only one group.")
    args = parser.parse_args()
    selected_targets = select_targets(args.qid, args.group)

    # Always run unit tests first
    run_tests()

    # Dry-run validation: check <image1> count and hash against preview
    import json as _json
    preview_path = f"{OUT_DIR}/visual_prompts_preview.json"
    preview_raw = _json.load(open(preview_path))
    preview_records = {r["qid"] + "_" + r["group"]: r for r in preview_raw}

    errors = []
    for t in selected_targets:
        qid, group = t["qid"], t["group"]
        key = qid + "_" + group
        row = data[qid]
        q = row["question"]
        opts = row["options"] if row["options"] else []
        prompt_text = build_prompt(q, opts, t["skill"])
        img = row["decoded_image"]
        img_h = img_hash(img)
        prompt_h = hashlib.sha256(prompt_text.encode()).hexdigest()[:12]

        img_count = prompt_text.count("<image1>")
        if img_count > 0:
            errors.append(f"Q{qid} {group}: <image1> count={img_count} (should be 0)")

        if key not in preview_records:
            errors.append(f"Q{qid} {group}: not found in preview")
        else:
            expected_h = preview_records[key].get("prompt_hash", "")
            if not expected_h:
                errors.append(f"Q{qid} {group}: preview missing prompt_hash field")
            elif prompt_h != expected_h:
                errors.append(f"Q{qid} {group}: hash mismatch {prompt_h} vs {expected_h}")

    if errors:
        print("\n[DRY-RUN VALIDATION ERRORS]")
        for e in errors:
            print(f"  {e}")
    else:
        print("\n[dry-run validation PASSED: 0 <image1> in all prompts, hashes match preview]")

    if args.run:
        print(f"\n[--run specified: calling API for {len(selected_targets)} targets]")
        run_api_calls(selected_targets)
    else:
        print("[dry-run mode — no API calls made]")
        for t in selected_targets:
            print(f"  Would process Q{t['qid']} group={t['group']}")
