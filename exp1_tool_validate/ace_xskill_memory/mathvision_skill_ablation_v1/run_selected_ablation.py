#!/usr/bin/env python3
"""
run_selected_ablation.py — Phase 1 API run for 5 selected questions.

Selected questions: Q92, Q1301, Q1335, Q739, Q766
Groups: A (no skill), B (skill), C (skill + tool if probe exists)

Deduplication: if B and C have same prompt_hash, only call API once and share result.
Default: dry-run (no API calls). Use --run to actually call.

Model: qwen3.5-35b-a3b, max_tokens=512, temperature=0.7, top_p=0.8
"""
import os, json, hashlib, base64, re, argparse
from datetime import datetime
from pathlib import Path
from datasets import load_from_disk
from PIL import Image
import io

EXP_DIR = Path("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1")
OUT_DIR = EXP_DIR

SELECTED_QIDS = ["92", "1301", "1335", "739", "766"]

# ── Load data ──────────────────────────────────────────────────────────────────
preview = json.loads((EXP_DIR / "prompts_preview.json").read_text())
ds = load_from_disk("/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/")
data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

# Filter to selected QIDs and group A/B/C
records = [r for r in preview if r["qid"] in SELECTED_QIDS]

# ── Helpers ─────────────────────────────────────────────────────────────────────
def img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()

def normalize_answer(raw: str) -> str:
    m = re.search(r"ANSWER:\s*\(?([A-Z0-9])\)?", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().upper()
    return raw.strip().strip("().,，").upper()

def check_grid_check_mentioned(raw: str) -> bool:
    """Check if raw response mentions GRID_CHECK or tool intermediate state."""
    if not raw:
        return False
    markers = ["GRID_CHECK", "grid_structure_probe", "cell_rows", "cell_cols",
               "horizontal_grid_lines", "vertical_grid_lines", "probe",
               "tool result", "coordinate_mode"]
    return any(m.lower() in raw.lower() for m in markers)

# ── Deduplication ───────────────────────────────────────────────────────────────
# Group records by prompt_hash — if B and C share same hash, only call once.
prompt_to_records = {}
for r in records:
    ph = r["prompt_hash"]
    if ph not in prompt_to_records:
        prompt_to_records[ph] = []
    prompt_to_records[ph].append(r)

unique_calls = list(prompt_to_records.keys())
print(f"Selected: {len(records)} records ({len(SELECTED_QIDS)} qids × 3 groups)")
print(f"Unique prompt_hashes: {len(unique_calls)} (deduplicated from {len(records)})")
print(f"API calls needed: {len(unique_calls)}")
print()

for ph, recs in prompt_to_records.items():
    labels = [f"Q{r['qid']}_{r['group']}" for r in recs]
    shared = " [SHARED]" if len(recs) > 1 else ""
    print(f"  hash={ph}: {', '.join(labels)}{shared}")

# ── API call logic ──────────────────────────────────────────────────────────────
def run_api_calls():
    import openai
    client = openai.OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    # Map prompt_hash → API result
    hash_to_result = {}
    call_order = []

    for ph in unique_calls:
        recs = prompt_to_records[ph]
        # Use first record for prompt_text and qid
        rep = recs[0]
        qid = rep["qid"]
        prompt_text = rep["prompt_text"]

        img = data[qid]["decoded_image"]
        img_b64 = img_to_b64(img)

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
        normalized = normalize_answer(raw) if raw else None
        ans_gt = rep["answer_gt"]
        correct = (normalized == str(ans_gt).strip().upper()) if normalized else False
        used_grid_check = check_grid_check_mentioned(raw)

        hash_to_result[ph] = {
            "raw_response": raw,
            "normalized_answer": normalized,
            "correct": correct,
            "usage_tokens": usage,
            "used_grid_check": used_grid_check,
        }
        call_order.append(ph)
        labels = [f"Q{r['qid']}_{r['group']}" for r in recs]
        print(f"  API call: hash={ph} ({', '.join(labels)}) | parsed={normalized} | correct={correct} | tokens={usage} | grid_check={used_grid_check}")

    # Build full results (one per record, sharing results for deduped hashes)
    results = []
    for r in records:
        ph = r["prompt_hash"]
        res = hash_to_result[ph]
        results.append({
            "qid": r["qid"],
            "group": r["group"],
            "task_type": r["task_type"],
            "skill_name": r.get("skill_name", ""),
            "has_skill": r["has_skill"],
            "has_tool_injection": r.get("has_tool_injection", r.get("tool_injected", False)),
            "answer_gt": r["answer_gt"],
            "raw_response": res["raw_response"],
            "normalized_answer": res["normalized_answer"],
            "correct": res["correct"],
            "prompt_hash": ph,
            "image_hash": r["image_hash"],
            "usage_tokens": res["usage_tokens"],
            "used_grid_check": res["used_grid_check"],
            "deduped": ph in [r2["prompt_hash"] for r2 in records if r2 is not r],
        })

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUT_DIR / f"results_selected_phase1_{timestamp}.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(results)} results to {results_path}")

    # Build summary
    summary = build_summary(results, call_order, prompt_to_records)
    summary_path = OUT_DIR / f"summary_selected_phase1_{timestamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved summary to {summary_path}")

    return results, summary


def build_summary(results, call_order, prompt_to_records):
    by_qid = {}
    for r in results:
        qid = r["qid"]
        if qid not in by_qid:
            by_qid[qid] = {}
        by_qid[qid][r["group"]] = r

    per_question = []
    for qid in SELECTED_QIDS:
        groups = by_qid.get(qid, {})
        a = groups.get("A", {})
        b = groups.get("B", {})
        c = groups.get("C", {})

        # B vs A delta
        b_a_delta = None
        if b.get("correct") is not None and a.get("correct") is not None:
            b_score = 1 if b["correct"] else 0
            a_score = 1 if a["correct"] else 0
            b_a_delta = b_score - a_score

        # C vs B delta
        c_b_delta = None
        if c.get("correct") is not None and b.get("correct") is not None:
            c_score = 1 if c["correct"] else 0
            b_score = 1 if b["correct"] else 0
            c_b_delta = c_score - b_score

        # Token comparison
        tokens = {}
        for g_name, g_data in [("A", a), ("B", b), ("C", c)]:
            tokens[g_name] = g_data.get("usage_tokens", 0)

        # B/C same hash?
        bc_same_hash = (b.get("prompt_hash") == c.get("prompt_hash"))

        per_question.append({
            "qid": qid,
            "task_type": a.get("task_type", ""),
            "skill_name": a.get("skill_name", ""),
            "answer_gt": a.get("answer_gt", ""),
            "A_correct": a.get("correct"),
            "A_answer": a.get("normalized_answer"),
            "A_tokens": a.get("usage_tokens", 0),
            "B_correct": b.get("correct"),
            "B_answer": b.get("normalized_answer"),
            "B_tokens": b.get("usage_tokens", 0),
            "C_correct": c.get("correct"),
            "C_answer": c.get("normalized_answer"),
            "C_tokens": c.get("usage_tokens", 0),
            "C_used_grid_check": c.get("used_grid_check", False),
            "B_minus_A": b_a_delta,
            "C_minus_B": c_b_delta,
            "BC_same_prompt_hash": bc_same_hash,
            "deduped_calls": sum(1 for ph in set(
                g.get("prompt_hash", "") for g in [a, b, c] if g
            )) < 3,
        })

    total_api_calls = len(call_order)
    return {
        "timestamp": datetime.now().isoformat(),
        "model": "qwen3.5-35b-a3b",
        "selected_qids": SELECTED_QIDS,
        "total_api_calls": total_api_calls,
        "total_results": len(results),
        "deduped_hashes": [ph for ph, recs in prompt_to_records.items() if len(recs) > 1],
        "per_question": per_question,
        "overall": {
            "questions_where_B_beats_A": sum(1 for q in per_question if q["B_minus_A"] and q["B_minus_A"] > 0),
            "questions_where_C_beats_B": sum(1 for q in per_question if q["C_minus_B"] and q["C_minus_B"] > 0),
            "questions_where_C_uses_grid_check": sum(1 for q in per_question if q["C_used_grid_check"]),
            "negative_control_hurt": any(
                q["B_minus_A"] is not None and q["B_minus_A"] < 0
                for q in per_question if q["qid"] == "766"
            ),
        },
    }


# ── Main ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 selected ablation (5 questions, A/B/C).")
    parser.add_argument("--run", action="store_true", help="Actually call the model API.")
    args = parser.parse_args()

    if args.run:
        print("[--run specified: calling API]")
        run_api_calls()
    else:
        print("[dry-run mode — no API calls made]")
        print(f"  Would make {len(unique_calls)} API calls for {len(records)} results")
