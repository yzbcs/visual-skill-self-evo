#!/usr/bin/env python3
"""
run_phase2_v3.py — Phase 2 V3 API runner: development anchors, true held-out, stress misinjection.

11 questions × 3 groups (A/B/C), 23 unique API calls after dedup.
Model: qwen3.5-35b-a3b, max_tokens=512, temperature=0.7, top_p=0.8

Roles:
  - debug_anchor: Q1301 (not scored, regression test)
  - development_anchor: Q195/Q417/Q27 (used to write skills, not scored)
  - held_out_scored: Q29/Q526/Q1781/Q819 (truly unseen, scored)
  - negative_control_gate: Q1813/Q418 (skill should NOT help)
  - stress_misinjection: Q1709 (forced grid_dimensions in C, tracked separately)

Default: dry-run (no API calls). Use --run to actually call.
"""
import os, json, hashlib, base64, re, argparse
from datetime import datetime
from pathlib import Path
from datasets import load_from_disk
from PIL import Image
import io

# Must clear SOCKS proxy before importing openai
for k in ["ALL_PROXY", "all_proxy"]:
    os.environ.pop(k, None)

EXP_DIR = Path(__file__).parent
PREVIEW_FILE = EXP_DIR / "phase2_prompts_preview_v3.json"
DATASET_PATH = "/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/"

ALL_QIDS = ["1301", "195", "417", "27", "29", "526", "1781", "819", "1813", "418", "1709"]

HELD_OUT_SCORED = ["29", "526", "1781", "819"]
DEVELOPMENT_ANCHORS = ["195", "417", "27"]
DEBUG_ANCHOR = ["1301"]
NEGATIVE_CONTROLS = ["1813", "418"]
STRESS_MISINJECTION = ["1709"]


def load_data():
    preview = json.loads(PREVIEW_FILE.read_text())
    ds = load_from_disk(DATASET_PATH)
    data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}
    records = [r for r in preview if r["qid"] in ALL_QIDS]
    return preview, data, records


def img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def normalize_answer(raw: str) -> str:
    if not raw:
        return ""
    # Try ANSWER: X pattern
    m = re.search(r"ANSWER:\s*\(?([A-Z0-9]+)\)?", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().upper()
    # Try <answer>...</answer>
    m = re.search(r"<answer>\s*([A-Z0-9]+)\s*</answer>", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().upper()
    # Try last standalone number or letter in the output
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*$", raw.strip())
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-E])\b", raw)
    if m:
        return m.group(1).upper()
    return raw.strip().strip("().,，").upper()


def check_tool_mentioned(raw: str) -> bool:
    """Check if raw response mentions tool-injected structure."""
    if not raw:
        return False
    markers = ["GRID_CHECK", "grid_structure_probe", "cell_rows", "cell_cols",
               "horizontal_grid_lines", "vertical_grid_lines", "probe",
               "tool result", "coordinate_mode", "occupancy"]
    return any(m.lower() in raw.lower() for m in markers)


def get_role(qid: str) -> str:
    if qid in DEBUG_ANCHOR:
        return "debug_anchor"
    if qid in DEVELOPMENT_ANCHORS:
        return "development_anchor"
    if qid in HELD_OUT_SCORED:
        return "held_out_scored"
    if qid in NEGATIVE_CONTROLS:
        return "negative_control_gate"
    if qid in STRESS_MISINJECTION:
        return "stress_misinjection"
    return "unknown"


def build_summary(results, prompt_to_records, all_qids):
    by_qid = {}
    for r in results:
        qid = r["qid"]
        if qid not in by_qid:
            by_qid[qid] = {}
        by_qid[qid][r["group"]] = r

    per_question = []
    for qid in all_qids:
        groups = by_qid.get(qid, {})
        a, b, c = groups.get("A", {}), groups.get("B", {}), groups.get("C", {})

        b_a = (1 if b.get("correct") else 0) - (1 if a.get("correct") else 0) if b.get("correct") is not None and a.get("correct") is not None else None
        c_b = (1 if c.get("correct") else 0) - (1 if b.get("correct") else 0) if c.get("correct") is not None and b.get("correct") is not None else None

        per_question.append({
            "qid": qid,
            "role": get_role(qid),
            "task_type": a.get("task_type", ""),
            "skill_name": a.get("skill_name", ""),
            "answer_gt": a.get("answer_gt", ""),
            "A_correct": a.get("correct"),
            "A_answer": a.get("normalized_answer", ""),
            "A_tokens": a.get("usage_tokens", 0),
            "B_correct": b.get("correct"),
            "B_answer": b.get("normalized_answer", ""),
            "B_tokens": b.get("usage_tokens", 0),
            "C_correct": c.get("correct"),
            "C_answer": c.get("normalized_answer", ""),
            "C_tokens": c.get("usage_tokens", 0),
            "C_used_tool": c.get("used_tool", False),
            "B_minus_A": b_a,
            "C_minus_B": c_b,
            "BC_same_hash": b.get("prompt_hash") == c.get("prompt_hash"),
        })

    # Aggregate by role
    def role_acc(role_qids):
        a_ok = sum(1 for q in per_question if q["qid"] in role_qids and q["A_correct"])
        b_ok = sum(1 for q in per_question if q["qid"] in role_qids and q["B_correct"])
        c_ok = sum(1 for q in per_question if q["qid"] in role_qids and q["C_correct"])
        return {"A": a_ok, "B": b_ok, "C": c_ok, "total": len(role_qids)}

    return {
        "timestamp": datetime.now().isoformat(),
        "model": "qwen3.5-35b-a3b",
        "all_qids": all_qids,
        "total_api_calls": len(prompt_to_records),
        "total_results": len(results),
        "deduped_hashes": [ph for ph, recs in prompt_to_records.items() if len(recs) > 1],
        "held_out_scored": role_acc(HELD_OUT_SCORED),
        "development_anchors": role_acc(DEVELOPMENT_ANCHORS),
        "debug_anchor": role_acc(DEBUG_ANCHOR),
        "negative_controls": role_acc(NEGATIVE_CONTROLS),
        "stress_misinjection": role_acc(STRESS_MISINJECTION),
        "per_question": per_question,
        "decision": {
            "held_out_C_over_B": sum(1 for q in per_question if q["qid"] in HELD_OUT_SCORED and q.get("C_minus_B", 0) and q["C_minus_B"] > 0),
            "held_out_C_over_A": sum(1 for q in per_question if q["qid"] in HELD_OUT_SCORED and q.get("C_minus_B") is not None and (1 if q["C_correct"] else 0) > (1 if q["A_correct"] else 0)),
            "held_out_B_over_A": sum(1 for q in per_question if q["qid"] in HELD_OUT_SCORED and q.get("B_minus_A") is not None and q["B_minus_A"] > 0),
            "negative_control_hurt": any(
                q.get("B_minus_A") is not None and q["B_minus_A"] < 0
                for q in per_question if q["qid"] in NEGATIVE_CONTROLS
            ),
        },
    }


def run_api_calls(records, data, prompt_to_records):
    import openai
    client = openai.OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    unique_hashes = list(prompt_to_records.keys())
    hash_to_result = {}
    call_order = []

    for i, ph in enumerate(unique_hashes):
        recs = prompt_to_records[ph]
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

        labels = [f"Q{r['qid']}_{r['group']}" for r in recs]
        print(f"  [{i+1}/{len(unique_hashes)}] API call: {', '.join(labels)} ... ", end="", flush=True)

        try:
            resp = client.chat.completions.create(
                model="qwen3.5-35b-a3b",
                messages=messages,
                max_tokens=512,
                temperature=0.7,
                top_p=0.8,
            )
            raw = resp.choices[0].message.content
            usage = resp.usage.total_tokens if resp.usage else 0
            normalized = normalize_answer(raw)
            ans_gt = rep["answer_gt"]
            correct = (normalized == str(ans_gt).strip().upper()) if normalized else False
            used_tool = check_tool_mentioned(raw)

            hash_to_result[ph] = {
                "raw_response": raw,
                "normalized_answer": normalized,
                "correct": correct,
                "usage_tokens": usage,
                "used_tool": used_tool,
            }
            print(f"parsed={normalized} | correct={correct} | tokens={usage}")
        except Exception as e:
            print(f"ERROR: {e}")
            hash_to_result[ph] = {
                "raw_response": None,
                "normalized_answer": None,
                "correct": None,
                "usage_tokens": 0,
                "used_tool": False,
                "error": str(e),
            }

        call_order.append(ph)

    # Build full results
    results = []
    for r in records:
        ph = r["prompt_hash"]
        res = hash_to_result[ph]
        results.append({
            "qid": r["qid"],
            "group": r["group"],
            "role": get_role(r["qid"]),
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
            "used_tool": res["used_tool"],
            "deduped": len(prompt_to_records.get(ph, [])) > 1,
        })

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = EXP_DIR / f"results_phase2_v3_{timestamp}.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(results)} results to {results_path}")

    summary = build_summary(results, prompt_to_records, ALL_QIDS)
    summary_path = EXP_DIR / f"summary_phase2_v3_{timestamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved summary to {summary_path}")

    return results, summary


def main():
    parser = argparse.ArgumentParser(description="Phase 2 V3 ablation runner (11 questions, A/B/C).")
    parser.add_argument("--run", action="store_true", help="Actually call the model API.")
    args = parser.parse_args()

    preview, data, records = load_data()

    # Deduplication
    prompt_to_records = {}
    for r in records:
        ph = r["prompt_hash"]
        if ph not in prompt_to_records:
            prompt_to_records[ph] = []
        prompt_to_records[ph].append(r)

    unique_hashes = list(prompt_to_records.keys())
    print(f"Phase 2 V3: {len(records)} records ({len(ALL_QIDS)} qids × 3 groups)")
    print(f"Unique prompt_hashes: {len(unique_hashes)} (deduplicated from {len(records)})")
    print(f"API calls needed: {len(unique_hashes)}")
    print()
    print("Question roles:")
    print(f"  held_out_scored:    {HELD_OUT_SCORED}")
    print(f"  development_anchor: {DEVELOPMENT_ANCHORS}")
    print(f"  debug_anchor:       {DEBUG_ANCHOR}")
    print(f"  negative_control:   {NEGATIVE_CONTROLS}")
    print(f"  stress_misinjection:{STRESS_MISINJECTION}")
    print()

    if args.run:
        print("[--run specified: calling API]")
        print()
        run_api_calls(records, data, prompt_to_records)
    else:
        print("[dry-run mode — no API calls made]")
        print(f"  Would make {len(unique_hashes)} API calls for {len(records)} results")
        print()
        print("Dedup details:")
        for ph, recs in prompt_to_records.items():
            labels = [f"Q{r['qid']}_{r['group']}" for r in recs]
            shared = " [SHARED]" if len(recs) > 1 else ""
            print(f"  hash={ph}: {', '.join(labels)}{shared}")


if __name__ == "__main__":
    main()
