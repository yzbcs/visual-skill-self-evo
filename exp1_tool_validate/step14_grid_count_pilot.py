"""
Step14: MathVision-Mini grid/unit-square counting pilot.

This is the first narrow task-specific structural skill after the generic
scratchpad negative result. It targets clean line-art questions where the
answer comes from counting unit-square area.

Default scope: Q23 chocolate heart.
"""

from __future__ import annotations

import base64
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
SOURCE_FILE = ROOT / "results" / "mathvision_mini_subset" / "full_pilot.jsonl"
RESULT_DIR = ROOT / "results" / "mathvision_grid_count_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.grid_count_scratchpad import build_grid_count_scratchpad
from utils.qwen_client import QwenClient


SYSTEM_PROMPT_NUMERIC = """You are a strict verifier for a visual grid-counting skill.

You are given one generated scratchpad image. It contains:
- the original image
- a dark-line mask
- detected grid lines and a snapped red polygon
- a text panel with the program's area calculation

Your job is not to blindly trust the program, but do not redo a long manual
count. Only check whether the red polygon and grid visibly match the original
drawing. If there is no obvious visual mismatch, accept the program's counted
unit-square area and computed answer. Ignore pixel-size diagnostics.

Output exactly these two lines and nothing else:
Decision: ACCEPT or REJECT
Answer: <number>"""

SYSTEM_PROMPT_CHOICE = """You are a strict verifier for a visual grid-counting skill.

You are given one generated scratchpad image. Only check whether the red
polygon and grid visibly match the original drawing. If there is no obvious
visual mismatch, accept the program's counted unit-square area and computed
answer. Ignore pixel-size diagnostics.

Output exactly these two lines and nothing else:
Decision: ACCEPT or REJECT
Answer: X
(X is A/B/C/D/E)"""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def encode_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def normalize_answer(text: str, has_options: bool) -> str:
    text = (text or "").strip()
    if text.startswith("[Error]"):
        return "?"
    if has_options:
        upper = text.upper()
        match = re.search(r"ANSWER\s*[:：]\s*([A-E])\b", upper)
        if match:
            return match.group(1)
        matches = re.findall(r"\b([A-E])\b", upper)
        return matches[-1] if matches else "?"
    match = re.search(r"ANSWER\s*[:：]\s*(-?\d+(?:\.\d+)?)", text, flags=re.I)
    if match:
        return match.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else "?"


def answer_equal(pred: str, gt: str, has_options: bool) -> bool:
    pred = str(pred).strip()
    gt = str(gt).strip()
    if has_options:
        return pred.upper() == gt.upper()
    try:
        return abs(float(pred) - float(gt)) < 1e-6
    except ValueError:
        return re.sub(r"\s+", "", pred) == re.sub(r"\s+", "", gt)


def parse_decision(text: str) -> str:
    match = re.search(r"DECISION\s*[:：]\s*(ACCEPT|REJECT)", text or "", flags=re.I)
    if match:
        return match.group(1).upper()
    if re.search(r"\bREJECT\b", text or "", flags=re.I):
        return "REJECT"
    if re.search(r"\bACCEPT\b", text or "", flags=re.I):
        return "ACCEPT"
    return "UNKNOWN"


def extract_unit_value(question: str) -> float | None:
    patterns = [
        r"each\s+square\s+weighs\s+(-?\d+(?:\.\d+)?)",
        r"each\s+unit\s+square\s+(?:is|equals|represents)\s+(-?\d+(?:\.\d+)?)",
        r"each\s+square\s+(?:is|equals|represents)\s+(-?\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.I)
        if match:
            return float(match.group(1))
    return None


def format_tool_payload(tool_result: dict[str, Any]) -> str:
    keys = [
        "success",
        "reason",
        "snapped_polygon_grid",
        "rounded_area_unit_squares",
        "unit_value",
        "computed_answer",
    ]
    payload = {key: tool_result.get(key) for key in keys}
    return json.dumps(payload, ensure_ascii=False, indent=2)


def ask_verifier(
    client: QwenClient,
    question: str,
    scratchpad_path: Path,
    tool_result: dict[str, Any],
    has_options: bool,
) -> str:
    system = SYSTEM_PROMPT_CHOICE if has_options else SYSTEM_PROMPT_NUMERIC
    img_b64 = encode_file(scratchpad_path)
    candidate_answer = tool_result.get("computed_answer")
    if candidate_answer is None:
        candidate_answer = tool_result.get("rounded_area_unit_squares")
    candidate_line = ""
    if candidate_answer is not None:
        candidate_line = (
            "\nCandidate final answer after applying the problem's unit value: "
            f"{candidate_answer}\n"
            "The counted area alone is not necessarily the final answer. "
            "For example, if area=14 and unit_value=10, the final answer is 140, not 14.\n"
            f"If there is no visible mismatch, reply exactly:\n"
            f"Decision: ACCEPT\nAnswer: {candidate_answer}\n"
        )
    text = (
        f"{question}\n\n"
        "Program result to verify:\n"
        f"{format_tool_payload(tool_result)}"
        f"{candidate_line}"
    )
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": text},
            ],
        },
    ]
    resp = client.chat(messages, temperature=0.0, max_tokens=256)
    return resp.get("content", "").strip()


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_FILE)
    parser.add_argument("--ids", type=str, default="23")
    parser.add_argument("--model", type=str, default="qwen3-vl-flash")
    parser.add_argument("--no-vlm", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "q23_pilot.jsonl")
    parser.add_argument("--summary", type=Path, default=RESULT_DIR / "q23_pilot_summary.json")
    parser.add_argument("--scratchpad-dir", type=Path, default=RESULT_DIR / "scratchpads")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested_ids = [qid.strip() for qid in args.ids.split(",") if qid.strip()]
    if not requested_ids:
        raise RuntimeError("--ids must contain at least one question id")

    source_rows = {str(row["question_id"]): row for row in load_jsonl(args.source)}
    selected = []
    for qid in requested_ids:
        if qid not in source_rows:
            raise RuntimeError(f"question id {qid} not found in {args.source}")
        selected.append(source_rows[qid])

    ds = load_from_disk(str(DATA_DIR))
    by_id = {str(row["id"]): row for row in ds}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.scratchpad_dir.mkdir(parents=True, exist_ok=True)
    client = None if args.no_vlm else QwenClient(model=args.model)

    results = []
    t0 = time.time()
    with open(args.output, "w", encoding="utf-8") as out_f:
        for idx, row in enumerate(selected, start=1):
            qid = str(row["question_id"])
            item = by_id[qid]
            work_dir = args.scratchpad_dir / qid
            work_dir.mkdir(parents=True, exist_ok=True)
            original_path = work_dir / "current.jpg"
            scratchpad_path = work_dir / "grid_count_scratchpad.png"
            item["decoded_image"].convert("RGB").save(original_path, "JPEG", quality=95)

            unit_value = extract_unit_value(row["question"])
            tool_result = build_grid_count_scratchpad(
                original_path,
                scratchpad_path,
                unit_value=unit_value,
            )

            has_options = bool(row.get("options"))
            tool_prediction = "?"
            if tool_result.get("computed_answer") is not None:
                value = float(tool_result["computed_answer"])
                tool_prediction = str(int(value)) if value.is_integer() else str(value)
            elif tool_result.get("rounded_area_unit_squares") is not None:
                tool_prediction = str(tool_result["rounded_area_unit_squares"])

            if args.no_vlm:
                response = "[Skipped verifier: --no-vlm]"
                verifier_prediction = tool_prediction
                decision = "ACCEPT" if tool_result.get("success") else "REJECT"
            else:
                try:
                    response = ask_verifier(client, row["question"], scratchpad_path, tool_result, has_options)
                except Exception as exc:
                    response = f"[Error] {type(exc).__name__}: {exc}"
                verifier_prediction = normalize_answer(response, has_options)
                decision = parse_decision(response)

            accepted = bool(tool_result.get("success")) and decision == "ACCEPT"
            final_prediction = verifier_prediction if accepted else str(row.get("prediction", "?"))
            gt = str(row["answer"]).strip().upper()
            baseline_correct = bool(row.get("correct"))
            skill_correct = answer_equal(final_prediction, gt, has_options)
            helped = (not baseline_correct) and skill_correct
            hurt = baseline_correct and (not skill_correct)

            record = {
                "benchmark": "mathvision-mini",
                "question_id": qid,
                "subject": row["subject"],
                "level": row.get("level"),
                "question": row["question"],
                "options": row.get("options"),
                "answer": gt,
                "baseline_prediction": row.get("prediction"),
                "baseline_correct": baseline_correct,
                "tool_prediction": tool_prediction,
                "verifier_prediction": verifier_prediction,
                "verifier_decision": decision,
                "accepted": accepted,
                "skill_prediction": final_prediction,
                "skill_correct": skill_correct,
                "helped": helped,
                "hurt": hurt,
                "used_scratchpad": bool(tool_result.get("success")),
                "scratchpad_path": str(scratchpad_path),
                "tool_result": tool_result,
                "response": response,
                "model": args.model if not args.no_vlm else "no-vlm",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            results.append(record)

            status = "HELP" if helped else ("HURT" if hurt else ("OK" if skill_correct else "MISS"))
            print(
                f"[{idx}/{len(selected)}] {status} id={qid} "
                f"baseline={row.get('prediction')} tool={tool_prediction} "
                f"verifier={verifier_prediction} final={final_prediction} gt={gt} "
                f"decision={decision}"
            )

    stats_by_subject = defaultdict(lambda: {"total": 0, "skill_correct": 0, "helped": 0, "hurt": 0})
    for rec in results:
        bucket = stats_by_subject[rec["subject"]]
        bucket["total"] += 1
        bucket["skill_correct"] += int(rec["skill_correct"])
        bucket["helped"] += int(rec["helped"])
        bucket["hurt"] += int(rec["hurt"])

    summary = {
        "model": args.model if not args.no_vlm else "no-vlm",
        "source": str(args.source),
        "ids": requested_ids,
        "total": len(results),
        "baseline_correct": sum(int(r["baseline_correct"]) for r in results),
        "tool_success": sum(int(r["tool_result"].get("success")) for r in results),
        "accepted": sum(int(r["accepted"]) for r in results),
        "skill_correct": sum(int(r["skill_correct"]) for r in results),
        "helped": sum(int(r["helped"]) for r in results),
        "hurt": sum(int(r["hurt"]) for r in results),
        "runtime_seconds": round(time.time() - t0, 1),
        "stats_by_subject": {k: dict(v) for k, v in stats_by_subject.items()},
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSummary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved to {args.output}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
