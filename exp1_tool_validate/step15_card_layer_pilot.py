"""
Step15: Card layer-order pilot for Q90.

Runs the card_layer_scratchpad tool, then:
  1. (Optional) VLM reads card numbers from the scratchpad image
  2. Program maps tool cluster order -> card number order
  3. Program matches card number order against answer options

The VLM is only an optional card-number reader. The answer is computed
programmatically from tool order + mapping + option matching.

Default scope: Q90 (five stacked square cards).
"""

from __future__ import annotations

import base64
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
SOURCE_FILE = ROOT / "results" / "mathvision_mini_subset" / "full_pilot.jsonl"
RESULT_DIR = ROOT / "results" / "mathvision_card_layer_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.card_layer_scratchpad import build_card_layer_scratchpad
from utils.qwen_client import QwenClient


SYSTEM_PROMPT = (
    "You are a card number reader. You look at labeled card images and "
    "identify which number is printed on each labeled card region."
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def encode_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def parse_mapping(text: str) -> dict[str, int]:
    """Parse 'C2=5, C3=2, C6=3, C4=1, C5=4' style mapping from VLM response."""
    mapping = {}
    for m in re.finditer(r"C(\d+)\s*=\s*(\d+)", text, flags=re.I):
        mapping[f"C{m.group(1)}"] = int(m.group(2))
    return mapping


def ask_card_reader(
    client: QwenClient,
    question: str,
    scratchpad_path: Path,
    original_path: Path,
    tool_result: dict[str, Any],
) -> str:
    """Ask VLM to read card numbers from the original image, guided by the scratchpad labels.

    Returns the raw VLM response text containing the C-id -> card number mapping.
    """
    fill_cards = [c for c in tool_result.get("cards", []) if not c.get("is_outline")]
    card_list = ", ".join(
        f"C{c['card_id']} (gray={c['gray_center']})" for c in fill_cards
    )

    text = (
        f"{question}\n\n"
        f"The image shows stacked square cards, each with a number (1-5) printed on it.\n"
        f"A tool has labeled each card region as: {card_list}\n\n"
        f"Look at BOTH the original image (left) and the labeled scratchpad (right).\n"
        f"For each labeled card region, identify which card number is printed on it.\n\n"
        f"Respond with ONLY a mapping like:\n"
        f"MAPPING: C2=5, C3=2, C6=3, C4=1, C5=4\n\n"
        f"Do not write anything else."
    )

    img_b64 = encode_file(scratchpad_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": text},
            ],
        },
    ]
    resp = client.chat(messages, temperature=0.0, max_tokens=128)
    return resp.get("content", "").strip()


def compute_answer(
    tool_order: list[int],
    mapping: dict[str, int],
    options: list[str],
) -> str | None:
    """Map tool cluster order through card-number mapping, then match against options.

    Returns the matched option letter (A-E), or None if no match.
    """
    if not tool_order or not mapping:
        return None

    # Map cluster order to card number order
    card_numbers = []
    for cid in tool_order:
        key = f"C{cid}"
        if key not in mapping:
            return None
        card_numbers.append(mapping[key])

    # Format as "n1-n2-n3-n4-n5"
    order_str = "-".join(str(n) for n in card_numbers)

    # Match against options
    for i, opt in enumerate(options):
        if order_str in str(opt):
            return chr(65 + i)

    return None


def answer_equal(pred: str, gt: str) -> bool:
    return pred.strip().upper() == gt.strip().upper()


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_FILE)
    parser.add_argument("--ids", type=str, default="90")
    parser.add_argument("--model", type=str, default="qwen3-vl-flash")
    parser.add_argument("--no-vlm", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "q90_pilot.jsonl")
    parser.add_argument("--summary", type=Path, default=RESULT_DIR / "q90_pilot_summary.json")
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
            scratchpad_path = work_dir / "card_layer_scratchpad.png"
            item["decoded_image"].convert("RGB").save(original_path, "JPEG", quality=95)

            tool_result = build_card_layer_scratchpad(
                original_path,
                scratchpad_path,
                expected_n_cards=5,
            )

            has_options = bool(row.get("options"))
            options = row.get("options", [])
            tool_order = tool_result.get("candidate_order", [])

            if not tool_result.get("success"):
                response = f"[Tool failed: {tool_result.get('reason', 'unknown')}]"
                mapping = {}
                final_prediction = str(row.get("prediction", "?"))
            elif args.no_vlm:
                response = "[Skipped VLM: --no-vlm]"
                mapping = {}
                final_prediction = str(row.get("prediction", "?"))
            else:
                try:
                    response = ask_card_reader(
                        client, row["question"], scratchpad_path,
                        original_path, tool_result,
                    )
                except Exception as exc:
                    response = f"[Error] {type(exc).__name__}: {exc}"
                mapping = parse_mapping(response)

                # Programmatic answer: tool order + mapping + option matching
                answer_letter = compute_answer(tool_order, mapping, options)
                if answer_letter is not None:
                    final_prediction = answer_letter
                else:
                    # Mapping incomplete or no option match -> fallback to baseline
                    final_prediction = str(row.get("prediction", "?"))

            accepted = (
                tool_result.get("success", False)
                and bool(mapping)
                and final_prediction != str(row.get("prediction", "?"))
            )
            gt = str(row["answer"]).strip().upper()
            baseline_correct = bool(row.get("correct"))

            skill_correct = answer_equal(final_prediction, gt) if has_options else False
            helped = (not baseline_correct) and skill_correct
            hurt = baseline_correct and (not skill_correct)

            record = {
                "benchmark": "mathvision-mini",
                "question_id": qid,
                "subject": row["subject"],
                "question": row["question"],
                "options": options,
                "answer": gt,
                "baseline_prediction": row.get("prediction"),
                "baseline_correct": baseline_correct,
                "tool_success": tool_result.get("success", False),
                "tool_order": tool_order,
                "tool_confidence": tool_result.get("order_confidence"),
                "tool_n_relations": len(tool_result.get("pairwise_relations", [])),
                "vlm_mapping": mapping,
                "vlm_response": response,
                "accepted": accepted,
                "skill_prediction": final_prediction,
                "skill_correct": skill_correct,
                "helped": helped,
                "hurt": hurt,
                "scratchpad_path": str(scratchpad_path),
                "tool_result": tool_result,
                "model": args.model if not args.no_vlm else "no-vlm",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            results.append(record)

            status = "HELP" if helped else ("HURT" if hurt else ("OK" if skill_correct else "MISS"))
            print(
                f"[{idx}/{len(selected)}] {status} id={qid} "
                f"baseline={row.get('prediction')} tool_order={tool_order} "
                f"mapping={mapping} final={final_prediction} gt={gt}"
            )

    summary = {
        "model": args.model if not args.no_vlm else "no-vlm",
        "source": str(args.source),
        "ids": requested_ids,
        "total": len(results),
        "tool_success": sum(int(r["tool_success"]) for r in results),
        "accepted": sum(int(r["accepted"]) for r in results),
        "baseline_correct": sum(int(r["baseline_correct"]) for r in results),
        "skill_correct": sum(int(r["skill_correct"]) for r in results),
        "helped": sum(int(r["helped"]) for r in results),
        "hurt": sum(int(r["hurt"]) for r in results),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSummary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved to {args.output}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
