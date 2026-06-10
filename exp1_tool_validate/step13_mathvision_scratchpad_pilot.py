"""
Step13: MathVision-Mini compact visual scratchpad pilot.

This is the first executable skill prototype after pivoting away from
VStarBench positional grounding. It deterministically creates one compact
4-panel intermediate visual state before calling the VLM:
  original / enhanced / edges / center crop

Default scope:
  - baseline-wrong questions
  - combinatorial geometry and descriptive geometry
  - 6 questions per subject
"""

from __future__ import annotations

import json
import re
import sys
import time
import base64
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).parent.parent))

from skill_verification.skills.tools.reasoning.build_visual_scratchpad import build_visual_scratchpad
from utils.qwen_client import QwenClient


ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
SOURCE_FILE = ROOT / "results" / "mathvision_mini_subset" / "full_pilot.jsonl"
RESULT_DIR = ROOT / "results" / "mathvision_scratchpad_pilot"

DEFAULT_SUBJECTS = [
    "combinatorial geometry",
    "descriptive geometry",
]

SYSTEM_PROMPT_CHOICE = """You are a mathematical visual reasoning expert.

You are given one compact visual scratchpad image. It contains a full-image
overview plus enlarged zoom panels.

Use the overview to understand layout, then use the zoom panels to inspect
small structures, boundaries, counts, overlaps, folds, views, and geometric
relations. Do not rely on only one panel if another panel contradicts it.

The last line must be:
Answer: X
(X is A/B/C/D/E)"""

SYSTEM_PROMPT_NUMERIC = """You are a mathematical visual reasoning expert.

You are given one compact visual scratchpad image. It contains a full-image
overview plus enlarged zoom panels.

Use the overview to understand layout, then use the zoom panels to inspect
small structures, boundaries, counts, overlaps, folds, views, and geometric
relations. Do not rely on only one panel if another panel contradicts it.

The last line must be:
Answer: <number>"""


def normalize_answer(text: str, has_options: bool) -> str:
    text = (text or "").strip()
    if text.startswith("[Error]"):
        return "?"
    if has_options:
        upper = text.upper()
        m = re.search(r"ANSWER\s*[:：]\s*([A-E])\b", upper)
        if m:
            return m.group(1)
        matches = re.findall(r"\b([A-E])\b", upper)
        return matches[-1] if matches else "?"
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


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def ask_with_scratchpad(client: QwenClient, question: str, scratchpad_path: Path, has_options: bool) -> str:
    system = SYSTEM_PROMPT_CHOICE if has_options else SYSTEM_PROMPT_NUMERIC
    img_b64 = encode_image(scratchpad_path)
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": question},
            ],
        },
    ]
    resp = client.chat(messages, temperature=0.0)
    return resp.get("content", "").strip()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def select_rows(
    source_rows: list[dict[str, Any]],
    subjects: set[str],
    *,
    per_subject: int,
    limit: int,
    wrong_only: bool,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        if row["subject"] not in subjects:
            continue
        if wrong_only and row.get("correct"):
            continue
        grouped[row["subject"]].append(row)

    selected = []
    for subject in sorted(grouped):
        rows = sorted(grouped[subject], key=lambda r: int(r["question_id"]))
        if per_subject:
            rows = rows[:per_subject]
        selected.extend(rows)
    if limit:
        selected = selected[:limit]
    return selected


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_FILE)
    parser.add_argument("--subjects", type=str, default=",".join(DEFAULT_SUBJECTS))
    parser.add_argument("--per-subject", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-correct", action="store_true")
    parser.add_argument("--model", type=str, default="qwen3-vl-flash")
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "pilot_wrong12.jsonl")
    parser.add_argument("--summary", type=Path, default=RESULT_DIR / "pilot_wrong12_summary.json")
    parser.add_argument("--scratchpad-dir", type=Path, default=RESULT_DIR / "scratchpads")
    parser.add_argument("--scratchpad-mode", type=str, default="quadrants", choices=["quadrants", "views"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subjects = {s.strip() for s in args.subjects.split(",") if s.strip()}

    source_rows = load_jsonl(args.source)
    selected = select_rows(
        source_rows,
        subjects,
        per_subject=args.per_subject,
        limit=args.limit,
        wrong_only=not args.include_correct,
    )
    if not selected:
        raise RuntimeError("No rows selected.")

    ds = load_from_disk(str(DATA_DIR))
    by_id = {str(row["id"]): row for row in ds}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.scratchpad_dir.mkdir(parents=True, exist_ok=True)

    client = QwenClient(model=args.model)
    results = []
    t0 = time.time()
    with open(args.output, "w", encoding="utf-8") as out_f:
        for idx, row in enumerate(selected, start=1):
            qid = str(row["question_id"])
            item = by_id[qid]
            image = item["decoded_image"].convert("RGB")
            work_dir = args.scratchpad_dir / qid
            work_dir.mkdir(parents=True, exist_ok=True)
            original_path = work_dir / "current.jpg"
            scratchpad_path = work_dir / "current_scratchpad.png"
            image.save(original_path, "JPEG")
            build_visual_scratchpad(
                str(original_path),
                output_path=str(scratchpad_path),
                mode=args.scratchpad_mode,
            )

            has_options = bool(row.get("options"))
            try:
                response = ask_with_scratchpad(client, row["question"], scratchpad_path, has_options)
            except Exception as e:
                response = f"[Error] {type(e).__name__}: {e}"

            pred = normalize_answer(response, has_options)
            gt = str(row["answer"]).strip().upper()
            skill_correct = answer_equal(pred, gt, has_options)
            baseline_correct = bool(row.get("correct"))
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
                "skill_prediction": pred,
                "skill_correct": skill_correct,
                "helped": helped,
                "hurt": hurt,
                "used_scratchpad": scratchpad_path.exists() and not response.startswith("[Error]"),
                "scratchpad_path": str(scratchpad_path) if scratchpad_path.exists() else "",
                "scratchpad_mode": args.scratchpad_mode,
                "response": response,
                "model": args.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            results.append(record)

            status = "HELP" if helped else ("HURT" if hurt else ("OK" if skill_correct else "MISS"))
            print(
                f"[{idx}/{len(selected)}] {status} id={qid} "
                f"baseline={row.get('prediction')} skill={pred} gt={gt} "
                f"[{row['subject']}]"
            )

    stats_by_subject = defaultdict(lambda: {"total": 0, "skill_correct": 0, "helped": 0, "hurt": 0})
    for rec in results:
        bucket = stats_by_subject[rec["subject"]]
        bucket["total"] += 1
        bucket["skill_correct"] += int(rec["skill_correct"])
        bucket["helped"] += int(rec["helped"])
        bucket["hurt"] += int(rec["hurt"])

    summary = {
        "model": args.model,
        "source": str(args.source),
        "subjects": sorted(subjects),
        "total": len(results),
        "baseline_correct": sum(int(r["baseline_correct"]) for r in results),
        "skill_correct": sum(int(r["skill_correct"]) for r in results),
        "helped": sum(int(r["helped"]) for r in results),
        "hurt": sum(int(r["hurt"]) for r in results),
        "used_scratchpad": sum(int(r["used_scratchpad"]) for r in results),
        "scratchpad_mode": args.scratchpad_mode,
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
