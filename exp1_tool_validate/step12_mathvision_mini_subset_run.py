"""
Step12: MathVision-Mini subset runner for the benchmark pivot.

Goal:
  - Move away from VStarBench positional grounding.
  - Focus on MathVision-Mini subjects that are more compatible with
    executable visual skills: graph theory, topology, combinatorics,
    combinatorial geometry, and geometry-heavy diagram tasks.

This script reuses the existing qwen3-vl-flash baseline prompt from
run_mathvision_mini.py, but restricts evaluation to a subject subset.
It writes a JSONL of results plus a short summary and wrong-id list.
"""

from __future__ import annotations

import base64
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.qwen_client import QwenClient


ROOT = Path(__file__).parent
DATA_DIR = ROOT.parent / "data" / "benchmarks" / "mathvision-mini"
WRONG_FILE = ROOT.parent / "data" / "wrong_answers" / "mathvision_mini.jsonl"
RESULT_DIR = ROOT / "results" / "mathvision_mini_subset"

DEFAULT_SUBJECTS = [
    "graph theory",
    "topology",
    "combinatorics",
    "combinatorial geometry",
    "descriptive geometry",
    "transformation geometry",
]

SYSTEM_PROMPT_CHOICE = """You are a mathematical visual reasoning expert.

Please follow these steps:
1. Carefully inspect the image and extract all relevant information.
2. Convert the visual information into a mathematical problem.
3. Reason step by step.
4. Select the most reasonable option.

The last line must be:
Answer: X
(X is A/B/C/D/E)"""

SYSTEM_PROMPT_NUMERIC = """You are a mathematical visual reasoning expert.

Please follow these steps:
1. Carefully inspect the image and extract all relevant information.
2. Convert the visual information into a mathematical problem.
3. Reason step by step.
4. Give the final answer.

The last line must be:
Answer: <number>
Only output the number. Do not output anything else."""


def pil_to_base64(img) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def normalize_answer(text: str, has_options: bool) -> str:
    text = text.strip()
    if has_options:
        text_upper = text.upper()
        m = re.search(r"ANSWER\s*[:：]\s*([A-E])\b", text_upper)
        if m:
            return m.group(1)
        matches = re.findall(r"\b([A-E])\b", text_upper)
        return matches[-1] if matches else "?"
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else "?"


def build_question(item: dict[str, Any]) -> tuple[str, str]:
    q = item["question"]
    options = item["options"]
    if options:
        opts = "\n".join(f"({chr(65+i)}) {opt}" for i, opt in enumerate(options))
        q = f"{q}\n{opts}\n\nPlease think step by step and then give the final answer."
        return SYSTEM_PROMPT_CHOICE, q
    q = q + "\n\nPlease think step by step and then give the final numeric answer."
    return SYSTEM_PROMPT_NUMERIC, q


def load_wrong_ids() -> set[str]:
    wrong_ids = set()
    with open(WRONG_FILE, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            wrong_ids.add(str(rec["question_id"]))
    return wrong_ids


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=str, default=",".join(DEFAULT_SUBJECTS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--model", type=str, default="qwen3-vl-flash")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-done", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "subset_run.jsonl")
    parser.add_argument("--wrong-ids", type=Path, default=RESULT_DIR / "wrong_ids.txt")
    parser.add_argument("--summary", type=Path, default=RESULT_DIR / "summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subjects = {s.strip() for s in args.subjects.split(",") if s.strip()}

    ds = load_from_disk(str(DATA_DIR))
    rows = [r for r in ds if r["subject"] in subjects]
    rows.sort(key=lambda r: int(r["id"]))

    if args.start:
        rows = rows[args.start :]
    if args.limit:
        rows = rows[: args.limit]

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    records: list[dict[str, Any]] = []
    if args.skip_done and args.output.exists():
        with open(args.output, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                done_ids.add(rec["question_id"])
                records.append(rec)

    client = QwenClient(model=args.model)
    wrong_ids = load_wrong_ids()
    pending_rows = [(idx, item) for idx, item in enumerate(rows, start=1) if str(item["id"]) not in done_ids]
    skipped_done = len(rows) - len(pending_rows)

    print(f"Selected {len(rows)} rows, pending {len(pending_rows)}, skipped_done {skipped_done}, workers={args.workers}")

    def process_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        qid = str(item["id"])
        image = item["decoded_image"]
        img_b64 = pil_to_base64(image)
        system, question = build_question(item)
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": question},
                ],
            },
        ]

        try:
            resp = client.chat(messages, temperature=0.0)
            content = resp.get("content", "").strip()
        except Exception as e:
            content = f"[Error] {type(e).__name__}: {e}"

        has_options = bool(item["options"])
        pred = normalize_answer(content, has_options)
        gt = str(item["answer"]).strip().upper()
        correct = pred == gt

        return {
            "benchmark": "mathvision-mini",
            "question_id": qid,
            "subject": item["subject"],
            "level": item["level"],
            "question": question,
            "options": item["options"],
            "answer": gt,
            "prediction": pred,
            "correct": correct,
            "model": args.model,
            "response": content,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    with open(args.output, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(process_one, idx, item): (idx, item)
                for idx, item in pending_rows
            }
            for fut in as_completed(futures):
                idx, item = futures[fut]
                qid = str(item["id"])
                try:
                    record = fut.result()
                except Exception as e:
                    record = {
                        "benchmark": "mathvision-mini",
                        "question_id": qid,
                        "subject": item["subject"],
                        "level": item["level"],
                        "question": build_question(item)[1],
                        "options": item["options"],
                        "answer": str(item["answer"]).strip().upper(),
                        "prediction": "?",
                        "correct": False,
                        "model": args.model,
                        "response": f"[Error] {type(e).__name__}: {e}",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }

                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                records.append(record)

                if record["correct"]:
                    print(f"[{idx}/{len(rows)}] ✅ id={qid} [{item['subject']}]")
                else:
                    print(f"[{idx}/{len(rows)}] ❌ id={qid} pred={record['prediction']} gt={record['answer']} [{item['subject']}]")

    def parse_ts(value: str) -> datetime | None:
        try:
            return datetime.fromisoformat(value)
        except Exception:
            return None

    stats_by_subject = defaultdict(lambda: {"total": 0, "correct": 0, "wrong": 0})
    total = len(records)
    correct_cnt = 0
    actual_wrong_ids: list[str] = []
    timestamps = []
    for rec in records:
        stats_by_subject[rec["subject"]]["total"] += 1
        if rec.get("correct"):
            correct_cnt += 1
            stats_by_subject[rec["subject"]]["correct"] += 1
        else:
            actual_wrong_ids.append(str(rec["question_id"]))
            stats_by_subject[rec["subject"]]["wrong"] += 1
        ts = parse_ts(str(rec.get("timestamp", "")))
        if ts is not None:
            timestamps.append(ts)

    wall_time = 0.0
    if timestamps:
        wall_time = (max(timestamps) - min(timestamps)).total_seconds()

    summary = {
        "model": args.model,
        "subjects": sorted(subjects),
        "workers": max(1, args.workers),
        "planned_total": len(rows),
        "skipped_done": skipped_done,
        "processed_total": total,
        "total": total,
        "correct": correct_cnt,
        "accuracy": (correct_cnt / total * 100) if total else 0.0,
        "runtime_seconds": round(wall_time, 1),
        "actual_wrong_ids": sorted(actual_wrong_ids, key=lambda x: int(x)),
        "wrong_ids_from_global_mathvision_mini": sorted([str(r["id"]) for r in rows if str(r["id"]) in wrong_ids], key=lambda x: int(x)),
        "stats_by_subject": {k: dict(v) for k, v in stats_by_subject.items()},
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(args.wrong_ids, "w", encoding="utf-8") as f:
        for qid in actual_wrong_ids:
            f.write(f"{qid}\n")

    print("\nSummary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved to {args.output}")
    print(f"Summary: {args.summary}")
    print(f"Wrong ids: {args.wrong_ids}")


if __name__ == "__main__":
    main()
