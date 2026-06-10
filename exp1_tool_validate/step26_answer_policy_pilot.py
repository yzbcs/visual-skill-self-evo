"""
Step26: Answer-first / no-deliberation policy pilot.

This is a closing experiment, not a new domain skill.

Question:
  Do trajectory-derived behavioral policies improve MathVision-Mini answers?

Groups:
  A: original Step12-style step-by-step baseline
  B: answer-first, then at most one short justification sentence
  C: answer-only, no explanation

Default set:
  15 baseline-wrong + 5 baseline-correct questions from the Step12 subset.

Metrics:
  - correct / parse_none / average output length by group
  - B/C rescue and hurt relative to same-run A
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
RESULT_DIR = ROOT / "results" / "answer_policy_26"

sys.path.insert(0, str(PROJECT))
from utils.qwen_client import QwenClient


DEFAULT_QIDS = [
    # Baseline-wrong examples from Step12/full_pilot.jsonl.
    "23", "34", "35", "50", "52",
    "63", "66", "75", "90", "91",
    "92", "93", "99", "110", "118",
    # Baseline-correct controls from Step12/full_pilot.jsonl.
    "27", "45", "46", "53", "55",
]


SYSTEM_A_CHOICE = """You are a mathematical visual reasoning expert.

Please follow these steps:
1. Carefully inspect the image and extract all relevant information.
2. Convert the visual information into a mathematical problem.
3. Reason step by step.
4. Select the most reasonable option.

The last line must be:
Answer: X
(X is A/B/C/D/E)"""

SYSTEM_A_NUMERIC = """You are a mathematical visual reasoning expert.

Please follow these steps:
1. Carefully inspect the image and extract all relevant information.
2. Convert the visual information into a mathematical problem.
3. Reason step by step.
4. Give the final answer.

The last line must be:
Answer: <number>
Only output the number. Do not output anything else."""

SYSTEM_SHORT = (
    "You are a mathematical visual reasoning expert. Follow the user's output "
    "format exactly."
)


def pil_to_base64(img) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def is_mc(item: dict[str, Any]) -> bool:
    return bool(item.get("options"))


def answer_kind(item: dict[str, Any]) -> str:
    return "a single letter A/B/C/D/E" if is_mc(item) else "a number"


def options_text(item: dict[str, Any]) -> str:
    options = item.get("options") or []
    if not options:
        return ""
    return "\n".join(f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options))


def build_question(item: dict[str, Any]) -> str:
    q = re.sub(r"<image\d+>", "", item.get("question", "")).strip()
    opts = options_text(item)
    if opts:
        return f"{q}\n{opts}"
    return q


def build_prompt(item: dict[str, Any], group: str) -> tuple[str, str, int]:
    q = build_question(item)
    kind = answer_kind(item)

    if group == "A":
        if is_mc(item):
            prompt = f"{q}\n\nPlease think step by step and then give the final answer."
            return SYSTEM_A_CHOICE, prompt, 2048
        prompt = f"{q}\n\nPlease think step by step and then give the final numeric answer."
        return SYSTEM_A_NUMERIC, prompt, 2048

    if group == "B":
        prompt = (
            f"{q}\n\n"
            "Answer first. Your first line must be exactly:\n"
            f"ANSWER: <{kind}>\n"
            "After that, write at most one short sentence of justification."
        )
        return SYSTEM_SHORT, prompt, 128

    if group == "C":
        prompt = (
            f"{q}\n\n"
            "Return exactly one line and nothing else:\n"
            f"ANSWER: <{kind}>"
        )
        return SYSTEM_SHORT, prompt, 64

    raise ValueError(f"Unknown group: {group}")


def parse_answer(text: str, mc: bool) -> str | None:
    matches = re.findall(r"ANSWER\s*[:：]\s*([A-Ea-e]|-?\d+(?:\.\d+)?)\b", text, re.I)
    if matches:
        return normalize(matches[-1], mc)

    stripped = text.strip()
    if mc and re.fullmatch(r"[A-Ea-e]", stripped):
        return stripped.upper()
    if not mc and re.fullmatch(r"-?\d+(?:\.\d+)?", stripped):
        return stripped
    return None


def normalize(value: str, mc: bool) -> str | None:
    value = value.strip().strip(".")
    if mc:
        return value.upper() if re.fullmatch(r"[A-Ea-e]", value) else None
    m = re.search(r"-?\d+(?:\.\d+)?", value)
    return m.group(0) if m else None


def answer_matches(pred: str | None, gt: str) -> bool:
    if pred is None:
        return False
    pred = pred.strip().upper()
    gt = gt.strip().upper()
    if pred == gt:
        return True
    try:
        return abs(float(pred) - float(gt)) < 0.01
    except (ValueError, TypeError):
        return False


def load_rows(qids: list[str]) -> dict[str, dict[str, Any]]:
    ds = load_from_disk(str(DATA_DIR))
    wanted = {str(qid) for qid in qids}
    rows = {}
    for row in ds:
        qid = str(row.get("id", ""))
        if qid in wanted:
            rows[qid] = row
    missing = [qid for qid in qids if qid not in rows]
    if missing:
        raise KeyError(f"Missing qids: {missing}")
    return rows


def run_call(client: QwenClient, row: dict[str, Any], group: str) -> dict[str, Any]:
    system, prompt, max_tokens = build_prompt(row, group)
    img_b64 = pil_to_base64(row["decoded_image"])
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ],
        },
    ]
    try:
        resp = client.chat(messages, temperature=0.0, max_tokens=max_tokens)
        reasoning = resp.get("reasoning_content", "") or ""
        content = resp.get("content", "") or ""
        text = (str(reasoning) + "\n" + str(content)).strip()
        error = None
    except Exception as exc:
        reasoning = ""
        content = ""
        text = f"[Error] {type(exc).__name__}: {exc}"
        error = text

    mc = is_mc(row)
    pred = parse_answer(text, mc)
    gt = str(row.get("answer", "")).strip().upper()
    return {
        "pred": pred,
        "gt": gt,
        "correct": answer_matches(pred, gt),
        "parse_none": pred is None,
        "starts_answer": bool(re.match(r"\s*ANSWER\s*[:：]", text, re.I)),
        "content_len": len(str(content)),
        "reasoning_len": len(str(reasoning)),
        "text_len": len(text),
        "raw": text,
        "error": error,
    }


def run_pilot(qids: list[str], model: str, workers: int) -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows(qids)
    client = QwenClient(model=model)

    tasks = []
    for qid in qids:
        for group in ("A", "B", "C"):
            tasks.append((qid, group))

    records: dict[str, dict[str, Any]] = {}
    started = time.time()
    print(f"Step26: {len(qids)} questions × 3 groups = {len(tasks)} calls")

    def work(qid: str, group: str) -> tuple[str, str, dict[str, Any]]:
        return qid, group, run_call(client, rows[qid], group)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(work, qid, group): (qid, group) for qid, group in tasks}
        for fut in as_completed(futures):
            qid, group = futures[fut]
            try:
                out_qid, out_group, result = fut.result()
            except Exception as exc:
                out_qid, out_group = qid, group
                result = {
                    "pred": None,
                    "gt": str(rows[qid].get("answer", "")).strip().upper(),
                    "correct": False,
                    "parse_none": True,
                    "starts_answer": False,
                    "content_len": 0,
                    "reasoning_len": 0,
                    "text_len": 0,
                    "raw": f"[Error] {type(exc).__name__}: {exc}",
                    "error": str(exc),
                }
            records[f"{out_qid}_{out_group}"] = result
            status = "Y" if result["correct"] else ("?" if result["parse_none"] else "N")
            print(
                f"Q{out_qid:>4} {out_group}: {status} "
                f"pred={result['pred']} gt={result['gt']} len={result['text_len']}"
            )

    per_question = {}
    totals = {
        group: {
            "correct": 0,
            "parse_none": 0,
            "starts_answer": 0,
            "total_text_len": 0,
            "errors": 0,
        }
        for group in ("A", "B", "C")
    }
    deltas = {
        "B_rescue": 0,
        "B_hurt": 0,
        "C_rescue": 0,
        "C_hurt": 0,
    }

    for qid in qids:
        row = rows[qid]
        qrec = {
            "qid": qid,
            "subject": row.get("subject"),
            "level": row.get("level"),
            "answer": str(row.get("answer", "")).strip().upper(),
            "has_options": is_mc(row),
            "groups": {},
        }
        a_ok = records[f"{qid}_A"]["correct"]
        for group in ("A", "B", "C"):
            rec = records[f"{qid}_{group}"]
            qrec["groups"][group] = {
                "pred": rec["pred"],
                "correct": rec["correct"],
                "parse_none": rec["parse_none"],
                "starts_answer": rec["starts_answer"],
                "text_len": rec["text_len"],
                "raw": rec["raw"],
                "error": rec["error"],
            }
            totals[group]["correct"] += int(rec["correct"])
            totals[group]["parse_none"] += int(rec["parse_none"])
            totals[group]["starts_answer"] += int(rec["starts_answer"])
            totals[group]["total_text_len"] += rec["text_len"]
            totals[group]["errors"] += int(bool(rec["error"]))

        for group in ("B", "C"):
            ok = records[f"{qid}_{group}"]["correct"]
            if ok and not a_ok:
                deltas[f"{group}_rescue"] += 1
            if a_ok and not ok:
                deltas[f"{group}_hurt"] += 1
        per_question[qid] = qrec

    summary = {
        "model": model,
        "qids": qids,
        "n_questions": len(qids),
        "groups": {},
        "deltas_vs_A": deltas,
        "per_question": per_question,
        "runtime_seconds": round(time.time() - started, 2),
    }
    for group, t in totals.items():
        n = len(qids)
        summary["groups"][group] = {
            "correct": t["correct"],
            "accuracy": t["correct"] / n if n else 0,
            "parse_none": t["parse_none"],
            "starts_answer": t["starts_answer"],
            "avg_text_len": round(t["total_text_len"] / n, 1) if n else 0,
            "errors": t["errors"],
        }

    verdict = "STOP"
    best_delta = max(
        deltas["B_rescue"] - deltas["B_hurt"],
        deltas["C_rescue"] - deltas["C_hurt"],
    )
    if best_delta > 0:
        verdict = "POSITIVE: answer policy improves same-run net accuracy"
    elif best_delta == 0:
        verdict = "NEUTRAL: answer policy changes format but not net accuracy"
    else:
        verdict = "NEGATIVE: answer policy hurts same-run net accuracy"
    summary["verdict"] = verdict

    out_path = RESULT_DIR / "step26_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    jsonl_path = RESULT_DIR / "step26_records.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for qid in qids:
            f.write(json.dumps(per_question[qid], ensure_ascii=False) + "\n")

    print("\nAggregate")
    for group in ("A", "B", "C"):
        g = summary["groups"][group]
        print(
            f"  {group}: correct={g['correct']}/{len(qids)} "
            f"parse_none={g['parse_none']} starts_answer={g['starts_answer']} "
            f"avg_len={g['avg_text_len']}"
        )
    print(f"  B rescue/hurt: {deltas['B_rescue']}/{deltas['B_hurt']}")
    print(f"  C rescue/hurt: {deltas['C_rescue']}/{deltas['C_hurt']}")
    print(f"Verdict: {verdict}")
    print(f"Saved: {out_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qids", nargs="*", default=DEFAULT_QIDS)
    parser.add_argument("--model", default="qwen3-vl-flash")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pilot(args.qids, model=args.model, workers=args.workers)
