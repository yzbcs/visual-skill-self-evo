"""
Step23c: Qwen image-answer format compliance probe.

This is not a skill experiment. It only asks whether the current
qwen3-vl-flash + image call can reliably produce a parseable final answer.

The probe compares:
  - system-message formatting vs user-message formatting
  - default generation vs enable_thinking=False
  - plain ANSWER: X format vs JSON mode
  - text-only forced answer vs image-attached forced answer vs real questions
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
RESULT_DIR = ROOT / "results" / "qwen_format_probe_23c"

sys.path.insert(0, str(PROJECT))

from utils.qwen_client import QwenClient


PROBE_QIDS = ["90", "92"]


VARIANTS: list[dict[str, Any]] = [
    {
        "id": "system_default_answer64",
        "system": (
            "You MUST answer with exactly one line: ANSWER: X. "
            "Do not explain."
        ),
        "prompt_style": "answer",
        "extra_payload": {},
        "max_tokens": 64,
    },
    {
        "id": "user_default_answer64",
        "system": "",
        "prompt_style": "answer",
        "extra_payload": {},
        "max_tokens": 64,
    },
    {
        "id": "user_no_thinking_answer64",
        "system": "",
        "prompt_style": "answer",
        "extra_payload": {"enable_thinking": False},
        "max_tokens": 64,
    },
    {
        "id": "user_no_thinking_json128",
        "system": "",
        "prompt_style": "json",
        "extra_payload": {
            "enable_thinking": False,
            "response_format": {"type": "json_object"},
        },
        "max_tokens": 128,
    },
]


def load_question(qid: str) -> dict[str, Any]:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row.get("id", "")) == qid:
            return row
    raise KeyError(f"Q{qid} not found")


def save_image(row: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = row.get("decoded_image") or row.get("image")
    if img is None:
        raise ValueError(f"No image data for Q{row.get('id')}")
    if hasattr(img, "save"):
        img.save(path)
    elif isinstance(img, bytes):
        path.write_bytes(img)
    elif isinstance(img, str):
        from shutil import copy2

        src = DATA_DIR / img
        if not src.exists():
            raise ValueError(f"Image not found: {src}")
        copy2(src, path)
    else:
        raise ValueError(f"Unexpected image type: {type(img)}")
    return path


def answer_type(gt: str) -> str:
    return "letter A-E" if gt.strip().upper() in {"A", "B", "C", "D", "E"} else "number"


def options_text(row: dict[str, Any]) -> str:
    options = row.get("options", [])
    if not options:
        return "N/A"
    return " ".join(f"{chr(65 + i)}={o}" for i, o in enumerate(options))


def question_text(row: dict[str, Any]) -> str:
    return re.sub(r"<image\d+>", "", row.get("question", "")).strip()


def make_probe_cases() -> list[dict[str, Any]]:
    rows = {qid: load_question(qid) for qid in PROBE_QIDS}
    for qid, row in rows.items():
        save_image(row, RESULT_DIR / qid / "original.jpg")

    q90 = rows["90"]
    q92 = rows["92"]
    return [
        {
            "id": "text_only_forced",
            "qid": None,
            "image": None,
            "expected": "B",
            "answer_kind": "letter A-E",
            "base_text": "This is a format test. The correct test answer is B.",
        },
        {
            "id": "image_forced_q90",
            "qid": "90",
            "image": RESULT_DIR / "90" / "original.jpg",
            "expected": "B",
            "answer_kind": "letter A-E",
            "base_text": (
                "This is a format test. Ignore the image content. "
                "The correct test answer is B."
            ),
        },
        {
            "id": "real_q90_mc",
            "qid": "90",
            "image": RESULT_DIR / "90" / "original.jpg",
            "expected": str(q90.get("answer", "")),
            "answer_kind": answer_type(str(q90.get("answer", ""))),
            "base_text": (
                f"Question: {question_text(q90)}\n"
                f"Options: {options_text(q90)}"
            ),
        },
        {
            "id": "real_q92_numeric",
            "qid": "92",
            "image": RESULT_DIR / "92" / "original.jpg",
            "expected": str(q92.get("answer", "")),
            "answer_kind": answer_type(str(q92.get("answer", ""))),
            "base_text": (
                f"Question: {question_text(q92)}\n"
                f"Options: {options_text(q92)}"
            ),
        },
    ]


def make_prompt(case: dict[str, Any], variant: dict[str, Any]) -> str:
    if variant["prompt_style"] == "json":
        return (
            f"{case['base_text']}\n\n"
            "Return only valid JSON, with no markdown and no explanation.\n"
            f'The JSON schema is: {{"answer": "<{case["answer_kind"]}>"}}'
        )
    return (
        f"{case['base_text']}\n\n"
        "Return exactly one line and nothing else:\n"
        f"ANSWER: <{case['answer_kind']}>"
    )


def build_messages(case: dict[str, Any], variant: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if variant["system"]:
        messages.append({"role": "system", "content": variant["system"]})

    content: list[dict[str, Any]] = []
    prompt = make_prompt(case, variant)
    # Put instructions before the image. Qwen docs recommend carrying output
    # constraints in the user message for general visual conversations.
    content.append({"type": "text", "text": prompt})
    if case["image"] is not None:
        import base64

        img_b64 = base64.b64encode(Path(case["image"]).read_bytes()).decode("utf-8")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            }
        )
    messages.append({"role": "user", "content": content})
    return messages


def normalize(value: str | None) -> str | None:
    if value is None:
        return None
    value = str(value).strip().strip(".").strip()
    if re.fullmatch(r"[A-Ea-e]", value):
        return value.upper()
    m = re.search(r"-?\d+(?:\.\d+)?", value)
    if m:
        return m.group(0)
    return value


def parse_answer(text: str) -> str | None:
    m = re.search(r"ANSWER:\s*([A-Ea-e]|-?\d+(?:\.\d+)?)\b", text)
    if m:
        return normalize(m.group(1))

    stripped = text.strip()
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict) and "answer" in obj:
        return normalize(obj["answer"])

    # Keep this fallback deliberately narrow: exact one-token response only.
    if re.fullmatch(r"[A-Ea-e]|-?\d+(?:\.\d+)?", stripped):
        return normalize(stripped)
    return None


def extract_text(message: dict[str, Any]) -> tuple[str, str]:
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(item) for item in content)
    return str(reasoning), str(content)


def run_probe(rounds: int, model: str) -> dict[str, Any]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    client = QwenClient(model=model)
    cases = make_probe_cases()
    records: list[dict[str, Any]] = []

    for rnd in range(1, rounds + 1):
        print(f"\nROUND {rnd}/{rounds}")
        for case in cases:
            for variant in VARIANTS:
                messages = build_messages(case, variant)
                full = client.chat(
                    messages,
                    temperature=0.0,
                    max_tokens=variant["max_tokens"],
                    extra_payload=variant["extra_payload"],
                    return_full_response=True,
                )
                choice = full.get("choices", [{}])[0]
                message = choice.get("message", {})
                reasoning, content = extract_text(message)
                joined = (reasoning + "\n" + content).strip()
                parsed = parse_answer(joined)
                expected = normalize(case["expected"])
                ok = parsed == expected
                has_reasoning = bool(reasoning.strip())
                finish_reason = choice.get("finish_reason")

                record = {
                    "round": rnd,
                    "case": case["id"],
                    "qid": case["qid"],
                    "variant": variant["id"],
                    "expected": expected,
                    "parsed": parsed,
                    "format_ok": parsed is not None,
                    "correct": ok,
                    "finish_reason": finish_reason,
                    "has_reasoning_content": has_reasoning,
                    "content_len": len(content),
                    "reasoning_len": len(reasoning),
                    "raw_content": content,
                    "raw_reasoning": reasoning,
                    "usage": full.get("usage", {}),
                }
                records.append(record)
                status = "OK" if ok else ("PARSE" if parsed else "NONE")
                print(
                    f"  {case['id']:<18} {variant['id']:<28} "
                    f"parsed={parsed!s:<5} exp={expected!s:<5} "
                    f"{status:<5} finish={finish_reason}"
                )

    summary: dict[str, Any] = {
        "model": model,
        "rounds": rounds,
        "n_calls": len(records),
        "format_ok": sum(r["format_ok"] for r in records),
        "correct": sum(r["correct"] for r in records),
        "by_variant": {},
        "by_case": {},
        "records": records,
    }
    for key in ("variant", "case"):
        target = summary[f"by_{key}"]
        for name in sorted({r[key] for r in records}):
            rows = [r for r in records if r[key] == name]
            target[name] = {
                "n": len(rows),
                "format_ok": sum(r["format_ok"] for r in rows),
                "correct": sum(r["correct"] for r in rows),
                "has_reasoning_content": sum(r["has_reasoning_content"] for r in rows),
                "finish_reasons": sorted({str(r["finish_reason"]) for r in rows}),
            }

    out_path = RESULT_DIR / "step23c_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--model", default="qwen3-vl-flash")
    args = parser.parse_args()
    run_probe(rounds=args.rounds, model=args.model)
