"""
Step20: Oracle Visual Intermediate Upper-Bound Test.

Core question: Does a CORRECT visual intermediate image help the VLM
answer better than text-only structured description?

Three groups:
  A: Original image only (baseline, already have)
  B: Original image + oracle text description
  C: Original image + oracle visual intermediate image

Each question runs 3 rounds. Stability metrics:
  stable help:  C correct in ≥2/3 rounds, baseline wrong
  strong help:  C correct in 3/3 rounds
  visual-specific: C correct but B wrong (at least 2/3 rounds)

Stop conditions:
  ≤1 question with stable help → STOP
  C ≤ B overall → STOP
  ≥4 questions with stable help and C > B → CONTINUE
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
BASELINE_FILE = ROOT / "results" / "mathvision_mini_full" / "full_pilot.jsonl"
RESULT_DIR = ROOT / "results" / "oracle_visual_intermediate_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.oracle_visual_templates import (
    ORACLE_GENERATORS,
    ORACLE_TEXTS,
    PILOT_QIDS,
)
from utils.qwen_client import QwenClient

# ── Verifier prompts ────────────────────────────────────────────────────

VERIFIER_A_SYSTEM = (
    "You MUST start your response with ANSWER: X (where X is your answer). "
    "Then give 1 sentence of reasoning. Example: ANSWER: E\\nCard 5 is on top."
)

VERIFIER_A_PROMPT = """\
Question: {question}
Options: {options}

Start with ANSWER: X, then briefly explain."""

VERIFIER_B_SYSTEM = (
    "You MUST start your response with ANSWER: X (where X is your answer). "
    "Then give 1 sentence of reasoning."
)

VERIFIER_B_PROMPT = """\
Question: {question}
Options: {options}

Structured description of the diagram:
{oracle_text}

Use the image and description. Start with ANSWER: X, then explain."""

VERIFIER_C_SYSTEM = (
    "You MUST start your response with ANSWER: X (where X is your answer). "
    "Then give 1 sentence of reasoning."
)

VERIFIER_C_PROMPT = """\
Question: {question}
Options: {options}

TOP image: structural diagram. BOTTOM image: original problem.
Use both images. Start with ANSWER: X, then explain."""


# ── Helpers ─────────────────────────────────────────────────────────────

def load_baseline(path: Path) -> dict[str, dict]:
    results = {}
    if not path.exists():
        return results
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            results[str(row["question_id"])] = row
    return results


def load_question(qid: str) -> dict | None:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row["id"]) == qid:
            return row
    return None


def save_image(row: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = row.get("decoded_image") or row.get("image")
    if img is None:
        raise ValueError(f"No image data for Q{row['id']}")
    if hasattr(img, "save"):
        img.save(str(path))
    elif isinstance(img, bytes):
        path.write_bytes(img)
    elif isinstance(img, str):
        img_path = DATA_DIR / img
        if img_path.exists():
            import shutil
            shutil.copy2(str(img_path), str(path))
        else:
            raise ValueError(f"Image file not found: {img_path}")
    else:
        raise ValueError(f"Unexpected image type: {type(img)}")
    return path


def encode_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def parse_answer(text: str) -> str | None:
    # First extract the content after "ANSWER:" up to newline/punctuation
    m = re.search(r"ANSWER:\s*(.+?)(?:\n|\.|$)", text, re.I)
    if not m:
        return None
    raw = m.group(1).strip()
    # Try single letter A-E
    letter = re.search(r"\b([A-Ea-e])\b", raw)
    if letter:
        return letter.group(1).upper()
    # Try number (int or float)
    num = re.search(r"(\d+(?:\.\d+)?)", raw)
    if num:
        return num.group(1)
    return None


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


def concat_images(top_path: Path, bottom_path: Path, output_path: Path) -> Path:
    from PIL import Image, ImageDraw
    top = Image.open(top_path)
    bottom = Image.open(bottom_path)
    w = max(top.width, bottom.width)
    if top.width != w:
        top = top.resize((w, int(top.height * w / top.width)))
    if bottom.width != w:
        bottom = bottom.resize((w, int(bottom.height * w / bottom.width)))
    gap = 6
    total_h = top.height + gap + bottom.height
    canvas = Image.new("RGB", (w, total_h), "white")
    canvas.paste(top, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, top.height + gap // 2), (w, top.height + gap // 2)],
              fill="red", width=3)
    canvas.paste(bottom, (0, top.height + gap))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_path))
    return output_path


# ── Main ────────────────────────────────────────────────────────────────

def run_pilot(qids: list[str], client: QwenClient, n_rounds: int = 3) -> None:
    baseline = load_baseline(BASELINE_FILE)
    # round_results[round][qid] = {a, b, c answers}
    all_rounds: list[dict[str, dict]] = []

    for rnd in range(1, n_rounds + 1):
        print(f"\n{'#'*60}")
        print(f"ROUND {rnd}/{n_rounds}")
        print(f"{'#'*60}")
        round_data: dict[str, dict] = {}

        for qid in qids:
            print(f"\n  Q{qid} (round {rnd})...")

            row = load_question(qid)
            if row is None:
                print(f"    NOT FOUND")
                continue

            question = row.get("question", "")
            options = row.get("options", [])
            answer = str(row.get("answer", ""))
            subject = row.get("subject", "")

            q_clean = re.sub(r"<image\d+>", "", question).strip()
            options_str = " ".join(
                f"{chr(65+i)}={o}" for i, o in enumerate(options)
            ) if options else "N/A"

            bl = baseline.get(qid, {})
            bl_pred = bl.get("prediction", "?")
            bl_correct = bl.get("correct", None)

            # Save original image (only once)
            q_dir = RESULT_DIR / qid
            original_path = q_dir / "original.jpg"
            if not original_path.exists():
                save_image(row, original_path)

            # Generate oracle visual (only once)
            oracle_img_path = q_dir / "oracle_visual.png"
            if not oracle_img_path.exists():
                ORACLE_GENERATORS[qid](str(oracle_img_path))

            # Save oracle text (only once)
            oracle_text_path = q_dir / "oracle_text.txt"
            if not oracle_text_path.exists():
                oracle_text_path.write_text(ORACLE_TEXTS[qid], encoding="utf-8")

            oracle_text = ORACLE_TEXTS[qid]
            oracle_b64 = encode_file(oracle_img_path)
            orig_b64 = encode_file(original_path)

            # ── A: baseline (only run round 1, reuse after) ──
            if rnd == 1:
                a_prompt = VERIFIER_A_PROMPT.format(
                    question=q_clean[:500], options=options_str[:300])
                a_messages = [
                    {"role": "system", "content": VERIFIER_A_SYSTEM},
                    {"role": "user", "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                        {"type": "text", "text": a_prompt},
                    ]},
                ]
                a_resp = client.chat(a_messages, temperature=0.0, max_tokens=256)
                a_text = a_resp.get("content", "").strip()
                a_answer = parse_answer(a_text)
                # Save A result for reuse
                q_dir.mkdir(parents=True, exist_ok=True)
                (q_dir / "a_result.json").write_text(json.dumps({
                    "answer": a_answer, "raw": a_text[:300],
                    "correct": answer_matches(a_answer, answer),
                }))

            # Load A result
            a_data = json.loads((q_dir / "a_result.json").read_text())
            a_answer = a_data["answer"]

            # ── B: original + oracle text ──
            b_prompt = VERIFIER_B_PROMPT.format(
                question=q_clean[:500], options=options_str[:300],
                oracle_text=oracle_text)
            b_messages = [
                {"role": "system", "content": VERIFIER_B_SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": b_prompt},
                ]},
            ]
            b_resp = client.chat(b_messages, temperature=0.0, max_tokens=256)
            b_text = b_resp.get("content", "").strip()
            b_answer = parse_answer(b_text)

            # ── C: original + oracle visual ──
            # Concatenate oracle (top) + original (bottom)
            combo_path = q_dir / f"combo_r{rnd}.png"
            concat_images(oracle_img_path, original_path, combo_path)
            combo_b64 = encode_file(combo_path)

            c_prompt = VERIFIER_C_PROMPT.format(
                question=q_clean[:500], options=options_str[:300])
            c_messages = [
                {"role": "system", "content": VERIFIER_C_SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{combo_b64}"}},
                    {"type": "text", "text": c_prompt},
                ]},
            ]
            c_resp = client.chat(c_messages, temperature=0.0, max_tokens=256)
            c_text = c_resp.get("content", "").strip()
            c_answer = parse_answer(c_text)

            round_data[qid] = {
                "a_pred": a_answer,
                "b_pred": b_answer,
                "c_pred": c_answer,
                "a_correct": answer_matches(a_answer, answer),
                "b_correct": answer_matches(b_answer, answer),
                "c_correct": answer_matches(c_answer, answer),
                "b_raw": b_text[:200],
                "c_raw": c_text[:200],
            }

            a_s = "Y" if round_data[qid]["a_correct"] else "N"
            b_s = "Y" if round_data[qid]["b_correct"] else "N"
            c_s = "Y" if round_data[qid]["c_correct"] else "N"
            print(f"    A={a_s} B={b_s} C={c_s}  "
                  f"(a={a_answer}, b={b_answer}, c={c_answer}, gt={answer})")

        all_rounds.append(round_data)

    # ── Aggregate across rounds ──
    print(f"\n{'='*60}")
    print(f"AGGREGATE ANALYSIS ({n_rounds} rounds)")
    print(f"{'='*60}")

    summary_per_q = {}
    for qid in qids:
        row = load_question(qid)
        if row is None:
            continue
        answer = str(row.get("answer", ""))

        a_corrects = [all_rounds[r][qid]["a_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]
        b_corrects = [all_rounds[r][qid]["b_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]
        c_corrects = [all_rounds[r][qid]["c_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]

        n_a = sum(a_corrects)
        n_b = sum(b_corrects)
        n_c = sum(c_corrects)

        bl = baseline.get(qid, {})
        bl_correct = bl.get("correct", False)

        # Stability metrics
        stable_c = n_c >= 2 and not bl_correct
        strong_c = n_c >= 3 and not bl_correct
        visual_specific = n_c >= 2 and n_b < 2 and not bl_correct
        stable_b = n_b >= 2 and not bl_correct

        summary_per_q[qid] = {
            "gt": answer,
            "baseline_correct": bl_correct,
            "a_correct_n": n_a,
            "b_correct_n": n_b,
            "c_correct_n": n_c,
            "stable_help_c": stable_c,
            "strong_help_c": strong_c,
            "visual_specific": visual_specific,
            "stable_help_b": stable_b,
            "a_preds": [all_rounds[r][qid]["a_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
            "b_preds": [all_rounds[r][qid]["b_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
            "c_preds": [all_rounds[r][qid]["c_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
        }

    # Print table
    print(f"\n{'QID':>6} {'GT':>5} {'A(n)':>5} {'B(n)':>5} {'C(n)':>5} "
          f"{'stableC':>8} {'strongC':>8} {'vis-spec':>9} {'stableB':>8}")
    print("-" * 70)

    n_stable_c = 0
    n_strong_c = 0
    n_visual_specific = 0
    n_stable_b = 0

    for qid in qids:
        if qid not in summary_per_q:
            continue
        s = summary_per_q[qid]
        print(f"Q{qid:>5} {s['gt']:>5} {s['a_correct_n']:>5} {s['b_correct_n']:>5} "
              f"{s['c_correct_n']:>5} "
              f"{'Y' if s['stable_help_c'] else 'N':>8} "
              f"{'Y' if s['strong_help_c'] else 'N':>8} "
              f"{'Y' if s['visual_specific'] else 'N':>9} "
              f"{'Y' if s['stable_help_b'] else 'N':>8}")
        if s["stable_help_c"]:
            n_stable_c += 1
        if s["strong_help_c"]:
            n_strong_c += 1
        if s["visual_specific"]:
            n_visual_specific += 1
        if s["stable_help_b"]:
            n_stable_b += 1

    print(f"\nTotals:")
    print(f"  stable C help (≥2/3 correct, baseline wrong): {n_stable_c}")
    print(f"  strong C help (3/3 correct, baseline wrong):   {n_strong_c}")
    print(f"  visual-specific (C ≥2, B <2):                  {n_visual_specific}")
    print(f"  stable B help (≥2/3 correct, baseline wrong):  {n_stable_b}")

    # Verdict
    if n_stable_c <= 1:
        verdict = "STOP: ≤1 stable rescue, MathVision-Mini doesn't support this direction"
    elif n_stable_b >= n_stable_c:
        verdict = "STOP: B ≥ C, visual intermediate has no independent value"
    elif n_stable_c >= 4:
        verdict = f"CONTINUE: {n_stable_c} stable rescues with C > B, visual intermediate has value"
    else:
        verdict = f"MARGINAL: {n_stable_c} stable rescues, needs more data"

    print(f"\nVerdict: {verdict}")

    # Save results
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds,
        "n_questions": len(qids),
        "n_stable_c": n_stable_c,
        "n_strong_c": n_strong_c,
        "n_visual_specific": n_visual_specific,
        "n_stable_b": n_stable_b,
        "verdict": verdict,
        "per_question": summary_per_q,
        "raw_rounds": [
            {qid: data for qid, data in rd.items()}
            for rd in all_rounds
        ],
    }
    out_path = RESULT_DIR / "step20_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("qids", nargs="*", default=PILOT_QIDS)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    client = QwenClient(model="qwen3-vl-flash")
    run_pilot(args.qids, client, n_rounds=args.rounds)
