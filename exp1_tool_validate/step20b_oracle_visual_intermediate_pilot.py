"""
Step20b: Oracle Visual Intermediate — Corrected Pilot.

Fixes from Step20:
  1. A/B/C ALL run 3 rounds (no reuse of A)
  2. stable help compared against same-round A, not historical baseline
  3. Fixed parser: handles "ANSWER: Stick 3", "ANSWER: Piece B", etc.
  4. Oracle templates cleaned: removed answer-leaking content
  5. Metrics: C over A, C over B, B over A, C hurt A

Stability metrics (per question, across n rounds):
  c_over_a: rounds where C correct AND A wrong (same round)
  c_over_b: rounds where C correct AND B wrong (same round)
  b_over_a: rounds where B correct AND A wrong (same round)
  c_hurt_a: rounds where C wrong AND A correct (same round)

  stable_c_rescue: c_over_a ≥ 2 (C reliably fixes A's errors)
  stable_c_advantage: c_over_a ≥ 2 AND c_over_b ≥ 2 (visual-specific)
  stable_b_rescue: b_over_a ≥ 2 (text reliably fixes A's errors)
  stable_c_hurt: c_hurt_a ≥ 2 (C reliably breaks A's correct answers)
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
RESULT_DIR = ROOT / "results" / "oracle_visual_intermediate_pilot_20b"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.oracle_visual_templates import (
    ORACLE_GENERATORS,
    ORACLE_TEXTS,
    PILOT_QIDS,
)
from utils.qwen_client import QwenClient

# ── Verifier prompts ────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You MUST start your response with ANSWER: X (where X is your answer). "
    "Then give 1 sentence of reasoning. Example: ANSWER: E\nCard 5 is on top."
)

PROMPT_A = """\
Question: {question}
Options: {options}

Start with ANSWER: X, then briefly explain."""

PROMPT_B = """\
Question: {question}
Options: {options}

Structured description of the diagram:
{oracle_text}

Use the image and description. Start with ANSWER: X, then explain."""

PROMPT_C = """\
Question: {question}
Options: {options}

TOP image: structural diagram. BOTTOM image: original problem.
Use both images. Start with ANSWER: X, then explain."""


# ── Helpers ─────────────────────────────────────────────────────────────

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
    m = re.search(r"ANSWER:\s*(.+?)(?:\n|\.|$)", text, re.I)
    if not m:
        return None
    raw = m.group(1).strip()
    letter = re.search(r"\b([A-Ea-e])\b", raw)
    if letter:
        return letter.group(1).upper()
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

            q_clean = re.sub(r"<image\d+>", "", question).strip()
            options_str = " ".join(
                f"{chr(65+i)}={o}" for i, o in enumerate(options)
            ) if options else "N/A"

            q_dir = RESULT_DIR / qid
            original_path = q_dir / "original.jpg"
            if not original_path.exists():
                save_image(row, original_path)

            oracle_img_path = q_dir / "oracle_visual.png"
            if not oracle_img_path.exists():
                ORACLE_GENERATORS[qid](str(oracle_img_path))

            oracle_text_path = q_dir / "oracle_text.txt"
            if not oracle_text_path.exists():
                oracle_text_path.write_text(ORACLE_TEXTS[qid], encoding="utf-8")

            oracle_text = ORACLE_TEXTS[qid]
            orig_b64 = encode_file(original_path)

            # ── A: original only ──
            a_prompt = PROMPT_A.format(
                question=q_clean[:500], options=options_str[:300])
            a_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": a_prompt},
                ]},
            ]
            a_resp = client.chat(a_messages, temperature=0.0, max_tokens=256)
            a_text = a_resp.get("content", "").strip()
            a_answer = parse_answer(a_text)

            # ── B: original + oracle text ──
            b_prompt = PROMPT_B.format(
                question=q_clean[:500], options=options_str[:300],
                oracle_text=oracle_text)
            b_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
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
            combo_path = q_dir / f"combo_r{rnd}.png"
            concat_images(oracle_img_path, original_path, combo_path)
            combo_b64 = encode_file(combo_path)

            c_prompt = PROMPT_C.format(
                question=q_clean[:500], options=options_str[:300])
            c_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{combo_b64}"}},
                    {"type": "text", "text": c_prompt},
                ]},
            ]
            c_resp = client.chat(c_messages, temperature=0.0, max_tokens=256)
            c_text = c_resp.get("content", "").strip()
            c_answer = parse_answer(c_text)

            a_ok = answer_matches(a_answer, answer)
            b_ok = answer_matches(b_answer, answer)
            c_ok = answer_matches(c_answer, answer)

            round_data[qid] = {
                "a_pred": a_answer, "b_pred": b_answer, "c_pred": c_answer,
                "a_correct": a_ok, "b_correct": b_ok, "c_correct": c_ok,
                "c_over_a": c_ok and not a_ok,
                "c_over_b": c_ok and not b_ok,
                "b_over_a": b_ok and not a_ok,
                "c_hurt_a": a_ok and not c_ok,
                "a_raw": a_text[:150],
                "b_raw": b_text[:150],
                "c_raw": c_text[:150],
            }

            a_s = "Y" if a_ok else "N"
            b_s = "Y" if b_ok else "N"
            c_s = "Y" if c_ok else "N"
            flags = []
            if c_ok and not a_ok: flags.append("C>A")
            if c_ok and not b_ok: flags.append("C>B")
            if b_ok and not a_ok: flags.append("B>A")
            if a_ok and not c_ok: flags.append("C-HURT")
            print(f"    A={a_s} B={b_s} C={c_s}  "
                  f"(a={a_answer}, b={b_answer}, c={c_answer}, gt={answer})"
                  f"{'  '+','.join(flags) if flags else ''}")

        all_rounds.append(round_data)

    # ── Aggregate ──
    print(f"\n{'='*60}")
    print(f"AGGREGATE ANALYSIS ({n_rounds} rounds)")
    print(f"{'='*60}")

    summary_per_q = {}
    for qid in qids:
        row = load_question(qid)
        if row is None:
            continue
        answer = str(row.get("answer", ""))

        c_over_a_n = sum(all_rounds[r][qid]["c_over_a"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        c_over_b_n = sum(all_rounds[r][qid]["c_over_b"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        b_over_a_n = sum(all_rounds[r][qid]["b_over_a"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        c_hurt_a_n = sum(all_rounds[r][qid]["c_hurt_a"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        a_corrects = [all_rounds[r][qid]["a_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]
        b_corrects = [all_rounds[r][qid]["b_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]
        c_corrects = [all_rounds[r][qid]["c_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]

        summary_per_q[qid] = {
            "gt": answer,
            "a_correct_n": sum(a_corrects),
            "b_correct_n": sum(b_corrects),
            "c_correct_n": sum(c_corrects),
            "c_over_a_n": c_over_a_n,
            "c_over_b_n": c_over_b_n,
            "b_over_a_n": b_over_a_n,
            "c_hurt_a_n": c_hurt_a_n,
            "stable_c_rescue": c_over_a_n >= 2,
            "stable_c_advantage": c_over_a_n >= 2 and c_over_b_n >= 2,
            "stable_b_rescue": b_over_a_n >= 2,
            "stable_c_hurt": c_hurt_a_n >= 2,
            "a_preds": [all_rounds[r][qid]["a_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
            "b_preds": [all_rounds[r][qid]["b_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
            "c_preds": [all_rounds[r][qid]["c_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
        }

    # Print table
    print(f"\n{'QID':>6} {'GT':>4} {'A':>3} {'B':>3} {'C':>3} "
          f"{'C>A':>4} {'C>B':>4} {'B>A':>4} {'HURT':>4} "
          f"{'rescue':>7} {'c-adv':>6} {'b-res':>6} {'c-hurt':>7}")
    print("-" * 80)

    totals = {"c_rescue": 0, "c_advantage": 0, "b_rescue": 0, "c_hurt": 0,
              "c_over_a": 0, "c_over_b": 0, "b_over_a": 0, "c_hurt_a": 0}

    for qid in qids:
        if qid not in summary_per_q:
            continue
        s = summary_per_q[qid]
        print(f"Q{qid:>5} {s['gt']:>4} {s['a_correct_n']:>3} {s['b_correct_n']:>3} "
              f"{s['c_correct_n']:>3} "
              f"{s['c_over_a_n']:>4} {s['c_over_b_n']:>4} {s['b_over_a_n']:>4} "
              f"{s['c_hurt_a_n']:>4} "
              f"{'Y' if s['stable_c_rescue'] else '':>7} "
              f"{'Y' if s['stable_c_advantage'] else '':>6} "
              f"{'Y' if s['stable_b_rescue'] else '':>6} "
              f"{'Y' if s['stable_c_hurt'] else '':>7}")
        if s["stable_c_rescue"]: totals["c_rescue"] += 1
        if s["stable_c_advantage"]: totals["c_advantage"] += 1
        if s["stable_b_rescue"]: totals["b_rescue"] += 1
        if s["stable_c_hurt"]: totals["c_hurt"] += 1
        totals["c_over_a"] += s["c_over_a_n"]
        totals["c_over_b"] += s["c_over_b_n"]
        totals["b_over_a"] += s["b_over_a_n"]
        totals["c_hurt_a"] += s["c_hurt_a_n"]

    print(f"\nTotals (across all questions × {n_rounds} rounds):")
    print(f"  C-over-A round-instances: {totals['c_over_a']}")
    print(f"  C-over-B round-instances: {totals['c_over_b']}")
    print(f"  B-over-A round-instances: {totals['b_over_a']}")
    print(f"  C-hurt-A round-instances: {totals['c_hurt_a']}")
    print(f"\nStable metrics (≥2/{n_rounds} rounds):")
    print(f"  C rescue over A (stable):      {totals['c_rescue']}")
    print(f"  C advantage over B (stable):    {totals['c_advantage']}")
    print(f"  B rescue over A (stable):       {totals['b_rescue']}")
    print(f"  C hurts A (stable):             {totals['c_hurt']}")

    # Verdict
    n_q = len(summary_per_q)
    if totals["c_rescue"] == 0:
        verdict = "STOP: zero visual rescues"
    elif totals["c_hurt"] >= totals["c_rescue"]:
        verdict = f"STOP: C hurts as much as it helps ({totals['c_hurt']} hurt vs {totals['c_rescue']} rescue)"
    elif totals["b_rescue"] >= totals["c_rescue"]:
        verdict = f"STOP: B ≥ C rescue ({totals['b_rescue']} vs {totals['c_rescue']}), visual has no independent value"
    elif totals["c_rescue"] >= 4:
        verdict = f"CONTINUE: {totals['c_rescue']} stable rescues, visual intermediate has value"
    else:
        verdict = f"MARGINAL: {totals['c_rescue']} stable rescues, needs more data"

    print(f"\nVerdict: {verdict}")

    # Save
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds,
        "n_questions": len(qids),
        "totals": totals,
        "verdict": verdict,
        "per_question": summary_per_q,
        "raw_rounds": [
            {qid: data for qid, data in rd.items()}
            for rd in all_rounds
        ],
    }
    out_path = RESULT_DIR / "step20b_summary.json"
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
