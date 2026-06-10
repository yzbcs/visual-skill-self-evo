"""
Step21: Simple Visual Manipulation Skills Sanity Check.

Core question: Do simple visual operations (crop/zoom/enhance/rotate)
stably rescue MathVision-Mini errors?

Three groups (all run 3 rounds, same-round comparison):
  A: Original image only
  B: Original + simple visual skill sheet (crop/zoom/contrast/edge)
  C: Original + rotation sheet (only for rotation/view keywords)

Stability metrics (per question, across n rounds):
  b_over_a: rounds where B correct AND A wrong
  c_over_a: rounds where C correct AND A wrong
  b_hurt_a: rounds where B wrong AND A correct
  c_hurt_a: rounds where C wrong AND A correct

  stable_b_rescue: b_over_a >= 2
  stable_c_rescue: c_over_a >= 2
  stable_b_hurt:   b_hurt_a >= 2
  stable_c_hurt:   c_hurt_a >= 2

Stop conditions:
  simple skill stable rescue < 3 → STOP
  rescue >= 3 but hurt >= rescue → STOP (unreliable)
  rescue >= 4 and hurt minimal → consider expanding
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
RESULT_DIR = ROOT / "results" / "simple_visual_skill_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.simple_visual_transforms import (
    make_rotation_sheet,
    make_simple_sheet,
    should_trigger_rotation,
)
from utils.qwen_client import QwenClient

# ── Question Selection ──────────────────────────────────────────────────

# Step20b A=0 stable errors + supplemented baseline-wrong questions
PILOT_QIDS = [
    # Step20b A=0 (11)
    "35", "99", "1301", "210", "231", "126", "213", "286", "59", "4", "41",
    # Rotation-relevant baseline-wrong (5)
    "1011", "104", "11", "114", "115",
    # Other baseline-wrong (4)
    "1039", "105", "1060", "107",
]

# ── Prompts ─────────────────────────────────────────────────────────────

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

TOP image: enhanced views (cropped, zoomed, contrast, edges). BOTTOM image: original.
Use all views to find details. Start with ANSWER: X, then explain."""

PROMPT_C = """\
Question: {question}
Options: {options}

TOP image: rotation views (0°/90°/180°/270°/flipped). BOTTOM image: original.
Use all views to understand the 3D structure. Start with ANSWER: X, then explain."""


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
    # Pre-compute which questions trigger rotation sheet
    rotation_triggered = {}
    question_cache = {}
    for qid in qids:
        row = load_question(qid)
        if row is None:
            print(f"Q{qid}: NOT FOUND, skipping")
            continue
        question_cache[qid] = row
        q = row.get("question", "")
        rotation_triggered[qid] = should_trigger_rotation(q)
        tag = " [ROTATION]" if rotation_triggered[qid] else ""
        print(f"Q{qid}: rotation_trigger={rotation_triggered[qid]}{tag}")

    all_rounds: list[dict[str, dict]] = []

    for rnd in range(1, n_rounds + 1):
        print(f"\n{'#'*60}")
        print(f"ROUND {rnd}/{n_rounds}")
        print(f"{'#'*60}")
        round_data: dict[str, dict] = {}

        for qid in qids:
            if qid not in question_cache:
                continue
            row = question_cache[qid]
            print(f"\n  Q{qid} (round {rnd})...")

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

            # Generate simple sheet (once)
            simple_path = q_dir / "simple_sheet.png"
            if not simple_path.exists():
                from PIL import Image
                img = Image.open(original_path)
                sheet = make_simple_sheet(img)
                sheet.save(str(simple_path))
                print(f"    simple_sheet: {sheet.size}")

            # Generate rotation sheet (once, only if triggered)
            rotation_path = q_dir / "rotation_sheet.png"
            if rotation_triggered[qid] and not rotation_path.exists():
                from PIL import Image
                img = Image.open(original_path)
                sheet = make_rotation_sheet(img)
                sheet.save(str(rotation_path))
                print(f"    rotation_sheet: {sheet.size}")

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

            # ── B: original + simple sheet ──
            combo_b_path = q_dir / f"combo_simple_r{rnd}.png"
            concat_images(simple_path, original_path, combo_b_path)
            combo_b_b64 = encode_file(combo_b_path)

            b_prompt = PROMPT_B.format(
                question=q_clean[:500], options=options_str[:300])
            b_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{combo_b_b64}"}},
                    {"type": "text", "text": b_prompt},
                ]},
            ]
            b_resp = client.chat(b_messages, temperature=0.0, max_tokens=256)
            b_text = b_resp.get("content", "").strip()
            b_answer = parse_answer(b_text)

            # ── C: original + rotation sheet (only if triggered) ──
            c_answer = None
            c_text = ""
            if rotation_triggered[qid]:
                combo_c_path = q_dir / f"combo_rotation_r{rnd}.png"
                concat_images(rotation_path, original_path, combo_c_path)
                combo_c_b64 = encode_file(combo_c_path)

                c_prompt = PROMPT_C.format(
                    question=q_clean[:500], options=options_str[:300])
                c_messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/png;base64,{combo_c_b64}"}},
                        {"type": "text", "text": c_prompt},
                    ]},
                ]
                c_resp = client.chat(c_messages, temperature=0.0, max_tokens=256)
                c_text = c_resp.get("content", "").strip()
                c_answer = parse_answer(c_text)

            a_ok = answer_matches(a_answer, answer)
            b_ok = answer_matches(b_answer, answer)
            c_ok = answer_matches(c_answer, answer) if rotation_triggered[qid] else None

            round_data[qid] = {
                "a_pred": a_answer, "b_pred": b_answer, "c_pred": c_answer,
                "a_correct": a_ok, "b_correct": b_ok, "c_correct": c_ok,
                "b_over_a": b_ok and not a_ok,
                "b_hurt_a": a_ok and not b_ok,
                "rotation_triggered": rotation_triggered[qid],
                "a_raw": a_text[:150],
                "b_raw": b_text[:150],
                "c_raw": c_text[:150] if rotation_triggered[qid] else "",
            }
            if rotation_triggered[qid]:
                round_data[qid]["c_over_a"] = c_ok and not a_ok
                round_data[qid]["c_hurt_a"] = a_ok and not c_ok

            a_s = "Y" if a_ok else "N"
            b_s = "Y" if b_ok else "N"
            c_s = ("Y" if c_ok else "N") if rotation_triggered[qid] else "-"
            flags = []
            if b_ok and not a_ok: flags.append("B>A")
            if a_ok and not b_ok: flags.append("B-HURT")
            if rotation_triggered[qid]:
                if c_ok and not a_ok: flags.append("C>A")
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
        if qid not in question_cache:
            continue
        answer = str(question_cache[qid].get("answer", ""))
        triggered = rotation_triggered[qid]

        b_over_a_n = sum(all_rounds[r][qid]["b_over_a"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        b_hurt_a_n = sum(all_rounds[r][qid]["b_hurt_a"]
                         for r in range(n_rounds) if qid in all_rounds[r])
        a_corrects = [all_rounds[r][qid]["a_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]
        b_corrects = [all_rounds[r][qid]["b_correct"]
                       for r in range(n_rounds) if qid in all_rounds[r]]

        entry = {
            "gt": answer,
            "rotation_triggered": triggered,
            "a_correct_n": sum(a_corrects),
            "b_correct_n": sum(b_corrects),
            "b_over_a_n": b_over_a_n,
            "b_hurt_a_n": b_hurt_a_n,
            "stable_b_rescue": b_over_a_n >= 2,
            "stable_b_hurt": b_hurt_a_n >= 2,
            "a_preds": [all_rounds[r][qid]["a_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
            "b_preds": [all_rounds[r][qid]["b_pred"]
                        for r in range(n_rounds) if qid in all_rounds[r]],
        }

        if triggered:
            c_over_a_n = sum(all_rounds[r][qid].get("c_over_a", False)
                             for r in range(n_rounds) if qid in all_rounds[r])
            c_hurt_a_n = sum(all_rounds[r][qid].get("c_hurt_a", False)
                             for r in range(n_rounds) if qid in all_rounds[r])
            c_corrects = [all_rounds[r][qid]["c_correct"]
                           for r in range(n_rounds) if qid in all_rounds[r]]
            entry["c_correct_n"] = sum(c_corrects)
            entry["c_over_a_n"] = c_over_a_n
            entry["c_hurt_a_n"] = c_hurt_a_n
            entry["stable_c_rescue"] = c_over_a_n >= 2
            entry["stable_c_hurt"] = c_hurt_a_n >= 2
            entry["c_preds"] = [all_rounds[r][qid]["c_pred"]
                                for r in range(n_rounds) if qid in all_rounds[r]]

        summary_per_q[qid] = entry

    # Print table
    print(f"\n{'QID':>6} {'GT':>4} {'A':>3} {'B':>3} {'C':>3} "
          f"{'B>A':>4} {'B-H':>4} {'C>A':>4} {'C-H':>4} "
          f"{'b-res':>6} {'b-hrt':>6} {'c-res':>6} {'c-hrt':>6}")
    print("-" * 85)

    totals = {
        "b_rescue": 0, "b_hurt": 0,
        "c_rescue": 0, "c_hurt": 0,
        "b_over_a": 0, "b_hurt_a": 0,
        "c_over_a": 0, "c_hurt_a": 0,
        "n_rotation": 0,
    }

    for qid in qids:
        if qid not in summary_per_q:
            continue
        s = summary_per_q[qid]
        triggered = s["rotation_triggered"]
        c_n = s.get("c_correct_n", "-")
        c_oa = s.get("c_over_a_n", "-")
        c_ha = s.get("c_hurt_a_n", "-")
        c_res = "Y" if s.get("stable_c_rescue") else ""
        c_hrt = "Y" if s.get("stable_c_hurt") else ""

        print(f"Q{qid:>5} {s['gt']:>4} {s['a_correct_n']:>3} "
              f"{s['b_correct_n']:>3} {str(c_n):>3} "
              f"{s['b_over_a_n']:>4} {s['b_hurt_a_n']:>4} "
              f"{str(c_oa):>4} {str(c_ha):>4} "
              f"{'Y' if s['stable_b_rescue'] else '':>6} "
              f"{'Y' if s['stable_b_hurt'] else '':>6} "
              f"{c_res:>6} {c_hrt:>6}")

        if s["stable_b_rescue"]: totals["b_rescue"] += 1
        if s["stable_b_hurt"]: totals["b_hurt"] += 1
        if s.get("stable_c_rescue"): totals["c_rescue"] += 1
        if s.get("stable_c_hurt"): totals["c_hurt"] += 1
        totals["b_over_a"] += s["b_over_a_n"]
        totals["b_hurt_a"] += s["b_hurt_a_n"]
        if triggered:
            totals["n_rotation"] += 1
            totals["c_over_a"] += s.get("c_over_a_n", 0)
            totals["c_hurt_a"] += s.get("c_hurt_a_n", 0)

    n_q = len(summary_per_q)
    print(f"\nSummary ({n_q} questions, {n_rounds} rounds, "
          f"{totals['n_rotation']} with rotation triggered):")
    print(f"  B rescue over A (round-instances): {totals['b_over_a']}")
    print(f"  B hurt A (round-instances):         {totals['b_hurt_a']}")
    print(f"  C rescue over A (round-instances):   {totals['c_over_a']}")
    print(f"  C hurt A (round-instances):          {totals['c_hurt_a']}")
    print(f"\nStable metrics (≥2/{n_rounds}):")
    print(f"  stable B rescue: {totals['b_rescue']}")
    print(f"  stable B hurt:   {totals['b_hurt']}")
    print(f"  stable C rescue: {totals['c_rescue']}")
    print(f"  stable C hurt:   {totals['c_hurt']}")

    # Verdict
    b_net = totals["b_rescue"] - totals["b_hurt"]
    c_net = totals["c_rescue"] - totals["c_hurt"]

    if totals["b_rescue"] < 3 and totals["c_rescue"] < 3:
        verdict = (f"STOP: simple skill rescue < 3 "
                   f"(B={totals['b_rescue']}, C={totals['c_rescue']})")
    elif totals["b_hurt"] >= totals["b_rescue"] and totals["c_hurt"] >= totals["c_rescue"]:
        verdict = (f"STOP: hurt ≥ rescue "
                   f"(B: {totals['b_hurt']}hurt/{totals['b_rescue']}rescue, "
                   f"C: {totals['c_hurt']}hurt/{totals['c_rescue']}rescue)")
    elif totals["b_rescue"] + totals["c_rescue"] >= 4:
        verdict = (f"CONTINUE: {totals['b_rescue']} B-rescue + {totals['c_rescue']} C-rescue, "
                   f"consider expanding to 114 questions")
    else:
        verdict = (f"MARGINAL: B-rescue={totals['b_rescue']}, C-rescue={totals['c_rescue']}, "
                   f"needs more data")

    print(f"\nVerdict: {verdict}")

    # Save
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds,
        "n_questions": n_q,
        "n_rotation_triggered": totals["n_rotation"],
        "totals": totals,
        "verdict": verdict,
        "per_question": summary_per_q,
        "raw_rounds": [
            {qid: data for qid, data in rd.items()}
            for rd in all_rounds
        ],
    }
    out_path = RESULT_DIR / "step21_summary.json"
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
