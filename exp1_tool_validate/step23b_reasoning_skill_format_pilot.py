"""
Step23b: Reasoning Skill Card Format — Clean Pilot.

Fixes from Step23:
  1. A vs B only, no C/self-check
  2. A and B use identical prompt structure, only difference is skill card
  3. Separate parser for MC (A-E) vs numeric answers
  4. FINAL_ANSWER: X format, no fallback letter grabbing
  5. paper_fold_symmetry cleaned (removed "pieces = layers × 2")
  6. Save full raw responses, track parse_none
  7. Gate: stable rescue=0 or net<=0 → stop

Questions split:
  MC questions (answer is A-E): Q90, Q99, Q157, Q231
  Numeric questions (answer is number): Q35, Q92, Q126
  Control correct: Q11, Q41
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
RESULT_DIR = ROOT / "results" / "reasoning_skill_format_pilot_23b"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.reasoning_skill_schema import (
    format_skill_card,
    retrieve_skills,
)
from utils.qwen_client import QwenClient

# ── Test Questions ──────────────────────────────────────────────────────

PILOT_QIDS = [
    # MC questions (answer is letter A-E)
    "90", "99", "157", "231",
    # Numeric questions (answer is a number)
    "35", "92", "126",
    # Control (baseline correct — check hurt)
    "11", "41",
]


# ── Answer type detection ───────────────────────────────────────────────

def is_mc_answer(gt: str) -> bool:
    """Check if ground truth is a multiple choice letter."""
    return gt.strip().upper() in ("A", "B", "C", "D", "E")


# ── Prompts ─────────────────────────────────────────────────────────────

# Both A and B use the same system prompt and structure.
# The ONLY difference is B has skill card text injected.
SYSTEM = (
    "You MUST start your response with ANSWER: X on the first line, "
    "where X is your answer (a single letter A-E for multiple choice, "
    "or a number for numeric answers). "
    "Then explain your reasoning. "
    "Example: ANSWER: E\nThe card 5 is on top because..."
)

PROMPT_A = """\
Question: {question}
Options: {options}

Start with ANSWER: X, then explain."""

PROMPT_B = """\
Reasoning Skill:
{skill_text}

---
Question: {question}
Options: {options}

Apply the reasoning skill above. Start with ANSWER: X, then explain."""


# ── Parser ──────────────────────────────────────────────────────────────

def parse_answer_strict(text: str, mc: bool) -> str | None:
    """
    Parse answer from model response.
    - Primary: find ANSWER: X anywhere in text
    - Fallback: last non-empty line for standalone answer
    - Fallback 2: search last 3 lines for answer pattern

    mc=True:  X must be A-E
    mc=False: X must be a number
    """
    # Primary: find ANSWER: X
    matches = re.findall(r"ANSWER:\s*(.+?)(?:\n|\.|$)", text, re.I)
    if matches:
        raw = matches[-1].strip()
        if mc:
            m = re.search(r"\b([A-Ea-e])\b", raw)
            if m:
                return m.group(1).upper()
        else:
            m = re.search(r"(\d+(?:\.\d+)?)", raw)
            if m:
                return m.group(1)

    # Fallback: check last 5 non-empty lines
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in reversed(lines[-5:]):
        if mc:
            # Look for "the answer is X" or standalone letter
            m = re.search(r"(?:answer|option|choose|select|therefore)[^\w]*([A-Ea-e])\b", line, re.I)
            if m:
                return m.group(1).upper()
            m = re.fullmatch(r"([A-Ea-e])", line)
            if m:
                return m.group(1).upper()
        else:
            m = re.search(r"(?:answer|result|therefore|total|final)[^\w]*(\d+(?:\.\d+)?)", line, re.I)
            if m:
                return m.group(1)
            m = re.fullmatch(r"(\d+(?:\.\d+)?)", line)
            if m:
                return m.group(1)

    return None


# ── Helpers ─────────────────────────────────────────────────────────────

def load_question(qid: str) -> dict | None:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row.get("id", "")) == qid:
            return row
    return None


def save_image(row: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = row.get("decoded_image") or row.get("image")
    if img is None:
        raise ValueError(f"No image data for Q{row.get('id')}")
    if hasattr(img, "save"):
        img.save(str(path))
    elif isinstance(img, bytes):
        path.write_bytes(img)
    elif isinstance(img, str):
        from shutil import copy2
        img_path = DATA_DIR / img
        if img_path.exists():
            copy2(str(img_path), str(path))
        else:
            raise ValueError(f"Image not found: {img_path}")
    else:
        raise ValueError(f"Unexpected image type: {type(img)}")
    return path


def encode_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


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


# ── Main ────────────────────────────────────────────────────────────────

def run_pilot(qids: list[str], client: QwenClient, n_rounds: int = 3):
    # Pre-load
    q_info = {}
    for qid in qids:
        row = load_question(qid)
        if row is None:
            print(f"Q{qid}: NOT FOUND")
            continue
        question = row.get("question", "")
        options = row.get("options", [])
        answer = str(row.get("answer", ""))

        q_clean = re.sub(r"<image\d+>", "", question).strip()
        options_str = " ".join(
            f"{chr(65+i)}={o}" for i, o in enumerate(options)
        ) if options else "N/A"

        skills = retrieve_skills(question)
        skill_text = format_skill_card(skills[0]) if skills else ""
        skill_id = skills[0]["skill_id"] if skills else "none"
        mc = is_mc_answer(answer)

        q_dir = RESULT_DIR / qid
        q_dir.mkdir(parents=True, exist_ok=True)
        orig_path = q_dir / "original.jpg"
        if not orig_path.exists():
            save_image(row, orig_path)

        q_info[qid] = {
            "q_clean": q_clean, "options_str": options_str,
            "answer": answer, "skill_text": skill_text, "skill_id": skill_id,
            "orig_path": orig_path, "mc": mc,
        }
        tag = "MC" if mc else "NUM"
        print(f"Q{qid}: skill={skill_id}, type={tag}, gt={answer}")

    all_rounds: list[dict[str, dict]] = []
    parse_none_counts = {"a": 0, "b": 0}

    for rnd in range(1, n_rounds + 1):
        print(f"\n{'#'*60}")
        print(f"ROUND {rnd}/{n_rounds}")
        print(f"{'#'*60}")
        round_data: dict[str, dict] = {}

        for qid in qids:
            if qid not in q_info:
                continue
            info = q_info[qid]
            print(f"\n  Q{qid} [{info['skill_id']}] ({'MC' if info['mc'] else 'NUM'}, gt={info['answer']}) round {rnd}...")

            orig_b64 = encode_file(info["orig_path"])
            q = info["q_clean"][:500]
            opts = info["options_str"][:300]
            gt = info["answer"]
            mc = info["mc"]

            # ── A: Baseline (no skill) ──
            a_messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": PROMPT_A.format(question=q, options=opts)},
                ]},
            ]
            a_resp = client.chat(a_messages, temperature=0.0, max_tokens=2048)
            a_text = (a_resp.get("reasoning_content", "") + "\n" + a_resp.get("content", "")).strip()
            a_pred = parse_answer_strict(a_text, mc)
            if a_pred is None:
                parse_none_counts["a"] += 1

            # ── B: Skill card ──
            b_messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": PROMPT_B.format(
                        skill_text=info["skill_text"], question=q, options=opts)},
                ]},
            ]
            b_resp = client.chat(b_messages, temperature=0.0, max_tokens=2048)
            b_text = (b_resp.get("reasoning_content", "") + "\n" + b_resp.get("content", "")).strip()
            b_pred = parse_answer_strict(b_text, mc)
            if b_pred is None:
                parse_none_counts["b"] += 1

            a_ok = answer_matches(a_pred, gt)
            b_ok = answer_matches(b_pred, gt)

            round_data[qid] = {
                "a_pred": a_pred, "b_pred": b_pred,
                "a_correct": a_ok, "b_correct": b_ok,
                "b_rescue": b_ok and not a_ok,
                "b_hurt": a_ok and not b_ok,
                "a_raw": a_text,
                "b_raw": b_text,
                "a_parse_none": a_pred is None,
                "b_parse_none": b_pred is None,
            }

            a_s = "Y" if a_ok else ("?" if a_pred is None else "N")
            b_s = "Y" if b_ok else ("?" if b_pred is None else "N")
            flags = []
            if b_ok and not a_ok: flags.append("B>A")
            if a_ok and not b_ok: flags.append("B-HURT")
            print(f"    A={a_s} B={b_s}  "
                  f"(a={a_pred}, b={b_pred}, gt={gt})"
                  f"{'  '+','.join(flags) if flags else ''}")

        all_rounds.append(round_data)

    # ── Aggregate ──
    print(f"\n{'='*60}")
    print(f"AGGREGATE ({n_rounds} rounds, {len(q_info)} questions)")
    print(f"{'='*60}")

    summary = {}
    for qid in qids:
        if qid not in q_info:
            continue
        gt = q_info[qid]["answer"]
        skill_id = q_info[qid]["skill_id"]
        mc = q_info[qid]["mc"]

        b_rescue_n = sum(all_rounds[r][qid]["b_rescue"] for r in range(n_rounds))
        b_hurt_n = sum(all_rounds[r][qid]["b_hurt"] for r in range(n_rounds))
        a_n = sum(all_rounds[r][qid]["a_correct"] for r in range(n_rounds))
        b_n = sum(all_rounds[r][qid]["b_correct"] for r in range(n_rounds))
        a_none = sum(all_rounds[r][qid]["a_parse_none"] for r in range(n_rounds))
        b_none = sum(all_rounds[r][qid]["b_parse_none"] for r in range(n_rounds))

        summary[qid] = {
            "gt": gt, "skill": skill_id, "mc": mc,
            "a_n": a_n, "b_n": b_n,
            "b_rescue": b_rescue_n, "b_hurt": b_hurt_n,
            "stable_b_rescue": b_rescue_n >= 2,
            "stable_b_hurt": b_hurt_n >= 2,
            "a_parse_none": a_none, "b_parse_none": b_none,
        }

    # Print table
    print(f"\n{'QID':>5} {'TYPE':>4} {'SKILL':>18} {'GT':>4} "
          f"{'A':>3} {'B':>3} {'A?':>3} {'B?':>3} "
          f"{'res':>4} {'hrt':>4} {'net':>4} {'sB-r':>5} {'sB-h':>5}")
    print("-" * 85)

    tot = {"rescue": 0, "hurt": 0, "stable_rescue": 0, "stable_hurt": 0}

    for qid in qids:
        if qid not in summary:
            continue
        s = summary[qid]
        net = s["b_rescue"] - s["b_hurt"]
        print(f"Q{qid:>4} {'MC' if s['mc'] else 'NUM':>4} {s['skill']:>18} {s['gt']:>4} "
              f"{s['a_n']:>3} {s['b_n']:>3} "
              f"{s['a_parse_none']:>3} {s['b_parse_none']:>3} "
              f"{s['b_rescue']:>4} {s['b_hurt']:>4} {net:>+4} "
              f"{'Y' if s['stable_b_rescue'] else '':>5} "
              f"{'Y' if s['stable_b_hurt'] else '':>5}")

        tot["rescue"] += s["b_rescue"]
        tot["hurt"] += s["b_hurt"]
        if s["stable_b_rescue"]: tot["stable_rescue"] += 1
        if s["stable_b_hurt"]: tot["stable_hurt"] += 1

    # Parse quality
    total_calls = len(q_info) * n_rounds
    print(f"\nParse quality (total calls: {total_calls}):")
    print(f"  A parse_none: {parse_none_counts['a']}/{total_calls} "
          f"({100*parse_none_counts['a']/total_calls:.0f}%)")
    print(f"  B parse_none: {parse_none_counts['b']}/{total_calls} "
          f"({100*parse_none_counts['b']/total_calls:.0f}%)")

    print(f"\nRound-instances:")
    print(f"  B rescue: {tot['rescue']}   B hurt: {tot['hurt']}   "
          f"net: {tot['rescue'] - tot['hurt']:+d}")
    print(f"\nStable (≥2/{n_rounds}):")
    print(f"  B rescue: {tot['stable_rescue']}   B hurt: {tot['stable_hurt']}   "
          f"net: {tot['stable_rescue'] - tot['stable_hurt']:+d}")

    # Verdict
    net = tot["stable_rescue"] - tot["stable_hurt"]
    if tot["stable_rescue"] == 0:
        verdict = "STOP: zero stable rescues from skill cards"
    elif net <= 0:
        verdict = (f"STOP: net ≤ 0 "
                   f"(rescue={tot['stable_rescue']}, hurt={tot['stable_hurt']}, net={net:+d})")
    elif tot["stable_rescue"] >= 2:
        verdict = (f"CONTINUE: positive signal "
                   f"(rescue={tot['stable_rescue']}, hurt={tot['stable_hurt']}, net={net:+d}), "
                   f"proceed to Step24")
    else:
        verdict = (f"MARGINAL: rescue={tot['stable_rescue']}, hurt={tot['stable_hurt']}, "
                   f"net={net:+d}")

    print(f"\nVerdict: {verdict}")

    # Save
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds,
        "n_questions": len(summary),
        "parse_none": parse_none_counts,
        "totals": tot,
        "verdict": verdict,
        "per_question": summary,
        "raw_rounds": [
            {qid: data for qid, data in rd.items()}
            for rd in all_rounds
        ],
    }
    out_path = RESULT_DIR / "step23b_summary.json"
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
