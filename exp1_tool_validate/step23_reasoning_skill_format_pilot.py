"""
Step23: Reasoning Skill Card Format Pilot.

Core question: Does injecting an abstract reasoning skill card
(procedure, not code, no answers) help the VLM answer correctly?

Three groups (all run 3 rounds, same-round comparison):
  A: Baseline (original image + question)
  B: Skill card (skill card + original image + question)
  C: Skill card + self-check (skill card + original image + question +
     mandatory self-check step before answering)

Test questions:
  - Skill-applicable wrong: Q90, Q35, Q92, Q126, Q157, Q99, Q231
  - Control correct: Q11, Q41 (check for hurt)

Metrics (same-round):
  rescue: B/C correct, A wrong
  hurt:   B/C wrong, A correct
  net = rescue - hurt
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
RESULT_DIR = ROOT / "results" / "reasoning_skill_format_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.reasoning_skill_schema import (
    format_skill_card,
    retrieve_skills,
)
from utils.qwen_client import QwenClient

# ── Test Questions ──────────────────────────────────────────────────────

PILOT_QIDS = [
    # Skill-applicable (baseline wrong in Step20b)
    "90", "35", "92", "126", "157", "99", "231",
    # Control (baseline correct — check for hurt)
    "11", "41",
]


# ── Prompts ─────────────────────────────────────────────────────────────

SYSTEM_A = (
    "You MUST start your response with ANSWER: X (where X is your answer). "
    "Then give brief reasoning. Example: ANSWER: E\nCard 5 is on top."
)

SYSTEM_B = (
    "You are given a reasoning skill below. Apply it carefully to the question. "
    "You MUST start your response with ANSWER: X (where X is your answer). "
    "Then show your reasoning following the skill steps."
)

SYSTEM_C = (
    "You are given a reasoning skill below. Apply it carefully to the question. "
    "IMPORTANT: Before writing your final answer, you MUST complete the self-check "
    "items listed in the skill. Write 'SELF-CHECK:' followed by your checks, "
    "then write your final answer as ANSWER: X."
)

PROMPT_A = """\
Question: {question}
Options: {options}

Start with ANSWER: X, then briefly explain."""

PROMPT_B = """\
{skill_text}

---
Now apply this skill to the question:

Question: {question}
Options: {options}

Follow the skill steps. Start with ANSWER: X, then explain."""

PROMPT_C = """\
{skill_text}

---
Now apply this skill to the question:

Question: {question}
Options: {options}

STEP 1: Follow the skill steps to solve.
STEP 2: Complete ALL self-check items. Write SELF-CHECK: and verify each item.
STEP 3: Write your final ANSWER: X."""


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
            raise ValueError(f"Image file not found: {img_path}")
    else:
        raise ValueError(f"Unexpected image type: {type(img)}")
    return path


def encode_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def parse_answer(text: str) -> str | None:
    # Find the LAST ANSWER: (in case self-check generates one earlier)
    matches = re.findall(r"ANSWER:\s*(.+?)(?:\n|\.|$)", text, re.I)
    if not matches:
        m = re.search(r"\b([A-Ea-e])\b", text)
        return m.group(1).upper() if m else None
    raw = matches[-1].strip()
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


# ── Main ────────────────────────────────────────────────────────────────

def run_pilot(qids: list[str], client: QwenClient, n_rounds: int = 3):
    # Pre-load questions and retrieve skills
    q_info = {}
    for qid in qids:
        row = load_question(qid)
        if row is None:
            print(f"Q{qid}: NOT FOUND")
            continue
        question = row.get("question", "")
        options = row.get("options", [])
        answer = str(row.get("answer", ""))

        q_clean = re.sub(r"<image\\d+>", "", question).strip()
        options_str = " ".join(
            f"{chr(65+i)}={o}" for i, o in enumerate(options)
        ) if options else "N/A"

        skills = retrieve_skills(question)
        skill_text = format_skill_card(skills[0]) if skills else ""
        skill_id = skills[0]["skill_id"] if skills else "none"

        q_dir = RESULT_DIR / qid
        q_dir.mkdir(parents=True, exist_ok=True)
        orig_path = q_dir / "original.jpg"
        if not orig_path.exists():
            save_image(row, orig_path)

        q_info[qid] = {
            "q_clean": q_clean, "options_str": options_str,
            "answer": answer, "skill_text": skill_text, "skill_id": skill_id,
            "orig_path": orig_path,
        }
        print(f"Q{qid}: skill={skill_id}")

    all_rounds: list[dict[str, dict]] = []

    for rnd in range(1, n_rounds + 1):
        print(f"\n{'#'*60}")
        print(f"ROUND {rnd}/{n_rounds}")
        print(f"{'#'*60}")
        round_data: dict[str, dict] = {}

        for qid in qids:
            if qid not in q_info:
                continue
            info = q_info[qid]
            print(f"\n  Q{qid} [{info['skill_id']}] (round {rnd})...")

            orig_b64 = encode_file(info["orig_path"])
            q = info["q_clean"][:500]
            opts = info["options_str"][:300]
            gt = info["answer"]

            # ── A: Baseline ──
            a_messages = [
                {"role": "system", "content": SYSTEM_A},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": PROMPT_A.format(question=q, options=opts)},
                ]},
            ]
            a_resp = client.chat(a_messages, temperature=0.0, max_tokens=256)
            a_text = a_resp.get("content", "").strip()
            a_pred = parse_answer(a_text)

            # ── B: Skill card ──
            b_messages = [
                {"role": "system", "content": SYSTEM_B},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": PROMPT_B.format(
                        skill_text=info["skill_text"], question=q, options=opts)},
                ]},
            ]
            b_resp = client.chat(b_messages, temperature=0.0, max_tokens=512)
            b_text = b_resp.get("content", "").strip()
            b_pred = parse_answer(b_text)

            # ── C: Skill card + self-check ──
            c_messages = [
                {"role": "system", "content": SYSTEM_C},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                    {"type": "text", "text": PROMPT_C.format(
                        skill_text=info["skill_text"], question=q, options=opts)},
                ]},
            ]
            c_resp = client.chat(c_messages, temperature=0.0, max_tokens=768)
            c_text = c_resp.get("content", "").strip()
            c_pred = parse_answer(c_text)

            a_ok = answer_matches(a_pred, gt)
            b_ok = answer_matches(b_pred, gt)
            c_ok = answer_matches(c_pred, gt)

            round_data[qid] = {
                "a_pred": a_pred, "b_pred": b_pred, "c_pred": c_pred,
                "a_correct": a_ok, "b_correct": b_ok, "c_correct": c_ok,
                "b_rescue": b_ok and not a_ok,
                "c_rescue": c_ok and not a_ok,
                "b_hurt": a_ok and not b_ok,
                "c_hurt": a_ok and not c_ok,
                "a_raw": a_text[:150],
                "b_raw": b_text[:150],
                "c_raw": c_text[:150],
            }

            flags = []
            if b_ok and not a_ok: flags.append("B>A")
            if c_ok and not a_ok: flags.append("C>A")
            if a_ok and not b_ok: flags.append("B-HURT")
            if a_ok and not c_ok: flags.append("C-HURT")
            print(f"    A={'Y' if a_ok else 'N'} B={'Y' if b_ok else 'N'} C={'Y' if c_ok else 'N'}  "
                  f"(a={a_pred}, b={b_pred}, c={c_pred}, gt={gt})"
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

        b_rescue_n = sum(all_rounds[r][qid]["b_rescue"]
                         for r in range(n_rounds))
        c_rescue_n = sum(all_rounds[r][qid]["c_rescue"]
                         for r in range(n_rounds))
        b_hurt_n = sum(all_rounds[r][qid]["b_hurt"]
                       for r in range(n_rounds))
        c_hurt_n = sum(all_rounds[r][qid]["c_hurt"]
                       for r in range(n_rounds))
        a_n = sum(all_rounds[r][qid]["a_correct"] for r in range(n_rounds))
        b_n = sum(all_rounds[r][qid]["b_correct"] for r in range(n_rounds))
        c_n = sum(all_rounds[r][qid]["c_correct"] for r in range(n_rounds))

        summary[qid] = {
            "gt": gt, "skill": skill_id,
            "a_n": a_n, "b_n": b_n, "c_n": c_n,
            "b_rescue": b_rescue_n, "c_rescue": c_rescue_n,
            "b_hurt": b_hurt_n, "c_hurt": c_hurt_n,
            "stable_b_rescue": b_rescue_n >= 2,
            "stable_c_rescue": c_rescue_n >= 2,
            "stable_b_hurt": b_hurt_n >= 2,
            "stable_c_hurt": c_hurt_n >= 2,
        }

    # Print table
    print(f"\n{'QID':>5} {'SKILL':>18} {'GT':>4} {'A':>3} {'B':>3} {'C':>3} "
          f"{'B>res':>5} {'C>res':>5} {'B>hr':>5} {'C>hr':>5} "
          f"{'sB-r':>5} {'sC-r':>5} {'sB-h':>5} {'sC-h':>5}")
    print("-" * 95)

    tot = {"b_rescue": 0, "c_rescue": 0, "b_hurt": 0, "c_hurt": 0,
           "stable_b_rescue": 0, "stable_c_rescue": 0,
           "stable_b_hurt": 0, "stable_c_hurt": 0}

    for qid in qids:
        if qid not in summary:
            continue
        s = summary[qid]
        print(f"Q{qid:>4} {s['skill']:>18} {s['gt']:>4} "
              f"{s['a_n']:>3} {s['b_n']:>3} {s['c_n']:>3} "
              f"{s['b_rescue']:>5} {s['c_rescue']:>5} "
              f"{s['b_hurt']:>5} {s['c_hurt']:>5} "
              f"{'Y' if s['stable_b_rescue'] else '':>5} "
              f"{'Y' if s['stable_c_rescue'] else '':>5} "
              f"{'Y' if s['stable_b_hurt'] else '':>5} "
              f"{'Y' if s['stable_c_hurt'] else '':>5}")

        tot["b_rescue"] += s["b_rescue"]
        tot["c_rescue"] += s["c_rescue"]
        tot["b_hurt"] += s["b_hurt"]
        tot["c_hurt"] += s["c_hurt"]
        if s["stable_b_rescue"]: tot["stable_b_rescue"] += 1
        if s["stable_c_rescue"]: tot["stable_c_rescue"] += 1
        if s["stable_b_hurt"]: tot["stable_b_hurt"] += 1
        if s["stable_c_hurt"]: tot["stable_c_hurt"] += 1

    print(f"\nRound-instances (total across {n_rounds} rounds × {len(summary)} questions):")
    print(f"  B rescue: {tot['b_rescue']}   C rescue: {tot['c_rescue']}")
    print(f"  B hurt:   {tot['b_hurt']}   C hurt:   {tot['c_hurt']}")
    print(f"  B net:    {tot['b_rescue'] - tot['b_hurt']:+d}   C net:    {tot['c_rescue'] - tot['c_hurt']:+d}")
    print(f"\nStable (≥2/{n_rounds} rounds):")
    print(f"  B rescue: {tot['stable_b_rescue']}   C rescue: {tot['stable_c_rescue']}")
    print(f"  B hurt:   {tot['stable_b_hurt']}   C hurt:   {tot['stable_c_hurt']}")
    print(f"  B net:    {tot['stable_b_rescue'] - tot['stable_b_hurt']:+d}   C net:    {tot['stable_c_rescue'] - tot['stable_c_hurt']:+d}")

    # Verdict
    b_net = tot["stable_b_rescue"] - tot["stable_b_hurt"]
    c_net = tot["stable_c_rescue"] - tot["stable_c_hurt"]
    best_net = max(b_net, c_net)

    if tot["stable_b_rescue"] == 0 and tot["stable_c_rescue"] == 0:
        verdict = "STOP: zero stable rescues from skill cards"
    elif best_net <= 0:
        verdict = (f"STOP: net gain ≤ 0 "
                   f"(B net={b_net:+d}, C net={c_net:+d})")
    elif tot["stable_b_rescue"] + tot["stable_c_rescue"] >= 3 and best_net > 0:
        verdict = (f"CONTINUE: skill cards show positive signal "
                   f"(B net={b_net:+d}, C net={c_net:+d}), proceed to Step24")
    else:
        verdict = (f"MARGINAL: B net={b_net:+d}, C net={c_net:+d}, "
                   f"needs more data")

    print(f"\nVerdict: {verdict}")

    # Save
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds,
        "n_questions": len(summary),
        "totals": tot,
        "verdict": verdict,
        "per_question": summary,
        "raw_rounds": [
            {qid: data for qid, data in rd.items()}
            for rd in all_rounds
        ],
    }
    out_path = RESULT_DIR / "step23_summary.json"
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
