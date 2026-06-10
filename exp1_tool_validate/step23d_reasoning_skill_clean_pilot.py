"""
Step23d: Reasoning Skill Card — Clean Pilot with Validated Harness.

Uses the answer-only format validated by Step23c probe.
No explanation required, just the answer.

Groups:
  A: question + image → answer-only
  B: skill card + question + image → answer-only

Format: JSON {"answer": "X"} or ANSWER: X
Parser accepts both.

Questions:
  MC: Q90 (23c wrong), Q99, Q157, Q231
  NUM: Q35, Q92 (23c correct = control), Q126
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
RESULT_DIR = ROOT / "results" / "reasoning_skill_clean_pilot_23d"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.reasoning_skill_schema import (
    format_skill_card,
    retrieve_skills,
)
from utils.qwen_client import QwenClient

PILOT_QIDS = [
    "90", "99", "157", "231",
    "35", "92", "126",
    "11", "41",
]


def is_mc(gt: str) -> bool:
    return gt.strip().upper() in {"A", "B", "C", "D", "E"}


# ── Format-validated prompts ────────────────────────────────────────────

PROMPT_A = """\
{question}
Options: {options}

Return exactly one line and nothing else:
ANSWER: <{answer_kind}>"""

PROMPT_B = """\
Reasoning Skill:
{skill_text}

---
{question}
Options: {options}

Apply the skill. Return exactly one line and nothing else:
ANSWER: <{answer_kind}>"""


# ── Parser ──────────────────────────────────────────────────────────────

def parse_answer(text: str, mc: bool) -> str | None:
    """Parse ANSWER: X or JSON {"answer": "X"}."""
    # Try ANSWER: X
    m = re.search(r"ANSWER:\s*([A-Ea-e]|-?\d+(?:\.\d+)?)\b", text)
    if m:
        return _norm(m.group(1), mc)

    # Try JSON
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and "answer" in obj:
            return _norm(str(obj["answer"]), mc)
    except json.JSONDecodeError:
        pass

    # Fallback: standalone answer on last non-empty line
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        last = lines[-1]
        if mc and re.fullmatch(r"[A-Ea-e]", last):
            return last.upper()
        if not mc:
            m2 = re.fullmatch(r"-?\d+(?:\.\d+)?", last)
            if m2:
                return m2.group(0)

    return None


def _norm(val: str, mc: bool) -> str | None:
    val = val.strip().strip(".").strip()
    if mc:
        return val.upper() if re.fullmatch(r"[A-Ea-e]", val) else None
    m = re.search(r"-?\d+(?:\.\d+)?", val)
    return m.group(0) if m else None


# ── Helpers ─────────────────────────────────────────────────────────────

def load_question(qid: str) -> dict | None:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row.get("id", "")) == qid:
            return row
    return None


def answer_matches(pred: str | None, gt: str) -> bool:
    if pred is None:
        return False
    pred, gt = pred.strip().upper(), gt.strip().upper()
    if pred == gt:
        return True
    try:
        return abs(float(pred) - float(gt)) < 0.01
    except (ValueError, TypeError):
        return False


# ── Main ────────────────────────────────────────────────────────────────

def run_pilot(qids: list[str], client: QwenClient, n_rounds: int = 3):
    q_info = {}
    for qid in qids:
        row = load_question(qid)
        if row is None:
            print(f"Q{qid}: NOT FOUND")
            continue
        question = re.sub(r"<image\d+>", "", row.get("question", "")).strip()
        options = row.get("options", [])
        answer = str(row.get("answer", ""))
        options_str = " ".join(
            f"{chr(65+i)}={o}" for i, o in enumerate(options)
        ) if options else "N/A"

        skills = retrieve_skills(question)
        skill_text = format_skill_card(skills[0]) if skills else ""
        skill_id = skills[0]["skill_id"] if skills else "none"
        mc = is_mc(answer)
        answer_kind = "letter A-E" if mc else "number"

        q_dir = RESULT_DIR / qid
        q_dir.mkdir(parents=True, exist_ok=True)
        orig_path = q_dir / "original.jpg"
        if not orig_path.exists():
            img = row.get("decoded_image") or row.get("image")
            if hasattr(img, "save"):
                img.save(str(orig_path))

        q_info[qid] = {
            "question": question, "options_str": options_str,
            "answer": answer, "skill_text": skill_text, "skill_id": skill_id,
            "orig_path": orig_path, "mc": mc, "answer_kind": answer_kind,
        }
        print(f"Q{qid}: skill={skill_id}, type={'MC' if mc else 'NUM'}, gt={answer}")

    all_rounds: list[dict[str, dict]] = []
    parse_none = {"a": 0, "b": 0}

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

            orig_b64 = base64.b64encode(info["orig_path"].read_bytes()).decode()
            gt = info["answer"]
            mc = info["mc"]

            # ── A: question + image → answer-only ──
            a_prompt = PROMPT_A.format(
                question=info["question"][:500],
                options=info["options_str"][:300],
                answer_kind=info["answer_kind"],
            )
            a_messages = [{"role": "user", "content": [
                {"type": "text", "text": a_prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
            ]}]
            a_resp = client.chat(a_messages, temperature=0.0, max_tokens=64)
            a_text = (a_resp.get("reasoning_content", "") + "\n" + a_resp.get("content", "")).strip()
            a_pred = parse_answer(a_text, mc)
            if a_pred is None:
                parse_none["a"] += 1

            # ── B: skill card + question + image → answer-only ──
            b_prompt = PROMPT_B.format(
                skill_text=info["skill_text"],
                question=info["question"][:500],
                options=info["options_str"][:300],
                answer_kind=info["answer_kind"],
            )
            b_messages = [{"role": "user", "content": [
                {"type": "text", "text": b_prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
            ]}]
            b_resp = client.chat(b_messages, temperature=0.0, max_tokens=64)
            b_text = (b_resp.get("reasoning_content", "") + "\n" + b_resp.get("content", "")).strip()
            b_pred = parse_answer(b_text, mc)
            if b_pred is None:
                parse_none["b"] += 1

            a_ok = answer_matches(a_pred, gt)
            b_ok = answer_matches(b_pred, gt)

            round_data[qid] = {
                "a_pred": a_pred, "b_pred": b_pred,
                "a_correct": a_ok, "b_correct": b_ok,
                "b_rescue": b_ok and not a_ok,
                "b_hurt": a_ok and not b_ok,
                "a_raw": a_text[:200],
                "b_raw": b_text[:200],
                "a_parse_none": a_pred is None,
                "b_parse_none": b_pred is None,
            }

            a_s = "Y" if a_ok else ("?" if a_pred is None else "N")
            b_s = "Y" if b_ok else ("?" if b_pred is None else "N")
            flags = []
            if b_ok and not a_ok: flags.append("B>A")
            if a_ok and not b_ok: flags.append("B-HURT")
            print(f"    A={a_s} B={b_s}  (a={a_pred}, b={b_pred}, gt={gt})"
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
        mc = q_info[qid]["mc"]

        b_rescue_n = sum(all_rounds[r][qid]["b_rescue"] for r in range(n_rounds))
        b_hurt_n = sum(all_rounds[r][qid]["b_hurt"] for r in range(n_rounds))
        a_n = sum(all_rounds[r][qid]["a_correct"] for r in range(n_rounds))
        b_n = sum(all_rounds[r][qid]["b_correct"] for r in range(n_rounds))

        summary[qid] = {
            "gt": gt, "skill": q_info[qid]["skill_id"], "mc": mc,
            "a_n": a_n, "b_n": b_n,
            "b_rescue": b_rescue_n, "b_hurt": b_hurt_n,
            "stable_b_rescue": b_rescue_n >= 2,
            "stable_b_hurt": b_hurt_n >= 2,
        }

    print(f"\n{'QID':>5} {'TYPE':>4} {'SKILL':>18} {'GT':>4} "
          f"{'A':>3} {'B':>3} {'res':>4} {'hrt':>4} {'net':>4} {'sB-r':>5} {'sB-h':>5}")
    print("-" * 70)

    tot = {"rescue": 0, "hurt": 0, "stable_rescue": 0, "stable_hurt": 0}
    for qid in qids:
        if qid not in summary:
            continue
        s = summary[qid]
        net = s["b_rescue"] - s["b_hurt"]
        print(f"Q{qid:>4} {'MC' if s['mc'] else 'NUM':>4} {s['skill']:>18} {s['gt']:>4} "
              f"{s['a_n']:>3} {s['b_n']:>3} "
              f"{s['b_rescue']:>4} {s['b_hurt']:>4} {net:>+4} "
              f"{'Y' if s['stable_b_rescue'] else '':>5} "
              f"{'Y' if s['stable_b_hurt'] else '':>5}")
        tot["rescue"] += s["b_rescue"]
        tot["hurt"] += s["b_hurt"]
        if s["stable_b_rescue"]: tot["stable_rescue"] += 1
        if s["stable_b_hurt"]: tot["stable_hurt"] += 1

    total_calls = len(q_info) * n_rounds
    print(f"\nParse quality ({total_calls} calls each):")
    print(f"  A parse_none: {parse_none['a']}/{total_calls}")
    print(f"  B parse_none: {parse_none['b']}/{total_calls}")
    print(f"\nRound-instances: rescue={tot['rescue']}, hurt={tot['hurt']}, "
          f"net={tot['rescue']-tot['hurt']:+d}")
    print(f"Stable (≥2/{n_rounds}): rescue={tot['stable_rescue']}, "
          f"hurt={tot['stable_hurt']}, net={tot['stable_rescue']-tot['stable_hurt']:+d}")

    net = tot["stable_rescue"] - tot["stable_hurt"]
    if tot["stable_rescue"] == 0:
        verdict = "STOP: zero stable rescues"
    elif net <= 0:
        verdict = f"STOP: net≤0 (rescue={tot['stable_rescue']}, hurt={tot['stable_hurt']})"
    elif tot["stable_rescue"] >= 2:
        verdict = f"CONTINUE: positive signal (rescue={tot['stable_rescue']}, hurt={tot['stable_hurt']}, net={net:+d})"
    else:
        verdict = f"MARGINAL: rescue={tot['stable_rescue']}, hurt={tot['stable_hurt']}"
    print(f"\nVerdict: {verdict}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds, "n_questions": len(summary),
        "parse_none": parse_none, "totals": tot, "verdict": verdict,
        "per_question": summary,
        "raw_rounds": [{qid: d for qid, d in rd.items()} for rd in all_rounds],
    }
    out_path = RESULT_DIR / "step23d_summary.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("qids", nargs="*", default=PILOT_QIDS)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    client = QwenClient(model="qwen3-vl-flash")
    run_pilot(args.qids, client, n_rounds=args.rounds)
