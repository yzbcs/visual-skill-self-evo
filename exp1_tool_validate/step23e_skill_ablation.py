"""
Step23e: Skill Card Ablation — Content vs Format vs Generic.

4 groups on Q92 + control questions:
  A: baseline answer-only
  G: generic reasoning card ("identify givens, solve step by step, output answer")
  R: irrelevant skill card (stacking_order on grid path question)
  B: relevant grid_path_count skill card

Metrics:
  format rescue: A parse_none → other parsed
  reasoning rescue: A parsed wrong → other correct
  content advantage: B > G > R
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
RESULT_DIR = ROOT / "results" / "reasoning_skill_ablation_23e"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.reasoning_skill_schema import format_skill_card
from utils.qwen_client import QwenClient

PILOT_QIDS = [
    "92",   # primary: grid path, 23d A=parse_none B=3/3 correct
    "90",   # MC control
    "126",  # NUM control (ribbon fold)
]

GENERIC_CARD = """\
Reasoning Skill: General Problem Solving

WHEN TO USE: Any visual math problem.

STEPS:
1. Identify all given information from the image and question.
2. Identify what the question is asking.
3. Solve step by step silently.
4. Output your final answer.

OUTPUT: The answer only."""

IRRELEVANT_CARD = """\
Reasoning Skill: Stacking Order

WHEN TO USE: Objects (cards, sticks, sheets) stacked on top of each other.

CORE IDEA: Identify overlap/coverage relationships to determine stacking order.

STEPS:
1. List all objects in the image.
2. For each pair, determine which covers the other.
3. Build a partial order from pairwise overlaps.
4. Read the ordering according to what the question asks.

AVOID:
- Don't confuse 'placed first' with 'topmost'.
- Don't assume visual position equals stacking order.

OUTPUT: Ordered list, then map to the question's ask."""

RELEVANT_CARD = """\
Reasoning Skill: Grid Path Count

WHEN TO USE: A grid with arrows showing allowed directions. How many paths from start to end?

CORE IDEA: Dynamic programming — for each cell, ways to reach it = sum of ways from predecessors.

STEPS:
1. Identify grid dimensions and allowed move directions.
2. Label start (S) and end (E) positions.
3. Initialize: S cell has 1 way.
4. Fill each cell: sum path counts from all predecessor cells.
5. Value at E = total distinct paths.

AVOID:
- Don't enumerate paths for grids > 2×2 — use DP.
- Don't forget arrow direction constraints.
- Don't double-count.

OUTPUT: Single number: total distinct paths."""


GROUPS = {
    "A": None,           # baseline, no card
    "G": GENERIC_CARD,
    "R": IRRELEVANT_CARD,
    "B": RELEVANT_CARD,
}


def is_mc(gt: str) -> bool:
    return gt.strip().upper() in {"A", "B", "C", "D", "E"}


def parse_answer(text: str, mc: bool) -> str | None:
    m = re.search(r"ANSWER:\s*([A-Ea-e]|-?\d+(?:\.\d+)?)\b", text)
    if m:
        return _norm(m.group(1), mc)
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and "answer" in obj:
            return _norm(str(obj["answer"]), mc)
    except json.JSONDecodeError:
        pass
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


def load_question(qid: str) -> dict | None:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row.get("id", "")) == qid:
            return row
    return None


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
            "answer": answer, "mc": mc, "answer_kind": answer_kind,
            "orig_path": orig_path,
        }
        print(f"Q{qid}: type={'MC' if mc else 'NUM'}, gt={answer}")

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
            orig_b64 = base64.b64encode(info["orig_path"].read_bytes()).decode()
            gt = info["answer"]
            mc = info["mc"]

            for group, card in GROUPS.items():
                # Build prompt
                base = (
                    f"{info['question'][:500]}\n"
                    f"Options: {info['options_str'][:300]}\n\n"
                    f"Return exactly one line and nothing else:\n"
                    f"ANSWER: <{info['answer_kind']}>"
                )
                if card:
                    prompt = f"{card}\n\n---\n{base}"
                else:
                    prompt = base

                messages = [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{orig_b64}"}},
                ]}]
                resp = client.chat(messages, temperature=0.0, max_tokens=64)
                text = (resp.get("reasoning_content", "") + "\n" + resp.get("content", "")).strip()
                pred = parse_answer(text, mc)
                ok = answer_matches(pred, gt)

                round_data[f"{qid}_{group}"] = {
                    "pred": pred, "correct": ok, "parse_none": pred is None,
                    "raw": text[:200],
                }

                s = "Y" if ok else ("?" if pred is None else "N")
                print(f"  Q{qid} {group}: {s} (pred={pred}, gt={gt})")

        all_rounds.append(round_data)

    # ── Aggregate ──
    print(f"\n{'='*60}")
    print(f"AGGREGATE ({n_rounds} rounds)")
    print(f"{'='*60}")

    print(f"\n{'QID':>5} {'GT':>4} │ {'A':>5} {'G':>5} {'R':>5} {'B':>5} │ "
          f"{'A?':>3} {'G?':>3} {'R?':>3} {'B?':>3}")
    print("-" * 65)

    for qid in qids:
        if qid not in q_info:
            continue
        gt = q_info[qid]["answer"]
        row = {}
        for g in "AGRB":
            key = f"{qid}_{g}"
            ok_n = sum(all_rounds[r][key]["correct"] for r in range(n_rounds))
            none_n = sum(all_rounds[r][key]["parse_none"] for r in range(n_rounds))
            row[g] = {"ok_n": ok_n, "none_n": none_n}

        print(f"Q{qid:>4} {gt:>4} │ "
              f"{row['A']['ok_n']:>2}/3 {row['G']['ok_n']:>2}/3 "
              f"{row['R']['ok_n']:>2}/3 {row['B']['ok_n']:>2}/3 │ "
              f"{row['A']['none_n']:>3} {row['G']['none_n']:>3} "
              f"{row['R']['none_n']:>3} {row['B']['none_n']:>3}")

    # Detailed analysis for Q92
    print(f"\n{'='*60}")
    print(f"Q92 ABLATION DETAIL")
    print(f"{'='*60}")

    # Per-round Q92
    print(f"\n{'Round':>5} │ {'A':>8} {'G':>8} {'R':>8} {'B':>8}")
    print("-" * 50)
    for rnd in range(n_rounds):
        vals = []
        for g in "AGRB":
            key = f"92_{g}"
            d = all_rounds[rnd][key]
            if d["parse_none"]:
                vals.append("NONE")
            elif d["correct"]:
                vals.append(f"✓ {d['pred']}")
            else:
                vals.append(f"✗ {d['pred']}")
        print(f"  {rnd+1:>3} │ {vals[0]:>8} {vals[1]:>8} {vals[2]:>8} {vals[3]:>8}")

    # Format rescue
    a_none_q92 = sum(all_rounds[r]["92_A"]["parse_none"] for r in range(n_rounds))
    g_none_q92 = sum(all_rounds[r]["92_G"]["parse_none"] for r in range(n_rounds))
    r_none_q92 = sum(all_rounds[r]["92_R"]["parse_none"] for r in range(n_rounds))
    b_none_q92 = sum(all_rounds[r]["92_B"]["parse_none"] for r in range(n_rounds))

    a_ok_q92 = sum(all_rounds[r]["92_A"]["correct"] for r in range(n_rounds))
    g_ok_q92 = sum(all_rounds[r]["92_G"]["correct"] for r in range(n_rounds))
    r_ok_q92 = sum(all_rounds[r]["92_R"]["correct"] for r in range(n_rounds))
    b_ok_q92 = sum(all_rounds[r]["92_B"]["correct"] for r in range(n_rounds))

    print(f"\nFormat rescue (Q92 parse_none → parsed):")
    print(f"  A: {a_none_q92}/3 none  G: {g_none_q92}/3  R: {r_none_q92}/3  B: {b_none_q92}/3")
    print(f"\nReasoning rescue (Q92 correct):")
    print(f"  A: {a_ok_q92}/3  G: {g_ok_q92}/3  R: {r_ok_q92}/3  B: {b_ok_q92}/3")

    # Verdict
    print(f"\nContent advantage analysis:")
    if b_ok_q92 > max(g_ok_q92, r_ok_q92):
        print(f"  B ({b_ok_q92}/3) > max(G={g_ok_q92}, R={r_ok_q92}): CONTENT MATTERS")
    elif b_ok_q92 >= g_ok_q92 and b_ok_q92 >= r_ok_q92 and b_ok_q92 > a_ok_q92:
        print(f"  B ≥ G and B ≥ R, but not strictly >: PARTIAL CONTENT SIGNAL")
    elif g_ok_q92 >= b_ok_q92:
        print(f"  G ({g_ok_q92}/3) ≥ B ({b_ok_q92}/3): FORMAT/GENERIC EFFECT, NOT CONTENT")
    else:
        print(f"  Mixed results: no clear pattern")

    # Save
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_rounds": n_rounds,
        "q92_detail": {
            "a_ok": a_ok_q92, "g_ok": g_ok_q92,
            "r_ok": r_ok_q92, "b_ok": b_ok_q92,
            "a_none": a_none_q92, "g_none": g_none_q92,
            "r_none": r_none_q92, "b_none": b_none_q92,
        },
        "raw_rounds": [{k: v for k, v in rd.items()} for rd in all_rounds],
    }
    out_path = RESULT_DIR / "step23e_summary.json"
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
