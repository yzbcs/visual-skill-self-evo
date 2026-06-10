"""
Step16: Card layer-order stress test.

Phase 1: Filter 114 questions by keywords in question text.
Phase 2: Run card_layer_scratchpad tool-only (no VLM) on candidates.
Phase 3: Report which questions have viable tool output.

Does NOT run VLM or produce final answers. Only tests tool viability.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
SOURCE_FILE = ROOT / "results" / "mathvision_mini_subset" / "full_pilot.jsonl"
RESULT_DIR = ROOT / "results" / "mathvision_card_layer_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.card_layer_scratchpad import build_card_layer_scratchpad


# Phase 1 filter keywords
KEYWORDS = [
    "card", "cards",
    "square pieces", "square piece",
    "on top of each other",
    "on top of one another",
    "collected",
    "stack", "stacked", "stacking",
    "overlap", "overlapping", "overlapped",
    "layer", "layered", "layers",
    "pile", "piled",
    "placed on top",
    "one on top",
    "placed over",
    "cover", "covering", "covered",
    "occlusion", "occluded",
    "order",  # broad but useful as secondary signal
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def keyword_filter(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Phase 1: filter questions containing card/stack/overlap keywords."""
    candidates = []
    for row in rows:
        question = (row.get("question") or "").lower()
        matched_keywords = [kw for kw in KEYWORDS if kw in question]
        # "order" alone is too broad; require at least one other keyword
        if matched_keywords == ["order"]:
            continue
        if matched_keywords:
            row["_matched_keywords"] = matched_keywords
            candidates.append(row)
    return candidates


def assess_tool_viability(tool_result: dict[str, Any], expected_n_cards: int = 5) -> dict[str, Any]:
    """Phase 2: assess whether tool output is viable for answer computation."""
    if not tool_result.get("success"):
        return {"viable": False, "reason": f"tool_failed: {tool_result.get('reason', 'unknown')}"}

    order = tool_result.get("candidate_order", [])
    n_cards_in_order = len(order)
    relations = tool_result.get("pairwise_relations", [])
    confidence = tool_result.get("order_confidence", "unknown")

    # Check: order should have the expected number of cards
    if n_cards_in_order != expected_n_cards:
        return {
            "viable": False,
            "reason": f"wrong_n_cards: {n_cards_in_order} != {expected_n_cards}",
            "order": order,
            "confidence": confidence,
        }

    # Check: confidence should not be ambiguous
    if confidence == "ambiguous":
        return {
            "viable": False,
            "reason": "ambiguous_order",
            "order": order,
            "confidence": confidence,
        }

    # Check: all cards in order should have pairwise relations
    cards_with_upper = {rel["upper"] for rel in relations}
    cards_with_lower = {rel["lower"] for rel in relations}
    cards_in_relations = cards_with_upper | cards_with_lower
    cards_in_order = set(order)
    missing_cards = cards_in_order - cards_in_relations

    # Allow the top card to have no "lower" relation (no card above it)
    # and the bottom card to have no "upper" relation
    top_card = order[0] if order else None
    bottom_card = order[-1] if order else None
    uncovered = missing_cards - {top_card}
    if uncovered:
        return {
            "viable": False,
            "reason": f"missing_relations_for: {sorted(uncovered)}",
            "order": order,
            "confidence": confidence,
        }

    # Check: pairwise coverage
    n = len(order)
    total_pairs = n * (n - 1) // 2
    relation_pairs = {(rel["upper"], rel["lower"]) for rel in relations}
    # Count ordered pairs (both directions)
    ordered = sum(
        1 for i, a in enumerate(order) for b in order[i + 1:]
        if (a, b) in relation_pairs or (b, a) in relation_pairs
    )
    coverage = ordered / max(total_pairs, 1)

    return {
        "viable": True,
        "reason": "ok",
        "order": order,
        "confidence": confidence,
        "n_relations": len(relations),
        "pair_coverage": round(coverage, 2),
    }


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_FILE)
    parser.add_argument("--skip-filter", action="store_true",
                        help="Skip keyword filter, run tool on ALL 114 questions")
    parser.add_argument("--n-cards", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR / "stress_test")
    parser.add_argument("--scratchpad-dir", type=Path, default=RESULT_DIR / "stress_test_scratchpads")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.scratchpad_dir.mkdir(parents=True, exist_ok=True)

    source_rows = load_jsonl(args.source)
    ds = load_from_disk(str(DATA_DIR))
    by_id = {str(row["id"]): row for row in ds}

    # Phase 1: keyword filter
    if args.skip_filter:
        candidates = source_rows
        print(f"Phase 1: SKIP keyword filter, using all {len(candidates)} questions")
    else:
        candidates = keyword_filter(source_rows)
        print(f"Phase 1: keyword filter -> {len(candidates)}/{len(source_rows)} candidates")
        for row in candidates:
            print(f"  Q{row['question_id']}: {row.get('_matched_keywords', [])}")

    # Phase 2: tool-only pass
    print(f"\nPhase 2: running tool on {len(candidates)} candidates...")
    t0 = time.time()
    results = []

    for idx, row in enumerate(candidates, start=1):
        qid = str(row["question_id"])
        item = by_id.get(qid)
        if item is None:
            print(f"  [{idx}/{len(candidates)}] Q{qid}: NOT IN DATASET, skipping")
            continue

        work_dir = args.scratchpad_dir / qid
        work_dir.mkdir(parents=True, exist_ok=True)
        original_path = work_dir / "current.jpg"
        scratchpad_path = work_dir / "card_layer_scratchpad.png"
        item["decoded_image"].convert("RGB").save(original_path, "JPEG", quality=95)

        tool_result = build_card_layer_scratchpad(
            original_path, scratchpad_path, expected_n_cards=args.n_cards,
        )

        viability = assess_tool_viability(tool_result, args.n_cards)

        record = {
            "question_id": qid,
            "subject": row.get("subject"),
            "question": (row.get("question") or "")[:200],
            "baseline_prediction": row.get("prediction"),
            "baseline_correct": row.get("correct"),
            "tool_success": tool_result.get("success", False),
            "tool_order": tool_result.get("candidate_order", []),
            "tool_confidence": tool_result.get("order_confidence"),
            "tool_n_cards": len(tool_result.get("candidate_order", [])),
            "tool_n_relations": len(tool_result.get("pairwise_relations", [])),
            "viability": viability,
            "matched_keywords": row.get("_matched_keywords", []),
        }
        results.append(record)

        viable_tag = "VIABLE" if viability["viable"] else f"NO ({viability['reason'][:40]})"
        print(
            f"  [{idx}/{len(candidates)}] Q{qid}: {viable_tag} "
            f"order={tool_result.get('candidate_order', [])} "
            f"conf={tool_result.get('order_confidence')} "
            f"n_rel={len(tool_result.get('pairwise_relations', []))}"
        )

    # Phase 3: summary
    n_tool_success = sum(1 for r in results if r["tool_success"])
    n_viable = sum(1 for r in results if r["viability"]["viable"])
    n_baseline_wrong = sum(1 for r in results if not r.get("baseline_correct"))
    n_viable_and_wrong = sum(
        1 for r in results
        if r["viability"]["viable"] and not r.get("baseline_correct")
    )

    summary = {
        "total_source": len(source_rows),
        "keyword_candidates": len(candidates),
        "tool_success": n_tool_success,
        "viable": n_viable,
        "baseline_wrong": n_baseline_wrong,
        "viable_and_baseline_wrong": n_viable_and_wrong,
        "runtime_seconds": round(time.time() - t0, 1),
        "viable_questions": [
            {
                "qid": r["question_id"],
                "order": r["tool_order"],
                "confidence": r["tool_confidence"],
                "coverage": r["viability"].get("pair_coverage"),
                "baseline_correct": r.get("baseline_correct"),
            }
            for r in results if r["viability"]["viable"]
        ],
    }

    summary_path = args.output_dir / "stress_test_summary.json"
    detail_path = args.output_dir / "stress_test_detail.jsonl"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(detail_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nPhase 3: Summary")
    print(f"  keyword candidates: {len(candidates)}/{len(source_rows)}")
    print(f"  tool_success:       {n_tool_success}/{len(candidates)}")
    print(f"  viable:             {n_viable}/{len(candidates)}")
    print(f"  baseline_wrong:     {n_baseline_wrong}/{len(candidates)}")
    print(f"  viable AND wrong:   {n_viable_and_wrong} (potential HELP targets)")
    print(f"\n  Summary: {summary_path}")
    print(f"  Detail:  {detail_path}")
    print(f"  Runtime: {summary['runtime_seconds']}s")


if __name__ == "__main__":
    main()
