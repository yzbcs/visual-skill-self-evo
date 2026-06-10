"""
Step24: path_on_grid / graph_from_image Preflight Audit.

Scan MathVision-Mini for questions that can be converted to
graph_from_image schema (nodes/edges/start/target/rules).

Gate: need 3+ convertible questions beyond Q92, or stop.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
BASELINE_FILE = ROOT / "results" / "mathvision_mini_full" / "full_pilot.jsonl"
RESULT_DIR = ROOT / "results" / "path_on_grid_preflight"

sys.path.insert(0, str(PROJECT))


# ── Hand-annotated classification ───────────────────────────────────────
# After scanning all 67 keyword hits, manually classify each.

ANNOTATIONS = {
    # === CLEARLY CONVERTIBLE: grid + arrows/paths, count paths/routes ===
    "92": {
        "type": "grid_path_count",
        "convertible": True,
        "fields": ["nodes=3x3_grid", "start=TL", "target=BR", "edges=right+down_arrows", "task=count_paths"],
        "unified_schema": True,
        "notes": "3x3 grid, mouse to cheese, arrows show directions. Classic DP path count.",
    },
    "1301": {
        "type": "grid_path_count",
        "convertible": True,
        "fields": ["nodes=4x4_grid", "start=TL", "target=BR", "edges=king_moves_8dir", "task=count_shortest_routes"],
        "unified_schema": True,
        "notes": "4x4 grid, king moves (8 directions), shortest routes. Same schema as Q92.",
    },
    "295": {
        "type": "graph_connectivity",
        "convertible": True,
        "fields": ["nodes=islands", "edges=bridges", "task=min_bridges_to_disconnect"],
        "unified_schema": True,
        "notes": "10 islands, 15 bridges, min bridges to close for no path. Graph cut problem.",
    },
    "1335": {
        "type": "graph_path_sum",
        "convertible": True,
        "fields": ["nodes=labeled_cells", "edges=directed_arrows", "start=A", "target=B", "task=count_distinct_path_sums"],
        "unified_schema": True,
        "notes": "Go from A to B along arrows, count distinct sums. Directed graph + values.",
    },
    "739": {
        "type": "grid_shortest_path",
        "convertible": True,
        "fields": ["nodes=parking_grid", "start=S", "target=F", "edges=adjacent_no_car", "task=identify_shortest_route"],
        "unified_schema": True,
        "notes": "Parking lot, move S to F avoiding cars, shortest route. Grid with obstacles.",
    },
    "33": {
        "type": "grid_navigation",
        "convertible": True,
        "fields": ["nodes=grid_cells", "edges=arrow_directions", "start=home", "target=ladybird", "task=follow_path"],
        "unified_schema": True,
        "notes": "Ant walks along arrow directions. Follow path on grid.",
    },
    "117": {
        "type": "graph_ordering",
        "convertible": True,
        "fields": ["nodes=persons", "edges=shorter_than_arrows", "task=find_tallest"],
        "unified_schema": True,
        "notes": "Directed graph: arrows show who is shorter. Find partial order.",
    },
    "78": {
        "type": "grid_path_follow",
        "convertible": True,
        "fields": ["nodes=path_junctions", "edges=path_segments", "start=dog", "target=bone", "task=match_path_to_turns"],
        "unified_schema": True,
        "notes": "Dog follows black line, 3R+2L turns. Match path to description.",
    },
    "537": {
        "type": "grid_path_follow",
        "convertible": True,
        "fields": ["nodes=path_junctions", "edges=road_segments", "start=S", "task=identify_path_from_description"],
        "unified_schema": True,
        "notes": "Bike follows turns at crossings. Identify which map matches.",
    },
    "767": {
        "type": "graph_route_length",
        "convertible": True,
        "fields": ["nodes=stops", "edges=bus_route_segments", "task=compute_unknown_segment_length"],
        "unified_schema": True,
        "notes": "4 circular bus routes, known lengths, find unknown segment.",
    },

    # === MARGINAL: has graph elements but not cleanly path_on_grid ===
    "118": {
        "type": "coloring_connectivity",
        "convertible": False,
        "fields": [],
        "unified_schema": False,
        "notes": "Color houses so Maia can walk. Graph coloring + connectivity, not pure path count.",
    },
    "293": {
        "type": "grid_coloring",
        "convertible": False,
        "fields": [],
        "unified_schema": False,
        "notes": "5x5 grid, flip colors, not path counting.",
    },
    "210": {
        "type": "grid_collinear",
        "convertible": False,
        "fields": [],
        "unified_schema": False,
        "notes": "Grid points, count collinear triples. Not path/graph.",
    },
    "675": {
        "type": "graph_completion",
        "convertible": False,
        "fields": [],
        "unified_schema": False,
        "notes": "Missing hexagon in road network. Pattern matching, not algorithmic.",
    },

    # === NOT CONVERTIBLE: wrong meaning of "graph"/"path"/"arrow" ===
    # "graph" = function graph, not network graph
    # "arrow" = scoring arrow, direction indicator, etc.
    # "path" = geometric path, trajectory, not network path
}


def load_baseline() -> dict:
    results = {}
    if not BASELINE_FILE.exists():
        return results
    with open(BASELINE_FILE, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            results[str(row["question_id"])] = row
    return results


def run_audit():
    ds = load_from_disk(str(DATA_DIR))
    baseline = load_baseline()

    print("=" * 80)
    print("STEP24: graph_from_image PREFLIGHT AUDIT")
    print("=" * 80)

    # Count convertible
    convertible = {qid: a for qid, a in ANNOTATIONS.items() if a["convertible"]}
    not_convertible = {qid: a for qid, a in ANNOTATIONS.items() if not a["convertible"]}

    print(f"\nConvertible: {len(convertible)} questions")
    print(f"Not convertible: {len(not_convertible)} questions")

    # Print convertible table
    print(f"\n{'QID':>5} {'Type':>22} {'BL':>6} {'Schema':>7} Fields")
    print("-" * 80)

    convertible_with_bl = []
    for qid in sorted(convertible.keys(), key=lambda x: int(x)):
        a = convertible[qid]
        bl = baseline.get(qid, {})
        bl_s = "OK" if bl.get("correct") else "WRONG"

        print(f"Q{qid:>4} {a['type']:>22} {bl_s:>6} {'YES' if a['unified_schema'] else 'NO':>7} "
              f"{', '.join(a['fields'][:3])}")

        if bl.get("correct") is False:
            convertible_with_bl.append(qid)

    print(f"\nConvertible + baseline WRONG: {len(convertible_with_bl)}")
    print(f"  QIDs: {convertible_with_bl}")

    # Schema fit analysis
    print(f"\n{'='*80}")
    print("SCHEMA FIT ANALYSIS")
    print(f"{'='*80}")

    # Group by task type
    by_task = {}
    for qid, a in convertible.items():
        task = a["type"]
        if task not in by_task:
            by_task[task] = []
        by_task[task].append(qid)

    for task, qids in sorted(by_task.items()):
        bl_wrong = [q for q in qids if not baseline.get(q, {}).get("correct", True)]
        print(f"\n  {task}: {len(qids)} questions ({len(bl_wrong)} baseline-wrong)")
        for qid in qids:
            bl_s = "OK" if baseline.get(qid, {}).get("correct") else "WRONG"
            print(f"    Q{qid} [{bl_s}]")

    # Unified schema check
    unified = [qid for qid, a in convertible.items() if a["unified_schema"]]
    print(f"\n{'='*80}")
    print(f"UNIFIED SCHEMA FIT: {len(unified)}/{len(convertible)} convertible questions")
    print(f"{'='*80}")

    # Core schema: nodes, edges (directed/undirected), start, target, task
    print("""
Core schema for graph_from_image:
  {
    "nodes": [...],
    "edges": [{"from": ..., "to": ..., "directed": bool, "weight": ...}],
    "start": ...,
    "target": ...,
    "task": "count_paths" | "shortest_path" | "connectivity" | "path_sum" | ...
    "blocked": [...],
    "rules": "..."
  }
""")

    # Verdict
    print(f"{'='*80}")
    print("VERDICT")
    print(f"{'='*80}")

    if len(convertible) < 3:
        print("STOP: fewer than 3 convertible questions, not enough for train/test")
    elif len(convertible_with_bl) < 2:
        print("STOP: fewer than 2 convertible baseline-wrong questions, no rescue target")
    else:
        print(f"CONTINUE: {len(convertible)} convertible, {len(convertible_with_bl)} baseline-wrong")
        print(f"  Next step: design extraction probe for core schema")
        print(f"  Priority candidates: {convertible_with_bl}")

    # Save
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_convertible": len(convertible),
        "n_not_convertible": len(not_convertible),
        "n_baseline_wrong_convertible": len(convertible_with_bl),
        "convertible_qids": convertible_with_bl,
        "annotations": ANNOTATIONS,
    }
    out_path = RESULT_DIR / "step24_preflight.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    run_audit()
