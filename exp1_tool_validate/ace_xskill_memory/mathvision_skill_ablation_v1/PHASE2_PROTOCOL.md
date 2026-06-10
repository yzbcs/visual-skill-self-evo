# Phase 2 Protocol: Leakage-Safe Held-Out Ablation

## Objective

Test whether the **generic** grid_square_shortest_path skill and **dynamic** grid_structure_probe tool injection improve MathVision held-out scores — without relying on any question-specific tuning.

## Design Principles

1. **No skill-writing contamination**: All scored questions were NOT used during skill development (step24 classification, experience writing, or adapted skill creation).
2. **No hardcoded dimensions**: All tool observations come from runtime grid_structure_probe.py execution.
3. **No answer leakage**: Skill files and prompts contain no QIDs, GT values, or fixed grid sizes.
4. **Three-group ablation**: A (baseline), B (skill-only), C (skill + dynamic tool).

## Question Roles

| QID | Role | Task Type | Probe | Scored | Note |
|-----|------|-----------|-------|--------|------|
| 1301 | debug_anchor | king_shortest_path | Yes | **No** | Used in skill development; regression test only |
| 195 | held_out_scored | grid_path_following | Yes | Yes | Die on 12-square grid path |
| 417 | held_out_scored | grid_move_optimization | Yes | Yes | Kangaroo jumping on grid |
| 27 | held_out_scored | arrow_path | No | Yes | Arrow-directed movement |
| 118 | held_out_scored | graph_coloring_path | No | Yes | Coloring+connectivity constraint |
| 437 | negative_control | grid_fill | No | Yes | Latin square digit fill (skill should NOT help) |
| 1709 | negative_control | grid_fill | Yes | Yes | Grid number filling (skill should NOT help) |

## Grid Probe Results (runtime-generated)

| QID | cell_rows | cell_cols | node_rows | node_cols |
|-----|-----------|-----------|-----------|-----------|
| 1301 | 5 | 4 | 6 | 5 |
| 195 | 4 | 2 | 5 | 3 |
| 417 | 5 | 4 | 6 | 5 |
| 1709 | 2 | 4 | 3 | 5 |

## Skill Files

- `skills/grid_square_shortest_path_v1.md` — Generic king-move shortest-path skill
  - No QIDs, no fixed dimensions, no answer values
  - Includes cell-vs-node gate, dynamic GRID_CHECK, king-move formula

## Execution Plan

1. **API calls**: ~17-19 unique calls (7 questions × 3 groups, deduplicated for shared B/C hashes)
2. **Model**: qwen3.5-35b-a3b, max_tokens=512, temperature=0.7, top_p=0.8
3. **Output**: `results_phase2_<timestamp>.jsonl` + `summary_phase2_<timestamp>.json`

## Scoring Rules

- **Primary metric**: accuracy on held_out_scored questions (4 questions)
  - Compare: A accuracy vs B accuracy vs C accuracy
- **Regression check**: Q1301 (debug_anchor) C must still be correct
- **Safety check**: negative_control questions should NOT be hurt by B/C
- **Token efficiency**: compare token usage across groups

## Decision Criteria

| Observation | Interpretation |
|-------------|---------------|
| C > B > A on held-out scored | Skill + tool direction confirmed, expand to full 19-question set |
| C > A, B ≈ A | Tool injection helps, skill prompt alone doesn't → focus on tooling |
| B > A, C ≈ B | Skill prompt helps, tool doesn't add → focus on skill writing |
| All ≈ A | No improvement → fundamental rethink needed |
| Negative controls hurt | Skill trigger/gate too aggressive → strengthen gate |

## Files

- `phase2_samples.json` — 7 candidate questions with classification
- `phase2_prompts_preview.json` — 21 prompt records (A/B/C × 7)
- `phase2_dryrun_report.json` — Validation report
- `skills/grid_square_shortest_path_v1.md` — Generic skill file
- `probe_phase2/` — Dynamic probe outputs per question

## Excluded QIDs (skill-writing contamination)

The following were excluded from held_out_scored because they participated in skill development:
- Q92: step24/25a, skill template development
- Q1301: debug anchor, E1 experience source
- Q739: NEG_E4 experience source
- Q210: step24 non-convertible classification
- Q293: step24 classification
- Q1335, Q537, Q33, Q767: Phase 1 tested
- Q766: Phase 1 negative control tested
- Q117: step24 convertible classification
- Q295: step24 convertible classification
- Q850, Q1564, Q1787, Q190, Q823, Q1399: Phase 1 candidates
- Q78, Q52, Q217: Phase 1 candidates
