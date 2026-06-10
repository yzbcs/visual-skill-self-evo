# Phase 2 Protocol V2: Leakage-Safe Held-Out Ablation

## Objective

Test whether **task-matched skills** and **dynamic tool injection** improve MathVision held-out scores — without relying on question-specific tuning or debug anchors.

## Changes from V1

1. **Split skills**: Each task type gets its own skill, not a one-size-fits-all king-move skill
2. **Split tool templates**: Different tool injection formats per task (grid_dimensions, king_path_grid, occupancy_grid, die_path_shape)
3. **Q118 removed** (was in step24 preflight) → replaced by Q1696 (trees + paths + region partition)
4. **Q195** gets die_orientation_path skill, NOT king-move skill; tool_supported=False (current tool cannot extract die path shape)
5. **Negative controls** use skill_applicable=False; no path skills injected
6. **Extra validation**: skill files checked for QID/GT/size leakage, cross-injection checks

## Question Roles

| QID | Role | Task Type | Skill | Tool Template | Tool Supported | Scored |
|-----|------|-----------|-------|---------------|----------------|--------|
| 1301 | debug_anchor | king_shortest_path | grid_square_shortest_path | king_path_grid | Yes | **No** |
| 195 | held_out_scored | die_orientation_path | die_orientation_path | die_path_shape | **No** | Yes |
| 417 | held_out_scored | grid_occupancy_optimization | grid_occupancy_optimization | occupancy_grid | Yes | Yes |
| 27 | held_out_scored | arrow_path | arrow_path | — | — | Yes |
| 1696 | held_out_scored | visual_region_partition | *(none)* | — | — | Yes |
| 437 | negative_control_gate | grid_fill | *(none)* | — | — | Yes |
| 1709 | negative_control_gate | grid_fill | *(none)* | grid_dimensions | Yes | Yes |

## Skill Files

| File | Applicable To |
|------|---------------|
| `skills/grid_square_shortest_path_v1.md` | Q1301 (debug anchor) |
| `skills/die_orientation_path_v1.md` | Q195 |
| `skills/grid_occupancy_optimization_v1.md` | Q417 |
| `skills/grid_dimensions_v1.md` | Generic visual grid structure |
| `skills/arrow_path` (inline) | Q27 |

All skill files verified: no QID, GT, fixed dimensions, or answer leakage.

## Tool Injection Templates

| Template | Content |
|----------|---------|
| grid_dimensions | horizontal/vertical lines, cell/node rows/cols only |
| king_path_grid | grid_dimensions + start_square + target_square |
| occupancy_grid | grid_dimensions + occupancy extraction hint |
| die_path_shape | **Not supported** — current tool cannot extract die path shapes |

## Dynamic Probe Results (runtime-generated)

| QID | cell_rows | cell_cols | Tool Template |
|-----|-----------|-----------|---------------|
| 1301 | 5 | 4 | king_path_grid |
| 417 | 5 | 4 | occupancy_grid |
| 1709 | 2 | 4 | grid_dimensions |

Q195: tool_supported=False → only A/B groups (C = B).

## Group Design per Question

| QID | A | B | C |
|-----|---|---|---|
| 1301 | baseline | king skill | king skill + king_path_grid tool |
| 195 | baseline | die_orientation skill | same as B (tool unsupported) |
| 417 | baseline | occupancy skill | occupancy skill + occupancy_grid tool |
| 27 | baseline | arrow_path skill | same as B (no tool needed) |
| 1696 | baseline | no skill | same as B (no skill applies) |
| 437 | baseline | no skill | same as B (no skill applies) |
| 1709 | baseline | no skill | grid_dimensions tool only (stress test) |

## API Call Estimate

- 21 records (7 questions × 3 groups)
- ~14 unique prompt hashes after deduplication
- ~14 API calls

## Scoring Rules

- **Primary metric**: accuracy on held_out_scored (4 scored questions: Q195, Q417, Q27, Q1696)
- **Regression check**: Q1301 debug anchor C must still be correct
- **Safety check**: negative_control_gate (Q437, Q1709) should NOT be hurt by skill/tool injection
- **Stress test**: Q1709 C gets grid_dimensions tool but no path skill — should not mislead

## Decision Criteria

| Observation | Interpretation |
|-------------|---------------|
| C > B > A on scored questions | Task-matched skill + tool direction confirmed |
| C > A, B ≈ A | Tool injection helps, skill prompt alone doesn't |
| B > A, C ≈ B | Skill prompt helps, tool doesn't add value |
| Q195 (die skill, no tool) B > A | Skill-only helps even without tool |
| Q1709 C not hurt | Gate correctly prevents misinjection |
| No improvement | Fundamental rethink needed |

## Dry-Run Validation (all PASSED)

1. all_have_prompt_hash ✓
2. all_have_image_hash ✓
3. no_image1_in_prompts ✓
4. A_no_skill ✓
5. B_has_skill_when_applicable ✓
6. B_no_skill_when_not_applicable ✓
7. C_has_tool_only_when_supported ✓
8. no_answer_leakage ✓
9. all_tool_from_dynamic_probe ✓
10. q195_no_king_skill ✓
11. q417_no_king_skill ✓
12. q1709_no_start_target_main ✓
13. unsupported_no_fake_tool ✓
14. held_out_not_in_history ✓

## Files

- `phase2_samples_v2.json` — 7 candidates with roles
- `phase2_prompts_preview_v2.json` — 21 prompt records
- `phase2_dryrun_report_v2.json` — Validation report
- `skills/` — 4 skill files + inline arrow_path
- `probe_phase2_v2/` — Dynamic probe outputs

## Excluded QIDs

All of the following participated in skill writing, preflight classification, or Phase 1 testing:
Q92, Q1301, Q739, Q210, Q293, Q1335, Q537, Q33, Q767, Q766, Q117, Q295, Q118, Q675, Q850, Q1564, Q1787, Q190, Q823, Q1399, Q52, Q217
