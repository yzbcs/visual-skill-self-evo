# MathVision ACE/XSkill-Style Skill Ablation — Phase 1 Summary

Date: 2026-05-30

## Goal

The goal is unchanged: verify whether ACE-Skill / XSkill-style skills can improve MathVision performance.

We are not testing generic prompt engineering. The specific hypothesis is:

- Skill-only prompt cards may help by giving task-specific procedures.
- Tool-style skills may help more by injecting structured visual state, such as `GRID_CHECK`.
- Good skill gates should avoid hurting negative-control questions where the skill does not apply.

## Current Experiment Directory

`/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/`

Important files:

- `samples.json`: 19 candidate MathVision questions.
- `prompts_preview.json`: A/B/C prompt preview, 57 records.
- `probe_summary.json`: local grid probe outputs for 6 questions.
- `run_selected_ablation.py`: selected-question API runner, dry-run by default.
- `results_selected_phase1_20260530_003724.jsonl`: Phase 1 raw API results.
- `summary_selected_phase1_20260530_003724.json`: Phase 1 aggregate summary.

## Groups

| Group | Meaning |
|---|---|
| A | Raw question only, no skill, no tool observation |
| B | Skill-only prompt |
| C | Skill prompt + tool observation when available |

For Phase 1, B/C were deduplicated when their prompt hash was identical.

## Candidate Pool

19 questions were screened:

| Category | Count |
|---|---:|
| `path_on_grid` applicable | 7 |
| route-length comparison independent skill | 1 |
| negative controls / skill not applicable | 11 |

Grid probe was generated for 6 questions: Q92, Q1301, Q766, Q1564, Q1787, Q823.

## Phase 1 API Run

Run timestamp: `2026-05-30T00:37:24`

Model/settings:

- Model: `qwen3.5-35b-a3b`
- API calls: 13
- Result rows: 15
- Selected QIDs: Q92, Q1301, Q1335, Q739, Q766

| QID | Type | GT | A | B | C | Main observation |
|---|---|---:|---|---|---|---|
| 92 | `count_paths` | 6 | correct, 2023 tokens | correct, 2489 | correct, 1880 | All correct; C cheapest |
| 1301 | `king_shortest_path` | 4 | wrong: 1, 3918 | wrong: 1, 7078 | correct: 4, 3233 | Tool observation fixed visual grid-size error |
| 1335 | `arrow_path` | 2 | correct, 7345 | correct, 6076 | same as B | Skill reduced tokens, no accuracy delta |
| 739 | `route_length_comparison` | B | correct, 3668 | correct, 8755 | same as B | Skill did not improve and cost more |
| 766 | negative control, `grid_traversal` | D | correct, 3740 | correct, 2446 | correct, 2496 | No negative-control harm |

Aggregate:

- B beats A: 0 / 5
- C beats B: 1 / 5, only Q1301
- Negative control hurt: false
- Explicit `GRID_CHECK` mention in raw response: false, but Q1301 C used the injected grid dimensions implicitly.

## Interpretation

The strongest positive evidence is Q1301:

- A and B both misread the grid as `4x4` and answered `1`.
- C had tool-injected grid structure and answered `4`.
- This directly supports the tool-style skill hypothesis for fine-grained visual structure extraction.

Skill-only prompts did not show accuracy improvement in this small run:

- B-A delta was 0 on every selected question.
- B sometimes reduced tokens, but also increased tokens badly on Q739 and Q1301.

The current result is promising but not enough to claim MathVision score improvement:

- Sample size is 5 questions.
- Only one question produced a correctness gain.
- Q92/Q1335/Q739/Q766 were already solved by baseline.
- We need harder or failure-prone visual-structure cases to measure real score delta.

## Fixes Already Made

Before Phase 1, Q1301 skill was corrected:

- Old problem: skill treated the task as node/intersection counting.
- Correct framing: the king moves from square to square, so use cell/square coordinates.
- Added `GRID_CHECK` intermediate state.
- Added local `grid_structure_probe.py` in `path_on_grid_v0/tool_templates/`.

After candidate generation, two metadata/prompt issues were fixed:

- `prompts_preview.json` now includes `skill_name`, `needs_tool_probe`, and `tool_injected`.
- Q739 now uses `Route Length Comparison` skill instead of generic visual-grid skill.

## What This Supports

Supported:

- ACE/XSkill-style structured tool observation can fix at least one concrete MathVision visual extraction failure.
- The skill gate did not hurt the tested negative control Q766.
- Tool observation can reduce tokens on some tasks.

Not yet supported:

- Skill-only cards improve MathVision accuracy.
- The method improves overall MathVision score.
- The current grid probe generalizes to non-grid visual tasks.

## Next Step

Do not run all 19 questions yet.

Next should be Phase 2, focused on finding more informative cases:

1. Use existing `samples.json` and add 5-10 more failure-prone visual-structure questions if available.
2. Prioritize cases where baseline likely mis-extracts rows, columns, route geometry, small visual states, or graph topology.
3. Run A/B/C on a small batch where C has a real tool observation or where B has a specific task skill.
4. Keep negative controls in the batch to check for skill-trigger harm.

Recommended Phase 2 starter batch:

- Keep: Q1301 as anchor.
- Add skill-applicable no-probe questions: Q295, Q537, Q33, Q767.
- Add probe/negative-control stress tests: Q1564, Q823.
- Avoid Q1787 for now unless the probe overlay is manually verified; its `cell_cols=24` looks suspicious.

Minimum API budget:

- 6 questions × A/B/C, with deduplication where B/C hashes match.
- Expected about 14-18 calls depending on prompt reuse.

## Phase 2 Acceptance Criteria

Continue expanding only if at least one of these holds:

- C fixes additional A/B failures, not just Q1301.
- B improves over A on at least one non-probe skill-applicable question without hurting controls.
- C consistently reduces tokens without reducing accuracy.
- Negative controls remain safe.

Stop and revise skills if:

- B or C hurts negative controls.
- Tool observations are ignored or inject misleading structure.
- Gains only appear on Q1301 and do not transfer.

