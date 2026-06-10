# Exp1 Tool Validate

Last updated: 2026-05-26

This directory is now the working area for validating **skills for think-with-image** on MathVision-Mini. Earlier VStarBench experiments are archived under `archive/`.

## Current Mainline

The current direction is no longer to tune VStarBench grounding. VStarBench exposed a detector/positioning bottleneck: downstream skills are unreliable when object localization is wrong.

The active benchmark is:

```text
MathVision-Mini
```

## Latest Status

For the detailed continuation state, read:

```text
RESUME_NEXT_TIME.md
```

Stage report:

```text
docs/vision_skill_experiment_report.md
```

Current stop point:

```text
Step26 closed the current line with a behavioral policy test.

20 MathVision-Mini subset questions, same-run comparison:
  A original step-by-step baseline: 2/20 correct, parse_none 18/20
  B answer-first + one short sentence: 4/20 correct, parse_none 0/20
  C answer-only: 2/20 correct, parse_none 7/20

B vs A:
  rescue = 3
  hurt = 1
  net = +2

This is the only broad positive signal after the skill experiments: a
trajectory-derived answer-first decoding policy helps more reliably than
domain skill cards.
```

Next required action:

```text
Stop prompt-only domain skill cards.
Use Step26 as the final behavioral takeaway:
  answer first, keep reasoning short, avoid free-form deliberation loops.
```

Interpretation:

```text
Human-written domain prompt skills did not show reproducible content-specific
gain. The only useful extractable "skill" from trajectories is behavioral
control, not new visual domain knowledge.
```

The active question subset is:

```text
combinatorial geometry
descriptive geometry
transformation geometry
topology
graph theory
combinatorics
```

## Key Files

```text
RESUME_NEXT_TIME.md
```

Shortest continuation note. Read this first.

```text
think-with-image-papers.md
```

Paper list and direction references.

```text
step12_mathvision_mini_subset_run.py
```

MathVision-Mini subset runner. Supports resume and parallel calls.

```text
step13_mathvision_scratchpad_pilot.py
```

Generic compact visual scratchpad pilot. Kept because it is a useful negative result.

```text
step14_grid_count_pilot.py
```

Narrow grid/unit-square counting proof of concept. It is private to this
experiment directory and does not depend on `skill_verification/`.

```text
tools/grid_count_scratchpad.py
```

Task-specific structural scratchpad generator for clean unit-grid line art.

```text
step15_card_layer_pilot.py
```

Card layer-order extraction pilot. Runs card_layer_scratchpad tool, asks VLM
to read card numbers, computes answer programmatically.

```text
tools/card_layer_scratchpad.py
```

Card layer-order structural scratchpad generator. Segments stacked cards,
detects outline/white cards, derives pairwise over/under relations, produces
candidate topological order.

```text
step17_skill_opportunity_audit.py
```

Full MathVision-Mini opportunity audit over visual-operation families.

```text
step18b_paper_folding_hole_pilot.py
tools/paper_fold_scratchpad.py
```

Paper-folding pilot. Preserved as a negative result because fold-line
detection was stable but task-structure extraction was not.

```text
step19_visual_state_pilot.py
tools/visual_state_renderer.py
```

Generated visual-state pilot. The VLM emits a small JSON visual-state spec,
the program renders it, and a verifier compares text-only vs rendered inputs.

## Current Results

### Step12: MathVision-Mini Subject Subset

Result:

```text
13/114 = 11.4%
```

Files:

```text
results/mathvision_mini_subset/full_pilot.jsonl
results/mathvision_mini_subset/full_pilot_summary.json
results/mathvision_mini_subset/full_pilot_wrong_ids.txt
```

Per subject:

```text
combinatorial geometry: 5/19
descriptive geometry:   4/19
transformation geometry: 2/19
topology:               1/19
combinatorics:          1/19
graph theory:           0/19
```

### Step13: Generic Compact Scratchpad

Two generic single-image scratchpads were tested on 4 baseline-wrong questions.

```text
views mode:
  used_scratchpad: 4/4
  skill_correct: 0/4
  helped: 0

quadrants mode:
  used_scratchpad: 4/4
  skill_correct: 0/4
  helped: 0
```

Files:

```text
results/mathvision_scratchpad_pilot/pilot_wrong4_summary.json
results/mathvision_scratchpad_pilot/pilot_wrong4_quadrants_summary.json
```

Conclusion:

```text
Generic image rearrangement / enhancement / zoom is not enough.
The next skill must extract task-specific structure.
```

### Step14: Grid / Unit-Square Counting Proof Of Concept

Scope:

```text
Q23 chocolate heart
```

Result:

```text
baseline prediction: 4
tool counted area:   14 unit squares
unit value:          10 grams per square
tool answer:         140
verifier decision:   ACCEPT
final answer:        140
helped:              1/1
```

Files:

```text
step14_grid_count_pilot.py
tools/grid_count_scratchpad.py
results/mathvision_grid_count_pilot/q23_pilot.jsonl
results/mathvision_grid_count_pilot/q23_pilot_summary.json
results/mathvision_grid_count_pilot/scratchpads/23/grid_count_scratchpad.png
```

Conclusion:

```text
A narrow structural operation can rescue at least one baseline-wrong
MathVision-Mini question when the diagram is clean unit-grid line art.
This is a proof of concept only; it is not yet a general grid skill.
```

### Step14b: Grid-Counting Stress Test

Scope:

```text
All 114 questions, --no-vlm tool-only pass.
```

Result:

```text
tool_success: 28/114 (tool detected grid structure in the image)
tool_failure:  86/114 (insufficient grid lines or raw/snapped area disagreement)

Among the 28 tool_success:
  area matches ground truth: 1  (Q23 only)
  area does not match gt:   27  (question is not about counting unit squares)
```

Tool-success breakdown by question type:

```text
Q23  : grid counting area -> helped 1/1  (area=14 × 10 = 140 = gt)
Q190 : cell exchange in 4x4 table      (area=16, gt=4)
Q293 : color change in 5x5 fields      (area=25, gt=A)
Q437 : digits in 3x3 square            (area=9, gt=4)
Q766 : Hamiltonian path on board       (area=9, gt=D)
Q1301: king routes on grid             (area=20, gt=4)
Q1399: color cells of 3x3             (area=9, gt=5)
Q1680: paper strip fold cells          (area=20, gt=E)
Q1709: numbers in grid boxes           (area=8, gt=7)
Q1813: cards in 4x4 Latin square       (area=16, gt=4)
Q1915: magic multiplication square     (area=9, gt=4)
... and 16 more, all area != gt
```

Key insight:

```text
visual structure trigger != task trigger.

28/114 images contain detectable grid structure, but only Q23 asks
"how many unit squares is this area?".
The other 27 ask about paths, colors, folding, sorting, Latin squares,
etc. The grid is present but irrelevant to the task.

Correct trigger model:
  question semantics + image structure -> skill trigger
NOT:
  image contains grid -> skill trigger
```

Conclusion:

```text
Grid-counting is not expandable beyond Q23 in the current 114-question
subset. Stop grid-counting expansion.

The Step14 POC is preserved as a positive proof of concept:
  "structural scratchpad + verifier + gate" does work for Q23.
But the skill itself does not generalize to more questions here.

Files:
  results/mathvision_grid_count_pilot/all114_tool_pass/tool_pass_summary.json
  results/mathvision_grid_count_pilot/all114_tool_pass.log
  results/mathvision_grid_count_pilot/all114_tool_pass/<qid>/grid_count_scratchpad.png
```

### Step15: Card Layer-Order Extraction

Scope:

```text
Q90 five stacked square cards
```

Pipeline:

```text
1. K-means k=6 segmentation -> 5 card clusters + 1 background
2. Outline cluster detection (gray=12, thin border, excluded from ordering)
3. White card detection (background-colored pixels inside card stack hull)
4. Pairwise over/under relations from cluster dominance + convex hull gap-filling
5. Evidence-based topological sort (tie-break by total "upper" boundary_px)
6. VLM reads card numbers -> cluster-to-card mapping
7. Program maps tool order + mapping -> card number order -> option match
```

Result:

```text
baseline prediction: A (wrong)
tool cluster order:  [2, 3, 6, 4, 5]
VLM card mapping:   C2=5, C3=2, C6=3, C4=1, C5=4
mapped order:        5-2-3-1-4
answer match:        option E = gt E
helped:              1/1
```

Key technical decisions:

```text
- Evidence-based topological sort: when two cards have no direct pairwise
  relation, the card with stronger "upper" evidence (sum of boundary_px
  where it is the upper card) is ranked higher.
  This correctly places C3 (evidence=64142) above C6 (evidence=5809).
- VLM is only a card-number reader, not a verifier. The answer is computed
  programmatically from tool order + mapping + option matching.
- White card (C6) detected as background-colored pixels inside the outline
  cluster's convex hull. Convex hull gap-filling logic determines its
  over/under relations with non-white cards.
```

### Step16: Card Layer-Order Stress Test

Scope:

```text
Phase 1: keyword filter (card/stack/overlap/cover) on 114 questions
Phase 2: tool-only pass (no VLM) on keyword candidates
```

Result:

```text
keyword candidates: 15/114
tool_success:       15/15
viable:             11/15
```

Question-level analysis:

```text
Q90 : 5 stacked cards     -> HELP 1/1 (validated in Step15)
Q99 : 5 stacked plastic   -> MISS (bbox too broad, relations = area sort)
Q35 : 7 sticks overlapping -> MISS (wrong n_cards, sticks != cards)
Q45 : kangaroo card flip   -> false positive (not stacking)
Q91 : floor tiles          -> false positive (tiling)
Q254: triangle rolling     -> false positive (path calculation)
Q273: glass paper cover    -> false positive (surface unfolding)
Q357: string under coins   -> false positive (topology)
Q522: card sorting         -> false positive (sorting)
Q706: board covering       -> false positive (tiling)
Q823: cube stacking        -> false positive (3D, not flat cards)
Q1203: paper strip fold    -> false positive (folding, not stacking)
Q1680: paper strip fold    -> false positive (folding, not stacking)
Q1813: Latin square        -> false positive (grid placement)
Q1831: square overlap area -> false positive (geometric area)
```

Conclusion:

```text
Q90 is the only genuinely applicable card-layer target in 114 questions.
Q99 could potentially work with improved bbox estimation.
Card-layer skill pattern is validated but scope is limited in this benchmark.
```

Files:

```text
results/mathvision_card_layer_pilot/q90_pilot.jsonl
results/mathvision_card_layer_pilot/q90_pilot_summary.json
results/mathvision_card_layer_pilot/scratchpads/90/card_layer_scratchpad.png
```

### Step17: Visual-Operation Opportunity Audit

Scope:

```text
MathVision-Mini full 304-question set.
Classify questions by visual operation family.
```

Families with at least 5 candidates:

```text
paper_folding:              10 questions, 10 baseline-wrong
string_rope_counting:        8 questions,  6 baseline-wrong
path_on_grid:                6 questions,  5 baseline-wrong
overlap_layer_order:         5 questions,  5 baseline-wrong
grid_coloring_constraint:   19 questions, 13 baseline-wrong
counting_regions:            6 questions,  5 baseline-wrong
```

Conclusion:

```text
paper_folding looked like the strongest next target by frequency and headroom:
10 candidates and all 10 were baseline-wrong.

But this audit only identifies opportunity. It does not prove that a single
skill can extract the right structure across the family.
```

Files:

```text
step17_skill_opportunity_audit.py
results/skill_opportunity_audit/audit_table.json
results/skill_opportunity_audit/refined_audit.json
results/skill_opportunity_audit/question_classification.jsonl
```

### Step18: Paper-Folding Pilot

Initial target:

```text
simple fold + holes + unfold
Q157, Q1668
```

What worked:

```text
Fold-line detection was stable:
  Q157:  horizontal middle fold line
  Q1668: vertical fold line
```

What failed:

```text
Hole / cut extraction was not stable.

Q157 is a multi-step process diagram, not a single clean folded paper image.
The image contains arrows, labels, intermediate states, and answer options.
CV hole candidates mostly came from arrows/text/options, and VLM candidate
selection picked the wrong objects across runs.

Q1668 was misclassified: it is a fold+cut counting problem, not a
fold+hole+unfold option-matching problem.
```

Conclusion:

```text
Stop the paper-folding hole/unfold pilot.

The family has frequency, but the diagrams are too heterogeneous for the
current extractor. The core failure is the same pattern seen in grid/card
stress tests: visual structure trigger != task structure trigger.
```

Files:

```text
step18b_paper_folding_hole_pilot.py
tools/paper_fold_scratchpad.py
results/mathvision_paper_folding_pilot/step18b_pilot_summary.json
results/mathvision_paper_folding_pilot/step18b_pilot.jsonl
```

### Step19: Generated Visual-State Pilot

Question:

```text
Can we return to the original "think with image" idea by asking the VLM to
produce a structured visual-state spec, rendering that spec into an image, and
letting another VLM answer from original image + rendered intermediate image?
```

Three-way comparison on 20 baseline-wrong questions:

```text
A: baseline direct answer from qwen3-vl-flash
B: text-only verifier sees only the generated JSON visual-state spec
C: rendered verifier sees original image + rendered visual-state image
```

Initial run looked promising:

```text
valid specs: 16/20
B text-only: 3/16
C rendered:  5/16
```

After repair/retry and stricter answer parsing, three stability rounds were run:

```text
             R1        R2        R3
Valid specs  19/20     19/20     20/20
B text-only  0/19      1/19      2/20
C rendered   3/19      4/19      2/20
```

Rendered-answer stability:

```text
Q90   correct in R1/R2/R3  -> stable
Q59   correct in R1/R2 only
Q66   correct in R2 only
Q415  correct in R1/R2 only
Q92   correct in R3 only
```

Conclusion:

```text
Stop the current "VLM spec -> rendered image -> VLM freely answers" line.

The rendered intermediate image is still useful for debugging and explaining
Q90-like cases, but the verifier gain did not survive stability regression.
Only Q90 was stable across all three rounds, and R3 had C <= B.

The bottleneck moved from JSON parsing to verifier instability. Spec validity
improved from 16/20 to 19-20/20, but the answer still drifted across runs.
```

Files:

```text
step19_visual_state_pilot.py
tools/visual_state_renderer.py
results/visual_state_pilot/step19_pilot_summary.json
results/visual_state_pilot/step19_r1_summary.json
results/visual_state_pilot/step19_r2_summary.json
results/visual_state_pilot/step19_r3_summary.json
results/visual_state_pilot/step19b_full_run.log
```

## Current Status / Next Discussion

As of 2026-05-25:

```text
Stopped:
  - VStar relative-position skill as mainline
  - generic visual scratchpad
  - grid-counting expansion
  - card-layer expansion
  - paper-folding hole/unfold pilot
  - rendered visual-state verifier as current mainline

Positive but isolated POCs:
  - Q23 grid/unit-square counting
  - Q90 card layer-order
```

Main research conclusion today:

```text
The strict rendered-image think-with-image path has not shown stable evidence
on MathVision-Mini. It should be treated as a negative result for now, not as
the next default direction.

An executable schema+solver direction may still work for narrow templated
tasks, but it is a different framing: VLM extracts structured variables and a
program solves/checks them. That risks one-task-one-solver and may be hard to
auto-generate with qwen3-vl-flash.
```

Tomorrow's discussion should decide the framing before more implementation:

```text
1. Write up the current line as a negative result / boundary analysis.
2. Or explicitly pivot to executable schema+solver skills, acknowledging that
   it is narrower and less purely "think with rendered image".
3. Or choose a different benchmark/task family only after agreeing on the goal.
```

## Archive

Old VStarBench experiments were moved out of the main work path:

```text
archive/vstar_position_experiments/
archive/prompt_skill_failures/
archive/oracle_crop_debug/
```

These are retained for provenance, not for the current mainline.

## Notes

`skill_verification/` was not cleaned or migrated in this cleanup pass. It still contains the broader skill verification code and the temporary scratchpad-related changes from Step13.
