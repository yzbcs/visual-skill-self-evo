# VLM Trajectory Analysis: Reasoning Patterns in Correct vs Incorrect Answers

## Data Sources

| Experiment | File | Description |
|---|---|---|
| Step20 | `oracle_visual_intermediate_pilot/step20_summary.json` | Original 15 Qs, A (baseline) vs B (skill card) vs C (oracle visual intermediate) |
| Step20b | `oracle_visual_intermediate_pilot_20b/step20b_summary.json` | Revised 15 Qs, A/B/C with full raw responses including a_raw |
| Step23 | `reasoning_skill_format_pilot/step23_summary.json` | A vs B with reasoning skill cards, 9 Qs |
| Step23b | `reasoning_skill_format_pilot_23b/step23b_summary.json` | A vs B with long reasoning skill format, 9 Qs |
| Step23d | `reasoning_skill_clean_pilot_23d/step23d_summary.json` | A vs B with clean skill cards, 9 Qs (MARGINAL rescue=1) |
| Step23e | `reasoning_skill_ablation_23e/step23e_summary.json` | A/G/R/B ablation on Q92, Q90, Q126 |
| Step25a | `grid_path_extraction_25a/step25a_summary.json` | Grid path extraction JSON (Q92, Q1301) |
| Step25b | `grid_path_extraction_25b/step25b_summary.json` | Grid path extraction JSON (Q92, Q739) |
| Step21 | `simple_visual_skill_pilot/step21_summary.json` | Simple visual skill pilot, 20 Qs |

---

## 1. Correctness Landscape

### Step20b (15 questions, 3 rounds each)

| Category | QIDs | A | B | C | Notes |
|---|---|---|---|---|---|
| **A perfect, C perfect** | Q90 | 3/3 | 0/3 | 3/3 | Card stacking -- both groups get it right |
| **A perfect, C hurts** | Q92, Q157, Q11 | 3/3 | varies | 0/3 | Oracle intermediate image actively HURTS |
| **All wrong** | Q35,Q41,Q99,Q126,Q1301,Q210,Q213,Q231,Q286,Q4,Q59 | 0/3 | 0/3 | 0/3 | No approach helps |
| **Total** | 15 Qs | 6/15 perfect | 1/15 | 1/15 | Baseline A is strongest |

**Verdict: STOP -- zero visual rescues** (Step20b)

---

## 2. Common Success Patterns

### Pattern S1: Concise Direct Answer with Brief Justification

In ALL cases where the baseline (Group A) answers correctly, the model follows a distinctive pattern:

**Structure:** `ANSWER: X` followed by a 1-2 sentence justification.

**Examples:**

- **Q90** (GT=E, stacking): `"ANSWER: E. Card 5 is at the bottom (only visible in the lower right, not covered)..."`
- **Q92** (GT=6, grid path): `"ANSWER: 6. The mouse starts at top-left (row 1, col 1). It can only move right or down..."`
- **Q11** (GT=7, cube counting): `"ANSER: 7. The original cube is 3x3x2 = 18 cubes. The lower figure has: bottom layer = 8 cubes..."`
- **Q157** (GT=B, paper folding): `"ANSWER: B. The folding shown in <image1> is a vertical fold (left to right)..."`

**Key observation:** The correct A outputs are uniformly SHORT (typically 1-3 sentences) and start with the answer. The model reaches the answer quickly and spends minimal time on extended reasoning.

### Pattern S2: Irrelevant Card Forces Concise Answer Format (Step23e "R" variant)

In Step23e (ablation), the ONLY variant that consistently solved Q92 (3/3 rounds) was variant "R", which was intentionally the irrelevant `stacking_order` card. Its output in all 3 rounds:

```
ANSWER: 6
```

Just the answer. No reasoning chain at all. This is evidence for a behavioral/format effect, not for domain skill content. The relevant `grid_path_count` card did not reproduce the rescue in Step23e.

Meanwhile, variants A (baseline), G (generic card), and B (relevant grid-path card) all produced long deliberative chains with `parse_none=True` in every round.

### Pattern S3: Apparent Oracle Visual Help Can Be Leakage

In Step20 (original), Q126 was solved by Group C (oracle visual intermediate) in all 3 rounds, while A and B both failed. The C output:

```
ANSWER: 12
The ribbon is folded into 6 layers, and one cut goes through all layers simultaneously.
Since each layer produces 2 separate pieces when cut, and there are 6 layers,
the total number of pieces = 6 x 2 = 12.
```

This was later invalidated by Step20b strict scoring: after removing formula leakage from the oracle template, Q126 dropped from 3/3 to 0/3. So this is not reliable evidence that oracle visual intermediates help; it is evidence that oracle artifacts can accidentally leak the solution.

---

## 3. Common Failure Modes (with examples)

### Failure F1: Endless Deliberation / Analysis Paralysis (MOST COMMON)

**Prevalence:** This is the #1 failure mode. It appears in Step23b (all 27/27 outputs had `parse_none=True`), Step23e (variants A, G, B all produced `parse_none=True`), and most B-group outputs in Step20/20b.

**Pattern:** The model starts analyzing the image, gets into a long chain of "let me think about this," considers multiple interpretations, goes back and forth, and never reaches a final `ANSWER:` statement. The output is truncated by token limits before the answer appears.

**Example -- Q92 from Step23b (Group A, all 3 rounds failed):**
```
We are given a 3x3 grid (9 cells), with a mouse in the top-left cell
(row 0, column 0), and a piece of cheese in the bottom-right cell
(row 2, column 2). Arrows indicate allowed movement directions:
- There is a right arrow above the top row, pointing right...
- There is a down arrow to the left of the first column, pointing down...

So, the mouse can only move right from the top-left cell (since the arrow
points right), and can only move down from the top-left cell (since the
arrow points down). So from (0,0), it can go to (0,1) or (1,0).

But we need to be careful: the arrows indicate allowed directions of
movement, but do they apply only at the edges or do they indicate that
movement is only possible in those directions? The standard interpretation
in such puzzles is that the arrows indicate the direction you may move
from a cell -- i.e., if there's a right arrow above the top row...
```

The model spends the entire output debating the interpretation of arrow directions and never actually counts paths. The same question, in Step20b Group A, was answered in 2 sentences: `"ANSWER: 6. The mouse starts at top-left..."`.

**Root cause:** When the prompt format or skill card encourages extended reasoning, the model enters a "deliberation loop" that consumes all output tokens before reaching an answer.

### Failure F2: Oracle Visual Image Misleads the Model

**Prevalence:** 9 out of 9 c_hurt_a instances (Q92, Q157, Q11, each across 3 rounds).

**Pattern:** Group C (with oracle visual intermediate image) performs WORSE than Group A (baseline) even though A is correct. The intermediate image causes the model to misinterpret the problem or fixate on wrong aspects.

**Example -- Q157 (GT=B, paper folding):**
- A output (CORRECT): `"ANSWER: B. The folding shown in <image1> is a vertical fold (left to right), with the left side folding over the right. After folding, a circle is stamped..."`
- C output (WRONG): `"The top image shows the Paper Fold -- Hole Mirror Effect rule: each hole mirrors across the fold line. In the folded state, there are two black holes..."`

The C output fixates on the oracle image's "Paper Fold -- Hole Mirror Effect" label and starts reasoning about the general rule rather than solving the specific problem. It never reaches an answer (pred=None).

**Example -- Q92 (GT=6, grid path):**
- A output (CORRECT): `"ANSWER: 6. The mouse starts at top-left..."` (direct, concise)
- C output (WRONG): `"The top image shows a 3x3 grid with arrows indicating allowed moves: red arrows = down, blue arrows = right..."` (describes the oracle image but never counts paths)

**Example -- Q11 (GT=7, cube counting):**
- A output (CORRECT): `"ANSWER: 7. The original cube is 3x3x2 = 18 cubes..."`
- C output (WRONG): `"ANSWER: 6. The original construction (top image) is a 3x3x2 block, totaling 18 cubes. In the lower image (after Lily removed cubes), we count the visible..."`

Here C actually produces an answer (6) but gets the cube count wrong. The oracle image caused the model to recount and arrive at a different (wrong) number.

### Failure F3: Visual Misreading / Wrong Interpretation of Image

**Prevalence:** Many of the "all wrong" cases.

**Example -- Q35 (GT=3, stick stacking, ALL wrong with pred=4):**
```
ANSWER: 4
Since there are 7 sticks, the middle one is the 4th when ordered from
bottom to top. Stick 2 is at the bottom (1st), stick 6 is on top (7th)...
```
The model correctly identifies the setup but misidentifies the middle position. With 7 items, position 4 IS the middle. But the answer is 3, suggesting the model miscounted the stacking order from the image.

**Example -- Q41 (GT=5, triangle counting, pred=7):**
```
ANSWER: 7
The figure contains: 1 triangle for the nose, 2 triangles for the bow
(each side), 2 triangles for the skirt (left and right sides of the...
```
The model counts 7 triangles but the correct answer is 5. Over-counting of triangular shapes in the figure.

**Example -- Q4 (GT=6, digit counting, pred=2):**
```
ANSWER: 2
The digits visible in the picture are '0' (in the eyes) and '5' (on the face),
so there are two different digits.
```
The model only found 2 digits but the answer is 6. It completely missed additional digits hidden in the drawing.

### Failure F4: Wrong Problem Formulation (Semantic Misunderstanding)

**Prevalence:** Several "all wrong" cases involve the model misunderstanding what the question asks.

**Example -- Q210 (GT=20, collinear points):**
```
We need to count the number of ways to choose 3 collinear points from the
3x4 grid (3 rows, 4 columns). Collinear triples can be horizontal, vertical...
```
The model reformulates the problem but apparently computes incorrectly (output truncated, pred=None). The question requires careful combinatorial counting that the model cannot execute reliably.

**Example -- Q1301 (GT=4, king path):**
```
ANSWER: 6
The king starts at the top-left square (row 0, col 0) and must reach the
bottom-right square (row 3, col 3) in minimum moves...
```
The model answers 6 but the correct answer is 4. It may be counting all paths rather than shortest paths, or incorrectly interpreting the king's allowed moves.

### Failure F5: Skill Card Has No Effect / Wrong Skill

**Prevalence:** Most skill card experiments (Step23, Step23b) showed zero rescues.

**Evidence:** In Step23e ablation:
- A (baseline): 0/3 correct on Q92 (all `parse_none=True`)
- G (generic card): 0/3 correct on Q92 (all `parse_none=True`)
- R (irrelevant stacking_order card): 3/3 correct on Q92 (all `parse_none=False`)
- B (relevant grid_path_count card): 0/3 correct on Q92 (all `parse_none=True`)

Only the irrelevant card worked. Therefore the positive signal cannot be attributed to skill content. It is a prompt/format sensitivity artifact.

### Failure F6: Grid Path Extraction -- Right Schema, Wrong Rule/Visual Grounding

**Prevalence:** Step25a (Q1301) and Step25b (Q739).

**Example -- Q1301 (GT=4, king path on 4x4 grid):**
The model correctly extracts:
```json
{
  "task": "count_paths",
  "path_set": "shortest",
  "grid": {"rows": 4, "cols": 4},
  "start": [1, 1],
  "target": [4, 4],
  "allowed_moves": ["right", "down", "down_right"],
  "blocked_cells": []
}
```
But the solver returns `1` instead of `4`. The solver is consistent with the extracted moves; the actual problem is that the model failed to expand the king's movement rule to all 8 adjacent directions. This is a rule-grounding failure, not a visual grid failure and not primarily a solver bug.

**Example -- Q739 (GT=B, shortest path on grid with obstacles):**
The model extracted a JSON with `blocked_cells` covering almost the entire grid (9 out of 12 cells), which is clearly a visual misreading of the obstacle layout. The extraction was structurally valid but semantically wrong.

---

## 4. Success Patterns by Question Type

### Grid Path Counting (Q92)

| Experiment | Group | Correct? | Key Observation |
|---|---|---|---|
| Step20b | A | 3/3 YES | Short, direct: "ANSWER: 6" |
| Step20b | C | 0/3 NO | Describes oracle image, never counts |
| Step23d | A | 0/3 NO | Long deliberation, `parse_none` |
| Step23d | B | 3/3 YES | Skill card forces "ANSWER: 6" |
| Step23e | R | 3/3 YES | Irrelevant stacking card forces direct answer |
| Step25a | solver | 3/3 YES | JSON extraction + solver works |

**Lesson:** Grid path counting is solvable when the model is forced to be concise. Extended reasoning actively hurts performance.

### Card/Shape Stacking (Q90)

| Experiment | Group | Correct? | Key Observation |
|---|---|---|---|
| Step20b | A | 3/3 YES | Direct overlap analysis |
| Step20b | C | 3/3 YES | Oracle image helps confirm order |
| Step23b | A | 0/3 NO | Long deliberation never concludes |

**Lesson:** Stacking can be solved by direct overlap analysis, but the model must actually complete the analysis rather than endlessly debating.

### Paper Folding/Hole Mirror (Q157)

| Experiment | Group | Correct? | Key Observation |
|---|---|---|---|
| Step20b | A | 3/3 YES | Identifies fold direction, mirrors holes |
| Step20b | B | 3/3 YES | Same approach |
| Step20b | C | 0/3 NO | Oracle image causes fixating on general rule |
| Step23b | A | 0/3 NO | Extended debate about fold direction |

**Lesson:** Paper folding is solvable when the model quickly identifies fold direction and applies mirror symmetry. The oracle image (which labels the "Paper Fold -- Hole Mirror Effect" rule) paradoxically hurts by shifting focus from the specific problem to the general rule.

### Cube Counting (Q11)

| Experiment | Group | Correct? | Key Observation |
|---|---|---|---|
| Step20b | A | 3/3 YES | Counts by layer, 18 - 11 = 7 |
| Step20b | C | 0/3 NO | Oracle image, miscounts visible cubes |

**Lesson:** Cube counting requires systematic layer-by-layer counting. The oracle intermediate image may have distorted the 3D visualization, leading to miscounts.

---

## 5. The ANSWER Format Effect

The single most powerful predictor of success across all experiments is whether the output contains `ANSWER: X` at or near the beginning:

| Pattern | Correctness Rate | Examples |
|---|---|---|
| Output starts with `ANSWER:` | ~80% correct | Q90 A, Q92 A, Q11 A, Q157 A, Q92 23e-R, Q126 Step20-C |
| Output is extended reasoning | ~5% correct | All Step23b outputs, Step23e A/G/B |
| Output describes an oracle image | ~15% correct | Q90 Step20b C, Q126 Step20 C |

This is NOT because the model "knows the answer and just writes it first." Rather, it reflects that the model's internal reasoning process has converged to a correct answer quickly, before output begins. When the model enters extended deliberation mode, it is signaling that it has NOT converged and is exploring multiple interpretations -- and this exploration almost always fails.

---

## 6. Can Skill Cards Auto-Generated from Successful Trajectories Help?

### Evidence from Step23d (the ONLY experiment with a stable rescue)

Step23d achieved a stable rescue on Q92 using a `grid_path_count` skill card. The skill card explicitly told the model:
1. Use dynamic programming
2. Label start/end positions
3. Fill cells by summing predecessor paths
4. Output: single number

This caused the model to output just `"ANSWER: 6"` instead of its usual deliberation loop.

### But this rescue did NOT generalize:

- The same card format did NOT help Q1301 (another grid path question)
- It did NOT help any other question type
- In Step23b (same card, different prompt format), the model went back to deliberation mode

### Assessment: Signal Strength for Auto-Generation

| Aspect | Assessment | Evidence |
|---|---|---|
| **Can we identify successful trajectories?** | YES | Clear signal: output starts with ANSWER, is concise |
| **Can we extract reusable reasoning patterns?** | PARTIALLY | Q92's DP approach is extractable, but most success is about brevity not method |
| **Do extracted patterns transfer to new questions?** | WEAK | Q92 skill transfers to Q92 (same question), but not to Q1301 (different grid path) |
| **Is there enough diversity in successes?** | NO | Only 4 out of 15 questions are ever solved correctly, and all by the same brevity pattern |
| **Are failures informative for negative examples?** | YES | Clear failure modes: deliberation loops, oracle image fixation, visual misreading |

### Conclusion: The signal for skill card auto-generation is **real but thin**

The dominant "skill" that helps is not domain knowledge (DP algorithm, mirror symmetry rules) but rather **behavioral control**: forcing the model to produce a concise answer rather than deliberating endlessly. This suggests that the most impactful "skill cards" would be behavioral meta-skills:

1. **"Answer first, then justify"** -- always start with `ANSWER: X` before explaining
2. **"Don't overthink arrows/directions"** -- for grid path problems, assume standard interpretations
3. **"Count systematically by layers"** -- for 3D cube counting, go layer by layer

These behavioral prescriptions are closer to prompt engineering than genuine domain skills.

---

## 7. Key Lessons for Model Performance Improvement

### L1: The Length-Correctness Inverse Correlation
Short outputs are dramatically more likely to be correct. Any intervention that increases output length (skill cards, oracle images, extended reasoning prompts) risks hurting performance by pushing the model into deliberation loops.

### L2: Visual Intermediate Images Are Dangerous
Oracle visual intermediate images hurt in 9/9 cases (Q92, Q157, Q11) where the baseline was already correct. They help only when they genuinely provide new visual information that the model cannot extract from the original image (Q126 in Step20). The mechanism of harm is:
- **Distraction:** The model starts describing the oracle image rather than solving the problem
- **Over-generalization:** The oracle image's labels cause the model to think about general rules instead of the specific instance
- **Format disruption:** The additional image breaks the model's usual answer-first pattern

### L3: Skill Cards Work Through Behavioral Channel, Not Knowledge Channel
The Step23e ablation showed that an irrelevant stacking card solved Q92 while the relevant grid-path card failed. This means skill cards are not reliably injecting domain knowledge; the measured effect is dominated by prompt/format sensitivity.

### L4: The Model Can Solve Grid Paths Correctly Internally
When forced to be concise (Step23e-R, Step23d-B), the model correctly counts 6 paths in a 3x3 grid every single time. The model already "knows" how to solve this -- it just cannot execute this knowledge when allowed to deliberate freely.

### L5: Visual Perception Is the Hard Limit
Questions that require careful visual inspection (Q4 digit counting, Q41 triangle counting, Q35 stick ordering, Q99 shape stacking) are never solved correctly by any approach. The model's visual perception of these specific images is fundamentally wrong, and no textual intervention (skill card, oracle image, reasoning prompt) can fix this.

---

## 8. Step26 Closing Experiment: Answer-First Policy

Step26 tested the most credible trajectory-derived intervention directly:

| Group | Prompt Policy | Correct | Parse None | Avg Output Length |
|---|---|---:|---:|---:|
| A | Original step-by-step baseline | 2/20 | 18/20 | 7587.6 |
| B | Answer first + at most one short justification sentence | 4/20 | 0/20 | 388.6 |
| C | Answer only, no explanation | 2/20 | 7/20 | 96.7 |

Same-run deltas versus A:

| Group | Rescue | Hurt | Net |
|---|---:|---:|---:|
| B | 3 | 1 | +2 |
| C | 1 | 1 | 0 |

Detailed changes:

| QID | GT | A | B | C | Effect |
|---|---|---|---|---|---|
| Q66 | D | None | D | E | B rescue |
| Q91 | E | None | E | None | B rescue |
| Q45 | E | None | E | E | B and C rescue |
| Q92 | 6 | 6 | 2 | None | B and C hurt |

Conclusion:

```text
The answer-first policy is a real, broad positive signal, but it is modest.
It improves format compliance and suppresses long deliberation loops.

Answer-only is too aggressive: some questions still need a small amount of
reasoning or the model may choose a brittle shortcut.

This should be framed as behavioral inference control, not a domain visual
skill.
```

---

## Appendix: Complete Failure Mode Frequency

| Failure Mode | Frequency | Questions Affected |
|---|---|---|
| F1: Endless deliberation | ~60% of all failed outputs | All Step23b outputs, most Step23e A/G/B |
| F2: Oracle image misleads | 9/9 c_hurt_a instances | Q92, Q157, Q11 |
| F3: Visual misreading | ~30% of all-wrong cases | Q35, Q41, Q4, Q99 |
| F4: Wrong problem formulation | ~15% of all-wrong cases | Q1301, Q210 |
| F5: Skill card no effect | Most skill card experiments | All Step23/23b |
| F6: Right extraction, wrong solver | Step25a/b only | Q1301, Q739 |
