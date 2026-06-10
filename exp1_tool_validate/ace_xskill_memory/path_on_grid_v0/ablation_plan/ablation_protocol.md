# Ablation Protocol — path_on_grid Skill Transfer

> **NOTE:** This protocol describes text-only sanity tests using synthetic questions (no images).
> For the real visual ablation using MathVision images, see `visual_ablation_preview/`.

## Objective

Measure whether adapted skill cards (tailored to specific questions) provide benefit over:
- A baseline with no skill (A)
- A global skill card (B)
- An irrelevant skill card (D)

## Questions

| QID | Type | Skill Tested | Expected |
|-----|------|-------------|----------|
| 92  | Path count (3×3, right+down) | Basic adapted skill | C ≥ B > A |
| 1301 | King shortest paths (8-dir) | **E1** (8-direction king moves) | C ≫ B ≥ A |
| 739 | Route-option (parking lot) | **E3** (start/target gate) + **E4** (per-route validation) | C ≫ B ≥ A |
| 210 | Grid collinear triples | DO NOT USE path_on_grid | C ≈ D ≈ B (all should fail) |

## Groups

| Group | Skill Injected | Description |
|-------|----------------|-------------|
| **A** | none | Baseline: answer-first + short reason, no skill card |
| **B** | `SKILL.md` (full) | Global path_on_grid skill card |
| **C** | `adapted_<qid>.md` | Question-specific adapted skill card |
| **D** | `irrelevant_stacking_order_skill.md` | Unrelated skill card (no E1–E5) |

## Prompt Format (统一)

All groups use answer-first format:
```
<question>

Please give the answer first on its own line as "ANSWER: <answer>",
then write at most one short sentence of justification.

[optional Skill Reference block]

ANSWER: <answer>
Reason: <short justification>
```

## Stopping Rules

### Phase 1: Run Q1301 + Q739 only (budget saving)

**Maximum rollout budget:** 2 questions × 4 groups × 1 rollout = 8 API calls

**Stop immediately if:**
- C does **not** outperform D on Q1301 or Q739
  - i.e., `C_correct_rate ≤ D_correct_rate` on either question
  - If this happens, adapted skill provides no marginal benefit over irrelevant skill
  - **Halt all further runs**

**Continue if:**
- C outperforms D on both Q1301 and Q739
  - i.e., `C_correct_rate > D_correct_rate` on Q1301 **AND** Q739
  - Then proceed to Phase 2

### Phase 2: Extend to Q92 + Q210

- **Q92:** Run all 4 groups if C > D on Phase 1 questions
- **Q210:** Run all 4 groups to confirm negative baseline is flat across groups

**Stop immediately if:**
- On Q92: D_correct ≥ C_correct (irrelevant skill matches adapted skill — no skill benefit)
- On Q210: Any group achieves correct answer (Q210 should fail for all; any success suggests data issue)

## Expected Outcomes

| Scenario | Interpretation | Action |
|----------|---------------|--------|
| C > D on Q1301, C > D on Q739 | E1/E4 adaptation effective | Proceed to Phase 2 |
| C ≤ D on any Phase-1 question | Adapted skill not helping | **Stop** |
| D ≈ A ≈ B on Q210 | Negative baseline confirmed | Continue |
| Any group solves Q210 | Data contamination suspected | **Stop and audit** |

## Budget Tracking

| Phase | Questions | Groups | Rollouts | Max API Calls |
|-------|-----------|--------|----------|---------------|
| Phase 1 | Q1301, Q739 | A, B, C, D | 1 | 8 |
| Phase 2 (if Phase 1 passes) | Q92, Q210 | A, B, C, D | 1 | 8 |
| **Total** | | | | **16** |

## Implementation Note

This protocol assumes `--dry-run` was used to generate `prompts_preview.json` and `samples.json` for human review before executing API calls.

## Validation Checklist

Before running API calls, verify:
- [ ] `prompts_preview.json` contains 16 records
- [ ] Each record has: qid, group, question, skill_injected, selected_experiences, prompt_text
- [ ] Q1301 C-group has selected_experiences = ["E1"]
- [ ] Q739 C-group has selected_experiences = ["E3", "E4"]
- [ ] Q210 C-group has skill_injected = "DO_NOT_USE"
- [ ] D-group skill does NOT contain E1, E2, E3, E4, or E5
- [ ] adapted_739.md has been fixed: no "route B invalid" factual conclusion
