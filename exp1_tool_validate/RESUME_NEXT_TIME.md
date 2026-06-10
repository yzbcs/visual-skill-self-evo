# Resume Next Time

Last updated: 2026-05-26

This is the shortest entry point for continuing tomorrow's discussion.

## Current State

We are working on **vision skills / think-with-image** under:

```text
/home/sun/image_skill_thinker/exp1_tool_validate
```

Stage report for today's work:

```text
docs/vision_skill_experiment_report.md
```

Today we closed the current line with Step26, a trajectory-derived behavioral
policy test. Prompt-only domain skill cards remain stopped; the only broad
positive signal is answer-first output control.

Latest conclusion:

```text
Prompt-only domain reasoning skill cards do not currently have credible
evidence on MathVision-Mini with qwen3-vl-flash.

Step23d:
  relevant grid_path_count card rescued Q92 3/3, with 0 hurt.

Step23e ablation:
  A baseline:            Q92 0/3, parse_none 3/3
  G generic card:        Q92 0/3, parse_none 3/3
  R irrelevant stacking: Q92 3/3, parse_none 0/3
  B relevant grid_path:  Q92 0/3, parse_none 3/3

Therefore the Step23d positive signal cannot be attributed to the skill
content. An irrelevant stacking card solved Q92 while the relevant grid-path
card failed.

Step26:
  A original step-by-step baseline:        2/20 correct, parse_none 18/20
  B answer-first + one short justification: 4/20 correct, parse_none 0/20
  C answer-only:                           2/20 correct, parse_none 7/20

B vs A:
  rescue = 3
  hurt = 1
  net = +2

The useful extractable "skill" is behavioral:
  answer first, keep reasoning short, avoid free-form deliberation loops.
```

Working hypothesis:

```text
The measured domain-card effects are dominated by prompt sensitivity and
stochastic model behavior, not by reusable skill content.

This is worse than "no effect": an irrelevant skill card can produce the only
positive result, so the current skill-card format is not a defensible
think-with-image skill claim.

However, trajectory-level behavioral control does have measurable value:
answer-first improved same-run net accuracy in Step26 without introducing a
new domain-specific skill.
```

New files from today:

```text
step23_reasoning_skill_format_pilot.py
step23b_reasoning_skill_format_pilot.py
step23c_qwen_format_probe.py
step23d_reasoning_skill_clean_pilot.py
step23e_skill_ablation.py
step26_answer_policy_pilot.py
tools/reasoning_skill_schema.py
results/reasoning_skill_format_pilot/step23_summary.json
results/reasoning_skill_format_pilot_23b/step23b_summary.json
results/qwen_format_probe_23c/step23c_summary.json
results/reasoning_skill_clean_pilot_23d/step23d_summary.json
results/reasoning_skill_ablation_23e/step23e_summary.json
results/answer_policy_26/step26_summary.json
results/answer_policy_26/step26_records.jsonl
```

Also touched:

```text
/home/sun/image_skill_thinker/utils/qwen_client.py
```

Change made there:

```text
QwenClient.chat accepts extra_payload and return_full_response. This was used
for Step23c format probing.
```

## What Happened Before

VStarBench was the first benchmark.

```text
qwen3-vl-flash baseline: 155/191 = 81.2%
direct_attributes:       98/115  = 85.2%
relative_position:       57/76   = 75.0%
```

The best VStar relative-position skill was:

```text
skill_id: vstar_relative_position_centerline_v0
wrong-position rescue: 8/19
baseline-correct hurt: 7/57
relative_position net: 57/76 -> 58/76
full benchmark estimate: 155/191 -> 156/191
```

Reason we stopped VStar as mainline:

```text
The bottleneck was localization. When object localization is wrong, downstream
position skills are not stable enough to produce meaningful gain.
```

Then we pivoted to MathVision-Mini because the selected subset had more
headroom:

```text
MathVision-Mini subject subset: 13/114 = 11.4%
```

## Important Results So Far

Generic visual scratchpads:

```text
views mode:     helped 0/4
quadrants mode: helped 0/4
```

Conclusion:

```text
Cropping, enhancement, edges, and quadrant zooms are not enough. A useful
skill must expose task structure, not just rearrange the image.
```

Grid/unit-square counting:

```text
Q23 POC: helped 1/1
Stress test: 28/114 images had detectable grid structure
Genuine target: Q23 only
```

Conclusion:

```text
Grid-counting is a positive single-question POC, but not expandable on this
subset. Visual structure trigger != task trigger.
```

Card layer-order:

```text
Q90 POC: helped 1/1
Tool order: [2, 3, 6, 4, 5]
Mapped card order: 5-2-3-1-4
Answer: E
Stress test: Q90 only was genuinely applicable
```

Conclusion:

```text
Q90 validates a stronger skill pattern than grid-counting, but it is still an
isolated target in the 114-question subset.
```

Paper folding:

```text
Opportunity audit: paper_folding had 10 candidates, all 10 baseline-wrong
Pilot target: simple fold + holes + unfold
```

What failed:

```text
Fold-line detection was stable, but hole/cut extraction was unstable.
Q157 is a multi-step process diagram with arrows/options mixed in.
Q1668 was misclassified and is not a simple fold+hole+unfold task.
```

Conclusion:

```text
Stop paper-folding hole/unfold pilot.
```

## Step19 Visual-State Stability Result

Step19 tested:

```text
A: baseline direct answer
B: VLM-generated JSON visual-state spec -> text-only verifier
C: same spec rendered into image -> original + rendered verifier
```

Initial run looked promising:

```text
valid specs: 16/20
B text-only: 3/16
C rendered:  5/16
```

After repair/retry and stricter parsing, three stability rounds:

```text
             R1        R2        R3
Valid specs  19/20     19/20     20/20
B text-only  0/19      1/19      2/20
C rendered   3/19      4/19      2/20
```

Rendered correctness by question:

```text
Q90   correct in R1/R2/R3  -> stable
Q59   correct in R1/R2 only
Q66   correct in R2 only
Q415  correct in R1/R2 only
Q92   correct in R3 only
```

Final Step19 conclusion:

```text
STOP.

Only Q90 was stable. R3 had C <= B, so the rendered intermediate image did not
show stable incremental value as a verifier input.

Spec validity improved from 16/20 to 19-20/20, but verifier answers still
drifted. The main bottleneck is not just JSON parsing; it is unstable use of
the rendered state by qwen3-vl-flash.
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

## Step20 To Step23 Summary

### Step20: Oracle Visual Intermediate

Initial oracle run looked informative but used a loose/incorrect rescue
criterion.

After strict correction in Step20b:

```text
C rescue over A (stable):    0
C advantage over B (stable): 0
B rescue over A (stable):    0
C hurts A (stable):          3 questions (Q92, Q157, Q11)
```

Important correction:

```text
Q126 looked like a visual-intermediate rescue before, but after removing
formula leakage from the oracle image/text, C dropped from 3/3 to 0/3.
```

Conclusion:

```text
Even hand-made oracle visual intermediate images did not show independent
rescue value under strict scoring. They can hurt baseline-correct cases.
```

Files:

```text
step20b_oracle_visual_intermediate_pilot.py
tools/oracle_visual_templates.py
results/oracle_visual_intermediate_pilot_20b/step20b_summary.json
```

### Step21: Simple Visual Transform Skills

Tested simple packaged image operations:

```text
crop / zoom / contrast / edge / rotate / flip composite sheets
```

Result:

```text
B simple sheet stable rescue:    0
C rotation sheet stable rescue:  0
B stable hurt:                   2 (Q11, Q105)
C stable hurt:                   1 (Q11)
```

Conclusion:

```text
The composite-sheet format is actively risky. It made the image too large and
messy, causing many parse failures and some stable hurt.
```

Files:

```text
step21_simple_visual_skill_pilot.py
tools/simple_visual_transforms.py
results/simple_visual_skill_pilot/step21_summary.json
```

### Step22: VStar Localization Skill

Goal:

```text
Try a localization skill for VStar by selecting/cropping relevant regions.
```

Result:

```text
baseline-wrong helped: 0/35
baseline-correct hurt: 4/40
crop used: 20/75
stable rescue: 0
stable hurt: 4
```

Failure mode:

```text
Single-target crops often remove the relative-position context needed by the
question. The gate let through confident but harmful crops.
```

Conclusion:

```text
Do not continue the single-crop VStar localization skill. If revisiting VStar,
the only plausible version is object-A/object-B overlay on the original image,
not cropping away context.
```

Files:

```text
step22_vstar_localization_skill_pilot.py
tools/vstar_localization_skill.py
results/vstar_localization_skill_pilot/step22_summary.json
```

### Step23: Reasoning Skill Card Format

Motivation:

```text
Avoid one-question executable solvers. Test easier-to-generate, more general
procedure cards:

skill_id
when_to_use
core_idea
steps
avoid
self_check
output_format
```

Step23 result:

```text
B skill card stable rescue:              0
C skill card + self-check stable rescue: 0
B stable hurt:                           0
C stable hurt:                           1 (Q90)
```

But Step23 was not clean because:

```text
1. Parser fallback grabbed the first standalone A-E letter from long reasoning.
2. Prompt forced ANSWER: X even for numeric-answer questions.
3. Retrieval was keyword-only and broad.
4. Some skill cards contained overly strong or wrong rules.
```

Step23b fixed those issues:

```text
A vs B only
MC and numeric parser separated
No first-letter fallback
Full raw responses saved
```

Step23b result:

```text
A parse_none: 27/27 = 100%
B parse_none: 27/27 = 100%
ANSWER: mentions in raw outputs:       0/54
FINAL_ANSWER: mentions in raw outputs: 0/54
```

Conclusion:

```text
Step23b is not a skill-card result. It is a harness/model-I/O failure.
The model wrote long reasoning and never emitted the requested answer marker.
```

### Step23c: Format Probe

Purpose:

```text
Measure only whether the current qwen3-vl-flash image-call setup can output a
parseable short answer. This is not a skill experiment.
```

Probe variants:

```text
system_default_answer64
user_default_answer64
user_no_thinking_answer64
user_no_thinking_json128
```

Probe cases:

```text
text_only_forced
image_forced_q90
real_q90_mc
real_q92_numeric
```

Result:

```text
text_only_forced:  all variants parsed B correctly
image_forced_q90:  all variants parsed B correctly
real_q90_mc:       all variants parsed, all wrong vs E
real_q92_numeric:  3 variants parsed 6 correctly, one no_thinking run hit length
```

Conclusion:

```text
The model can follow answer-format instructions in image calls. Step23b's
100% parse_none was a harness/prompt design issue, not a fundamental API
format impossibility.
```

### Step23d: Clean Skill-Card Pilot

Harness:

```text
A vs B only
answer-only output format
validated parser
no self-check
```

Result:

```text
stable B rescue:        1 (Q92 grid_path_count)
stable B hurt:          0
round-instance rescue:  3 (Q92 3/3)
round-instance hurt:    0
A parse_none:           9/27
B parse_none:           3/27
```

Initial interpretation:

```text
MARGINAL. Positive net signal, but Q92 rescue was A=parse_none -> B correct,
so it might reflect format/task-focus effects rather than skill content.
```

### Step23e: Skill-Card Ablation

Q92 groups:

```text
A baseline:            correct 0/3, parse_none 3/3
G generic card:        correct 0/3, parse_none 3/3
R irrelevant stacking: correct 3/3, parse_none 0/3
B relevant grid_path:  correct 0/3, parse_none 3/3
```

Conclusion:

```text
STOP prompt-only reasoning skill cards.

The only group that solved Q92 was the irrelevant stacking_order card.
The relevant grid_path_count card did not reproduce Step23d.
Therefore the Step23d signal was not content-specific and not reliable.
```

### Step26: Answer-First Behavioral Policy

Motivation:

```text
Trajectory analysis showed a strong length/correctness pattern:
short answer-first outputs were often correct, while long deliberation chains
often ended in parse_none or wrong answers.
```

Groups:

```text
A: original Step12-style step-by-step baseline
B: answer first, then at most one short justification sentence
C: answer only, no explanation
```

Scope:

```text
20 MathVision-Mini subset questions:
  15 baseline-wrong from Step12
  5 baseline-correct controls from Step12
```

Result:

```text
A original step-by-step:        2/20 correct, parse_none 18/20, avg_len 7587.6
B answer-first + short reason:  4/20 correct, parse_none 0/20,  avg_len 388.6
C answer-only:                  2/20 correct, parse_none 7/20,  avg_len 96.7

B vs A: rescue 3, hurt 1, net +2
C vs A: rescue 1, hurt 1, net 0
```

Rescue/hurt details:

```text
B rescue: Q66, Q91, Q45
B hurt:   Q92
C rescue: Q45
C hurt:   Q92
```

Conclusion:

```text
The trajectory-derived answer-first policy is the only broad positive signal.
Answer-only is too aggressive; it can remove useful minimal reasoning.

This is not a domain visual skill. It is an inference-control / decoding
policy that suppresses harmful long deliberation.
```

## Open Decision For Tomorrow

Do not continue prompt-only domain skill-card patching. The current evidence
says domain-card effects are prompt noise, not reusable visual skill content.

Options to discuss:

```text
1. Treat MathVision/VStar work as a boundary analysis:
   - VStar crop/localization skills: weak or harmful
   - MathVision rendered/oracle/simple-transform intermediates: no stable rescue
   - prompt-only reasoning skill cards: stopped by Step23e ablation
   - executable POCs: Q23 and Q90 only, both isolated
   - trajectory-derived answer-first policy: Step26 net +2/20

2. If continuing on MathVision, require a stricter skill definition:
   a skill must produce a verifiable intermediate artifact or executable
   check, and must transfer across a held-out cluster of similar tasks.

3. If writing a positive result, frame it as behavioral inference control,
   not domain skill learning:
   answer-first + short justification improves over free-form CoT on this
   subset, but does not solve visual perception bottlenecks.
```

Important caution:

```text
VLM-extracts-variables + program-solves is likely useful only in narrow,
templated domains. On open-ended MathVision-style visual math, it risks the
same one-task-one-solver problem, and qwen3-vl-flash may not be able to
auto-generate robust solver skills.
```

## Prompt To Resume With Codex

If the chat context is lost, paste this:

```text
请阅读 /home/sun/image_skill_thinker/exp1_tool_validate/RESUME_NEXT_TIME.md
和 /home/sun/image_skill_thinker/exp1_tool_validate/README.md。
我们正在做 vision skills / think-with-image。
VStar 路线因为定位瓶颈已经停了；MathVision-Mini 上 Q23 grid 和 Q90 card 都是正向 POC，但都是孤例。
paper_folding 因为结构抽取不稳停止。
Step19 rendered visual-state 三轮稳定性后停止；Step20b oracle visual intermediate 严格口径 C rescue=0；
Step21 simple visual transforms rescue=0 且有 hurt；Step22 VStar crop localization rescue=0 且有 hurt。
Step23c 证明 qwen3-vl-flash + image 可以按格式输出短答案；Step23d 一度出现 Q92 grid_path_count 3/3 rescue；
但 Step23e ablation 推翻了这个信号：Q92 上 A/G/B 全 parse_none，只有不相关的 stacking_order card 3/3 正确。
所以 prompt-only reasoning skill card 方向停止。
Step26 做了最终收尾：A 原 step-by-step 2/20，B answer-first+短解释 4/20，C answer-only 2/20；B 相对 A rescue=3 hurt=1 net=+2。
现在不要继续 patch domain skill card，也不要自动生成 domain skill。
可写的正向发现是 trajectory-derived behavioral policy：answer first, keep reasoning short。
如果继续做真正 vision skill，只讨论更严格定义：必须有可验证中间产物或 executable check，并在 held-out cluster 上迁移。
```
