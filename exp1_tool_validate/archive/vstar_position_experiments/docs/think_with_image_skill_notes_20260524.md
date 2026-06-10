# Think-with-Image Skills 讨论记录

日期：2026-05-24

范围：`/home/sun/image_skill_thinker/exp1_tool_validate`

## 1. 当前问题

师兄给的方向是把 skills 用到 **think with image**。当前困难是：如果 skill 只是普通提示词，例如“判断左右要小心”“先观察目标”，它很难稳定提升视觉推理，甚至会伤害 baseline。

我们当前形成的判断：

- skill 不应该只是写给 VLM 看的提示词。
- skill 应该是 **可执行的视觉推理操作模板**。
- 在 think-with-image 方向里，skill 的核心作用是规定：
  - 什么时候构造视觉中间态；
  - 构造什么视觉中间态；
  - 如何验证这个中间态是否可信；
  - 什么时候接受它并覆盖 baseline；
  - 什么时候拒绝并回退 baseline。

一句话定义：

> Skill = trigger + visual operation + intermediate visual state + verifier + accept/reject gate + fallback.

## 2. Baseline 状态

`qwen3-vl-flash` 在 VStarBench 191 题上的 baseline：

```text
155/191 = 81.2%
```

按类别：

```text
direct_attributes: 98/115 = 85.2%
relative_position: 57/76  = 75.0%
```

错题分布：

```text
direct_attributes 错 17 道
relative_position 错 19 道
```

关键观察：

- 17 个属性题错误大多是视觉感知错误。
- exp1 前 20 轮实验显示，属性题上工具和文字技能基本都会系统性伤害 baseline。
- 19 个位置题错误全部是 A/B 左右对调。
- 因此 VStarBench 上最合理的 first target 是 `relative_position`，而不是全题型增强。

## 3. 为什么当前 prompt skill 不够

已有的 skill 文档类似：

```text
遇到左右题：
- 先检测两个物体
- query 要加 "the"
- 用 compare_positions
- 信工具结果
```

这类 skill 的问题：

- 谁来调用工具由模型决定；
- 怎么选 bbox 由模型决定；
- 工具结果什么时候可信由模型决定；
- 工具错了模型也可能照信；
- system prompt 和 skill 冲突时，模型可能忽略 skill；
- 属性题也可能被误导去调用工具。

所以这类 skill 更像“说明书”，不是稳定的视觉推理机制。

## 4. 当前已经实现的 v0 skill

文件：

```text
step10_position_only_full191.py
```

当前 v0 skill 名称可以记为：

```yaml
skill_id: vstar_relative_position_centerline_v0
type: executable_visual_reasoning_skill
scope: VStarBench relative_position only
```

它不是自由 ReAct，而是 deterministic controller。

### 4.1 Trigger

只处理：

```text
category == relative_position
```

且题目必须匹配：

```text
Is X on the left or right side of Y?
```

其它情况直接回退 baseline。

### 4.2 Operation

流程：

```text
1. 从问题中解析 object_a 和 object_b
2. 解析选项映射，例如：
   (A) left / (B) right
   或 (A) right / (B) left
3. 将检测 query 规范化为 "the {object}"
4. 分别检测 object_a 和 object_b
5. 对检测框做过滤：
   - confidence >= min_confidence
   - area_ratio <= max_area_ratio
   - bbox 格式有效
6. 每个目标选择置信度最高的 bbox
7. 检查两个 bbox：
   - IoU <= max_iou
   - center_x gap >= min_center_gap_ratio * image_width
8. 比较两个中心点：
   - center_x(A) < center_x(B) => A is left of B
   - otherwise => A is right of B
9. 将 left/right 映射回选项字母
10. 只有所有检查通过才覆盖 baseline
```

默认 gate：

```yaml
min_confidence: 0.20
max_area_ratio: 0.30
max_iou: 0.50
min_center_gap_ratio: 0.03
```

### 4.3 Fallback

任何一步失败都不改答案：

```text
final = baseline_pred
```

失败原因会记录到 `tool_info.reason`，例如：

```text
parse_failed
detection_failed
bbox_overlap
small_center_gap
option_mapping_failed
```

## 5. v0 实验结果

### 5.1 只跑 baseline 错的 19 道 relative_position

结果文件：

```text
results/step10_position_wrong19.json
```

结果：

```text
Baseline: 0/19
v0 skill: 8/19
Helped: 8
Hurt: 0
Tool accepted: 13
```

救回的题：

```text
126, 132, 135, 153, 156, 180, 184, 185
```

被 gate 拒绝的题：

```text
116 bbox_overlap
140 small_center_gap
151 small_center_gap
154 small_center_gap
162 bbox_overlap
189 bbox_overlap
```

### 5.2 只跑 baseline 对的 57 道 relative_position

结果文件：

```text
results/step10_position_correct57.json
```

结果：

```text
Baseline: 57/57
v0 skill: 50/57
Helped: 0
Hurt: 7
Tool accepted: 40
```

误伤题：

```text
152, 155, 164, 167, 168, 187, 190
```

### 5.3 合并 relative_position 76 题

当前默认 gate 下：

```text
baseline: 57/76 = 75.0%
v0 skill: 58/76 = 76.3%
net: +1
```

折算完整 191：

```text
155/191 -> 156/191
```

这说明 v0 skill 有信号，但 gate 还不够好。

## 6. 离线 gate sweep 结果

使用已保存结果离线扫 gate，不重跑 GroundingDINO。

当前发现：

```text
max_area_ratio 从 0.30 收紧到 0.15：
  helped: 8
  hurt: 5
  net: +3
  relative_position: 60/76
  full 191 估计: 158/191 = 82.7%
```

另一个更保守组合：

```text
min_confidence = 0.30
max_area_ratio = 0.15
  helped: 6
  hurt: 3
  net: +3
```

结论：

- 只调数字 gate，当前上限大约是 full 191 的 +3 题。
- 这低于最初希望的 +8 到 +10。
- 主要瓶颈是检测框语义不可靠：bbox 数字合法，但框住的未必是目标物体。

## 7. “中间视觉状态”是什么意思

当前 v0 只拿 bbox 数字算：

```text
object A bbox = [...]
object B bbox = [...]
center_x(A) < center_x(B)
```

这不是很强的 think-with-image，因为模型/系统没有真正“看见”中间推理状态。

所谓 **中间视觉状态**，是把工具结果画回图像，生成一张可检查的视觉草稿图。

例如对左右题：

```text
原图
  + 红框：object A
  + 蓝框：object B
  + 两个中心点
  + 水平 centerline
  + 箭头或文字标注：A is left/right of B
```

这张带框、点、线、标注的新图就是 intermediate visual state。

它的作用：

- 让推理过程可见；
- 让 verifier 能检查检测框是否语义正确；
- 让系统不要只凭 bbox 数字盲目覆盖 baseline。

## 8. 下一版 v1 skill 设想

v1 可以叫：

```yaml
skill_id: vstar_relative_position_visual_scratchpad_v1
```

核心变化：

```text
检测 A/B
  ↓
生成 annotated image:
  - A bbox
  - B bbox
  - center points
  - horizontal comparison line
  - relation label
  ↓
VLM verifier 只做窄检查:
  - A 框里是否真的是 object_a?
  - B 框里是否真的是 object_b?
  - 两个框是否可用于判断左右?
  - 标注的 left/right 是否符合图像?
  ↓
verifier 通过才覆盖 baseline
否则回退 baseline
```

verifier 输出应该是结构化 JSON，例如：

```json
{
  "box_a_contains_target": true,
  "box_b_contains_target": true,
  "spatial_relation_visible": true,
  "relation": "left",
  "accept": true,
  "reason": "Both boxes contain the requested objects and A is visibly left of B."
}
```

注意：verifier 不应该重新自由答题。它只检查视觉草稿图是否可信。

## 9. v1 的研究意义

v0 的特别之处只是：

```text
prompt skill -> executable controller
```

还不够像 think-with-image。

v1 的特别之处才是：

```text
skill 不只是调用工具；
skill 规定如何构造中间视觉状态；
skill 规定如何验证这个视觉状态；
skill 只有在视觉状态可信时才更新答案。
```

这更符合 think-with-image 的核心：

> Image is not only input. Image becomes a dynamic workspace for reasoning.

## 10. 后续可讨论的问题

下一次恢复讨论时，可以从这几个问题继续：

1. v1 annotated image 应该怎么画？
   - bbox 颜色；
   - center point；
   - centerline；
   - relation label；
   - 是否裁剪局部图。

2. verifier 应该看什么图？
   - 原图 + 标注图；
   - 只看标注图；
   - A/B 局部 crop + 标注图。

3. verifier prompt 怎么写，才能只检查而不是重新答题？

4. 是否需要缓存 annotated images，形成可视化 case study？

5. 是否把这个 v1 做成真正的 skill card：

```yaml
trigger
visual_operation
intermediate_visual_state
verifier
accept_condition
fallback
failure_modes
```

6. 如果 VStarBench 提升有限，是否把同样框架迁移到更适合 think-with-image 的 benchmark：
   - MathVista geometry/chart 子集；
   - MathVision geometry；
   - ChartQA；
   - BLINK spatial reasoning。

## 11. 恢复会话时可以给 Codex 的提示词

如果会话丢失，可以直接发：

```text
请继续阅读 /home/sun/image_skill_thinker/exp1_tool_validate/think_with_image_skill_notes_20260524.md。
我们正在讨论 skills for think-with-image。
当前已有 v0 executable skill: step10_position_only_full191.py。
v0 在 VStarBench relative_position 上救回 8 道错题，但误伤 7 道正确题，默认 gate 对 full 191 只有 +1。
下一步想做 v1: visual scratchpad + VLM verifier，生成带 bbox/centerline 的中间视觉状态，并让 verifier 决定是否覆盖 baseline。
请基于文档继续设计 v1。
```

