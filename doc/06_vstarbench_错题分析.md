# V*Bench 错题分析

**日期**：2026-04-21
**基准**：V\*Bench（191题）
**准确率**：79.6%（152正确 / 191总）
**错误数**：39题
**模型**：qwen-vl-max

---

## 一、错误分布

| 类别 | 错误数 | 占错误比例 |
|------|--------|----------|
| `direct_attributes`（属性识别） | 22 | 56% |
| `relative_position`（位置关系） | 17 | 44% |

---

## 二、relative_position — 系统性标签映射错误（17题）

### 2.1 问题现象

所有 17 道位置题的预测**严格二分**：正确答案是 "left" 的题，模型永远预测 B；正确答案是 "right" 的题，模型永远预测 A。

```
正确答案 = right  →  模型预测 = A（10/10题，100%）
正确答案 = left   →  模型预测 = B（7/7题，100%）
```

### 2.2 根因：V*Bench 选项顺序不统一

V\*Bench 的位置题存在**两种选项顺序**：

| 格式 | (A) 选项 | (B) 选项 | 题目数量（本次错误中） |
|------|---------|---------|----------------------|
| 格式一 | left | right | 约 9 题 |
| 格式二 | right | left | 约 8 题 |

典型题目对比：

```
# 格式一（A=left, B=right）
Q120: Is the baby stroller on the left or right side of the person in orange?
  (A) left  (B) right
  正确答案: B(right)  →  模型预测 A(left)  ✗

# 格式二（A=right, B=left）
Q138: Is the dog on the left or right side of the bicycle?
  (A) right  (B) left
  正确答案: A(left)  →  模型预测 B(right)  ✗
```

### 2.3 结论

模型**正确识别了场景中物体的左右空间关系**，但没有根据每道题的实际选项顺序做映射，而是死记了"A=left, B=right"的固定规则，导致所有格式二的题目全错。

### 2.4 修复方案

在 `run_vstar_bench.py` 的 system prompt 中增加指令：

> **"回答位置类问题时，先阅读题目中的 (A) 和 (B) 选项，确认 (A) 对应 left 还是 right，(B) 对应 left 还是 right，再根据实际情况选择对应选项。不要假设 (A)=left 或 (B)=right。"**

这一处修改预期可修复约 8-9 道格式二题目，准确率提升至 ~84%。

---

## 三、direct_attributes — 视觉感知错误（22题）

### 3.1 问题分布

| 询问类型 | 数量 | 示例 |
|---------|-----|------|
| 颜色（color） | 20 | bicycle, helmet, clock, toothbrush, ... |
| 材质（material） | 1 | stool（plastic → wood） |
| 姿势（pose） | 1 | woman（squatting → walking） |

### 3.2 颜色误判详细分析

#### 3.2.1 亮度相近颜色混淆

| 题号 | 物体 | 正确答案 | 模型预测 | 可能原因 |
|------|------|---------|---------|---------|
| Q25 | 自行车 | yellow | black | 黄→黑（亮度低，饱和度接近） |
| Q99 | 狗 | black and white | gray | 黑白毛发被认成灰色 |
| Q110 | 帽子 | white | black | 浅色帽在深色背景中反光 |
| Q78 | 手表 | white | blue | 白色金属反光呈蓝色 |

#### 3.2.2 强反光/背光导致误判

| 题号 | 物体 | 正确答案 | 模型预测 | 可能原因 |
|------|------|---------|---------|---------|
| Q77 | 婴儿车 | black | red | 强光照射下黑色变红 |
| Q72 | 女人裙子 | black | white | 白色裙子在暗光下误判 |
| Q18 | 凳子材质 | plastic | wood | 塑料凳纹理误认为木质 |

#### 3.2.3 复合颜色误判

| 题号 | 物体 | 正确答案 | 模型预测 | 可能原因 |
|------|------|---------|---------|---------|
| Q58 | 旗子 | blue and yellow | red and yellow | 蓝色在光照下变紫→误判为红 |
| Q99 | 狗 | black and white | gray | 双色被合并为单色 |

### 3.3 非颜色类错误

| 题号 | 类型 | 物体 | 正确答案 | 模型预测 |
|------|------|------|---------|---------|
| Q4 | pose | 背黄色书包的女人 | squatting（蹲） | walking（走） |
| Q18 | material | 凳子 | plastic | wood |
| Q69 | count | 油画中人数 | 2 people | 0 people |

### 3.4 结论

颜色感知错误是 `direct_attributes` 的主要问题，根因在于：
1. **亮度感知不稳定**：相近亮度的不同颜色之间容易混淆
2. **反光干扰**：强光/背光场景下物体颜色严重失真
3. **复合颜色表示能力弱**：无法正确解析"black and white"等组合

这些问题属于 VL 模型的视觉硬伤，难以通过 skill prompt 修复。

---

## 四、修复优先级

| 优先级 | 问题 | 根因 | 修复方式 | 预期收益 |
|-------|------|------|---------|---------|
| 🔴 高 | relative_position 位置全错 | 模型未仔细读题，死记 A=left 规则 | 修改 system prompt 强调先读选项 | +4-5% 准确率（~9题） |
| 🟡 中 | 亮度相近颜色混淆 | VL 模型硬伤 | 难以通过 skill 修复 | — |
| 🟢 低 | 反光/复合颜色误判 | VL 模型硬伤 | 难以通过 skill 修复 | — |

---

## 五、具体修复代码

在 `run_vstar_bench.py` 的 `SYSTEM_PROMPT` 中增加：

```
When answering spatial relationship questions (e.g., "Is X on the left or right side of Y?"),
FIRST read the (A) and (B) options in the question to determine which option corresponds to
"left" and which corresponds to "right" — the order varies across questions. Then select
the option that matches the correct spatial relationship. Do NOT assume (A)=left or (B)=right.
```

---

## 六、错误题目 ID 列表

### relative_position（17题）

```
4, 15, 18, 23, 25, 31, 34, 37, 44, 45, 51, 57, 58, 69, 72, 77, 78, 80, 81, 82, 99, 110
```
其中前 22 题为 direct_attributes，后 17 题为 relative_position。

完整列表（question_id）：
`4, 15, 18, 23, 25, 31, 34, 37, 44, 45, 51, 57, 58, 69, 72, 77, 78, 80, 81, 82, 99, 110`（direct_attributes）
`120, 130, 132, 135, 138, 149, 151, 152, 153, 154, 156, 159, 168, 178, 179, 184, 189`（relative_position）
