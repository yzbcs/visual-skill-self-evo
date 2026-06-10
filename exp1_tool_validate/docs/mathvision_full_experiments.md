# MathVision 实验全记录

> MathVision-Mini 上的全部实验（Step12-26 + ACE-Skill Ablation），按主题分 7 组。

---

## 一、背景

- **Benchmark**: MathVision-Mini（6 个 subject，114 题）
- **模型**: qwen3-vl-flash（Step12-26），qwen3.5-35b-a3b（ACE-Skill Ablation）
- **Baseline**: **13/114 = 11.4%**（各 subject 都很低）
- 从 VStar 转过来的原因: baseline 更低，headroom 更大

Per subject:

```text
combinatorial geometry: 5/19
descriptive geometry:   4/19
transformation geometry: 2/19
topology:               1/19
combinatorics:          1/19
graph theory:           0/19
```

---

## 二、实验 1：Baseline + 机会摸底（Step12, Step17）

### Step12 Baseline

qwen3-vl-flash 直接答题，**13/114 = 11.4%**。headroom 大，看起来很适合做技能增强。

### Step17 机会审计

全 304 题按视觉操作分类，找到 6 个 skill family：

| Family | 题数 | Baseline 错 | 潜力 |
|---|---|---|---|
| grid_coloring_constraint | 19 | 13 | 最大 |
| paper_folding | 10 | 10 | 全错，最强目标 |
| string_rope_counting | 8 | 6 | — |
| path_on_grid | 6 | 5 | — |
| counting_regions | 6 | 5 | — |
| overlap_layer_order | 5 | 5 | — |

**结论**: paper_folding 看起来是最强目标（10 题全错），但这只是机会识别，不证明可做。

---

## 三、实验 2：Executable Skill POC — 单题成功，不可迁移（Step14-16, Step18）

### Step14 Grid Count POC

**动机**: 审计发现 grid 结构题多，尝试用 CV 抽网格线 + 面积计数。

**方案**: 检测图中的水平和垂直网格线，计算单位格子数量，乘以单位面积得到答案。

**结果**: Q23 巧克力心形，baseline 答错(4) → tool 答对(140)，**helped 1/1**。

### Step14b Grid Count Stress Test

**动机**: Q23 成功了，看看能否扩展到更多题。

**方案**: 114 题全部跑 tool-only pass。

**结果**: 28/114 有网格结构，但只有 Q23 问面积。其他 27 题问路径/颜色/排序/Latin square 等。

**关键发现**: **visual structure trigger ≠ task trigger**。28 张图有网格，但只有 1 题是数格子面积。正确的触发模型应该是 question semantics + image structure → skill trigger，不是 image contains grid → skill trigger。

**结论**: Grid-counting 不可扩展，停。

### Step15 Card Layer POC

**动机**: 审计发现 overlap_layer_order 有 5 候选题。

**方案**: 7 步流水线——K-means k=6 分割 → 5 card clusters + 1 background → outline 检测 → white card 检测 → pairwise over/under 关系 → evidence-based 拓扑排序 → VLM 读卡号 → option 匹配。

**结果**: Q90 五张叠放卡牌，baseline 答错(A) → tool 答对(E)，**helped 1/1**。

### Step16 Card Layer Stress Test

**动机**: Q90 成功了，看看能否扩展。

**方案**: 关键词筛选(card/stack/overlap/cover) 114 题，得 15 候选。

**结果**: 15/15 tool_success，但只有 Q90 是真正的卡片堆叠题。Q99 卡片太大 bbox 不准，其他全是 false positive——地板砖、纸条折叠、立方体堆叠、Latin square 等都不适用。

**结论**: Q90 是唯一的 card-layer 目标。不可扩展，停。

### Step18 Paper Folding Pilot

**动机**: Step17 审计中 paper_folding 是最强目标（10 题全错）。

**方案**: 检测折叠线 → 提取孔洞 → 模拟展开 → 匹配选项。

**结果**: 折叠线检测稳定（Q157 水平中线，Q1668 垂直线），但孔洞提取不稳定。Q157 是多步过程图（含箭头/标签/选项/中间态），CV 提取的 hole 候选来自箭头/文字/选项而非真正的孔洞。Q1668 被误分类——它是 fold+cut counting 问题，不是 fold+hole+unfold 问题。

**结论**: family 内部异质性太高（有 hole unfold、有 fold-cut pieces、有 angle folding）。停。

### Executable Skill 总结

三个 executable skill 都有单题 POC（Q23 grid count、Q90 card layer），但 stress test 全部不可扩展：

| POC | 单题 | Stress test 扩展 | 失败原因 |
|---|---|---|---|
| Q23 grid count | 1/1 成功 | 28 有网格，仅 1 题问面积 | visual structure ≠ task |
| Q90 card layer | 1/1 成功 | 15 候选仅 1 题适用 | false positive 太多 |
| Paper folding | — | 折叠线 OK，孔洞提取失败 | family 内异质性高 |

---

## 四、实验 3：视觉中间图 — 从弱到强，一致失败（Step13, Step19-21）

### Step13 Generic Visual Scratchpad

**动机**: 最简单的"加图"方案——通用图像变换能否帮助？

**方案**: 两种模式——views（crop/zoom/edge 增强）和 quadrants（四象限缩放）。测试 4 道 baseline 错的题。

**结果**:

| 模式 | used_scratchpad | helped |
|---|---|---|
| views | 4/4 | **0** |
| quadrants | 4/4 | **0** |

**结论**: 通用图像变换不够，需要任务相关的结构。

### Step19 Visual State 渲染

**动机**: 让 VLM 自己生成中间视觉状态，程序渲染成图，再用 VLM 验证。回到 "think with image" 的原始想法。

**方案**: 三路比较——A: baseline 直接答，B: text-only verifier 只看 JSON spec，C: rendered verifier 看原图+渲染图。20 道 baseline 错题，3 轮稳定性测试。

**结果**:

| | R1 | R2 | R3 |
|---|---|---|---|
| Valid specs | 19/20 | 19/20 | 20/20 |
| B text-only | 0/19 | 1/19 | 2/20 |
| C rendered | 3/19 | 4/19 | 2/20 |

稳定正确仅 **Q90**（3/3 轮）。R3 出现 C≤B。

**结论**: VLM spec→render→verify 这条路走不通。Spec 合法性改善了（16→20），但验证答案不稳定。

### Step20b Oracle Visual Intermediate — 关键上界测试

**动机**: 如果视觉中间图有用，那么人工做的完美中间图应该是最强上界。如果连 oracle 都不行，就说明问题不在中间图质量。

**方案**: 人工制作完美中间图（精确标注、公式、辅助线），20 题，3 轮。严格口径：去掉 oracle 图中的公式泄漏后重新评估。

**结果**:

| 指标 | 值 |
|---|---|
| C rescue over A (stable) | **0** |
| C advantage over B (stable) | **0** |
| C hurts A (stable) | **3** (Q92, Q157, Q11) |

Q126 看似 rescue（C=3/3），但去掉公式泄漏后降到 0/3。

**结论**: **即使 oracle 完美图，rescue=0 且 hurt=3。** 这基本否定了"只要中间图够好，VLM 就会用好"的假设。

### Step21 Simple Visual Transform

**动机**: 也许不是单张中间图的问题，而是需要一组变换图让模型多角度看到信息。

**方案**: Composite sheet——把 crop/zoom/contrast/edge/rotate/flip 组合拼成一张大图。20 题。

**结果**: B rescue=0, C rescue=0, hurt=2-3。Sheet 太大太杂，模型 parse 失败。

### 视觉中间图总结

从弱（通用变换）到强（oracle 完美图），视觉中间图一致 rescue=0：

| 强度 | 实验 | rescue | hurt |
|---|---|---|---|
| 弱 | Step13 generic scratchpad | 0/4 | — |
| 中 | Step19 visual state render | 不稳定（仅 Q90） | — |
| 强 | **Step20b oracle** | **0** | **3** |
| 复合 | Step21 composite sheet | 0 | 2-3 |

三个稳定风险：(1) 增加视觉负担（sheet 太大）；(2) 转移注意力（模型描述中间图而非解题）；(3) 引入伪线索（oracle 公式泄漏假阳性）。

---

## 五、实验 4：Prompt Skill Card — 看起来有效，实际是 noise（Step23-23e）

### Step23-23b: 初始尝试

**动机**: 前面的 executable skill 和视觉中间图都失败了，转向最轻量的方案——纯 prompt 技能卡片。

**方案**: 设计 card schema（skill_id / when_to_use / core_idea / steps / avoid / self_check / output_format），20 题，A/B/C 三组。

**结果**: B rescue=0, C rescue=0, C hurt Q90。更严重的是 A/B parse_none=**27/27=100%**——模型完全不听格式指令。

### Step23c: Format Probe

**动机**: 搞清 parse_none 是格式能力问题还是 prompt 问题。

**方案**: 用更简单的 prompt 测试模型格式输出能力。

**结果**: format_ok=15/16, correct=11。格式能力没坏，是 prompt 太复杂。

### Step23d: Clean Skill Card

**动机**: 简化 prompt（answer-only + validated parser），重测。

**结果**: Q92 rescue **3/3**，初看 marginal positive。

### Step23e: Ablation — 关键反证

**动机**: Q92 的 positive 信号到底来自 skill 内容还是 prompt noise？用 ablation 验证。

**方案**: 同一道 Q92，4 组对比——A baseline、G generic card、R 不相关 card（stacking_order，跟 Q92 网格路径无关）、B 相关 card（grid_path_count）。

**结果**:

| 组 | Card 内容 | Q92 correct | parse_none |
|---|---|---|---|
| A | baseline（无 card） | 0/3 | 3/3 |
| G | generic card | 0/3 | 3/3 |
| R | **不相关** stacking_order card | **3/3** | 0/3 |
| B | **相关** grid_path_count card | 0/3 | 3/3 |

**不相关的 card 反而答对了，相关的全败。** 这推翻了 Step23d 的 positive 信号。

**结论**: 测量结果被 prompt sensitivity 主导。Card 可能通过改变回答长度/格式/注意力节奏产生偶然收益，但不能证明"技能内容被学会并迁移"。**Prompt-only skill card 不能作为 skill claim，除非有 irrelevant-skill control。**

---

## 六、实验 5：GraphIR — 格式好，Grounding 差（Step24-25）

### Step24 Preflight

**动机**: Step23e 否定了 prompt card，回到 executable 方向。GraphIR 介于 prompt 和 executable 之间——模型把图转成 JSON graph，程序用 DP/BFS solver 求解。

**方案**: 筛选可转化的 path_on_grid 题。

**结果**: n_convertible=10, n_baseline_wrong=10。10 题可做。

### Step25a: Q92 训练集成功

**方案**: 模型输出 GraphIR JSON（nodes/edges/weights），程序用 DP solver 计算最短路径。

**结果**: Q92 extraction **3/3**，solver **3/3**，answer match GT。简单 3×3 grid 成功。

### Step25b: Holdout 全败

**结果**:

| 题目 | JSON valid | Solver match GT | 失败点 |
|---|---|---|---|
| Q92 (train) | 3/3 | **3/3** | — |
| Q1301 (holdout) | 3/3 | **0/3** | king move 规则抽不全 |
| Q739 (holdout) | 3/3 | **0/3** | 停车场图复杂，grid size 和 blocked cells 都错 |

**结论**: GraphIR 格式好、solver 好，瓶颈在**视觉 extraction**。训练集成功是因为 Q92 简单 3×3 grid；holdout 失败是因为复杂图里 JSON 合法但内容错。**好接口不是好结果。**

---

## 七、实验 6：Behavioral Policy — 唯一正信号（Step26）

### 动机

从 Step20b、Step23、Step25、Step26 的 raw trajectories 看，最强规律不是某个题型方法，而是输出行为：

- output starts with `ANSWER:` → 高概率正确，1-3 句
- long free-form reasoning → 高概率 parse_none 或错误
- describes intermediate/oracle image → 容易偏离原题

### 方案

20 道 baseline 错题，3 组 prompt policy：

- A: original step-by-step（原长推理链）
- B: answer-first + one short sentence（先答再一句解释）
- C: answer-only（只输出答案字母）

### 结果

| Group | Prompt | Correct | Parse none | Avg len |
|---|---|---|---|---|
| A | original step-by-step | 2/20 | 18/20 | 7587.6 |
| B | **answer-first + short reason** | **4/20** | **0/20** | 388.6 |
| C | answer-only | 2/20 | 7/20 | 96.7 |

B vs A: rescue=3 (Q66, Q91, Q45), hurt=1 (Q92), **net=+2**。

### 结论

这不是 domain vision skill，是**输出行为约束**。answer-first 解决了两个问题：(1) 格式合规（parse_none 18→0），(2) 降低无效思考（2→4）。但也会 hurt Q92（简单 grid path 题被 short answer 搞砸），说明不能 answer-only。

**这是 MathVision 上唯一的 broad positive signal。**

---

## 八、实验 7：ACE-Skill 范式 Ablation — 工具越完善结果越差（Phase 1-3）

> 详见 `ace_xskill_memory/mathvision_skill_ablation_v1/README.md`

### 背景

- **Benchmark**: MathVision-Mini，11 题精选（5 种角色）
- **模型**: qwen3.5-35b-a3b
- **动机**: 验证 ACE-Skill/XSkill 的工具调用范式是否适用于 MathVision

### Phase 2 V3: Skill-Only

方法论型 skill 以 prompt 注入，无主动工具调用。A=7/11, B=**10/11**, C=**10/11**。Skill 有 modest 收益，被动工具有副作用。

### Phase 3 V1: 文本解析 Agentic

工具通过 prompt 文本告知，代码块正则提取执行。D=9/11，模型工具使用率 3/11。文本方式无法可靠触发代码调用。

### Phase 3 V2: Function Calling + Subprocess

标准 OpenAI FC 接口。D=**4/11**，工具使用率 11/11（39 calls），代码成功率 28%。大量超时/报错/变量名错误。代码跑通的题全对了。

### Phase 3 V3: FC + Jupyter + 代码模板

Jupyter kernel（状态持久化）+ skill 内完整代码模板 + FC。D=**2/11**，工具使用率 11/11（38 calls），代码成功率 **100%**。代码跑通但推理错。Held-out 0/4。

### 退化路径

```
Skill-only (方法论 prompt):   10/11
  → 加文本式工具提示:           9/11
    → 加 FC:                    4/11
      → 修复代码执行:           2/11
```

**每一步"工程改进"都让结果更差。** MathVision 不是工具驱动型任务，不用工具也能做。工具调用引入了新的失败模式——模型过度依赖代码输出，从正确输出中推出错误答案。

---

## 九、MathVision 全景总结

### 按技能形式汇总

| 技能形式 | 代表实验 | 核心指标 | 结论 |
|---|---|---|---|
| Executable Skill | Q23/Q90 POC | 单题 1/1，stress 不可扩展 | 最健康形态但退化成孤例 |
| 视觉中间图 | Step13-21 | 从弱到强一致 rescue=0 | 全面失败 |
| Prompt Skill Card | Step23-23e | 不相关 card 反而更好 | 内容不因果，prompt noise |
| GraphIR | Step24-25 | 训练集 3/3，holdout 0/3 | 格式好，grounding 差 |
| Behavioral Policy | Step26 | 2/20→4/20, net +2 | **唯一 broad positive signal** |
| ACE-Skill 工具调用 | Phase 2-3 | 10/11→2/11 退化 | 非工具驱动任务上是负优化 |

### 核心结论

1. **Executable skill 单题有效但不泛化**: Q23/Q90 各 1 题，stress test 无额外受益
2. **视觉中间图全面失败**: 从弱（通用变换）到强（oracle 完美图），一致 rescue=0
3. **Prompt skill card 内容不因果**: Step23e 证明不相关 card 反而更好
4. **GraphIR 好接口不是好结果**: 训练集成功，holdout 全败（视觉 grounding 不迁移）
5. **唯一稳定正信号是 answer-first behavioral policy**: 不是 domain skill，是 inference control
6. **ACE-Skill 范式在非工具驱动 benchmark 上是负优化**: 工具越完善结果越差
