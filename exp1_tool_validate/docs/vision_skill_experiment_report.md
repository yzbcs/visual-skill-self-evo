# Vision Skill 实验报告：26+5 步边界探索

> 一句话总结：我们测试了 6 种 skill 形式（executable solver、visual intermediate、oracle image、prompt skill card、GraphIR、behavioral policy）+ ACE-Skill 范式 ablation，在 MathVision-Mini 和 VStar 上跑了 31 轮实验。结论是——**domain vision skill 在当前 benchmark 上没有可迁移的证据**。唯一稳定正信号是 answer-first behavioral policy（net +2/20）。ACE-Skill 范式（Function Calling + 代码执行）从 Skill-only 10/11 退化到 FC+Jupyter+模板 2/11，证明 MathVision 不是工具驱动型任务，benchmark 选择比 skill 设计更重要。

## 0️⃣ 总览

### 📊 全部实验汇总

| 方向 | Skill 形式 | 代表实验 | 核心指标 | 结论 |
|---|---|---|---|---|
| VStar 定位增强 | crop/zoom 辅助答题 | Step22 | rescue 0/35, hurt 4/40 | crop 丢上下文，定位不准下游全崩 |
| MathVision grid 计数 | CV 抽结构 + solver | Q23 POC | help 1/1，stress 仅 Q23 适用 | 单题 POC，不可迁移 |
| MathVision 卡牌排序 | segmentation + overlap + VLM | Q90 POC | help 1/1，stress 仅 Q90 适用 | 同上，孤例 |
| Generic visual scratchpad | crop/zoom/edge/quadrant | Step13 | help 0/4 | 图像变换不够，需要任务结构 |
| Visual state 渲染 | VLM→JSON→render→verify | Step19 R1-R3 | 稳定正确仅 Q90 | spec 改善但 verify 不稳定 |
| Oracle visual intermediate | 人工完美中间图 | Step20b | rescue 0, hurt 3 | 即使 oracle 也无独立 rescue |
| Simple visual transform | composite sheet | Step21 | rescue 0, hurt 2-3 | sheet 太大太杂，parse 失败 |
| Prompt skill card | when_to_use+steps+avoid | Step23-23e | 相关 card 失败，不相关成功 | 内容不因果，prompt noise |
| GraphIR | nodes/edges + DP solver | Step24/25 | Q92 3/3，holdout 0/3 | 格式好，视觉 grounding 不迁移 |
| Behavioral meta-skill | answer-first + short reason | Step26 | 2/20→4/20, net +2 | 唯一 broad positive signal |
| ACE-Skill ablation: Skill-only | 方法论 prompt 注入 | Phase 2 V3 | 7/11→10/11 | modest 收益 |
| ACE-Skill ablation: 文本解析 agentic | ```python 正则提取 | Phase 3 V1 | 9/11 (工具使用 3/11) | 模型不调工具 |
| ACE-Skill ablation: FC+subprocess | Function Calling | Phase 3 V2 | 4/11 (代码成功率 28%) | 大量超时/报错 |
| ACE-Skill ablation: FC+Jupyter+模板 | Jupyter kernel + 代码模板 | Phase 3 V3 | **2/11** (代码成功率 100%) | 代码跑通但推理错 |

### 🎯 阶段判断

这不是"完全没有东西"。更准确的说法是：

1. **工具型结构抽取确实能救题**，Q23、Q90、Q92 都有正向 POC。
2. **但成功没形成可迁移 skill family**，stress test 或 holdout 一上来就掉。
3. **Prompt-only skill card 不可信**，Step23e 证明相关 card 并不比不相关 card 更有效。
4. **视觉中间图路线风险极高**，即使 oracle 图也可能让模型偏离原题。
5. **轨迹里最稳定的可复用信号是行为约束**：少想、先答、短解释。
6. **ACE-Skill 范式在非工具驱动 benchmark 上是负优化**：Skill-only 10/11 → 工具调用 2/11。

---

## 1️⃣ VStar：工具+技能在视觉定位 benchmark 上的边界探索

### 📈 背景

- **Benchmark**: VStarBench（191 题，选择题 A-E）
- **模型**: qwen3-vl-flash（通过 DashScope API）
- **Baseline**: **155/191 = 81.2%**（direct_attributes 85.2%, relative_position 75.0%）
- **测试集**: 39 道难题（baseline = **15/39 = 38.5%**）
- **工具集**: detect_objects (GroundingDINO), find_color_dominant, compare_positions, count_objects, crop

VStar 题型分两类：**direct_attributes**（颜色/材质/姿态，22 题）和 **relative_position**（左右/前后关系，17 题）。两类题的核心瓶颈不同——属性题依赖视觉感知精度，位置题依赖坐标系推理。

---

### 🧪 实验 1：裸工具 vs 技能引导 vs 改造工具（R8, R10, R11）

**动机**: 隔离三个因素——工具本身是否有用？技能引导能否教会模型用工具？工具质量对结果的影响有多大？

**R8 裸工具（无技能引导）**: 给模型 5 个工具定义（Function Calling `tool_choice="auto"`），不给任何使用指导。模型会主动调工具（108 次调用），但不会正确使用——检测到的 bbox 不准，HSV 颜色分析误导，工具返回的错误信号比模型自己的直觉更差。

**R10 技能引导 + 旧像素颜色工具**: 往 system prompt 注入手写技能文档（query 格式 `"the {物体名}"`、调用策略、常见错误），ReAct 循环让模型自主调工具。颜色判断用像素级 HSV 分桶。位置题大幅提升（7→12），但属性题崩了——HSV 对 27×27px 小区域极度不准，6 道颜色题从对变错。

**R11 VLM 裁剪判断颜色（改造工具）**: 把 find_color_dominant 从像素 HSV 改成"裁剪区域 → 发 VLM 问颜色"。属性题从 2/22 恢复到 6/22，首次超过 baseline。

**结果对比**:

| 实验 | 正确率 | Net | 属性题 | 位置题 | 工具调用 |
|---|---|---|---|---|---|
| Baseline | 15/39 = 38.5% | — | 8/22 | 7/17 | 0 |
| R8 裸工具 | 10/39 = 25.6% | **-5** | 5/22 | 5/17 | 108 |
| R10 旧颜色 skill | 14/39 = 35.9% | -1 | **2/22** | **12/17** | 108 |
| R11 VLM 颜色 skill | 16/39 = 41.0% | **+1** | 6/22 | 10/17 | 108 |

**结论**: 三层发现——(1) 裸工具有害（Net=-5），模型会调但调不好；(2) 技能引导能修复裸工具的负效果（Net 从 -5 到 -1），但受限于工具质量；(3) **换更好的工具比优化技能更有效**（HSV→VLM，Net 从 -1 到 +1）。位置技能持续有效是因为 compare_positions 的几何计算比模型"直觉"可靠；属性技能受限于检测精度。

---

### 🧪 实验 2：技能驱动最优方案（R16）

**动机**: R15 发现当 system prompt 说"请先用工具"而技能说"别调工具"时，模型完全无视技能。尝试让 system prompt 保持中立，技能成为唯一的策略来源。

**方案**:
- system prompt 只说 "You are a visual reasoning assistant."，不含任何策略指令
- 位置/计数技能内含 "请先使用工具获取需要的信息"
- 属性技能内含 "禁止调用任何工具，直接用你的视觉判断"

**结果**: **17/39 = 43.6%**（Net = +2）——历史最优

| | Baseline | R11 VLM skill | **R16 技能驱动** |
|---|---|---|---|
| 正确率 | 15/39 | 16/39 | **17/39** |
| 属性题 | 8/22 | 6/22 | **6/22** |
| 位置题 | 7/17 | 10/17 | **11/17** |
| 属性题工具调用 | — | 64 次 | **29 次** |

**结论**: system prompt 不能和 skill 矛盾。策略完全交给技能后，模型确实减少了属性题的工具调用（64→29 次），find_color_dominant 只调了 4 次（之前 21 次）。但整体提升 marginal（只比 baseline 多对 2 题），属性题仍然 -2。

---

### 🧪 实验 3：视觉反馈尝试（R12, R13）

**动机**: R11 中工具产生了裁剪图但没有发给模型看。如果让模型看到工具处理的区域，能否帮助判断？

**R12 裁剪图/标注图反馈**: 两种方式——(A) 直接发裁剪图，(B) 在原图上画检测框。两种都比不发图更差。Q34 从对变错（BROKE）。

**R13 小区域自动扩展**: 检测区域太小（<50px）导致颜色不准，以中心扩展 2x/3x。只修复 2/8。

**结果**: 两轮尝试一致无效。

**结论**: 视觉反馈的前提是检测准确。GroundingDINO 的检测框偏移到物体边缘/背景时，发裁剪图等于发错误信息。扩展也只是以中心放大，位置错了不能靠放大修复。**检测质量是工具增强推理的硬上限。**

---

### 🧪 实验 4：纯文字技能消融（R17, R18, R19）

**动机**: 隔离技能知识本身的价值。如果只给推理策略而不给工具，能否提升正确率？测试了三种策略写法。

**R17 详细推理策略**: 位置题提醒"以图像坐标系判断左右"，颜色题提醒"小心背景干扰、先定位物体"。属性题从 8/22 崩到 2/22——"小心背景干扰"让模型过度分析、自我怀疑。

**R18 排除法策略**: 换成"先排除不可能的选项，对比剩余选项"。比 v1 好（12→14），但属性仍只有 4/22。发现所有 HURT 的属性题模型都选了 A——排除法引入了选项 bias。

**R19 物理特征知识**: 换成具体物理知识（颜色易混淆对、材质判断特征表）。13/39，仍不如 baseline。

**结果对比**:

| 版本 | 正确率 | Net | 属性题 | 位置题 |
|---|---|---|---|---|
| Baseline | 15/39 | — | 8/22 | 7/17 |
| v1 详细策略 | 12/39 | -3 | **2/22** | 10/17 |
| v2 排除法 | 14/39 | -1 | 4/22 | 10/17 |
| v3 物理特征 | 13/39 | -2 | 4/22 | 9/17 |

**结论**: **三次尝试全部不如 baseline。** 纯文字技能对位置题有效（纠正了坐标系推理错误），但对属性题一致有害。属性题的错误在**视觉感知层面**——模型看错了颜色，不管写什么文字指导都无法弥补。这揭示了文字技能的作用边界：**只能纠正推理错误，不能改善视觉感知。**

---

### 💡 VStar 总结

| 条件 | 正确率 | Net | 属性题 | 位置题 |
|---|---|---|---|---|
| Baseline | 15/39 = 38.5% | — | 8/22 | 7/17 |
| R8 裸工具 | 10/39 = 25.6% | -5 | 5/22 | 5/17 |
| R11 VLM skill | 16/39 = 41.0% | +1 | 6/22 | 10/17 |
| **R16 技能驱动** | **17/39 = 43.6%** | **+2** | 6/22 | 11/17 |
| R17-19 纯文字（最好） | 14/39 | -1 | 4/22 | 10/17 |

VStar 上的核心瓶颈是**检测/定位精度**。GroundingDINO 对小物体和复杂场景检测不准，直接限制了所有下游技能和工具的效果。最优方案（R16，Net=+2）的提升来自位置题的几何计算，属性题始终是负的。

**停止 VStar 主攻的原因**: (1) 检测精度是硬上限，不是技能能解决的；(2) 即使最优方案也只 marginal +2；(3) 需要换不需要精确定位的 benchmark 来验证技能框架的真正潜力。

---

## 2️⃣ MathVision：Executable Skill 的单题 POC

### 📈 现况

MathVision-Mini 选了 6 个 subject（combinatorial geometry、descriptive geometry、transformation geometry、topology、graph theory、combinatorics），baseline **13/114 = 11.4%**。

这给了很大 headroom，也解释了为什么一开始觉得应该能出 skill。

### 🧪 Executable Visual Skill 代表结果

| 题目 | Skill | 做法 | 结果 | Insight |
|---|---|---|---|---|
| Q23 | grid/unit-square counting | grid line detection + area count | baseline wrong → tool answer `140`，help **1/1** | 干净 unit-grid 图上可行 |
| Q90 | card layer order | segmentation + overlap + VLM 读卡号 + option match | baseline wrong → `E`，help **1/1** | CV 负责结构，VLM 只读 label |
| Q92 | graph/grid path count | GraphIR JSON + DP solver | extraction **3/3**，solver **6=GT** | 简单网格上可稳定 |

### 📌 指标收益

这些是最像"真正技能"的成功：有中间产物、可检查、可执行。

**但不可迁移**：

```text
Q23 stress test: 28/114 有 grid structure，但真正问 unit-square area 的只有 Q23
Q90 stress test: keyword candidates 15/114，真正 card-layer target 只有 Q90
Q92 transfer 到 Q1301/Q739: 全部失败
```

### 💡 Insight

Executable skill 是最健康的形态，但在 MathVision 上容易退化成**一题一个 solver**。

真正的问题是：
1. **视觉结构相似 ≠ 任务相同**：grid 可能是面积、路径、颜色、排序、Latin square
2. **题面语义和图结构必须共同触发 skill**，单靠 image trigger 大量 false positive
3. **VLM extraction 不可靠**：复杂图里抽出的 JSON 很合法，但内容错

---

## 3️⃣ 视觉中间图：从弱到强，一致失败

### 📈 现况

"Think with image" 的直觉是：给模型一张更好的图，它应该更会做。我们试了三种强度。

### 🧪 弱：Generic Visual Scratchpad (Step13)

```text
views mode:     helped 0/4
quadrants mode: helped 0/4
```

裁剪、增强、边缘、四象限缩放——不是"加一张图就会更会想"。

### 🧪 中：VLM 渲染中间图 (Step19)

VLM 生成 visual-state JSON，程序 render 成中间图，三轮稳定性测试：

| | R1 | R2 | R3 |
|---|---|---|---|
| Valid specs | 19/20 | 19/20 | 20/20 |
| B text-only | 0/19 | 1/19 | 2/20 |
| C rendered | 3/19 | 4/19 | 2/20 |

稳定正确仅 **Q90**（3/3 轮）。R3 出现 C ≤ B。

### 🧪 强：Oracle Visual Intermediate (Step20b)

**人工做的完美中间图**，严格口径评估：

| 指标 | 值 |
|---|---|
| C rescue over A (stable) | **0** |
| C advantage over B (stable) | **0** |
| C hurts A (stable) | **3** (Q92, Q157, Q11) |

关键修正：Q126 看起来是 rescue，但**去掉 oracle 图中的公式泄漏后**，C 从 3/3 降到 0/3。

### 🧪 Simple Visual Transform (Step21)

Composite sheet（crop/zoom/contrast/edge/rotate/flip 组合图）：

| | B (simple sheet) | C (rotation sheet) |
|---|---|---|
| stable rescue | 0 | 0 |
| stable hurt | 2 (Q11, Q105) | 1 (Q11) |

### 💡 Insight

视觉中间图不是天然帮助。它有三个稳定风险：

1. **增加视觉负担**：composite sheet 太大太杂，parse_none 暴涨
2. **转移注意力**：模型开始描述中间图，不是解原题
3. **引入伪线索**：oracle 图泄漏公式会假阳性；去泄漏后正信号消失

**Step20b 是关键上界测试**。即使是人工 oracle 图，严格口径下 rescue=0 且 hurt=3。这基本否定了"只要中间图够好，VLM 就会用好"的假设。

---

## 4️⃣ Prompt Skill Card：看起来有效，实际是 Noise

### 📈 现况

Step23 设计了 card schema：`skill_id / when_to_use / core_idea / steps / avoid / self_check / output_format`

### 🧪 Step23-23d: 初看有信号

| 实验 | 结果 |
|---|---|
| Step23 | B rescue 0, C rescue 0, C hurt Q90 |
| Step23b | A/B parse_none **27/27 = 100%**（模型完全不听格式指令） |
| Step23c | 证明格式能力没坏（probe 全 parse 成功） |
| Step23d | Q92 rescue **3/3**，初看 marginal positive |

### 🧪 Step23e: Ablation 推翻一切

同一道 Q92，4 组对比：

| 组 | Card 内容 | Q92 correct | parse_none |
|---|---|---|---|
| A | baseline（无 card） | 0/3 | 3/3 |
| G | generic card | 0/3 | 3/3 |
| R | **不相关** stacking_order card | **3/3** | 0/3 |
| B | **相关** grid_path_count card | 0/3 | 3/3 |

### 💡 Insight

Step23e 是这条线的关键反证：真正答对的是**不相关的 card**，相关的反而全 parse_none。

这说明测量结果被 **prompt sensitivity 主导**。它可能通过改变回答长度、格式、注意力节奏产生偶然收益，但不能证明"技能内容被学会并迁移"。

**结论：Prompt-only skill card 不能作为主要 claim**。除非有 held-out transfer + content ablation，否则不能说它是 skill。

---

## 5️⃣ GraphIR：格式好，Grounding 差

### 📈 现况

介于 executable skill 和 prompt skill 之间的结构：模型负责把图转成 GraphIR JSON，程序负责 DP/BFS/route check。

### 🧪 结果

| 题目 | 角色 | JSON valid | Solver match GT | 失败点 |
|---|---|---|---|---|
| Q92 | train | **3/3** | **3/3** | 简单 3×3 grid，成功 |
| Q1301 | holdout | 3/3 | **0/3** | king move 规则抽不全 |
| Q739 | holdout | 3/3 | **0/3** | grid size、blocked cells 都错 |

### 💡 Insight

GraphIR 格式没问题，solver 没问题，**瓶颈在 extraction**：

1. Q1301：rule grounding 失败（知道是 king，没扩展成 8 方向）
2. Q739：visual grounding 失败（停车场图复杂，JSON 合法但内容错）

GraphIR 是**好接口，不是好结果**。适合保留到工具驱动型 benchmark 继续测。

---

## 6️⃣ Behavioral Meta-Skill：唯一正信号

### 📈 现况

从 Step20b、Step23、Step25、Step26 的 raw trajectories 看，最强规律不是某个题型方法，而是输出行为：

| Pattern | 现象 |
|---|---|
| output starts with `ANSWER:` | 高概率正确，1-3 句 |
| long free-form reasoning | 高概率 parse_none 或错误 |
| describes intermediate/oracle image | 容易偏离原题 |

### 🧪 Step26: Answer-First Policy

| Group | Prompt policy | Correct | Parse none | Avg len |
|---|---|---|---|---|
| A | original step-by-step | 2/20 | 18/20 | 7587.6 |
| B | answer-first + one short reason | **4/20** | **0/20** | 388.6 |
| C | answer-only | 2/20 | 7/20 | 96.7 |

| 对比 | Rescue | Hurt | Net |
|---|---|---|---|
| B vs A | 3 | 1 | **+2** |
| C vs A | 1 | 1 | 0 |

B rescue: Q66, Q91, Q45。B hurt: Q92。

### 💡 Insight

长推理不是更强，很多时候是**模型没有收敛的信号**。

这不是 domain vision skill，但它是目前唯一 broad positive signal。`answer-first + short reason` 解决了两个问题：
1. 格式合规：parse_none 从 18/20 → 0/20
2. 降低无效思考：accuracy 从 2/20 → 4/20

但也会 hurt Q92，说明不能 answer-only。

---

## 7️⃣ ACE-Skill 范式 Ablation：工具越完善，结果越差

### 📈 现况

前 26 步实验证明 MathVision/VStar 上的 domain vision skill 难以泛化。但我们还没按 ACE-Skill/XSkill 论文的设定测试：**skill + Function Calling + 代码执行**。

ACE-Skill 论文中全部 4 个 benchmark（TIR-Bench、VisualToolBench、MMSearch-Plus、AgentVista）都是**工具驱动型任务**。问题是：把这套范式搬到 MathVision 上会怎样？

代码：`ace_xskill_memory/mathvision_skill_ablation_v1/`

### 🧪 实验设计

**数据**: 11 道题，5 种角色分配：

| 角色 | 题目 | 目的 |
|---|---|---|
| debug_anchor | Q1301 | 回归测试 |
| development_anchor | Q195, Q417, Q27 | 写 skill 参考题 |
| held_out_scored | Q29, Q526, Q1781, Q819 | 核心计分 |
| negative_control_gate | Q1813, Q418 | skill 不应帮助 |
| stress_misinjection | Q1709 | 注入不相关 skill |

**Skill**: 4 个方法论型 skill（grid_dimensions、grid_square_shortest_path、grid_occupancy_optimization、die_orientation_path），含 OpenCV 代码模板。

### 🧪 Round 1: Phase 2 V3 — Skill-Only（A/B/C）

方法论型 skill 以 prompt 注入，无主动工具调用。

| 角色 | A (baseline) | B (skill-only) | C (skill+被动工具) |
|---|---|---|---|
| held_out_scored (4题) | 3/4 | **4/4** | 3/4 |
| development_anchor (3题) | 1/3 | **3/3** | **3/3** |
| debug_anchor (1题) | 0/1 | 0/1 | **1/1** |
| negative_control (2题) | **2/2** | **2/2** | **2/2** |
| **总计** | **7/11** | **10/11** | **10/11** |

Skill-only modestly 有效：7/11 → 10/11。被动工具注入反而降了 Q29。

### 🧪 Round 2: Phase 3 V1 — 文本解析式 Agentic

| | A | B | C | D |
|---|---|---|---|---|
| 全部 | 7/11 | **10/11** | **10/11** | 9/11 |
| held_out | 3/4 | **4/4** | 3/4 | **4/4** |

模型工具使用率：**3/11**。文本方式无法可靠触发代码调用。

### 🧪 Round 3: Phase 3 V2 — FC + Subprocess

| | A | B | C | D (FC) |
|---|---|---|---|---|
| 全部 | 7/11 | **10/11** | **10/11** | **4/11** |
| held_out | 3/4 | **4/4** | 3/4 | **1/4** |

模型工具使用率：**11/11**（39 次调用）。代码成功率：**28%**（11/39）。

FC 大幅提升工具使用率，但代码质量差：大量超时、变量名错误、重复死循环。代码跑通的题**全对了**。

### 🧪 Round 4: Phase 3 V3 — FC + Jupyter + 代码模板

3 层工程优化：Jupyter kernel（状态持久化）+ skill 内代码模板（copy & adapt）+ Function Calling。

| | A | B | C | D (V3) |
|---|---|---|---|---|
| 全部 | 7/11 | **10/11** | **10/11** | **2/11** |
| held_out | 3/4 | **4/4** | 3/4 | **0/4** |

模型工具使用率：**11/11**（38 次调用）。代码执行成功率：**100%**（38/38）。

逐题详情：

| QID | 角色 | GT | A | B | C | D | 代码(成功/总) | Turns |
|---|---|---|---|---|---|---|---|---|
| 29 | held_out | 10 | ✗ | ✓ | ✗ | ✗ | 4/4 | 5 |
| 526 | held_out | 21 | ✓ | ✓ | ✓ | ✗ | 5/5 | 5 |
| 1781 | held_out | 3 | ✓ | ✓ | ✓ | ✗ | 4/4 | 5 |
| 819 | held_out | 4 | ✓ | ✓ | ✓ | ✗ | 3/3 | 5 |
| 1301 | debug | 4 | ✗ | ✗ | ✓ | ✗ | 5/5 | 5 |
| 195 | dev | 3 | ✗ | ✓ | ✓ | ✗ | 4/4 | 5 |
| 417 | dev | 1 | ✓ | ✓ | ✓ | ✗ | 3/3 | 5 |
| 27 | dev | A | ✗ | ✓ | ✓ | ✗ | 2/2 | 3 |
| 1813 | neg_ctrl | 4 | ✓ | ✓ | ✓ | ✓ | 3/3 | 5 |
| 418 | neg_ctrl | 60 | ✓ | ✓ | ✓ | ✗ | 4/4 | 5 |
| 1709 | stress | 7 | ✓ | ✓ | ✓ | ✓ | 1/1 | 2 |

### 📌 五轮汇总

| Round | 方案 | 正确率 | 工具使用 | 代码成功 | 核心瓶颈 |
|---|---|---|---|---|---|
| Phase 2 V3 | Skill-only | **10/11** | - | - | 被动工具注入有副作用 |
| Phase 3 V1 | 文本解析 | 9/11 | 3/11 | - | 模型不调工具 |
| Phase 3 V2 | FC+subprocess | 4/11 | 11/11 | 28% | 代码质量差 |
| Phase 3 V3 | FC+Jupyter+模板 | **2/11** | 11/11 | **100%** | 推理能力不足 |

### 💡 Insight: 退化路径

```
Skill-only (方法论 prompt):   10/11
  → 加文本式工具提示:           9/11 (模型不调工具)
    → 加 FC:                    4/11 (模型调工具但代码跑不通)
      → 修复代码执行:           2/11 (代码跑通但推理错)
```

**每一步"工程改进"都让结果更差。** 这不是偶然，而是 MathVision 的特质决定的：

1. **MathVision 不是工具驱动型任务**：大部分题靠视觉识别 + 数理推理就能解
2. **工具调用引入了新的失败模式**：模型过度依赖代码输出，从正确输出中推出错误答案
3. **MathVision 不是工具驱动型任务**：ACE-Skill 同样用 Qwen3.5-35B-A3B 在 TIR-Bench 上取得 +10.63 Avg@4，说明模型能力不是瓶颈，任务类型才是
4. **代码模板让模型"看起来很忙"**：38 次代码调用全部成功，但注意力全放在代码上

### 💡 与 ACE-Skill/XSkill 的关键差异

| 维度 | ACE-Skill/XSkill | 我们的实验 |
|---|---|---|
| Benchmark | TIR-Bench 等工具驱动型 | MathVision（视觉推理型） |
| 模型 | **Qwen3.5-35B-A3B**（同样） | qwen3.5-35b-a3b |
| Skill 来源 | 50 步自进化蒸馏（聚类隔离+双粒度检索） | 手写方法论 + 代码模板 |
| 知识组织 | 聚类隔离 + experience pool + skill document | flat prompt 注入 |
| 任务本质 | 不用工具做不了 | 不用工具也能做 |

---

## 8️⃣ Paper Folding：结构抽取不稳的失败案例

### 📈 现况

Opportunity audit 发现 paper_folding 有 10 个 candidates，全部 baseline-wrong，是最像可做 family 的方向。

### 🧪 尝试

```text
fold-line detection: 稳定
hole/cut extraction: 不稳定
Q157: multi-step process diagram with arrows/options mixed in
Q1668: misclassified, not simple fold+hole+unfold
```

### 💡 Insight

视觉结构看似规则（折叠线 + 孔），但 family 内部 heterogeneity 很高：既有 hole unfold，也有 fold-cut pieces，也有 angle folding。停止。

---

## 9️⃣ 轨迹里能提取什么经验？

### 📈 最强信号

从全部实验的 raw trajectories 看，最强规律不是某个题型方法，而是输出行为：

| 可提取经验类型 | 示例 | 是否可信 |
|---|---|---|
| behavioral | 先答，再一句短解释 | ✅ 可信，Step26 有同轮净收益 |
| weak domain heuristic | grid path 不要过度解释箭头 | ⚠️ 有参考价值，但未证明迁移 |
| executable procedure | grid count、card order、GraphIR | ⚠️ 题内强，跨题弱 |

### 💡 Insight

如果要说"我们从轨迹提取了 skill"，最诚实的 claim 是：

```text
我们提取到了一个 answer-first behavioral policy，
它改善了 qwen3-vl-flash 在 MathVision-Mini 上的格式合规和少量准确率。
```

不能说："我们已经学到了可泛化的 MathVision domain skills。"

---

## 🔟 反思🤕

### 🤕 失败一：把"有视觉结构"误认为"可产生技能"

Q23、Q90 给了正反馈，但 stress test 证明很多结构只是表面相似。真正的 skill trigger 必须同时看题意和图结构。

### 🤕 失败二：视觉中间图被高估了

Step20b oracle 实验很关键。即使中间图是人工完美做的，模型也未必会用，甚至会被干扰。Think-with-image 不是"加一张图就会更会想"。

### 🤕 失败三：Prompt skill card 太容易制造假阳性

Step23e 直接把问题打穿。不相关 card 能答对，相关 card 失败，说明不能只看 rescue，必须有 irrelevant-skill control。

### 🤕 失败四：没更早做 train/test split

很多 POC 在单题上成立，但没有 held-out transfer。后续必须把 same-question improvement 和 held-out skill transfer 分开。

### 🤕 失败五：在非工具驱动 benchmark 上强推工具调用

ACE-Skill 的 4 个 benchmark 全部是工具驱动型任务。我们在 MathVision 上强推工具调用，结果从 10/11 降到 2/11。**Benchmark 选择比 skill 设计更重要。**

---

## TakeAway💡

1. **MathVision/VStar 上没有可信的 transferable domain vision skill**。31 轮实验一致指向这个结论。
2. **Executable skill 是最健康的形态**，但在 MathVision 上退化成孤例 solver（Q23、Q90、Q92）。
3. **Visual intermediate / oracle image 不是可靠上界**，Step20b 严格口径 rescue=0 且 hurt=3。
4. **Prompt-only skill card 不能作为 skill claim**，Step23e 证明内容不因果。
5. **轨迹中最有价值的经验是 answer-first behavioral policy**，Step26 modest 但真实的 net +2。
6. **Skill-only（方法论 prompt）有 modest 收益**（7/11→10/11），但引入工具调用后一致降分（10/11→2/11）。
7. **工具调用的价值取决于 benchmark 类型**，ACE-Skill/XSkill 成功建立在工具驱动型 benchmark 上。
8. **关键差距不在模型能力，在任务类型和知识组织**。ACE-Skill 同样用 Qwen3.5-35B 在 TIR-Bench 上取得 +10.63 Avg@4，说明同样的模型在工具驱动 benchmark 上能大幅提升。
9. **下一步应该转向 TIR-Bench**，用 train/test 分离 + relevant/irrelevant ablation + tool-result evidence 验证 skill 是否真的有效。

## References

```text
# 主报告
docs/vision_skill_experiment_report.md          # 本文件
RESUME_NEXT_TIME.md                             # 实验日志

# Step12-26 产物
results/visual_state_pilot/step19_*.json         # Step19 视觉状态渲染
results/oracle_visual_intermediate_pilot_20b/    # Step20b oracle 中间图
results/simple_visual_skill_pilot/step21_*.json  # Step21 简单视觉变换
results/vstar_localization_skill_pilot/          # Step22 VStar 定位
results/reasoning_skill_ablation_23e/            # Step23e skill ablation
results/answer_policy_26/                        # Step26 行为策略
results/grid_path_extraction_25b/                # Step25 GraphIR

# ACE-Skill Ablation
ace_xskill_memory/mathvision_skill_ablation_v1/README.md
ace_xskill_memory/mathvision_skill_ablation_v1/summary_phase2_v3_*.json
ace_xskill_memory/mathvision_skill_ablation_v1/summary_phase3_agent_*.json
ace_xskill_memory/mathvision_skill_ablation_v1/summary_phase3_v2_fc_*.json
ace_xskill_memory/mathvision_skill_ablation_v1/summary_phase3_v3_*.json
ace_xskill_memory/mathvision_skill_ablation_v1/phase3_overview.html

# 外部参考
TIR-Bench: https://github.com/agents-x-project/TIR-Bench
XSkill: https://github.com/XSkill-Agent/XSkill
ACE-Skill paper: https://arxiv.org/pdf/2605.08887
```
