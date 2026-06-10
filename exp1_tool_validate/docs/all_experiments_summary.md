# 全部实验梳理：VStar (Step0-22) + MathVision (Step12-26) + ACE-Skill Ablation (Phase 1-3)

> 按时间线梳理，不遗漏任何一个实验。

---

## 一、VStar 上的实验（Step0 - Step22，共 20+ 轮）

### 背景

- **Benchmark**: VStarBench（191 题，选择题 A-E）
- **模型**: qwen3-vl-flash（通过 DashScope API）
- **Baseline**: **155/191 = 81.2%**（direct_attributes 85.2%, relative_position 75.0%）
- **测试集**: qwen-vl-max 之前答错的 **39 题**（qwen3-vl-flash baseline = **15/39 = 38.5%**）
- **工具集**: detect_objects (GroundingDINO), find_color_dominant, compare_positions, count_objects, crop

### VStar 实验历程

| Round | 实验 | 方案 | 正确率 | Net vs BL | 核心发现 |
|---|---|---|---|---|---|
| R1 | Step0 Baseline | 纯模型 191 题 | **155/191 = 81.2%** | — | 直接属性 85.2%，相对位置 75.0% |
| R1.5 | GroundingDINO Query 测试 | 测试 query 格式 | - | - | 必须加 "the" 前缀才能检测到物体 |
| R2 | Step3 Full 39 | 代码驱动工具调用 + GPU | **16/39 = 41.0%** (BL=3/39) | **+13** | 位置题提升最大（1/17→10/17） |
| R3 | 裁剪图方案 | VLM 直接看裁剪区域 | **1/6** | -5 vs v2 | 裁剪图反而干扰判断 |
| R4 | 复杂策略改进 | 多 bbox 投票 + 多候选 | **12/39 = 30.8%** | -4 vs v2 | 简单策略 > 复杂策略 |
| R8 | Step5 ReAct 裸工具 | qwen3-vl-flash + 裸 FC | **10/39 = 25.6%** | **-5** | 裸工具有害！Helped=6, Hurt=11 |
| R10 | Step6 技能引导（旧颜色） | skill + 工具 + 像素 HSV | **14/39 = 35.9%** | **-1** | 位置题 12/17 但属性题崩到 2/22 |
| R11 | Step6 VLM 颜色改造 | VLM 裁剪判断颜色 | **16/39 = 41.0%** | **+1** | 首次超 baseline！属性 6/22 恢复 |
| R12 | 裁剪图/标注图反馈 | 让模型看到工具区域 | 比不加图更差 | - | 检测框本身不准，发裁剪图=发错误信息 |
| R13 | 小区域自动扩展 | 扩展检测区域 2x/3x | 修复 2/8 | - | 检测框偏了，扩展后还是背景 |
| R15 | 选择性技能注入 | 属性题"别调工具" | **16/39 = 41.0%** | **+1** | 模型完全无视"禁止调工具"指令 |
| R16 | 技能驱动最优方案 | system prompt 中立 + skill 全权 | **17/39 = 43.6%** | **+2** | 历史最好！system prompt 不能和 skill 矛盾 |
| R17 | 纯文字技能 v1 | 详细推理策略 | **12/39 = 30.8%** | **-3** | 属性题灾难性恶化到 2/22 |
| R18 | 纯文字技能 v2 | 排除法策略 | **14/39 = 35.9%** | **-1** | 属性题恢复到 4/22 但仍差 |
| R19 | 纯文字技能 v3 | 物理特征知识 | **13/39 = 33.3%** | **-2** | 颜色/材质知识无法弥补视觉感知差距 |
| R20 | Baseline 稳定性验证 | 重跑 baseline | **15/39** | — | temperature=0.0 下稳定 |
| R21 | Step9 Grid Crop | 网格裁剪定位 | **15/39** (enhanced=0) | **-15** | 全部失败 |
| R22 | Step22 VStar Localization | crop/zoom 辅助定位 | rescue **0/35**, hurt **4/40** | **负** | crop 丢上下文，定位不准下游全崩 |

### VStar 核心结论

1. **最优方案**: 技能驱动（R16）17/39 = 43.6%，Net = +2
2. **纯工具有害**: 裸 FC 10/39，Net = -5
3. **纯文字技能有害**: 三次尝试全部不如 baseline
4. **文字技能只能纠正推理错误，不能改善视觉感知**: 位置题有效（纠正坐标系混淆），属性题无效（错误在视觉感知层）
5. **system prompt 必须和 skill 保持一致**: 矛盾时模型听 system prompt，skill 被无视
6. **检测质量是上限**: GroundingDINO 检测不准 → 所有下游改进都无效

---

## 二、MathVision 上的实验（Step12 - Step26，共 15 步）

### 背景

- **Benchmark**: MathVision-Mini（6 个 subject，114 题）
- **模型**: qwen3-vl-flash
- **Baseline**: **13/114 = 11.4%**
- 从 VStar 转过来的原因: baseline 更低，headroom 更大

### MathVision 实验历程

| Step | 实验 | 方案 | 核心指标 | 结论 |
|---|---|---|---|---|
| Step12 | Baseline 跑分 | qwen3-vl-flash 直接答题 | **13/114 = 11.4%** | headroom 大 |
| Step13 | Visual Scratchpad | crop/zoom/edge + quadrant 缩放 | views helped **0/4**, quadrants helped **0/4** | 图像变换不够，需要任务结构 |
| Step14 | Grid Count Pilot | CV 抽网格线 + 面积计数 | Q23 help **1/1**（baseline wrong→correct） | 单题 POC 成立 |
| Step15 | Card Layer Pilot | segmentation + overlap + VLM 读卡号 | Q90: tool_success=1, accepted=0 | 框架跑通但未 accepted |
| Step16 | Card Layer Stress Test | 扩大到 114 题验证 | 仅 Q90 适用 | 孤例，不可迁移 |
| Step17 | Skill Opportunity Audit | 全 304 题分类 | 6 个 skill family，paper_folding 最强（10 题全错） | 定方向 |
| Step18b | Paper Folding Pilot | 折叠线检测 + 孔洞提取 | cv_ok=2, correct=0, helped=**0** | 孔洞提取不稳定 |
| Step19 | Visual State Pilot | VLM→JSON→render→verify, R1-R3 | R3: C≤B，稳定正确仅 Q90 | spec 改善但 verify 不稳定，STOP |
| Step20/20b | Oracle Visual Intermediate | 人工完美中间图 | rescue **0**, hurt **3**（Q92, Q157, Q11） | 即使 oracle 也 hurt，关键上界测试 |
| Step21 | Simple Visual Transform | composite sheet (crop/zoom/edge/rotate) | B rescue **0** C rescue **0**, hurt 2-3 | sheet 太大太杂，STOP |
| Step22 | VStar Localization | crop/zoom 辅助 VStar 答题 | rescue **0/35**, hurt **4/40** | crop 丢上下文，STOP |
| Step23 | Reasoning Skill Card | when_to_use+steps+avoid prompt | B rescue **0**, C rescue **0**, C hurt Q90 | harness 不干净 |
| Step23b | Skill Card (harness fix) | 修复 parser 和格式 | A/B parse_none **27/27 = 100%** | 模型完全不听格式指令 |
| Step23c | Format Probe | 测试格式输出能力 | format_ok 15/16, correct 11 | 格式能力没坏，是 prompt 问题 |
| Step23d | Clean Skill Card | answer-only + validated parser | Q92 rescue **3/3**, stable rescue **1** | 初看 marginal positive |
| Step23e | Skill Card Ablation | 相关 vs 不相关 card | 不相关 card 3/3，相关 card **0/3** | **推翻 Step23d**，内容不因果 |
| Step24 | Path on Grid Preflight | 可转化题筛选 | n_convertible=10, n_baseline_wrong=10 | 10 题可做 GraphIR |
| Step25a | Grid Path Extraction (Q92/Q1301) | GraphIR + DP solver | Q92 match **3/3**, Q1301 match **0/3** | 训练集成功，holdout 失败 |
| Step25b | Grid Path Transfer (Q92/Q739) | GraphIR + DP solver | Q92 match **3/3**, Q739 match **0/3** | 同上，视觉 grounding 不迁移 |
| Step26 | Answer-First Policy | answer-first + short reason | **4/20** (BL=2/20), parse_none **0/20**, net **+2** | **唯一 broad positive signal** |

### MathVision 核心结论

1. **Executable Skill 单题有效但不迁移**: Q23（grid count）和 Q90（card layer）各帮 1 题，stress test 无额外受益
2. **GraphIR 格式好但 grounding 差**: Q92 3/3 成功，Q1301/Q739 holdout 全败（视觉抽取不可靠）
3. **视觉中间图全面失败**: 从弱（Step13）到强（Step20b oracle），一致 rescue=0
4. **Prompt skill card 内容不因果**: Step23e 证明不相关 card 反而更好
5. **Answer-first behavioral policy 有效**: 2/20→4/20, net +2，但不是 domain skill

---

## 三、ACE-Skill 范式 Ablation（Phase 1-3，5 轮）

### 背景

- **Benchmark**: MathVision-Mini，11 题精选（5 种角色）
- **模型**: qwen3.5-35b-a3b
- **动机**: 验证 ACE-Skill/XSkill 的工具调用范式是否适用于 MathVision

### 实验历程

| Round | 方案 | 正确率 | 工具使用 | 代码成功 | 核心瓶颈 |
|---|---|---|---|---|---|
| Phase 1 | 5 题 × A/B/C | C 只救了 Q1301 | - | - | 工具注入对视觉提取有效 |
| Phase 2 V3 | 11 题 × A/B/C (Skill-only) | A=7/11, B=**10/11**, C=**10/11** | - | - | Skill 有 modest 收益，被动工具有副作用 |
| Phase 3 V1 | 文本解析 agentic | D=9/11 | 3/11 | - | 模型几乎不用工具 |
| Phase 3 V2 | Function Calling + subprocess | D=**4/11** | 11/11 (39 calls) | 28% | 代码质量差，大量超时/报错 |
| Phase 3 V3 | FC + Jupyter + 代码模板 | D=**2/11** | 11/11 (38 calls) | **100%** | 代码跑通但推理错 |

**退化路径**: Skill-only 10/11 → 文本提示 9/11 → FC 4/11 → FC+Jupyter+模板 2/11

### ACE-Skill Ablation 核心结论

1. **MathVision 不是工具驱动型任务**: 不用工具也能做
2. **工具调用是负优化**: 每一步"工程改进"都让结果更差
3. **模型代码能力是硬约束**: 100% 代码成功但只有 2/11 正确
4. **与 ACE-Skill/XSkill 的关键差异**: benchmark 类型（工具驱动 vs 视觉推理）+ 模型能力（GPT-5-mini vs qwen3.5-35b）

---

## 四、全部实验的统一结论

### 按技能形式汇总

| 技能形式 | VStar 结果 | MathVision 结果 | 总体结论 |
|---|---|---|---|
| **Executable Skill** (CV 抽结构 + solver) | 有工具直接效果（R2 位置题 +9） | Q23/Q90/Q92 各 1 题成功，holdout 全败 | 最健康形态但容易退化成孤例 |
| **工具调用 + Skill 引导** | R16 最优 17/39 (+2) | Phase 3 从 10/11→2/11（负优化） | VStar 有效，MathVision 有害 |
| **纯文字 Skill** (推理策略) | 三次尝试全部不如 BL | Step23e 证明不相关 card 更好 | 不可信，被 prompt sensitivity 主导 |
| **视觉中间图** | 裁剪图/标注图更差 | rescue 0, hurt 3（即使 oracle） | 全面失败，不是"加图就更强" |
| **GraphIR** | - | 格式好但 grounding 差 | 好接口不是好结果 |
| **Behavioral Policy** | - | 2/20→4/20, net +2 | 唯一 broad positive signal |

### 按 benchmark 汇总

| | VStar (191 题) | MathVision (114 题) | MathVision (11 题 ablation) |
|---|---|---|---|
| Baseline | 81.2% | 11.4% | 63.6% (7/11) |
| 最优方案 | 43.6% on hard 39 (net +2) | 4/20 (answer-first) | 10/11 (skill-only) |
| 最差方案 | 裸工具 25.6% (net -5) | oracle 图 hurt=3 | FC+Jupyter 2/11 |
| 核心瓶颈 | 检测精度 | 视觉抽取不可迁移 | 模型代码/推理能力 |

### 最终 TakeAway

1. **VStar**: 工具+技能最优 Net=+2，但纯工具和纯文字 skill 全部有害。瓶颈在检测精度。
2. **MathVision**: 31 轮实验没找到可迁移的 domain vision skill。Executable skill 单题有效但不泛化。
3. **ACE-Skill 范式**: 在非工具驱动 benchmark 上是负优化。Benchmark 选择比 skill 设计更重要。
4. **唯一稳定正信号**: answer-first behavioral policy（不是 domain skill，是 inference control）。
5. **下一步**: 转向 TIR-Bench（工具驱动型 benchmark），在真正适合的设定下验证 skill 是否有效。
