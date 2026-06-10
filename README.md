# image_skill_thinker

> Visual Reasoning MoA (Mixture of Agents) + Evo — 视觉推理多提案器系统与进化式技能学习

---

## 项目概述

**目标**：研究如何让视觉推理系统自动从错误中学习——分析失败案例 → 生成/改进技能 → 验证效果 → 更新技能库。

**核心灵感**：Trace2Skill 论文（从轨迹中提取技能）+ MoE/MoA 多提案器架构

**模型**：qwen3-vl-flash（阿里千问视觉语言模型）

**Benchmark**：
- VStarBench（191题，视觉定位+空间推理）
- RealWorldQA（765题，日常物体空间关系）
- MathVision-Mini（304题，数学视觉推理）
- MathVista（约1000题，数学视觉综合）

---

## 核心架构

### 三阶段 Evo 闭环

```
Stage 1: 轨迹生成
  → 3个Proposer并行（Evidence / Decompose / Conservative）
  → Aggregator 投票聚合
  → 答案验证

Stage 2: Repair（仅失败时触发）
  → 推断失败类型
  → 检索修复Bundle
  → RepairAgent 修复

Stage 3: 技能整合（始终执行）
  → Analyst 分析轨迹
  → Gatekeeper 过滤
  → 写入技能库 + 晋升/衰减
```

### 三种 Proposer（差异化技能访问）

| Proposer | 风格 | 技能来源桶 |
|---|---|---|
| EvidenceProposer | 快速证据提取，1-2步，信任第一观察 | plan_templates |
| DecomposeProposer | 分步推理，3+步，系统化拆解 | procedural_skills |
| ConservativeProposer | 保守验证，检查歧义 | failure_guards |

### 四桶技能系统

| 桶 | 用途 | 来源 |
|---|---|---|
| plan_templates | Proposer_A 证据驱动 | plan_seed |
| procedural_skills | Proposer_B 分步推理 | plan_seed |
| failure_guards | Proposer_C 保守验证 | plan_seed / repair_case |
| repair_operators | Repair 修复阶段 | repair_case |

**关键机制**：`migrate_skill()` 将一次成功轨迹同时分发到3个桶；一次失败轨迹只进入 failure_guards + repair_operators。

---

## 三个核心目录

### 1. `moa_visual/` — 原始完整实现

**最完整的 MoA + Evo 系统**，包含全套组件。

```
moa_visual/
├── evo_loop.py              # 三阶段闭环主逻辑
├── evolution.py             # 进化逻辑
├── benchmark_runner.py      # 基准运行器
├── run_moa.py               # 入口（便捷函数）
├── aggregator.py            # 投票 / LLM综合聚合
├── proposers/               # 3种Proposer实现
│   ├── base.py             # 基类
│   ├── evidence.py         # EvidenceProposer
│   ├── decompose.py        # DecomposeProposer
│   ├── conservative.py    # ConservativeProposer
│   ├── perception.py       # 感知类Proposer
│   ├── calculation.py      # 计算类Proposer
│   └── verification.py     # 验证类Proposer
├── memory/                 # 技能存储系统
│   ├── store.py            # MemoryStore 四桶存储
│   ├── retriever.py        # 技能检索（hybrid_score）
│   ├── writer.py           # 技能写入 + migrate_skill
│   ├── promotion.py        # 晋升机制
│   ├── migration.py        # 技能分发逻辑
│   ├── gatekeeper.py       # Gatekeeper过滤
│   ├── scoring.py          # 检索评分
│   ├── compiler.py         # ContextCompiler
│   └── schema.py          # 数据类定义
├── analyst/                # 轨迹分析
│   └── (SuccessAnalyst + ErrorAnalyst)
├── repair/                # 修复系统
│   ├── agent.py           # RepairAgent
│   └── templates.py       # 修复模板
├── trace/                 # 轨迹收集
└── verifier/              # 答案验证
```

**技能数据模型**（schema.py）：
- `PlanTemplate` — 计划模板
- `ProceduralSkill` — 程序化技能（含完整步骤结构）
- `FailureGuard` — 失败防护
- `RepairOperator` — 修复操作符
- `EpisodeCase` — 历史案例（不含答案防泄漏）

**失败类型签名**：perception_error, calculation_error, logic_error, multi_step_execution_error, operation_understanding_error, reasoning_chain_incomplete, parameter_error, unit_conversion_error, tool_error, execution_order_error, verification_error, UNKNOWN_FAILURE

---

### 2. `moa_visual_v2/` — v2 重构版本

**从 moa_visual 精简重构**，代码更紧凑（约 moa_visual 的 1/3 大小），API 一致。

```
moa_visual_v2/
├── evo_loop.py              # 核心闭环（~93KB）
├── skill_library.py          # 技能库管理（~46KB）
├── aggregator.py             # 聚合器
├── verifier.py               # 验证器
├── proposers/                # Proposer实现
└── memory/
    ├── store.py              # 存储
    ├── retrieval.py          # 检索
    ├── scoring.py            # 评分
    ├── promotion.py         # 晋升
    ├── decay.py              # 衰减
    ├── migration.py          # 迁移
    ├── compiler.py           # 编译
    ├── schema.py             # 数据模型
    └── objects.py            # 数据对象
```

**主要变化**：
- 合并了 skill_library.py，统一管理技能
- 简化了 memory 模块结构
- 失败类型签名重新定义（OBJECT_NOT_DETECTED, COLOR_MISCLASSIFIED, POSITION_REVERSED, COUNT_OFF_BY_ONE 等）

**使用方式**：
```python
from moa_visual_v2 import VisualMoAEvo

evo = VisualMoAEvo(benchmark="mathvision-mini")
result = evo.run(question="...", image_b64="...", ground_truth="64")
```

---

### 3. `exp1_tool_validate/` — 技能验证实验工作区

**当前活跃工作区**，26轮迭代实验，记录了所有尝试过的方法和结论。

```
exp1_tool_validate/
├── step12_mathvision_mini_subset_run.py    # 跑 MathVision-Mini 子集
├── step13_mathvision_scratchpad_pilot.py   # 通用视觉scratchpad
├── step14_grid_count_pilot.py               # 网格计数POC
├── step15_card_layer_pilot.py               # 卡牌层序POC
├── step17_skill_opportunity_audit.py        # 视觉操作机会审计
├── step18b_paper_folding_hole_pilot.py     # 折纸POC
├── step19_visual_state_pilot.py             # 生成视觉状态POC
├── step20_oracle_visual_intermediate_pilot.py  # Oracle视觉中间图
├── step21_simple_visual_skill_pilot.py      # 简单视觉变换技能
├── step22_vstar_localization_skill_pilot.py # VStar定位技能
├── step23_reasoning_skill_format_pilot.py   # 推理技能卡片格式
├── step26_answer_policy_pilot.py            # 答案优先策略 ← 最终正向信号
├── tools/                                  # 技能工具实现
│   ├── grid_count_scratchpad.py
│   ├── card_layer_scratchpad.py
│   ├── paper_fold_scratchpad.py
│   ├── visual_state_renderer.py
│   └── ...
├── results/                                # 实验结果
├── docs/
│   └── vision_skill_experiment_report.md   # 实验报告
├── RESUME_NEXT_TIME.md                     # 最简继续入口
└── README.md                              # 详细实验记录
```

---

## 实验历程与关键结论

### Benchmark 错题分布

| Benchmark | 错题率 | 主要错误类型 |
|---|---|---|
| VStarBench | 20.4% | 颜色识别错(22条)、左右判断反(17条) |
| RealWorldQA | 25.2% | A/B/C选项混淆(93条)、计数off-by-1(~50条) |
| MathVision-Mini | 41.8% | 感知错误(~38条)、感知+推理混合(~50条)、纯推理错误(~38条) |

### 已放弃的方向

| 方向 | 结论 | 原因 |
|---|---|---|
| VStarBench 主线 | 停止 | 定位瓶颈，下游技能不可靠 |
| 通用视觉 scratchpad | helped 0/4 | 裁剪/放大/四象限无效 |
| Grid-counting 扩展 | 停止 | 视觉结构触发 ≠ 任务触发，只 Q23 有效 |
| Card layer-order 扩展 | 停止 | Q90 是唯一有效目标，无法扩展 |
| Paper-folding hole/unfold | 停止 | 折痕检测稳定，但孔/切割提取不稳定 |
| Rendered visual-state verifier | 停止 | 三轮稳定性测试，只有 Q90 稳定 |
| Oracle visual intermediate | C rescue=0 | 严格口径下无 rescue |
| Simple visual transforms | rescue=0 | 有 hurt |
| VStar crop localization | rescue=0 | 有 hurt |
| **Prompt-only domain skill cards** | **停止** | Step23e 消融：无关 card 解决 Q92，相关 card 反而失败 |

### 唯一正向信号

**Step26 答案优先策略**（Behavioral Policy）：

```
A: 原版 step-by-step:       2/20 正确, 18/20 parse_none, 平均长度 7587.6
B: 答案优先+一句话解释:     4/20 正确,  0/20 parse_none, 平均长度 388.6
C: 仅答案:                 2/20 正确,  7/20 parse_none, 平均长度 96.7

B vs A: rescue=3, hurt=1, net=+2
```

**结论**：可提取的"技能"是**行为策略**而非领域知识——answer first, keep reasoning short, avoid free-form deliberation loops。

---

## 设计亮点与教训

### 亮点

1. **角色差异化技能访问**：每个 Proposer 从不同桶检索，确保推理多样性
2. **一技能→多桶迁移**：migrate_skill() 机制让成功轨迹同时填充三个技能桶
3. **历史案例防泄漏**：failed_trace 不含答案，防止修复时泄漏
4. **frozen 机制**：连续2次失败的技能自动冻结，不再被检索

### 教训

1. **视觉结构触发 ≠ 任务触发**：图像中有网格结构，不代表题目在问网格问题
2. **prompt-only skill card 不可靠**：无关的技能卡片可能产生正向结果，纯粹的 prompt 敏感性无法区分
3. **VLM 不稳定是核心瓶颈**：相同输入在不同 run 中答案漂移，可靠的视觉 skill 需要可验证的中间产物

---

## 快速开始

### 运行 MoA 视觉推理

```python
# moa_visual
from moa_visual.run_moa import run_visual_moa

result = run_visual_moa(
    question="How many cubes are removed?",
    image_path="path/to/image.png",
    ground_truth="64",
    model="qwen3-vl-flash",
    verbose=True
)

# moa_visual_v2
from moa_visual_v2 import VisualMoAEvo

evo = VisualMoAEvo(benchmark="mathvision-mini")
result = evo.run(question="...", image_b64="...", ground_truth="64")
```

### 运行 Benchmark

```bash
cd /home/sun/image_skill_thinker/run

# MathVision-Mini
python run_mathvision_mini.py

# VStarBench
python run_vstarbench_39.py

# v2 统一入口
python run_benchmarks_v2.py
```

---

## 文档索引

| 文档 | 内容 |
|---|---|
| `moa_visual/doc/README.md` | 早期项目状态 |
| `moa_visual/doc/01_架构设计.md` | 架构设计决策 |
| `docs/MOA框架详解_20260519.md` | 最全框架文档（~800行） |
| `docs/MOA_Evo外部参考详解_20260519.md` | MOA_Evo 参考 |
| `doc/错题分类与技能改进思路_20260507.md` | 错题分析与改进思路 |
| `exp1_tool_validate/README.md` | 详细实验记录 |
| `exp1_tool_validate/RESUME_NEXT_TIME.md` | 最简继续入口 |
| `exp1_tool_validate/docs/vision_skill_experiment_report.md` | 实验报告 |

---

## 交接建议

**当前状态**（2026-06-08）：
- Prompt-only domain skill cards 方向已停止，无可靠证据
- 唯一正向信号是 answer-first behavioral policy（Step26）
- 真正的 vision skill 需要更严格定义：**必须有可验证的中间产物或 executable check，并在 held-out cluster 上迁移**

**建议**：
1. 先读 `exp1_tool_validate/RESUME_NEXT_TIME.md` 了解当前状态
2. 核心代码在 `moa_visual/` 和 `moa_visual_v2/`
3. 如果继续 vision skill 研究，建议明确"可验证中间产物"的定义
4. `docs/MOA框架详解_20260519.md` 是最完整的框架参考文档

---

*最后更新：2026-06-08*
