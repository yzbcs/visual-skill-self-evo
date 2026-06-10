# 视觉推理 MoA 迁移计划

**日期**：2026-04-25
**版本**：v5
**目标**：从 SkillThinker 单轮推理迁移到视觉推理 MoA + Evo 迭代框架

---

## 一、迁移背景与目标

### 核心问题
- SkillThinker 当前 MoA 只有 Stage 1（轨迹生成），缺少 Analyst、Skill Library 的晋升/衰减机制
- 需要将 MOA_Evo 的三阶段闭环（Trajectory → Analyst → Skill Consolidation）迁移过来

### 迁移目标
1. 实现三阶段闭环（Trajectory Generation → Analyst Patches → Skill Consolidation）
2. 建立 Skill Library（存储、检索、晋升、衰减）
3. 让 Proposer 能调用工具（复用 skill_verification/executor）
4. 支持批量处理与断点续跑

---

## 二、MOA_Evo 三阶段流程（参考）

```
Stage 1: Trajectory Generation
├── Planner 检索 Skill Library，构建 context
├── 3个 Proposer 并行生成 proposals
├── Aggregator 综合结论
├── 执行工具（如需要）
└── Verifier 验证答案

Stage 2: Analyst Patches
├── 失败轨迹 → Error Analyst × MoA 并行分析
├── 成功轨迹 → Success Analyst × MoA 并行分析
├── Skill Merge Agent 聚合多个 Analyst 输出
└── Gatekeeper 判断是否写入

Stage 3: Skill Consolidation
├── 写入 Memory Store
├── 支持计数 +1，置信度更新
└── 检查晋升条件 → 晋升 / 衰减
```

---

## 三、核心机制方案（基于MOA_Evo分析）

### 3.1 晋升触发条件

**MOA_Evo 原始逻辑**（skill_library.py 745-765）：
```python
# 成功时
skill.usage_count += 1
skill.success_count += 1
skill.confidence = min(1.0, skill.confidence + 0.02)
skill.memory_score = min(2.0, skill.memory_score + 0.25)

# 失败时
skill.confidence = max(0.05, skill.confidence - 0.03)
skill.memory_score = max(-2.0, skill.memory_score - 0.35)
skill.failure_streak += 1
if skill.failure_streak >= 2 and skill.usage_count >= 2:
    skill.frozen = True
```

**视觉推理适配方案**：

| 指标 | 成功时 | 失败时 |
|------|--------|--------|
| usage_count | +1 | +1 |
| success_count | +1 | 不变 |
| confidence | +0.02 | -0.03 |
| memory_score | +0.25 | -0.35 |
| failure_streak | 归零 | +1 |

**晋升条件**：`success_count >= 3` 且 `confidence >= 0.75` 且 `failure_streak < 2`
**冻结条件**：`failure_streak >= 2` 且 `usage_count >= 2`
**衰减机制**：`memory_score *= 0.97`，`harm_rate > 0.25` → inactive

---

### 3.2 Skill Trigger 机制

**MOA_Evo 的 trigger_signature**：
```python
trigger_signature = {
    "task_family": "...",           # 任务类型
    "operation_family": [...],      # 操作类型列表
    "sheet_signature": {...}       # 表格签名（spreadsheet专用）
}
```

**视觉推理适配**：
```python
trigger_signature = {
    "task_family": "counting" | "geometry" | "topology" | "spatial",
    "operation_family": ["color_detection", "shape_analysis", "spatial_reasoning", "calculation"],
    "visual_features": ["grid", "island", "block", "trajectory"],  # 视觉特征关键词
}
```

**检索评分（hybrid_score）**：
```
family_match:           35%  (task_family 匹配)
overlap_score:          20%  (operation_family 重叠)
visual_feature_match:   15%  (visual_features 匹配)
stage_match:            10%  (当前阶段匹配)
confidence:             10%  (技能置信度)
recency_or_support:     10%  (使用次数)
```

---

### 3.3 Repair 修复粒度

**MOA_Evo 的 RepairOperator 结构**：
```python
repair_actions: List[str]      # 修复动作序列
patch_rules: List[str]         # 修补规则
verification_steps: List[str]  # 验证步骤
must_preserve: List[str]       # 必须保留
forbidden_patterns: List[str]   # 禁止模式
```

**视觉推理适配（步骤级修复）**：

```python
REPAIR_TEMPLATES = {
    "perception_error": {
        "failure_signature": "perception_error",
        "repair_actions": [
            "调用感知工具获取客观数据（如 count_frogs_on_island）",
            "用工具结果替代 VLM 主观描述",
            "重新执行推理步骤"
        ],
        "verification_steps": [
            "工具数据与推理结论一致",
            "最终答案匹配选项"
        ]
    },
    "calculation_error": {
        "failure_signature": "calculation_error",
        "repair_actions": [
            "重新读取题目中的数值参数",
            "检查公式是否正确",
            "用工具重新计算对比"
        ],
        "verification_steps": [
            "计算结果匹配选项"
        ]
    },
    "logic_error": {
        "failure_signature": "logic_error",
        "repair_actions": [
            "检查推理链是否完整",
            "补充缺失的中间步骤",
            "重新推导结论"
        ],
        "verification_steps": [
            "推理步骤无跳跃",
            "结论与前提一致"
        ]
    }
}
```

---

### 3.4 轨迹收集信息

**MOA_Evo 的 EpisodeCase**：
```python
execution_trace: List[Dict]    # 完整执行过程
repair_trace: List[Dict]       # 修复过程
failure_stage: str             # 失败阶段
failure_signature: str         # 失败类型
outcome: str                   # success/failure
```

**视觉推理适配（VisualReasoningTrace）**：

```python
class VisualReasoningTrace:
    task_id: str
    task_family: str                    # counting/geometry/topology/spatial
    question: str
    image: bytes | None
    proposals: list[dict]               # 3个Proposer的输出
    aggregator_output: dict             # Aggregator结论
    tool_calls: list[dict]               # 工具调用记录 [{tool_name, args, result}]
    final_answer: str
    ground_truth: str
    outcome: "success" | "failure"
    failure_signature: str | None       # 如失败，失败类型

    # 分析用
    analyst_outputs: list[dict] | None
    extracted_skills: list[dict] | None
```

---

## 四、文件结构

```
skillthinker/
├── moa_visual/
│   ├── __init__.py
│   ├── run_moa.py                    # 旧主入口
│   ├── aggregator.py                 # 聚合器
│   ├── evo_loop.py                   # 三阶段闭环主入口
│   │
│   ├── proposers/                    # Proposer系统
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── perception.py
│   │   ├── calculation.py
│   │   └── verification.py
│   │
│   ├── memory/                       # 技能记忆系统
│   │   ├── __init__.py
│   │   ├── schema.py                 # 技能数据类
│   │   ├── store.py                  # JSON文件存储
│   │   ├── retriever.py              # 检索逻辑
│   │   ├── scoring.py                # hybrid_score评分
│   │   ├── compiler.py               # Context渲染
│   │   ├── gatekeeper.py             # 写入过滤
│   │   ├── writer.py                 # 技能写入
│   │   └── promotion.py               # 晋升机制
│   │
│   ├── trace/                        # 轨迹收集
│   │   ├── __init__.py
│   │   └── collector.py              # 轨迹收集器
│   │
│   ├── analyst/                       # 轨迹分析
│   │   ├── __init__.py
│   │   ├── base.py                   # BaseAnalyst
│   │   ├── success.py                # SuccessAnalyst（MoA驱动）
│   │   └── error.py                  # ErrorAnalyst（MoA驱动）
│   │
│   ├── repair/                        # 修复系统
│   │   ├── __init__.py
│   │   ├── agent.py                  # RepairAgent
│   │   └── templates.py              # 修复模板
│   │
│   ├── verifier/                      # 验证系统
│   │   ├── __init__.py
│   │   └── final_answer.py           # 答案验证
│   │
│   └── batch/                         # 批量处理与断点续跑
│       ├── __init__.py
│       ├── batch_task.py             # BatchTask, BatchProgress
│       ├── progress.py                # 进度管理
│       ├── batch_runner.py            # 批量处理器
│       └── cli.py                     # 命令行接口
│
├── skill_verification/               # 复用现有系统
│   ├── executor.py                    # 工具执行器
│   ├── skill_loader.py                # 技能加载
│   └── reasoning_tools/               # 预定义工具
│
├── data/
│   ├── skill_memory/                  # 技能存储
│   ├── traces/                        # 轨迹存储
│   └── batch_progress/                # 批量进度
│
└── doc/
    └── 视觉推理MoA迁移计划_v3.md     # 本文档
```

---

## 五、三阶段闭环实现

### Stage 1: 轨迹生成

```python
def run_moa_with_trace(question, image_path, ground_truth):
    # 1. 检索 Skill Library
    skills = retriever.retrieve_for_all_proposers(task_family, operation_family)

    # 2. MoA 推理
    proposals = [proposer.run(question, image_path, skills) for proposer in proposers]

    # 3. Aggregator 综合
    aggregated = aggregator.aggregate(proposals)

    # 4. 工具调用（如需要）
    tool_calls = executor.execute_pending()

    # 5. 验证答案
    is_correct = verify_final_answer(aggregated["answer"], ground_truth)

    # 6. 收集轨迹
    trace = VisualReasoningTrace(
        task_id=task_id,
        proposals=proposals,
        aggregator_output=aggregated,
        tool_calls=tool_calls,
        final_answer=aggregated["answer"],
        ground_truth=ground_truth,
        outcome="success" if is_correct else "failure",
        failure_signature=identify_failure(proposals, aggregated) if not is_correct else None
    )

    return trace
```

### Stage 2: Analyst Patches

```python
def analyze_trace(trace):
    if trace.outcome == "failure":
        # Error Analyst × MoA 并行分析
        analysts = [ErrorAnalyst_pattern, ErrorAnalyst_rootcause, ErrorAnalyst_prevention]
    else:
        # Success Analyst × MoA 并行分析
        analysts = [SuccessAnalyst_step, SuccessAnalyst_principle, SuccessAnalyst_pattern]

    # 并行调用3个Analyst
    analyses = [analyst.analyze(trace) for analyst in analysts]

    # Skill Merge Agent 聚合
    merged = merge_analyses(analyses, trace)

    # Gatekeeper 判断是否写入
    decision = gatekeeper.should_write(merged)

    if decision == "accept":
        return writer.write(merged, trace)
    return None
```

### Stage 3: Skill Consolidation

```python
def consolidate_skill(extracted_skill, trace):
    # 写入 Memory Store
    store.save(extracted_skill)

    # 晋升检查
    if should_promote(extracted_skill):
        promote(extracted_skill)

    # 更新统计
    promote_skill(extracted_skill.skill_id, success=(trace.outcome == "success"))

    # 衰减检查
    decay_all()
```

---

## 六、Memory 数据类设计

### VisualReasoningSkill（基类）

```python
@dataclass
class MemoryStats:
    usage_count: int = 0
    success_count: int = 0
    confidence: float = 0.0
    memory_score: float = 0.0
    failure_streak: int = 0
    frozen: bool = False
    frozen_reason: str = ""

@dataclass
class VisualReasoningSkill(MemoryStats):
    memory_id: str = ""
    name: str = ""
    trigger: str = ""
    failure_pattern: str = ""
    action_rule: str = ""
    verification: str = ""
    domain: str = "visual_reasoning"
    memory_type: str = "plan_seed"  # plan_seed | repair_case | failure_guard
```

### ProceduralSkill

```python
@dataclass
class ProceduralSkill(VisualReasoningSkill):
    stage: str = "planner"
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    preconditions: List[str] = field(default_factory=list)
    procedure_steps: List[str] = field(default_factory=list)
    applicability_checks: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    postchecks: List[str] = field(default_factory=list)
    scope: str = "general"
```

### FailureGuard

```python
@dataclass
class FailureGuard(VisualReasoningSkill):
    stage: str = "planner"
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    anti_pattern: str = ""
    constraint: str = ""
    rationale: str = ""
    scope: str = "general"
    harm_rate: float = 0.0
```

### RepairOperator

```python
@dataclass
class RepairOperator(VisualReasoningSkill):
    failure_signature: str = ""
    applicable_scope: str = "general"
    trigger_conditions: List[str] = field(default_factory=list)
    repair_actions: List[str] = field(default_factory=list)
    verification_steps: List[str] = field(default_factory=list)
    must_preserve: List[str] = field(default_factory=list)
```

---

## 七、批量处理与断点续跑

### 功能概述

支持批量处理任务，实时保存进度，Ctrl+C 中断后可从断点继续。

### 文件结构

```
batch/
├── batch_task.py      # BatchTask, BatchProgress 数据类
├── progress.py        # 进度管理器
├── batch_runner.py    # 批量处理器
└── cli.py             # 命令行接口
```

### 命令行接口

```bash
# 运行批量任务
python -m moa_visual.batch.cli run tasks.jsonl -o results.json

# 从断点继续
python -m moa_visual.batch.cli resume batch_abc123 -o results.json

# 查看状态
python -m moa_visual.batch.cli status
python -m moa_visual.batch.cli status -b batch_abc123

# 生成报告
python -m moa_visual.batch.cli report batch_abc123 -d
```

### 输入格式 (JSONL)

```jsonl
{"task_id": "Q1", "question": "问题1", "ground_truth": "A", "task_family": "geometry"}
{"task_id": "Q2", "question": "问题2", "ground_truth": "B", "task_family": "counting"}
```

### 断点续跑原理

1. 每个任务完成后**立即保存**进度到 `data/batch_progress/{batch_id}.json`
2. Ctrl+C 中断后，用 `resume` 命令从断点继续
3. 进度文件包含所有任务的完整状态

### 进度文件结构

```json
{
    "batch_id": "batch_abc123",
    "total": 100,
    "completed": 45,
    "failed": 3,
    "start_time": "2026-04-24T10:00:00",
    "last_update": "2026-04-24T10:30:00",
    "results": [
        {"task_id": "Q1", "status": "success", "answer": "A", "is_correct": true},
        {"task_id": "Q2", "status": "failed", "error": "timeout"},
        ...
    ]
}
```

### BatchRunner 用法

```python
from moa_visual.batch import BatchRunner, BatchTask

runner = BatchRunner(model="qwen-vl-max")

# 从任务列表运行
tasks = [
    BatchTask(task_id="Q1", question="...", ground_truth="A"),
    BatchTask(task_id="Q2", question="...", ground_truth="B"),
]
progress = runner.run(tasks, resume=True)

# 从JSONL文件运行
progress = runner.run_from_jsonl("tasks.jsonl", resume=True)

# 保存结果
runner.save_results(progress, "results.json")
```

---

## 八、实施计划

### Phase 1: Memory 基础 ✅

**目标**：建立 Skill 存储和检索

- [x] `memory/schema.py` - 定义数据类
- [x] `memory/store.py` - JSON 文件存储
- [x] `memory/retriever.py` - 检索逻辑
- [x] `memory/scoring.py` - hybrid_score 评分

### Phase 2: Trace 收集 ✅

**目标**：建立轨迹数据结构

- [x] `trace/collector.py` - 轨迹收集器

### Phase 3: Analyst ✅

**目标**：实现轨迹分析

- [x] `analyst/base.py` - BaseAnalyst
- [x] `analyst/success.py` - SuccessAnalyst
- [x] `analyst/error.py` - ErrorAnalyst
- [x] `memory/gatekeeper.py` - 写入过滤
- [x] `memory/writer.py` - 技能写入

### Phase 4: Repair ✅

**目标**：实现修复机制

- [x] `repair/templates.py` - 修复模板
- [x] `repair/agent.py` - RepairAgent

### Phase 5: Verifier ✅

**目标**：实现验证机制

- [x] `verifier/final_answer.py` - 答案验证

### Phase 6: Evo Loop ✅

**目标**：实现三阶段闭环

- [x] `evo_loop.py` - 主循环

### Phase 7: Batch & Resume ✅

**目标**：批量处理与断点续跑

- [x] `batch/batch_task.py` - 数据类
- [x] `batch/progress.py` - 进度管理
- [x] `batch/batch_runner.py` - 批量处理器
- [x] `batch/cli.py` - 命令行接口

**总计：6个Phase全部完成**

---

## 九、与现有系统集成

```
现有系统                        新增 MoA 系统
    │                              │
    ▼                              ▼
skill_loader ──────────────▶  retriever（新建）
    │                              │
    ▼                              ▼
executor ──────────────────▶ executor（共用）
    │                              │
    ▼                              ▼
单轮推理                    MoA 三阶段闭环
                             │
                             ▼
                        Skill Library（新建）
                             │
                             ▼
                        BatchRunner（批量处理）
```

**集成策略**：
- 保留现有工具和 skill_loader
- 新增 MoA 层在上方
- 逐步替代单轮推理

---

## 十、风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| Analyst 输出质量不稳定 | 中 | Gatekeeper 严格过滤，人工抽检 |
| 技能晋升条件难以确定 | 中 | 先用宽松条件，后续调参 |
| 视觉推理错误类型难以归类 | 中 | 先用简单分类（perception/calculation/logic） |
| 系统复杂度高 | 高 | 分阶段交付，每阶段可独立运行 |

---

## 十一、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1 | 2026-04-23 | 初始版本，仅 Stage 1 MoA |
| v2 | 2026-04-24 | 增加三阶段闭环、Memory系统、晋升/衰减机制 |
| v3 | 2026-04-24 | 增加批量处理与断点续跑功能 |
| v4 | 2026-04-24 | 修复与MOA_Evo实现差异：Repair不看ground_truth、Gatekeeper增加task_outcome判断、增加retrieve_repair_bundle |
| v5 | 2026-04-25 | 增加推理链（reasoning_trace）收集、EpisodeCase增加failed_trace和repair_hints字段 |

---

## 十二、与 MOA_Evo 实现差异修复（v4）

### 1. Repair Agent 不泄露 ground_truth

**问题**：早期实现中 Repair Agent 的 prompt 直接展示了正确答案（ground_truth），导致"作弊式修复"。

**MOA_Evo 实现**：Repair Agent 只接收 task + draft answer + repair memories + diagnoses，**不包含正确答案**。

**修复后**：
```python
# 修复前（错误）
- 原始答案: {trace.final_answer}
- 正确答案: {trace.ground_truth}  # 泄露答案！

# 修复后（正确）
- 原始答案: {trace.final_answer}
- 失败类型: {trace.failure_signature}
```

### 2. Gatekeeper 增加 task_outcome 判断

**问题**：Gatekeeper 只检查字段存在和格式，不区分成功/失败轨迹，导致失败轨迹也会写入 repair skill。

**MOA_Evo 实现**：如果任务最终失败（still failed），**拒绝写入 repair skill**。

**修复后**：
```python
def should_write(self, analyst_output, task_outcome="success"):
    # 如果任务失败，拒绝写入 repair operator
    if task_outcome == "failure" and analyst_output.get("analyst_type", "").startswith("error"):
        return {"decision": "reject", "reason": "Task still failed - repair skill not approved"}
```

### 3. 增加 retrieve_repair_bundle 方法

**问题**：缺少完整的修复上下文检索方法。

**MOA_Evo 实现**：返回 primary_operator + supporting_operators + repair_guards + repair_exemplar。

**修复后**：
```python
def retrieve_repair_bundle(self, query_ctx, failure_signature, verifier_feedback="", top_k=3):
    operators = self.retrieve_repair_operators(query_ctx, failure_signature, top_k=top_k)
    guards = self.retrieve_failure_guards(query_ctx, stage="repair", top_k=4)
    return {
        "failure_signature": failure_signature,
        "primary_operator": operators[0] if operators else None,
        "supporting_operators": operators[1:3] if len(operators) > 1 else [],
        "repair_guards": guards,
        "verifier_feedback": verifier_feedback,
    }
```

---

*文档创建：2026-04-23*
*最后更新：2026-04-24（v4：修复与MOA_Evo实现差异）*

---

## 十三、推理链收集与错误分析（v5）

### 背景

视觉推理没有代码执行那样的自动验证（traceback），也找不到单元格对比，只能得到"答案对/错"的结果。

为了让 Repair 获得更具体的错误信息，参考 MOA_Evo 的 diagnosis 机制，实现推理链收集。

### 1. reasoning_trace 收集

**目标**：保存 Proposer 的推理步骤，供 Analyst 分析。

**实现**：在 `VisualReasoningTrace` 中增加 `reasoning_trace` 字段。

**收集内容**：
```python
reasoning_trace.append({
    "role": "Perception",
    "answer": "5",
    "steps": ["Step1: ...", "Step2: ..."],
    "observation": "观察到...",
})
```

### 2. EpisodeCase 增加 failed_trace 和 repair_hints

**目标**：存储 Analyst 分析的错误推理和修复提示，供后续 Repair 检索。

**实现**：在 `EpisodeCase` 中增加 failed_trace 和 repair_hints 字段。

### 3. Analyst 分析推理链

**实现**：在 `build_analysis_prompt` 中增加推理链信息。

**Analyst 输出**：
```json
{
  "failure_pattern": "Perception模块错误识别...",
  "root_cause": "感知模块输出具体数值而非识别信息不足",
}
```

### 4. Repair 获取历史失败分析

**实现**：在 `compile_for_repair` 中增加 failed_trace 和 repair_hints 到历史案例输出中。

---

## 十四、验证结果

运行测试后 EpisodeCase 存储内容：
```json
{
  "failed_trace": "The perception module incorrectly identified...",
  "repair_hints": "感知模块错误地输出了具体数值5...",
  "success_after_repair": false
}
```

---

*文档创建：2026-04-23*
*最后更新：2026-04-25（v5：推理链收集与错误分析）*
