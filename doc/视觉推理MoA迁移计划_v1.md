# 视觉推理 MoA 迁移计划

**日期**：2026-04-23
**版本**：v1
**目标**：从 SkillThinker 单轮推理迁移到视觉推理 MoA 迭代框架

---

## 一、当前状态 vs 目标状态

| 维度 | 当前（SkillThinker） | 目标（MoA风格） |
|------|---------------------|----------------|
| 推理模式 | 单次 VLM 调用 | 多角色迭代 |
| 工具 | 预定义 Python 函数 | 预定义 + 动态生成 |
| 验证 | 最终答案匹配 | 步骤级验证 |
| 修复 | 无 | Repair Agent |
| 记忆 | 无 | Skill Library |
| 技能来源 | 人工设计 | 轨迹提取 |

---

## 二、迁移阶段总览

```
┌─────────────────────────────────────────────────────────┐
│ 阶段1: MoA 基础框架                                      │
│ ├── 定义视觉推理 Proposer 视角                            │
│ ├── 实现 Aggregator                                      │
│ └── 集成现有工具链                                       │
├─────────────────────────────────────────────────────────┤
│ 阶段2: 轨迹收集与格式化                                  │
│ ├── 设计轨迹 schema                                      │
│ ├── 收集成功/失败轨迹                                    │
│ └── Analyst 分析器实现                                    │
├─────────────────────────────────────────────────────────┤
│ 阶段3: Skill Library 搭建                                │
│ ├── 设计视觉推理 skill schema                            │
│ ├── 实现 MemoryStore / Retriever / Compiler              │
│ └── 实现 Gatekeeper + Writer                            │
├─────────────────────────────────────────────────────────┤
│ 阶段4: Verifier 开发                                     │
│ ├── 定义 failure taxonomy                                │
│ ├── 实现步骤级验证                                       │
│ └── 感知验证工具集成                                      │
├─────────────────────────────────────────────────────────┤
│ 阶段5: Repair Agent                                      │
│ ├── 定义 repair operator schema                          │
│ ├── 实现修复策略                                         │
│ └── 集成到主流程                                         │
├─────────────────────────────────────────────────────────┤
│ 阶段6: 闭环测试与迭代                                     │
│ ├── 在基准上测试                                         │
│ ├── 记录指标                                             │
│ └── 持续优化                                             │
└─────────────────────────────────────────────────────────┘
```

**总工期：6-8周**

---

## 三、核心架构

```
视觉推理任务
    ↓
┌─────────────────────────────────────┐
│  Skill Library 检索                  │
│  → Planner Skill Bundle              │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  MoA Proposers (3个视角)            │
│  ├── Proposer-A: 感知视角           │
│  │   （颜色/形状/位置/大小）         │
│  ├── Proposer-B: 计算视角            │
│  │   （公式/推理/步骤拆解）          │
│  └── Proposer-C: 验证视角            │
│      （反向思考/异常检测）            │
└─────────────────────────────────────┘
    ↓ 三个候选答案
┌─────────────────────────────────────┐
│  Aggregator                         │
│  综合多视角结论 → 共识答案           │
│  如分歧大 → 触发 Repair             │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Verifier                           │
│  ├── 最终答案匹配 ✓                 │
│  └── 步骤级验证 (待实现)            │
└─────────────────────────────────────┘
    ↓ 如错误
┌─────────────────────────────────────┐
│  Repair Agent                        │
│  基于 failure pattern 修复           │
└─────────────────────────────────────┘
    ↓
Skill Library 写入
    ↓
下一轮任务检索增强
```

---

## 四、详细实施

### 阶段1：MoA 基础框架（1周）

**目标：** 实现多角色推理雏形

#### 1.1 定义视觉推理 Proposer 视角

```python
# Proposer-A: 感知视角
PROMPTS = {
    "perception": """你是一个感知专家，专注于图像的视觉特征。

输出格式：
{
    "observation": "我看到...",
    "perceived_features": ["特征1", "特征2"],
    "answer": "..."
}""",

    "calculation": """你是一个计算专家，专注于数学公式和逻辑推理。

输出格式：
{
    "reasoning_steps": ["Step 1: ...", "Step 2: ..."],
    "calculation": "计算过程",
    "answer": "..."
}""",

    "verification": """你是一个验证专家，专注于反向思考和异常检测。

输出格式：
{
    "potential_issues": ["潜在问题1", "潜在问题2"],
    "verification_result": "验证结论",
    "answer": "..."
}"""
}
```

#### 1.2 实现 Aggregator

```python
class VisualReasoningAggregator:
    def aggregate(self, proposals: list[dict]) -> dict:
        """
        共识检测策略：
        1. 如果 2/3 以上 proposer 答案一致 → 共识答案
        2. 如果分歧大 → 触发 Repair
        3. 记录分歧原因供后续分析
        """
```

#### 1.3 集成现有工具链

- `skill_loader.py` → 适配新架构
- `executor.py` → 支持多轮调用
- `match_to_options` → 集成到 aggregator

**产出：** 可运行的多角色推理框架

---

### 阶段2：轨迹收集与格式化（1周）

**目标：** 统一轨迹格式，为 skill 提取做准备

#### 2.1 设计轨迹 Schema

```python
class VisualReasoningTrace:
    task_id: str
    task_family: str                    # "counting" | "geometry" | "topology"
    question: str
    image: bytes
    proposals: list[dict]              # 3个Proposer的输出
    aggregator_output: dict
    final_answer: str
    ground_truth: str
    outcome: "success" | "failure"
    failure_signature: str | None       # 如果失败，失败类型

    # 后续分析用
    analyst_outputs: list[dict] | None
    extracted_skills: list[dict] | None
```

#### 2.2 Analyst 实现

```python
class SuccessAnalyst:
    """成功轨迹分析"""
    def analyze(self, trace: VisualReasoningTrace) -> dict:
        return {
            "effective_pattern": "...",   # 有效模式
            "transfer_scope": "...",      # 可迁移范围
            "confidence": 0.8
        }

class ErrorAnalyst:
    """失败轨迹分析"""
    def analyze(self, trace: VisualReasoningTrace) -> dict:
        return {
            "failure_signature": "calculation_error",
            "root_cause": "...",          # 根因
            "fix_suggestion": "..."       # 修复建议
        }
```

**产出：** 统一的轨迹格式 + Analyst 实现

---

### 阶段3：Skill Library 搭建（1-2周）

**目标：** 实现结构化记忆系统

#### 3.1 视觉推理 Skill Schema

```python
# 1. VisualPatternCase (Episode Case)
class VisualPatternCase:
    task_id: str
    task_family: str                   # "counting" | "geometry" | "topology"
    visual_signature: str              # 视觉特征
    reasoning_trace: list[str]         # 推理链
    outcome: str
    confidence: float


# 2. VisualProceduralSkill
class VisualProceduralSkill:
    task_family: str
    trigger_signature: str             # 触发条件
    procedure_steps: list[str]        # 步骤指引
    required_tools: list[str]         # 需要的工具
    applicability_checks: list[str]    # 适用性检查
    forbidden_patterns: list[str]      # 禁止的模式
    confidence: float
    support_count: int


# 3. PerceptionGuard
class PerceptionGuard:
    stage: str                         # "perception"
    anti_pattern: str                  # 反面模式
    constraint: str                    # 约束
    trigger_conditions: list[str]


# 4. RepairOperator
class RepairOperator:
    failure_signature: str             # 失败类型
    trigger_conditions: list[str]      # 触发条件
    repair_actions: list[str]         # 修复动作
    patch_rules: list[str]            # 修补规则
    must_preserve: list[str]         # 必须保留
    verification_steps: list[str]     # 验证步骤
```

#### 3.2 核心组件

```python
class VisualSkillStore:
    """记忆存储"""
    def __init__(self):
        self.cases: list[VisualPatternCase]
        self.skills: list[VisualProceduralSkill]
        self.guards: list[PerceptionGuard]
        self.repair_ops: list[RepairOperator]

    def add(self, skill: dict): ...

    def retrieve(self, query: dict, role: str) -> list: ...


class VisualSkillRetriever:
    """记忆检索"""
    def retrieve(self, query: VisualReasoningQuery,
                role: str) -> dict:
        """
        role: "planner" | "executor" | "repair"
        返回不同角色需要的 skill bundle
        """


class VisualContextCompiler:
    """上下文编译"""
    def compile_for_planner(self, skills: list) -> str: ...
    def compile_for_executor(self, skills: list) -> str: ...
    def compile_for_repair(self, skills: list) -> str: ...


class Gatekeeper:
    """Skill 写入过滤"""
    def should_write(self, analyst_output: dict) -> bool:
        """
        判断是否值得写入
        - 过滤太 task-specific 的经验
        - 过滤泛泛而谈的建议
        """


class SkillWriter:
    """Skill 写入"""
    def write(self, analyst_output: dict) -> dict:
        """
        将 Analyst 输出写成结构化 skill
        确定 skill 类型，补充必要字段
        """
```

**产出：** 可运行的 Skill Library 系统

---

### 阶段4：Verifier 开发（1-2周）⚠️ 高风险

**目标：** 实现步骤级验证

#### 4.1 视觉推理 Failure Taxonomy

| 失败类型 | 描述 | 示例 |
|---------|------|------|
| `perception_error` | 感知错误 | 把黄色认成黑色 |
| `parameter_error` | 参数读错 | 三角形边长 3.5→1 |
| `calculation_error` | 计算错误 | 公式用错 |
| `logic_error` | 逻辑错误 | 推理链跳跃 |
| `tool_error` | 工具调用错误 | 选了错误工具 |

#### 4.2 实现步骤级验证

```python
class StepLevelVerifier:
    def verify(self, reasoning_chain: list[str],
              expected_steps: list[str]) -> dict:
        """
        检测推理步骤是否完整
        返回：{
            "complete": bool,
            "missing_steps": [...],
            "confidence": float
        }
        """
```

#### 4.3 感知验证

```python
class PerceptionVerifier:
    """感知一致性验证"""

    def verify(self, vlm_description: str,
              image_path: str) -> dict:
        """
        1. 解析 VLM 的感知描述
        2. 用工具获取客观数据
        3. 对比是否一致

        例如：VLM说"看到3个青蛙"
              count_frogs_on_island() 返回 6
              → 不一致，标记为 perception_error
        """
```

#### 4.4 Verifier 接口

```python
class VisualReasoningVerifier:
    def verify_final_answer(self, answer: str,
                          ground_truth: str) -> bool:
        """最终答案匹配"""

    def verify_step_level(self, trace: VisualReasoningTrace) -> dict:
        """步骤级验证，返回 failure_signature"""

    def identify_failure(self, trace: VisualReasoningTrace) -> str:
        """识别失败类型"""
```

**产出：** 可运行的步骤级 Verifier

**⚠️ 风险：** 步骤级验证难以实现，先用规则+工具对比，降低要求

---

### 阶段5：Repair Agent（1周）

**目标：** 实现修复机制

#### 5.1 预定义 Repair Templates

```python
REPAIR_TEMPLATES = {
    "parameter_error": {
        "failure_signature": "parameter_error",
        "repair_actions": [
            "重新读取图像中的尺寸/数量参数",
            "使用对应工具重新计算",
            "对比工具结果与选项"
        ],
        "verification_steps": [
            "工具结果应匹配一个选项",
            "确认计算过程无逻辑跳跃"
        ]
    },

    "perception_error": {
        "failure_signature": "perception_error",
        "repair_actions": [
            "调用感知工具获取客观数据",
            "用工具结果替代主观描述",
            "重新推理"
        ],
        "verification_steps": [
            "工具数据与推理一致"
        ]
    },

    "calculation_error": {
        "failure_signature": "calculation_error",
        "repair_actions": [
            "检查公式是否正确",
            "重新执行计算步骤",
            "用 match_to_options 验证结果"
        ],
        "verification_steps": [
            "计算结果匹配选项"
        ]
    }
}
```

#### 5.2 Repair Agent 实现

```python
class VisualReasoningRepairAgent:
    def repair(self, trace: VisualReasoningTrace,
              failure_sig: str,
              skills: list[RepairOperator]) -> str:
        """
        1. 根据 failure_sig 检索对应 repair skill
        2. 执行 repair_actions
        3. 生成修复后的答案
        4. 返回修复答案
        """
```

**产出：** 可运行的 Repair Agent

---

### 阶段6：闭环测试与迭代（1周）

**目标：** 端到端验证 + 持续优化

#### 6.1 完整流程

```python
def run_visual_moa(task: dict) -> dict:
    # 1. 检索相关 skills
    skills = retriever.retrieve(task, role="planner")

    # 2. MoA 推理
    proposals = [
        proposer_a.run(task, skills),
        proposer_b.run(task, skills),
        proposer_c.run(task, skills)
    ]

    # 3. Aggregator
    aggregated = aggregator.aggregate(proposals)

    # 4. 验证
    if verifier.verify_final_answer(aggregated["answer"],
                                    task["ground_truth"]):
        outcome = "success"
        answer = aggregated["answer"]
    else:
        # 5. Repair
        failure_sig = verifier.identify_failure(trace)
        skills = retriever.retrieve(task, role="repair")
        answer = repair_agent.repair(trace, failure_sig, skills)
        outcome = "success" if answer == task["ground_truth"] else "failure"

    # 6. 记录轨迹
    trace = save_trace(task, proposals, aggregated, answer, outcome)

    # 7. 异步写入 skill
    if outcome == "success":
        analyst.analyze_and_write(trace, success=True)
    else:
        analyst.analyze_and_write(trace, success=False)

    return {"answer": answer, "outcome": outcome}
```

#### 6.2 记录指标

| 指标 | 描述 |
|------|------|
| 成功率 (Round N) | 每轮测试的准确率 |
| MoA 使用率 | 是否触发了多角色 |
| Repair 触发率 | 需要 Repair 的比例 |
| Skill Library 增长 | 新写入的 skill 数量 |
| 每题使用 skill 数 | 平均每题使用的 skill |
| 回归率 | 之前成功后来失败 |

#### 6.3 验证题目

| 题号 | 类型 | 验证目标 |
|------|------|---------|
| Q210 | 计数 | MoA 能否得到正确答案 |
| Q263 | 方块 | Repair 能否修复参数错误 |
| Q254 | 轨迹 | 多视角能否发现边长问题 |
| Q534 | 连通 | 感知验证能否纠正感知错误 |

---

## 五、文件结构

```
skillthinker/
├── moa_visual/                         # 新增 MoA 模块
│   ├── __init__.py
│   ├── proposers/                       # 阶段1
│   │   ├── base.py
│   │   ├── perception.py               # Proposer-A
│   │   ├── calculation.py              # Proposer-B
│   │   └── verification.py              # Proposer-C
│   ├── aggregator.py                    # 阶段1
│   │
│   ├── verifier/                        # 阶段4
│   │   ├── base.py
│   │   ├── final_answer.py
│   │   ├── step_level.py
│   │   └── perception.py
│   │
│   ├── repair/                          # 阶段5
│   │   ├── agent.py
│   │   └── templates.py
│   │
│   ├── memory/                          # 阶段3
│   │   ├── store.py
│   │   ├── retriever.py
│   │   ├── compiler.py
│   │   ├── gatekeeper.py
│   │   ├── writer.py
│   │   └── schema.py
│   │
│   ├── analyst/                         # 阶段2
│   │   ├── base.py
│   │   ├── success.py
│   │   └── error.py
│   │
│   ├── trace/                          # 阶段2
│   │   ├── schema.py
│   │   └── collector.py
│   │
│   ├── run_moa.py                      # 阶段6
│   └── config.py
│
├── skills/                              # 现有工具（保留）
│   └── tools/
│       └── reasoning/
│           ├── count_collinear_points.py
│           ├── count_frogs_on_island.py
│           └── ...
│
├── skill_verification/                  # 现有验证系统
│   ├── skill_agent.py
│   ├── skill_loader.py
│   └── ...
│
├── doc/
│   └── 视觉推理MoA迁移计划_v1.md        # 本文档
```

---

## 六、时间估算

| 阶段 | 工作量 | 风险 |
|------|--------|------|
| 阶段1 MoA基础 | 1周 | 低 |
| 阶段2 轨迹收集 | 1周 | 低 |
| 阶段3 Skill Library | 1-2周 | 中 |
| 阶段4 Verifier | 1-2周 | **高** |
| 阶段5 Repair | 1周 | 中 |
| 阶段6 闭环测试 | 1周 | 中 |

**总计：6-8周**

---

## 七、核心风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| Verifier 难以实现 | 高 | 先用规则+工具对比，不追求完美步骤级验证 |
| MoA 收益不确定 | 中 | 先在已知失败题上验证，再扩大范围 |
| Skill 提取质量 | 中 | Gatekeeper 严格过滤，人工抽检 |
| 系统复杂度 | 高 | 分阶段交付，每阶段可独立运行 |

---

## 八、与现有系统集成

```
现有系统                        新增 MoA 系统
    │                              │
    ▼                              ▼
skill_loader ──────────────▶  retriever (新)
    │                              │
    ▼                              ▼
executor ──────────────────▶ executor (共用)
    │                              │
    ▼                              ▼
单轮推理                    MoA 多轮迭代
                             │
                             ▼
                        Skill Library (新)
```

**集成策略：**
- 保留现有工具和 skill_loader
- 新增 MoA 层在上方
- 逐步替代单轮推理

---

## 九、与方案A（轻量）的对比

| 维度 | 方案A（轻量） | 方案B（MoA） |
|------|--------------|--------------|
| 改动量 | 小 | 大 |
| 实现周期 | 1周 | 6-8周 |
| 收益 | 检索增强 | 多视角+修复 |
| 适用场景 | 成功案例复用 | 失败案例修复 |
| 核心难点 | 技能提取 | Verifier设计 |

---

## 十、实施进度（2026-04-23）

### 阶段1：MoA 基础框架 ✅ 已完成

**已完成文件：**
```
moa_visual/
├── __init__.py
├── proposers/
│   ├── __init__.py
│   ├── base.py          # BaseProposer 基类
│   ├── perception.py     # 感知视角 Proposer
│   ├── calculation.py    # 计算视角 Proposer
│   └── verification.py   # 验证视角 Proposer
├── aggregator.py          # Aggregator 综合器
└── run_moa.py           # 主入口
```

**测试结果：**

| 题号 | 描述 | 结果 | 分析 |
|------|------|------|------|
| Q210 | 4×3网格共线点计数（无图） | ✅ 正确 | 3/3 共识，纯数学问题 |
| Q263 | 5×5×5方块计数（有图） | ❌ 错误（48 vs 64） | 2/3 共识，但VLM视觉读错 |

**结论：**
- MoA 框架已跑通
- 多视角可以产生共识，但视觉感知错误时仍然出错
- **需要集成工具才能提升准确率**

### 待完成

| 阶段 | 状态 | 说明 |
|------|------|------|
| 阶段2 轨迹收集 | 待开始 | 需要统一轨迹格式 |
| 阶段3 Skill Library | 待开始 | 复用 skill_library.py |
| 阶段4 Verifier | 待开始 | 高优先级 |
| 阶段5 Repair | 待开始 | 依赖 Verifier |
| 阶段6 闭环测试 | 待开始 | 依赖其他阶段 |

### 下一步

1. **集成工具到 MoA**：让 Proposer 可以调用工具
2. **实现 Verifier**：对比工具结果与 VLM 感知
3. **实现 Repair**：当 VLM 感知错误时用工具结果修复

---

*文档创建：2026-04-23*
*最后更新：2026-04-23（阶段1完成）*
