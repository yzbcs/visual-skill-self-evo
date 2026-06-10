# SkillThinker × MOA_Evo 框架嫁接可行性分析

## 1. 两个项目的本质差异

| 维度 | SkillThinker | MOA_Evo |
|------|--------------|---------|
| **核心功能** | 基准测试运行器 | **技能进化框架**（轨迹蒸馏 → 技能提取 → 记忆增强） |
| **执行模式** | 单次调用 Qwen-VL 推理 | MoA 多智能体迭代 + 验证器驱动修复 |
| **记忆系统** | 无 | 完整的 typed memory（plan_seed / repair_case / verifier_fix 等） |
| **技能来源** | 人工设计 prompt | **从轨迹中自动提取** |
| **适配基准** | 视觉推理（MathVision/RealWorldQA/VStar） | 代码助手/SWE-bench/SpreadsheetBench |

## 2. MOA_Evo 的技能生成流程

```
轨迹生成 (MoA Proposers)
    ↓
失败/成功 Analyst × MoA 并行分析
    ↓
Skill Merge Agent 聚合 → 结构化 Skill
    ↓
Typed Memory 晋升（procedural_skill / failure_guard / repair_operator）
    ↓
检索增强的下次执行
```

### 核心发现（从 README 提炼）

- 前置注入技能（front-loaded skill injection）对结构化任务**效果弱**
- **验证器反馈驱动的修复**比技能注入更重要
- 失败轨迹应先变为 `diagnosis`，只有成功的修复才能晋升为 `repair_case`
- 库质量 > 库大小

## 3. 应用于视觉推理 Benchmark 的可行性分析

### 可行部分

1. **轨迹收集** — 可以用 SkillThinker 的 Qwen-VL 调用生成轨迹，再用 MOA_Evo 的 Analyst 分析
2. **技能提取** — 可以从视觉推理的失败/成功轨迹中提取 pattern-level skill
3. **记忆检索** — 检索到的 skill 可用于后续推理轮次的 prompt 增强

### 主要障碍

| 障碍 | 说明 |
|------|------|
| **领域 gap** | MOA_Evo 的 failure signatures 是为电子表格任务定义的（`HEADER_ROW_PARSED_AS_DATA`、`SORT_APPLIED_TO_KEY_COLUMN_ONLY` 等），视觉推理没有这种结构化的执行反馈 |
| **验证器缺失** | 代码/Spreadsheet 有执行器+verifier，视觉推理只有最终答案匹配，无法做细粒度的 repair 引导 |
| **执行模式不匹配** | 视觉推理是"看图→推理→选答案"，不是"规划→执行→验证"的多步骤工作流 |
| **Skill Merge 偏向代码** | SkillWriter 的 few-shot 示例都是关于 pytest、fixture、字符串标准化等代码任务 |

## 4. 嫁接方案

### 方案 A：嫁接记忆检索层（较轻量）

```
SkillThinker (轨迹生成)
    ↓ 收集成功/失败轨迹
新增：SkillExtractor (复用 MOA_Evo 的 SkillExtractor 类)
    ↓ AI 提取视觉推理 pattern
SkillLibrary (记忆库)
    ↓ 检索
下次推理时注入相关 skill prompt
```

**优点**：改动小，复用 MOA_Evo 的 skill_library.py
**缺点**：无法获得 MoA 迭代带来的多视角分析收益

### 方案 B：完整引入 MoA 迭代（较重）

```
视觉推理任务
    ↓ MoA Proposers (多个视角分析图像)
Aggregator (综合多视角结论)
    ↓
验证答案 → 若错误 → Repair Agent
    ↓
Skill Library 积累视觉推理 pattern
```

**优点**：完整利用 MoA 的多智能体迭代能力
**缺点**：需要实现视觉推理专用的 verifier，改造工作量大

## 5. 推荐实施路径

**推荐方案 A — 分阶段实施**：

| 阶段 | 内容 | 产出 |
|------|------|------|
| 阶段 1 | 保持 SkillThinker 的基准运行方式 | 积累轨迹数据 |
| 阶段 2 | 新增 SkillExtractor，复用 `skill_library.py` 中的 `SkillExtractor` 类 | 从轨迹中提取结构化 skill |
| 阶段 3 | 积累足够的错题后，人工+AI 提取高阶 pattern | 视觉推理 pattern 库初版 |
| 阶段 4 | 在推理时检索并注入相关 skill | 记忆增强的视觉推理 |

### 关键前提

需要解决视觉推理的"验证器"问题——当前只有最终答案匹配，无法告诉修复 Agent 哪里出了问题。

可能的解法：
- 让模型输出推理步骤链（CoT），用启发式规则检测步骤级错误
- 用更强的 VLM 做 verifier（判断推理过程是否合理）

## 6. 结论

| 评估项 | 结论 |
|--------|------|
| 直接复用 MOA_Evo 跑视觉推理？ | ❌ 不行，框架面向的是代码/表格执行任务 |
| 复用 MOA_Evo 的技能提取和记忆系统？ | ✅ 可行，需要适配视觉领域 |
| SkillThinker 集成 MoA 风格迭代？ | ⚠️ 可行但收益不确定，视觉任务可能不需要多步骤修复 |
| 长期价值？ | ✅ 如果能建立视觉推理的 failure pattern 库，有助于提升基座模型的视觉推理能力 |

## 7. 下一步行动

1. **确认 SkillThinker 轨迹格式** — 统一轨迹输出格式，便于对接 SkillExtractor
2. **设计视觉推理专用的 failure pattern** — 参考 `schema.py` 中的 FAILURE_SIGNATURES，为视觉推理定义类似的 pattern 体系
3. **评估 SkillExtractor** — 先用少量轨迹测试 AI 提取的效果
4. **设计 skill 注入时机** — 是前置注入还是验证失败后注入？

---

*分析日期：2026-04-22*
