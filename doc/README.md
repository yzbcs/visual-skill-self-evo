# SkillThinker

> 状态：阶段一进行中
> 更新：2026-04-19

---

## 目标

在 MathVista pipeline 基础上加闭环，让系统**自动分析失败案例 → 生成/改进技能 → 验证效果**。

当前手写技能在 MathVista 上准确率 71%，低于 baseline 76.3%。SkillThinker 要解决技能负效果问题。

---

## 现状

### 已完成

| 模块 | 状态 | 说明 |
|------|------|------|
| 轨迹解析器 `trajectory_parser.py` | ✅ | 已验证，20条数据解析正确 |
| `qwen_client.py` | 🔧 | 已写，待验证 ReAct 工具调用 |

### 未完成

| 模块 | 说明 |
|------|------|
| `import_skills.py` | SKILL.md → JSON，技能入库所需 |
| TrajectoryAnalyzer Agent | 轨迹分析，ReAct 多轮 |
| SkillGenerator Agent | 技能生成 |
| SkillValidator Agent | 技能验证 |
| SkillManager Agent | 技能库管理 |

---

## 下一步

**阶段一剩余：**

1. 解决 `qwen_client.py` 的 ReAct 工具调用问题（qwen-vl-max 不触发 tool_call）
2. 写 `import_skills.py`

---

## 文档索引

| 文档 | 内容 |
|------|------|
| `01_架构设计.md` | 架构图、核心设计决策、缺陷分析 |
| `02_实施计划.md` | 四阶段详细计划、验收标准 |
| `03_参考笔记.md` | Trace2Skill 论文要点、数据基线、待确认问题 |
| `04_目录结构.md` | 各模块设计说明 |

---

## 当前数据

- 轨迹文件：`data/trajectories/skillthinker_test.jsonl`（20条，含正确/失败标注）
- 完整对比数据：`/home/sun/MathVista/results/baseline_clean/` vs `/home/sun/MathVista/results/with_skills_100/`
