# moa_visual_v2 迁移文档

## 1. 迁移背景

### 1.1 问题

`moa_visual/` 之前从 MOA_Evo 迁移，但迁移过程中丢失了 MOA_Evo 的核心技能管理机制：

| 机制 | MOA_Evo | moa_visual（旧） | 后果 |
|------|---------|------------------|------|
| Gatekeeper | LLM accept/reject + reusability + label_noise 检查 | 简单阈值过滤 | 低质量技能大量写入 |
| Merge Agent | 抽象分层（formal_reusable / weak_generalizable / episode_only） | 无 | task-level 技能直接入库 |
| Candidate 晋升 | support_count≥3, holdout_gain≥0.03, harm_rate≤0.10 | 无验证直接写入 | 一次失败就产生永久技能 |
| hybrid_score 检索 | 6 维加权 + harm/conflict/failure 惩罚 | 简化版丢失多维度 | 检索不精准 |
| 技能衰减 | harm_rate>0.25 → inactive | 无衰减 | 坏技能永不消退 |

导致技能越演化越差：**R1 纯推理 56.4% → R2+ 带技能 30.8%**

### 1.2 策略

不再重写，而是**直接复制 MOA_Evo 的 memory/ 核心代码**，只改领域相关部分：

- Spreadsheet 专属 → 视觉推理通用
- `sheet_signature`（sheet_count/has_header）→ `visual_features`（has_color_analysis/has_position_analysis/has_counting）
- Spreadsheet 错误分类（HEADER_ROW_PARSED_AS_DATA 等）→ 视觉错误分类（OBJECT_NOT_DETECTED / COLOR_MISCLASSIFIED 等）
- 去掉 `_is_spreadsheet_query` 门槛、`_is_hle_query` 判断、`layered_guards` 的 cell/header 分组

### 1.3 基线分支

`/home/sun/MOA_Evo/exp_moa_evo_t2s/src/`（最干净，核心 memory 文件与其他分支一致）

---

## 2. 架构设计

### 2.1 整体结构

```
moa_visual_v2/
├── __init__.py                    # 导出 VisualMoAEvo
├── evo_loop.py                    # 主循环：三阶段闭环
├── aggregator.py                  # 投票聚合（多数投票 + LLM 仲裁）
├── verifier.py                    # 答案验证（选项字母/数字/自由文本）
├── skill_library.py               # Skill 类 + Gatekeeper/Merge Agent prompts
├── memory/                        # MOA_Evo 核心迁移
│   ├── objects.py                 # 数据类（原封复制）
│   ├── store.py                   # 内存 JSON 存储（原封复制）
│   ├── scoring.py                 # hybrid_score 6 维加权（改为 visual_feature_match）
│   ├── promotion.py               # 晋升验证（原封复制）
│   ├── decay.py                   # 衰减（原封复制）
│   ├── retrieval.py               # 技能检索（去掉 spreadsheet 门槛）
│   ├── compiler.py                # 上下文编译（简化）
│   ├── migration.py               # Skill → typed objects
│   ├── schema.py                  # 视觉错误分类（全新 13 种）
│   └── __init__.py
└── proposers/                     # 视觉推理 Proposer
    ├── base.py                    # 基类（纯推理 + 工具调用双路径）
    ├── evidence.py                # Proposer A：证据驱动
    ├── decompose.py               # Proposer B：分步推理
    ├── conservative.py            # Proposer C：保守验证
    └── __init__.py
```

### 2.2 三阶段闭环

```
┌─────────────────────────────────────────────────┐
│ Stage 1: 轨迹生成                                │
│                                                   │
│  问题 + 图像                                      │
│      │                                            │
│      ▼                                            │
│  MemoryRetriever 检索技能                          │
│  （hybrid_score: family 35% + operation 20%       │
│   + visual_feature 15% + stage 10%                │
│   + confidence 10% + recency 10%）                │
│      │                                            │
│      ▼                                            │
│  3 Proposer 串行推理                               │
│  ├── Evidence: 快速扫描，直接给答案                 │
│  ├── Decompose: 分步推导，系统化                    │
│  └── Conservative: 交叉检查，验证后给答案           │
│      │                                            │
│      ▼                                            │
│  Aggregator 投票（≥2/3 共识 / LLM 仲裁）          │
│      │                                            │
│      ▼                                            │
│  Verifier 比对 ground_truth                       │
│      │                                            │
│      ├── 正确 → 进入 Stage 2 (success)            │
│      └── 错误 → Repair → 进入 Stage 2 (failure)   │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│ Stage 2: MoA Analyst + Gatekeeper + Merge Agent  │
│                                                   │
│  轨迹 → Analyst（LLM 分析成功/失败原因）           │
│              │                                    │
│              ▼                                    │
│  Gatekeeper（accept/reject）                      │
│  ├── reusability 评估                             │
│  ├── label_noise 检测                             │
│  └── reject → 结束                                │
│              │                                    │
│              ▼                                    │
│  Merge Agent（抽象分层）                           │
│  ├── formal_reusable → 正式技能                    │
│  ├── weak_generalizable → 弱抽象，存为 candidate   │
│  └── episode_only → 不写入                        │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│ Stage 3: 技能晋升与衰减                           │
│                                                   │
│  should_promote:                                  │
│  ├── support_count >= 3                           │
│  ├── holdout_gain >= 0.03                         │
│  └── harm_rate <= 0.10                            │
│                                                   │
│  apply_decay:                                     │
│  └── harm_rate > 0.25 → inactive                  │
└─────────────────────────────────────────────────┘
```

### 2.3 关键改动 vs MOA_Evo

| 组件 | MOA_Evo 原版 | moa_visual_v2 改动 |
|------|-------------|-------------------|
| scoring.py | `sheet_signature_match`（匹配 sheet_count/has_header/formula_density） | `visual_feature_match`（匹配 has_color_analysis/has_position_analysis/has_counting） |
| scoring.py | `family_match` 有 HLE 层级匹配 | 简化为精确匹配 + 子串宽松匹配 |
| retrieval.py | `_is_spreadsheet_query` 门槛（非 spreadsheet 全部返回 0.0） | 去掉门槛，所有任务平等检索 |
| retrieval.py | `_minimum_score` 按 spreadsheet/非 spreadsheet 分档 | 统一阈值（plan_template=0.45, episode_case=0.60 等） |
| compiler.py | `_is_hle_query`、`layered_guards`（cell/header/task_logic 分组） | 去掉，新增 `compile_for_planner` 直接编译为 prompt 片段 |
| migration.py | `execution_mode` 按 spreadsheet 判断 | 统一为 `guideline` |
| schema.py | 16 种 spreadsheet 错误（HEADER_ROW_PARSED_AS_DATA 等） | 13 种视觉错误（OBJECT_NOT_DETECTED / COLOR_MISCLASSIFIED 等） |
| schema.py | `build_query_context` 含 sheet_signature/state_signature | `_infer_operation_family` / `_infer_visual_features` 从问题文本推断 |
| proposers | JSON 输出格式（operation_sequence） | 直接输出答案文本 |
| proposers | 英文 prompt | 中文简洁 prompt |
| aggregator | 含 reasoning_chain_issues 检查 | 简化为纯投票 + LLM 仲裁 |
| evo_loop | Trajectory + DiagnosisRecord 体系 | 简化，直接用 LLM analyst + Gatekeeper + Merge Agent |

---

## 3. 视觉错误分类体系

MOA_Evo 有 16 种 spreadsheet 错误，moa_visual_v2 定义了 13 种视觉推理错误：

| 错误签名 | 含义 | 推断规则 |
|---------|------|---------|
| OBJECT_NOT_DETECTED | 模型未能检测到关键物体 | "not detected", "no object", "cannot find" |
| COLOR_MISCLASSIFIED | 颜色识别错误 | "color", "colour", "颜色" |
| POSITION_REVERSED | 左右/上下位置反转 | "position", "left", "right", "位置" |
| COUNT_OFF_BY_ONE | 计数差一 | "count", "how many", "数量" |
| TOOL_CALL_INEFFECTIVE | 工具调用无效 | "tool", "detect", "crop" |
| CROP_OUT_OF_BOUNDS | 裁剪超出目标区域 | - |
| ATTRIBUTE_CONFUSED | 物体属性混淆（大小/形状/材质） | "attribute", "size", "shape" |
| SPATIAL_REASONING_ERROR | 空间推理错误 | "spatial", "relative", "between" |
| OCCLUSION_MISREAD | 遮挡误判 | "occlusion", "hidden", "遮挡" |
| SCALE_MISJUDGED | 比例/大小判断错误 | "scale", "bigger", "smaller" |
| TEXT_UNRECOGNIZED | OCR/文字识别错误 | "text", "ocr", "文字" |
| AMBIGUOUS_ANSWER | 模型给出模棱两可的答案 | "ambiguous", "uncertain" |
| UNKNOWN_FAILURE | 无法分类 | - |

推断优先级：先用 LLM 分类（confidence≥0.6 则采用），否则回退到规则匹配。

---

## 4. 技能质量控制

### 4.1 Gatekeeper

对每个 Analyst 输出做 accept/reject 判断：

```
输入: Analyst 输出 + 任务结果 + 问题
输出: { decision, reason, is_label_noise, reusability, should_enter_main_library }

拒绝条件:
- 通用/模糊的教训
- 标签噪声（偶然成功/失败）
- 任务仍失败且未被修复 → 不允许写 repair_operator
```

### 4.2 Merge Agent（抽象分层）

Gatekeeper accept 后，Merge Agent 决定抽象层级：

| 层级 | 处理 | 条件 |
|------|------|------|
| formal_reusable | 正式写入技能库 | 去掉具体实体名后仍然有意义的规则 |
| weak_generalizable | 写为 Candidate，需攒够 support 才晋升 | 有一定可迁移性但太依赖特定话题 |
| episode_only | 不写入 | 纯个案，无可迁移性 |

### 4.3 晋升验证

```python
should_promote(support_count, holdout_gain, harm_rate):
    return support_count >= 3 and holdout_gain >= 0.03 and harm_rate <= 0.10
```

### 4.4 衰减

```
apply_decay: harm_rate > 0.25 → active=False
```

---

## 5. 运行方式

### 5.1 命令

```bash
# VStarBench 39 题多轮评测
python3 run/run_benchmarks_v2.py --benchmark vstarbench_39 --start-round 1

# 断点续跑（从 Round 2 开始）
python3 run/run_benchmarks_v2.py --benchmark vstarbench_39 --start-round 2

# 指定模型
python3 run/run_benchmarks_v2.py --benchmark vstarbench_39 --model qwen3-vl-flash
```

### 5.2 运行参数

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `--benchmark` | vstarbench_39 | 支持: vstarbench_39, mathvista, mathvision_mini, realworldqa |
| `--start-round` | 1 | 起始轮次（支持断点续跑） |
| `--num-rounds` | 3 | 总轮数 |
| `--model` | qwen3-vl-flash | VLM 模型 |

### 5.3 多轮设计

- **Round 1**: `use_skills=False` — 纯推理，无工具调用，技能库为空，只积累技能
- **Round 2+**: `use_skills=True` — 检索已积累技能 + 工具调用

### 5.4 输出

结果保存到 `run/results/moa_v2_{benchmark}_multi_round.json`，包含：
- 各轮每题结果（predicted, correct, used_repair, elapsed）
- 多轮准确率对比
- 技能库快照

---

## 6. 与旧版 moa_visual 的关键差异

| 方面 | moa_visual（旧） | moa_visual_v2（新） |
|------|-----------------|-------------------|
| 技能质量控制 | 无 Gatekeeper，Analyst 输出直接写入 | Gatekeeper accept/reject + Merge Agent 抽象分层 |
| 技能晋升 | 无验证，一次就写入 | Candidate 机制，support_count≥3 才晋升 |
| 技能衰减 | 无 | harm_rate>0.25 → inactive |
| 检索精度 | 简化版 hybrid_score | MOA_Evo 完整 6 维 + 惩罚项 |
| 错误分类 | 无结构化分类 | 13 种视觉错误分类（LLM + 规则回退） |
| Proposer 输出 | JSON 格式（常解析失败） | 直接输出答案文本 |
| Prompt 语言 | 英文 | 中文 |
| Proposer 并行 | max_workers=1 | max_workers=1（串行，避免 GPU OOM） |
| 工具调用 | Round 1 也调工具（导致 GPU OOM） | Round 1 纯推理，Round 2+ 才调工具 |
| 图像压缩 | 1024px（过激） | 2048px（只压超大图） |
| Benchmark 支持 | 仅 VStarBench | 4 个（VStarBench/MathVista/MathVision Mini/RealWorldQA） |

---

## 7. 复用的外部模块

以下模块不做任何改动，直接复用：

| 模块 | 路径 | 说明 |
|------|------|------|
| 工具系统 | `tools/` | detect_objects, compare_positions, find_color_dominant, crop, enhance, zoom, count_objects, ocr |
| API 客户端 | `utils/qwen_client.py` | QwenClient 封装（chat / call） |
| 工具 schema | `tools/tool_schema.py` | call_with_tools, TOOLS_SCHEMA |

---

## 8. 当前状态与下一步

### 8.1 已完成

- [x] Step 1: moa_visual_v2/memory/ 核心迁移（10 个文件）
- [x] Step 2: skill_library.py（Skill + SkillExtractor + Gatekeeper/Merge Agent prompts）
- [x] Step 3: proposers/（3 个 Proposer，简化 prompt）
- [x] Step 4: aggregator.py + verifier.py
- [x] Step 5: evo_loop.py 主循环
- [x] Step 6: run/run_benchmarks_v2.py 多 Benchmark 入口
- [x] Step 7: import 验证 + 单元测试通过

### 8.2 待做

- [ ] 跑 VStarBench 39 Round 1 纯推理，确认 baseline ≥ 56%
- [ ] 跑 Round 2+ 带技能，检查技能演化方向
- [ ] 检查 Gatekeeper 拒绝率、晋升条件是否生效
- [ ] 实现其他 3 个 benchmark 的数据加载（MathVista / MathVision Mini / RealWorldQA）

---

## 9. 实验推进历程

### Round 0: 问题诊断（2026-05-20）

**设计动机**: moa_visual 跑出 R1=56.4% → R2=30.8% 的严重退化，需要找出根因。

**分析结果**:
- 81 个技能中只有 8 个有 tool_guidance，全部来自未验证的失败轨迹
- 缺少 Gatekeeper → 低质量技能大量写入
- 缺少 Candidate 晋升 → 一次失败就产生永久技能
- 缺少衰减 → 坏技能永不消退
- Round 1 也调工具 → GPU OOM 崩溃

**核心洞察**: 不是推理能力的问题，是技能管理的机制缺失。需要从 MOA_Evo 完整迁移质量控制链。

### Round 1: moa_visual_v2 实现（2026-05-20）

**设计动机**: 直接复制 MOA_Evo 核心代码，只改领域相关部分，避免重写丢失机制。

**方案**:
- 从 `/home/sun/MOA_Evo/exp_moa_evo_t2s/src/` 复制 memory/ 核心文件
- scoring.py: sheet_signature_match → visual_feature_match
- retrieval.py: 去掉 _is_spreadsheet_query 门槛
- schema.py: 全新 13 种视觉错误分类
- skill_library.py: Skill 类加 tool_guidance，新的 Gatekeeper/Merge Agent prompts
- proposers: 去掉 JSON 格式要求，中文 prompt
- evo_loop.py: 三阶段闭环

**结果**: 20 个文件全部创建，import + 单元测试通过。

**下一步**: 跑 VStarBench 39 验证 baseline。
