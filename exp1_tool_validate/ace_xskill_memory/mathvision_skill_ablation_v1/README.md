# MathVision Skill Ablation v1

## Purpose

Verify whether ACE/XSkill-style skill/experience injection improves model performance on MathVision grid/path/visual-structure questions. This is an ablation study, **not** a claim of effectiveness.

## 实验推进历程

### Round 1: Phase 1 — 初步验证（5 题）

**动机**: 验证 skill + tool 是否对 MathVision 有任何帮助。

**方案**: 5 道题 × A/B/C 三组，model=qwen3.5-35b-a3b。

**结果**:

| QID | GT | A | B | C | 关键发现 |
|---|---|---|---|---|---|
| 92 | 6 | ✓ | ✓ | ✓ | 全对，无差异 |
| 1301 | 4 | ✗ | ✗ | **✓** | 工具注入修了网格维度 |
| 1335 | 2 | ✓ | ✓ | ✓ | Skill 降了 token |
| 739 | B | ✓ | ✓ | ✓ | Skill 无帮助 |
| 766 | D | ✓ | ✓ | ✓ | Negative control 安全 |

**核心发现**: C 组只在 Q1301 救活了一道，B 组没有提升。工具注入对视觉提取错误有效，但 skill-only 不够。

**下一步洞察**: 需要更多失败案例来验证；需要重构 skill 避免污染。

---

### Round 2: Phase 2 V3 — 扩大验证（11 题，5 角色）

**动机**: Phase 1 样本太小（5 题），需要更多 held-out + 开发锚点 + 负对照。

**方案**: 11 道题 × A/B/C，引入 5 种角色：
- debug_anchor (Q1301): 回归测试
- development_anchor (Q195/Q417/Q27): 写 skill 时用的题，不计分
- held_out_scored (Q29/Q526/Q1781/Q819): 真正没见过的题，计分
- negative_control_gate (Q1813/Q418): skill 不应该帮助的题
- stress_misinjection (Q1709): C 组强制注入错误工具

**Skill 设计**: 4 个手写方法论型 skill（grid_dimensions, grid_square_shortest_path, grid_occupancy_optimization, die_orientation_path），无代码模板。

**结果**:

| 角色 | A | B | C |
|---|---|---|---|
| held_out_scored (4题) | 3/4 | **4/4** | 3/4 |
| development_anchor (3题) | 1/3 | **3/3** | **3/3** |
| debug_anchor (1题) | 0/1 | 0/1 | **1/1** |
| negative_control (2题) | **2/2** | **2/2** | **2/2** |
| stress_misinjection (1题) | **1/1** | **1/1** | **1/1** |

**核心发现**:
1. **Skill-only (B) 有效**: held-out 3/4→4/4，救活了 Q29（网格计数 9→10）和 development anchors
2. **Skill + tool (C) 反而降了**: Q29 从对变错（10→11），工具注入有副作用
3. **Negative controls 安全**: 没有误伤
4. **提升来自 skill 本身**（方法论引导），不是工具

**下一步洞察**: Skill 有用但 tool 注入有副作用。尝试让模型主动调工具而非被动注入。

---

### Round 3: Phase 3 V1 — 文本解析式 Agentic Tool（11 题）

**动机**: Phase 2 V3 中 C 组（被动工具注入）有副作用，尝试让模型自己决定是否调工具。

**方案**: 11 道题 × D 组（skill + 主动调代码）。工具通过 prompt 文本告知（"你可以写 ```python 代码"），代码块通过正则提取执行。

**结果**:

| | A | B | C | D |
|---|---|---|---|---|
| 全部 | 7/11 | **10/11** | **10/11** | 9/11 |
| held_out | 3/4 | **4/4** | 3/4 | **4/4** |

模型工具使用率: **3/11**（仅 3 道题写了代码）

**核心发现**:
1. D 组 held-out=4/4 和 B 并列最高
2. **模型几乎不用工具**（3/11），大多直接推理
3. D 比 B 少对一道（Q1813 negative control 退步），可能是工具指令干扰

**下一步洞察**: 文本解析方式无法有效触发工具使用。需要用 Function Calling。

---

### Round 4: Phase 3 V2 — Function Calling 式 Agentic Tool（11 题）

**动机**: ACE-Skill/XSkill 都用 OpenAI Function Calling，模型被训练过知道"有工具就调"。测试标准 FC 是否能提升工具使用率。

**方案**: 11 道题 × D 组（skill + Function Calling）。API 传入 `tools` 参数（JSON Schema 定义 code_interpreter），解析 `tool_calls` 响应。

**结果**:

| | A | B | C | D(FC) |
|---|---|---|---|---|
| 全部 | 7/11 | **10/11** | **10/11** | **4/11** |
| held_out | 3/4 | **4/4** | 3/4 | **1/4** |

模型工具使用率: **11/11**（39 次代码调用）

**核心发现**:
1. Function Calling **确实大幅提升工具使用率**（3/11 → 11/11，39 次调用）
2. 但 D 组正确率 **暴跌至 4/11**，远低于 baseline
3. 原因: **模型写的 OpenCV 代码质量差**
   - 大量超时（20s timeout）：Q29/Q526/Q1781/Q819 全超时
   - 变量名错误（写 `image_clue` 而非 `original_image`）
   - 超时后重复同样代码，陷入死循环
4. **代码跑通的题全对了**: Q417（occupancy）、Q1813（拉丁方）、Q418（面积）、Q1709（填数）

**关键对比**: ACE-Skill/XSkill 用的是 GPT-5-mini/Gemini-2.5-Pro，代码能力强；我们用 qwen3.5-35b-a3b，复杂 OpenCV 代码写不好。

**下一步洞察**: 瓶颈不在"用不用工具"，而在"代码能不能跑通"。要解决代码质量问题。

---

### Round 5: Phase 3 V3 — Function Calling + Jupyter Kernel + 代码模板（11 题）

**动机**: Phase 3 V2 代码执行成功率仅 28%，瓶颈在代码质量。ACE-Skill 的 skill 里包含完整可运行代码模板，模型只需 copy & adapt。同时用 Jupyter kernel 替换 subprocess，实现状态持久化。

**方案**: 3 层工程优化：
1. Jupyter kernel（`kernel_code_interp.py`）替换 subprocess：变量跨调用保持，自动注入 `original_image`
2. 4 个 skill 文件加入完整 Python 代码模板（OpenCV 网格检测、骰子状态模拟等）
3. 标准 OpenAI Function Calling 接口

**结果**:

| | A | B | C | D(V3) |
|---|---|---|---|---|
| 全部 | 7/11 | **10/11** | **10/11** | **2/11** |
| held_out | 3/4 | **4/4** | 3/4 | **0/4** |

模型工具使用率: **11/11**（38 次代码调用），代码执行成功率: **100%**（38/38）

**核心发现**:
1. **代码执行成功率 100%**: Jupyter + 模板彻底解决了 Round 4 的执行问题
2. **但正确率更低了**: 2/11，比 FC+subprocess 的 4/11 还差
3. **即使代码跑通了，推理也错了**: 模型成功执行代码但从输出中推出错误答案
4. **Held-out 全军覆没**: 0/4
5. **原本不用代码就能对的题也被拖垮**: Q526/Q1781/Q819 在 A/B/C 都对，D 全错

**关键对比**: 代码模板让"代码执行"不再失败，但暴露了更深层的瓶颈——**模型推理能力不足以从正确代码输出中推出正确答案**。

**下一步洞察**: MathVision 不是工具驱动型 benchmark。ACE-Skill 范式需要在工具驱动的 benchmark（TIR-Bench）上验证。

---

## 五轮实验汇总

| Round | 方案 | 正确率 | 工具使用 | 代码成功 | 核心结论 |
|---|---|---|---|---|---|
| Phase 1 | 5题 × A/B/C | C 只救了 Q1301 | - | - | 工具注入对视觉提取有效 |
| Phase 2 V3 | 11题 × A/B/C | B=10/11, C=10/11 | - | - | Skill 有用，被动工具有副作用 |
| Phase 3 V1 | 文本解析 agentic | D=9/11 | 3/11 | - | 模型几乎不用工具 |
| Phase 3 V2 | Function Calling | D=4/11 | 11/11 | 28% | 模型大量调工具但代码质量差 |
| Phase 3 V3 | FC + Jupyter + 模板 | D=**2/11** | 11/11 | **100%** | 代码跑通但推理错 |

## 当前结论

1. **Skill (方法论型) 在 MathVision 上 modestly 有效**: B 组从 7/11 提升到 10/11
2. **被动工具注入有副作用**: C 组反而降了 Q29
3. **主动工具调用让模型过度依赖代码**: D 组从 9/11 → 4/11 → 2/11
4. **代码执行不是瓶颈，推理才是**: 100% 代码成功但只有 2/11 正确
5. **MathVision 不适合 ACE-Skill 范式**: 不是工具驱动型 benchmark
6. **模型能力是硬约束**: qwen3.5-35b 代码能力和推理能力都不足以支撑复杂视觉+代码任务

## 最终判断

ACE-Skill/XSkill 范式的成功建立在两个前提上：
1. **工具驱动型 benchmark**（TIR-Bench 等，不用工具就做不了）
2. **强模型**（GPT-5-mini / Gemini-2.5-Pro，代码+推理都强）

MathVision 两个都不满足。Skill-only 有 modest 价值，但工具调用在视觉推理型 benchmark 上是负优化。

**建议**: 转向 TIR-Bench，在真正工具驱动的任务上验证 ACE-Skill 范式。

## Directory Structure

```
mathvision_skill_ablation_v1/
├── README.md                              # This file (实验总览 + 推进历程)
├── PHASE1_SUMMARY.md                      # Phase 1 详细报告
├── PHASE2_PROTOCOL.md                     # Phase 2 V1 协议
├── PHASE2_PROTOCOL_V2.md                  # Phase 2 V2 协议
├── kernel_code_interp.py                  # Phase 3 V3: Jupyter kernel code interpreter
├── skills/                                # 4 个方法论型 skill 文件（含代码模板）
│   ├── grid_dimensions_v1.md
│   ├── grid_square_shortest_path_v1.md
│   ├── grid_occupancy_optimization_v1.md
│   └── die_orientation_path_v1.md
├── phase2_build_v3.py                     # Phase 2 V3 prompt builder
├── run_phase2_v3.py                       # Phase 2 V3 API runner
├── run_phase3_agent.py                    # Phase 3 V1: 文本解析 agentic
├── run_phase3_v2_fc.py                    # Phase 3 V2: Function Calling + subprocess
├── run_phase3_v3.py                       # Phase 3 V3: FC + Jupyter + 代码模板
├── phase3_overview.html                   # Phase 3 可视化
├── phase2_samples_v3.json                 # 11 题角色分配
├── phase2_prompts_preview_v3.json         # 33 条 prompt 预览
├── phase2_dryrun_report_v3.json           # Phase 2 V3 验证报告
├── probe_phase2_v3/                       # 工具 probe 输出
├── phase3_images/                         # Phase 3 图片文件
├── phase3_workdir/                        # Phase 3 代码执行目录
├── summary_phase2_v3_*.json               # Phase 2 V3 汇总
├── results_phase2_v3_*.jsonl              # Phase 2 V3 原始结果
├── summary_phase3_agent_*.json            # Phase 3 V1 汇总
├── results_phase3_agent_*.jsonl           # Phase 3 V1 原始结果
├── summary_phase3_v2_fc_*.json            # Phase 3 V2 汇总
├── results_phase3_v2_fc_*.jsonl           # Phase 3 V2 原始结果
├── summary_phase3_v3_*.json               # Phase 3 V3 汇总
└── results_phase3_v3_*.jsonl              # Phase 3 V3 原始结果
```

## Caveats

- Model: qwen3.5-35b-a3b via DashScope API
- Phase 1/2: Temperature=0.7, top_p=0.8, max_tokens=512
- Phase 3: Temperature=0.7, top_p=0.8, max_tokens=1024, max_turns=3-5
- Skill 是手写的方法论型（公式+流程+常见错误+代码模板），不是从 trajectory 蒸馏的
- Phase 3 V3 的 skill 含代码模板（copy & adapt 模式），更接近 ACE-Skill 设定
- 与 ACE-Skill/XSkill 的关键差异: 无 experience pool、无语义检索、无自进化、模型能力不同
