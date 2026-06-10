# Exp1: 工具调用验证实验

## 目的

验证 SkillThinker 的核心假设：**冻结的 VLM + 外部工具 + 策略技能 = 显著提升**。具体回答三个问题：

1. 工具能不能帮 VLM 做对它原本做错的题？
2. 光给工具定义，模型自己会用吗？
3. 策略/技能在其中扮演什么角色？

## 评测设置

- **模型**: qwen3-vl-flash（通过 DashScope API 调用）
- **Benchmark**: VStarBench（191 题，选择题 A-E）
- **测试集**: qwen-vl-max 之前答错的 39 题（qwen-vl-max baseline 3/39 = 7.7%，qwen3-vl-flash baseline 15/39 = 38.5%）
- **工具集**: detect_objects (GroundingDINO), find_color_dominant, compare_positions, count_objects, crop
- **硬件**: GTX 1650 4GB（工具推理），API 调用（模型推理），系统内存 7.7GB

## 实验推进历程

### Round 1: v1 — 原始工具调用（CPU，无 query 优化）

**动机**: 先看工具能不能跑通，检测效果如何。

**方案**: 从 39 题中挑 6 题手动验证。GroundingDINO 在 CPU 上运行，query 直接用物体名（如 "bicycle"），box_threshold 用默认 0.35。

**结果**: 0/6 检测 → 1/6 正确

**问题**:
- CPU 极慢（每题 10-23 秒）
- GroundingDINO query 不加 "the" 前缀时，检测率极低："bicycle" → 0 个结果，"suitcase" → 0 个结果
- 仅 ID=132 检测到 1 个物体（足球），但 compare_positions 需要两个物体

**关键发现**: GroundingDINO 对 query 格式极度敏感。

---

### Round 1.5: GroundingDINO Query 格式测试

**动机**: 系统性测试不同 query 格式的检测效果，找到最优写法。

**测试结果**:

| Query | 检测数 | 备注 |
|-------|--------|------|
| `bicycle` | 0 | 完全检测不到 |
| `bike` | 0 | 同上 |
| `the bicycle` | 7 | 稳定检测 |
| `a yellow bicycle on the street` | 6 | 可用，但混入 street 检测 |
| `bicycle . bike` | 0 | `.` 分隔无效 |
| `the bicycle . the bike` | 5 | 但结果混乱，不可靠 |
| `suitcase` | 0 | - |
| `the suitcase` | 6 | 稳定检测 |

**结论**: 必须加 "the" 前缀，不用 `.` 分隔多个物体。这个发现后来成为技能文档中的核心知识。

---

### Round 2: v2 — 优化 query + GPU（代码驱动工具调用）

**动机**: 修复 query 格式问题，切换 GPU 加速，扩大到全部 39 题。

**方案**:
- GPU 推理，query 统一用 `"the {物体名}"` 格式
- box_threshold 降至 0.20（默认 0.35 太高，漏检多）
- **代码硬编码调用链**: 根据题目类型自动选择策略
  - 颜色题: detect_objects → find_color_dominant → 把工具结果注入 prompt → 模型回答
  - 位置题: detect_objects(A) → detect_objects(B) → compare_positions → 把工具结果注入 prompt → 模型回答
- 过滤面积 > 30% 图像的异常大框，取置信度最高的 bbox

**结果**: **16/39 = 41.0%**（baseline 3/39 = 7.7%，Helped=15, Hurt=2, Net=+13）

| 类别 | 题数 | Baseline | v2 |
|------|------|----------|-----|
| direct_attributes | 22 | 2/22 | 6/22 |
| relative_position | 17 | 1/17 | 10/17 |
| - 颜色题 | 16 | - | 6/16 |
| - 位置题 | 17 | - | 10/17 |

**关键发现**:
- 位置题提升最大（1/17 → 10/17），因为 compare_positions 的几何计算比模型的"直觉"可靠得多
- 颜色题也有明显提升，但受限于 find_color_dominant 的精度
- 仍然 Hurt 了 2 题（ID=58, 77），都是颜色题

---

### Round 3: v3 — 裁剪图像 + VLM 直接看（失败尝试）

**动机**: 与其让模型读工具的文字结果，不如裁剪检测到的区域，让 VLM 直接看局部图。

**结果**: **1/6**（比 v2 的 4/6 更差）

**失败原因**: 标注了检测框的图像反而干扰了 VLM 的判断。模型难以从裁剪/标注的小图中提取颜色/位置信息。

**结论**: 工具结果以文字形式注入 prompt 比图像裁剪更有效。

---

### Round 4: v4 — 复杂策略改进（失败尝试）

**动机**: v2 还有 23 题没做对，尝试更复杂的策略提高覆盖率。

**改进点**:
- 位置题: 多对 bbox 投票（取所有配对中最常见的结果）
- 颜色题: 对所有候选 bbox 都分析颜色，让模型综合判断
- 修复了 find_color_dominant 的 HSV mask bug（"red" 分类覆盖了几乎所有像素）

**结果**: **12/39 = 30.8%**（比 v2 的 16/39 = 41.0% 更差）

**失败原因**:
- 多对投票引入了噪声配对（低质量 bbox 的比较结果不可靠）
- 多候选颜色信息让模型更困惑
- Bug 修复（color_dominant）虽然正确，但改变了之前偶然正确的输出

**结论**: 简单策略 > 复杂策略。v2 的"检测 → 取最优 → 单次分析"是最优解。

---

### Round 5: v5 — 裸工具定义（无策略）— qwen-vl-max 时代

> 此轮使用 qwen-vl-max，供历史参考。

**动机**: 隔离"工具"和"策略"的贡献。只给模型工具定义（OpenAI function calling 格式），不给任何使用策略。

**方案**: 把 TOOLS_SCHEMA 传给模型的 `tools` 参数，`tool_choice="auto"`，让模型自己决定是否调用、怎么调用。

**结果**: **2/39 = 5.1%**（39 题全部 turns=0，模型一次工具都没调）

**关键发现**: qwen-vl-max 完全忽略了 function calling 定义，直接用自己的判断答题。给了工具但不教怎么用 = 没给工具。

---

### Round 6: v6 — 技能引导（未完成）— qwen-vl-max 时代

> 此轮使用 qwen-vl-max，供历史参考。

**动机**: 验证核心假设——"技能文档 + 工具定义"能否让模型正确使用工具。

**当前状态**: 运行中断。前 13 题的 calls 仍然全是 0，模型没有调用任何工具。存在 `count_objects.md` 缺失的文件错误。

---

### Round 7: 切换模型至 qwen3-vl-flash

**动机**: qwen3-vl-flash 比 qwen-vl-max 更强且更快，且具备 function calling 能力。重新跑三个条件：纯模型 baseline、模型+工具（无技能）、模型+工具+技能。

**模型切换**: 全部 `.py` 文件中 `qwen-vl-max` → `qwen3-vl-flash`，共 18 个文件。

---

### Round 8: qwen3-vl-flash — 纯模型 + 裸工具（step5 成功）

**动机**: 用新模型重跑 step5，同时获得 baseline 和裸工具两个条件的数据。

**结果（step5_react_raw.py）**:

| 条件 | 正确率 | vs 旧 Baseline |
|------|--------|----------------|
| Baseline（纯模型，无工具） | 15/39 = **38.5%** | qwen-vl-max 只有 7.7% |
| ReAct（裸工具，无策略） | 10/39 = 25.6% | -12.9% |
| Helped | 6 | - |
| Hurt | 11 | - |
| Net | **-5** | - |

| 类别 | 题数 | Baseline | ReAct |
|------|------|----------|-------|
| direct_attributes | 22 | 8/22 | 5/22 |
| relative_position | 17 | 7/17 | 5/17 |

**关键发现**:
1. **qwen3-vl-flash 本身极强**: 纯模型 baseline 38.5%，远超 qwen-vl-max 的 7.7%（5 倍提升）
2. **裸给工具有害**: 加了工具反而降了 12.9%（Helped=6, Hurt=11）。模型会调用工具但用不好，工具返回的错误信号误导了推理
3. **工具调用行为变了**: qwen-vl-max 完全不调工具（calls=0），qwen3-vl-flash 会主动调工具但策略不对

---

### Round 9: qwen3-vl-flash — 技能引导（step6 OOM 未完成）

**动机**: 用技能文档引导模型正确使用工具，验证"技能引导能否修复裸工具的负效果"。

**方案**:
- 技能文档注入 system prompt（tool_query_guide.md + 按题型匹配的技能）
- ReAct 循环（和 step5 一样的调用方式）
- 预期对比: step5 baseline(38.5%) vs step5 裸工具(25.6%) vs step6 技能引导(?)

**当前状态**: ❌ **OOM 无法运行**

**OOM 排查过程**:

1. **初始问题**: step6 使用 `call_with_tools()`（来自 `tools.tool_schema`）反复 OOM（exit code 137）
2. **对比实验**: step5 相同的 `load_from_disk` + `setup_tools` 成功跑完 39 题
3. **单题测试**: 单题可以跑通（RSS 峰值 4.7GB），但 39 题累积超出 7.7GB
4. **去掉 `call_with_tools`**: 改成和 step5 完全一样的 ReAct 循环，仍然 OOM
5. **step5 重跑验证**: 用当前环境重跑 step5，也 OOM 了！

**OOM 根因分析**:

```
内存分布（单题测试数据）:
  Python 启动         ~1.1GB
  load_from_disk      ~3.0GB（Arrow mmap，虚拟占位）
  setup_tools         ~0.7GB
  GroundingDINO 加载   ~0.7GB（CPU 加载权重）
  ──────────────────────────
  基础开销合计         ~5.5GB
  系统总内存           7.7GB
  剩余可用            ~2.2GB
  每题推理开销         ~0.2-0.5GB（base64 图片 + messages 累积）
  39 题累积峰值        不足 → OOM
```

- `load_from_disk` 的 Arrow 数据集虽然是 mmap，但 RSS 计入后占 3GB
- GroundingDINO 模型用 `gd_load()` 加载到 CPU（~700MB），推理时 `.to(device)` 临时搬运到 GPU
- step5 第一次成功时可能 swap 还有空间，后续多次 OOM 尝试填满了 swap
- **清 swap 后无 swap 可用（swapoff → swapon 只重置了原有的 2GB swap）**，导致连 step5 也跑不了了

**解决方案**: 已增加 4GB swap，同时将 GroundingDINO 从 CUDA 切换到 CPU 推理，解决 OOM。

---

### Round 10: qwen3-vl-flash — 技能引导成功（step6 旧 find_color_dominant）

**动机**: 解决 OOM 后，用 `device="cpu"` 跑 GroundingDINO，首次完成技能引导实验。

**方案**:
- 增加 4GB swap（系统总计 7.7GB RAM + 6GB swap）
- GroundingDINO 用 CPU 推理（避免 CUDA 上下文占 1-2GB 系统 RAM）
- 数据集只加载 39 条需要的记录，加载完释放 Arrow 数据集
- 技能文档注入 system prompt，ReAct 循环让模型自主调工具

**结果**: **14/39 = 35.9%**（baseline 15/39 = 38.5%）

| 类别 | 题数 | Baseline | v6 旧 skill |
|------|------|----------|-------------|
| direct_attributes | 22 | 8/22 | 2/22 |
| relative_position | 17 | 7/17 | 12/17 |

| 状态 | 数量 |
|------|------|
| Helped | 9 |
| Hurt | 10 |
| Net | -1 |

**关键发现**:
1. **技能引导 >> 裸工具**：35.9% vs 25.6%（+10.3%），技能确实有效
2. **位置题大幅提升**：7/17 → 12/17，compare_positions 的几何计算可靠
3. **属性题崩了**：8/22 → 2/22，find_color_dominant 的像素级 HSV 分析对颜色题系统性误导

---

### Round 11: VLM 裁剪判断颜色（find_color_dominant 改造）

**动机**: Round 10 的核心瓶颈是 find_color_dominant 工具——对颜色题 Hurt 了 6 题，全是检测区域太小/错位导致像素级颜色分析不准。

**方案**:
- 改造 `FindColorDominantTool`：裁剪区域 → 发 qwen3-vl-flash 问颜色 → 返回 VLM 判断 + 像素统计参考
- 旧方案：HSV 分桶取最多像素的颜色名，对 27×27px 小区域极度不准
- 新方案：VLM 看裁剪图判断颜色，即使区域小也能给出更合理的判断
- 测试验证：在 8 道颜色题上，VLM 方案修复了 7/8 个 HURT case

**关键代码改动**:
- `tools/impl/color.py` — `FindColorDominantTool.execute()` 改为 VLM 裁剪判断
- `tools/__init__.py` — `setup_tools()` 传入 `vlm_model="qwen3-vl-flash"`
- `exp1_tool_validate/step6_skill_guided.py` — 数据集只加载 39 条 + GroundingDINO 改 CPU

**结果**: **16/39 = 41.0%** 🎉

| 条件 | 正确率 | Helped | Hurt | Net |
|------|--------|--------|------|-----|
| Baseline（纯模型） | 15/39 = 38.5% | - | - | - |
| Step5 裸工具 | 10/39 = 25.6% | 6 | 11 | -5 |
| Step6 旧 find_color_dominant | 14/39 = 35.9% | 9 | 10 | -1 |
| **Step6 VLM find_color** | **16/39 = 41.0%** | **10** | **9** | **+1** |

| 类别 | 题数 | Baseline | 旧 skill | **VLM skill** |
|------|------|----------|----------|---------------|
| direct_attributes | 22 | 8/22 | 2/22 | **6/22** |
| relative_position | 17 | 7/17 | 12/17 | **10/17** |

**工具调用统计**: 108 calls（detect_objects: 64, find_color_dominant: 21, compare_positions: 16, crop: 6, count_objects: 1）

**关键发现**:
1. **首次超过 baseline！** 41.0% > 38.5%，Net = +1
2. **VLM 颜色方案有效**：direct_attributes 从 2/22 恢复到 6/22
3. **位置题轻微波动**：12/17 → 10/17，可能是 VLM API 延迟导致模型行为微变
4. **整体趋势明确**：Net 从 -5（裸工具）→ -1（旧技能）→ +1（VLM 颜色）

### Round 12: 裁剪图/标注图反馈测试（失败）

**动机**: Round 11 中工具产生了裁剪图但没有发给模型看，想验证"让模型看到工具处理的区域"是否有帮助。

**方案**: 两种可视化方式：
- A. 裁剪图：检测到的物体裁剪图直接发送给模型
- B. 标注图：在原图上画检测框（不同颜色），让模型看到"框住了哪里"

测试 9 题（HELPED×2, HURT×3, BOTH_OK×1, BOTH_WRONG×3）。

**结果**: 两种方案都**比不加图更差**。

| ID | 类型 | 旧结果 | +裁剪图/标注图 | 变化 |
|----|------|--------|---------------|------|
| 34 | HELPED color | O | X | BROKE! |
| 132 | HELPED position | O | O | 不变 |
| 57 | HURT color | X | X | 不变 |
| 82 | HURT color | X | X | 不变 |
| 110 | HURT color | X | X | 不变 |

**失败原因**:
- 检测框本身就是错的（偏移到物体边缘/背景），发给模型裁剪图 = 发了错误信息
- 标注图上的框框住的不是目标物体，反而误导模型注意力
- 多个裁剪图（如 bicycle 检测到 8 个框）让模型无法对应到原图位置

---

### Round 13: 小区域自动扩展测试（效果有限）

**动机**: Round 11 中 HURT 的颜色题大多因为检测区域太小（<50px），像素/裁剪颜色都不准。尝试自动扩展检测区域 2x/3x。

**方案**: 对 8 道检测区域过小的题，以区域中心为中心扩展 2x/3x，用 VLM 看扩展后的裁剪图判断颜色。

**结果**: 2x 和 3x 均只修复 **2/8**。

| ID | 原始区域 | 2x | 3x | GT | 旧状态 |
|----|---------|-----|-----|-----|-------|
| 44 | 12×24 | X | X | D | BOTH_WRONG |
| 45 | 19×24 | X | X | D | BOTH_WRONG |
| 57 | 25×62 | O | O | C | HURT → FIXED |
| 78 | 18×30 | X | X | C | BOTH_WRONG |
| 82 | 27×27 | X | X | D | HURT |
| 110 | 20×15 | X | X | D | HURT |
| 99 | 38×42 | X | X | D | BOTH_WRONG |
| 31 | 52×48 | O | O | C | BOTH_WRONG → FIXED |

**失败原因**: 扩展只是以中心放大，如果检测框本身就在错误位置（偏移到物体边缘/背景），扩展后看到的还是背景。

---

### Round 14: 根本瓶颈分析 — 检测质量是上限

**动机**: Round 12/13 的多次改进尝试都无效，需要重新审视根本瓶颈。

**分析**: VStarBench 的所有题目类型都需要先定位目标物体：

| 题目类型 | 数量 | 定位精度要求 | 工具效果 |
|---------|------|------------|---------|
| position | 17/39 | 中等（大致位置即可比较） | 提升明显 |
| color | ~16/39 | 高（需定位到物体表面） | 系统性伤害 |
| material/pose | ~6/39 | 高 | 受限 |
| count | 1/39 | 中等 | 样本太少 |

**结论**: VStarBench 本质上是一个**视觉定位 + 属性判断**的综合测试，其中**定位是瓶颈环节**。GroundingDINO 对小物体/复杂场景的检测不够精确，直接限制了所有下游工具的效果。所有可视化改进（裁剪图、标注图、区域扩展）都无法突破这个上限。

Step6 VLM skill 的 39 题详细分布：

| 状态 | 数量 | 颜色 | 位置 | 材质 | 姿态 | 计数 |
|------|------|------|------|------|------|------|
| HELPED | 10 | 4 | 4 | 0 | 0 | 0 |  2 |
| HURT | 9 | 5 | 3 | 1 | 0 | 0 |
| BOTH_OK | 6 | — | — | — | — | — |
| BOTH_WRONG | 14 | 8 | 4 | 0 | 1 | 1 |

---

### Round 15: 选择性技能注入 — "别调工具"技能（失败）

**动机**: Round 14 确认属性题受限于检测精度，尝试用技能文档告诉模型"属性题别调工具"。

**方案**: 为属性题写 `no_tool_trust_self.md` 技能，明确告知"禁止调用任何工具"。位置题继续用正常技能。

**结果**: **16/39 = 41.0%**（和 Round 11 一样，Net = +1）

| 类别 | Baseline | 选择性技能 |
|------|----------|-----------|
| direct_attributes | 8/22 | 4/22（更差了！） |
| relative_position | 7/17 | 12/17 |

**失败原因**: 属性题虽然注入了"别调工具"技能，**模型完全无视**，属性题还是调了 64 次工具。原因是 system prompt 里写着"请先用工具获取需要的信息"，和技能矛盾，模型优先听了 system prompt。

**关键发现**: 通过 `test_model_thinking.py` 捕获了模型的思考过程——每道属性题都是读完"禁止调用任何工具"后立刻调了 `detect_objects`。文本层面的禁令无法覆盖 system prompt 的指令。

---

### Round 16: 技能驱动指令 — system prompt 与技能职责分离 ★

**动机**: Round 15 失败后，发现根因是 system prompt 和技能指令矛盾。重新设计：system prompt 只定义角色，技能文档全权决定行为。

**方案**:
- **system prompt**: 只说 "You are a visual reasoning assistant."，不再说"请先用工具"
- **位置/计数技能**: 技能文档内含 "请先使用工具获取需要的信息"
- **属性技能**: 技能文档内含 "禁止调用任何工具，直接用你的视觉判断"
- 技能成为**唯一的策略来源**，system prompt 保持中立

**结果**: **17/39 = 43.6%** — 历史最好！

| 条件 | 正确率 | Helped | Hurt | Net |
|------|--------|--------|------|-----|
| Baseline（纯模型） | 15/39 = 38.5% | - | - | - |
| Step5 裸工具 | 10/39 = 25.6% | 6 | 11 | -5 |
| Step6 VLM find_color | 16/39 = 41.0% | 10 | 9 | +1 |
| **Step6 技能驱动** | **17/39 = 43.6%** | **10** | **8** | **+2** |

| 类别 | 题数 | Baseline | VLM skill (R11) | 选择性技能 (R15) | **技能驱动 (R16)** |
|------|------|----------|-----------------|-----------------|-------------------|
| direct_attributes | 22 | 8/22 | 6/22 | 4/22 | **6/22** |
| relative_position | 17 | 7/17 | 10/17 | 12/17 | **11/17** |

**工具调用统计**: 82 calls（detect_objects: 52, compare_positions: 20, crop: 5, find_color_dominant: 4, count_objects: 1）

**关键发现**:
1. **Net = +2，首次突破**：整体 43.6%，比 baseline 高 5.1%
2. **属性题 calls 从 64 降到 29**：技能驱动后模型对属性题的工具调用减少了一半
3. **find_color_dominant 只调了 4 次**（之前 21 次），属性题确实少调了颜色工具
4. **位置题 11/17（64.7%）**：虽然比 R15 的 12/17 略低，但仍大幅高于 baseline 的 7/17
5. **内存稳定在 ~3.1 GB**：无泄漏，无 OOM 风险

**核心洞察**: system prompt 不应包含任何策略指令（如"请先用工具"），所有策略指令应来自技能文档。当 system prompt 与技能矛盾时，模型优先听 system prompt。将策略完全交给技能，system prompt 保持中立，模型才能正确遵循技能。

---

### Round 17: 纯文字技能实验 v1 — 详细推理策略（失败）

**动机**: 隔离技能知识本身的价值。如果只给推理策略而不给工具，能否提升正确率？

**方案**: 为每种题型写纯文字推理策略技能（无工具相关内容），不传 `tools` 参数，单轮 API 调用。

**技能内容**: 详细的推理指导——位置题提醒"以图像坐标系判断左右"，颜色题提醒"小心背景干扰、先定位物体"，材质题提醒"观察表面纹理"。

**结果**: **12/39 = 30.8%**（Net = -3）

| 类别 | Baseline | 纯文字技能 v1 |
|------|----------|-------------|
| direct_attributes | 8/22 | **2/22**（灾难性恶化） |
| relative_position | 7/17 | 10/17（有效） |

**失败原因**: 属性技能写的"小心背景干扰""先定位物体"让模型过度分析、自我怀疑，把本来能答对的题改错了。位置技能纠正了系统性的左右混淆 bug，所以有效。

---

### Round 18: 纯文字技能实验 v2 — 排除法策略（改进但仍差）

**动机**: v1 的详细策略导致模型过度思考，尝试更简洁的"排除法"策略。

**技能内容**: 颜色/材质技能改为"先排除不可能的选项，对比剩余选项"，更短的策略指导。

**结果**: **14/39 = 35.9%**（Net = -1）

| 类别 | Baseline | v1 详细 | v2 排除法 |
|------|----------|---------|----------|
| direct_attributes | 8/22 | 2/22 | **4/22** |
| relative_position | 7/17 | 10/17 | 10/17 |

比 v1 好（12→14），属性题从 2/22 恢复到 4/22，但仍不如 baseline。

**发现**: 发现所有 HURT 的属性题模型都选了 A——排除法策略导致模型从 A 开始看并倾向选 A。

---

### Round 19: 纯文字技能实验 v3 — 物理特征知识（无改善）

**动机**: 既然策略指导没用，换成具体的物理特征知识（颜色易混淆对、材质判断特征表）。

**技能内容**: 列出颜色易混淆对（红色vs橙色、深蓝vs黑色等）和材质判断特征（金属反光、木头纹理、塑料均匀等）。

**结果**: **13/39 = 33.3%**（Net = -2）

| 版本 | 总分 | 属性题 | 位置题 |
|------|------|--------|--------|
| Baseline | 15/39 | 8/22 | 7/17 |
| v1 详细策略 | 12/39 | 2/22 | 10/17 |
| v2 排除法 | 14/39 | 4/22 | 10/17 |
| v3 物理特征 | 13/39 | 4/22 | 9/17 |

**结论**: 纯文字技能三次尝试全部不如 baseline。属性题的错误是**视觉感知层面**的，文字指令无法弥补。位置技能能生效是因为纠正了**推理层面**的错误（左右坐标系混淆），属性题没有类似的推理 bug 可以通过文字修正。

---

### Round 20: Baseline 稳定性验证

**动机**: 确认 baseline 15/39 不是偶然。

**结果**: 重跑 baseline 依然 **15/39 = 38.5%**，`temperature=0.0` 下结果稳定。

## 核心结论

### 结论 1: 工具+技能仅有边际效果

在 VStarBench 上，最优的技能驱动方案（17/39 = 43.6%）比 baseline（15/39 = 38.5%）只多对了 2 题（Net = +2）。位置题受益于几何计算（+4），但属性题受限于检测精度（-2）。

### 结论 2: 纯工具和纯文字技能都无效

| 方案 | 正确率 | vs Baseline |
|------|--------|------------|
| Baseline | 15/39 = 38.5% | — |
| 纯工具（无技能） | 10/39 = 25.6% | -12.9% |
| 纯文字技能 v1（详细策略） | 12/39 = 30.8% | -7.7% |
| 纯文字技能 v2（排除法） | 14/39 = 35.9% | -2.6% |
| 纯文字技能 v3（物理特征） | 13/39 = 33.3% | -5.1% |
| **工具+技能（最优）** | **17/39 = 43.6%** | **+5.1%** |

纯工具和纯文字技能三次尝试全部不如 baseline。

### 结论 3: 文字技能只能纠正推理错误，不能改善视觉感知

位置技能有效是因为纠正了**推理层面**的系统性错误（左右坐标系混淆）。属性题的错误在**视觉感知层面**，不管怎么写文字指令都无法弥补——详细策略、排除法、物理特征知识，三种写法全部让属性题变差。

### 结论 4: system prompt 必须与技能保持一致

system prompt 不应包含策略指令。当 system prompt 与技能矛盾时，模型优先听 system prompt，技能被无视。策略应完全来自技能文档。

### 结论 5: 检测质量是工具增强推理的上限

VStarBench 本质上是视觉定位 benchmark，定位不准则一切下游推理都不可靠。

### 结论 6: VStarBench 不是验证"技能+工具"框架的最佳 benchmark

VStarBench 太吃视觉定位能力，导致工具和文字技能都难以发挥价值。应换定位需求更弱的 benchmark 来验证框架的真正潜力。

### 各条件完整对比

| 条件 | 正确率 | Helped | Hurt | Net | 工具调用 |
|------|--------|--------|------|-----|---------|
| Baseline | 15/39 = 38.5% | - | - | - | 0 |
| 裸工具 | 10/39 = 25.6% | 6 | 11 | -5 | ~108 |
| 旧 Skill（像素颜色） | 14/39 = 35.9% | 9 | 10 | -1 | 108 |
| VLM Skill | 16/39 = 41.0% | 10 | 9 | +1 | 108 |
| 选择性技能 | 16/39 = 41.0% | 10 | 9 | +1 | 116 |
| **技能驱动（工具最优）** | **17/39 = 43.6%** | **10** | **8** | **+2** | **82** |
| 纯文字技能 v1 | 12/39 = 30.8% | 4 | 7 | -3 | 0 |
| 纯文字技能 v2 | 14/39 = 35.9% | 5 | 6 | -1 | 0 |
| 纯文字技能 v3 | 13/39 = 33.3% | 4 | 6 | -2 | 0 |

## 文件索引

```
exp1_tool_validate/
├── README.md                    # 本文档
├── exp1_results.html            # 可视化结果总览
├── test_detect_query.py         # GroundingDINO query 格式测试
├── test_single.py               # 单题内存调试脚本
├── test_mem_compare.py          # step5 vs step6 内存对比脚本
├── test_vlm_color.py            # VLM 裁剪颜色方案测试（Round 11 验证）
├── test_crop_image.py           # 裁剪图/标注图反馈测试（Round 12）
├── test_expand_region.py        # 小区域自动扩展测试（Round 13）
├── test_model_thinking.py       # 模型思考过程捕获（Round 15 调试）
├── test_why_ignore_skill.py     # 技能无视原因探测（Round 16 调试）
├── test_why_call_tool.py        # 无工具回答对比测试
├── test_baseline_verify.py      # Baseline 稳定性验证（Round 20）
├── step1_manual_tool_test.py    # v1/v2: 手动工具调用（6 题）
├── step2_crop_vlm_test.py       # v3: 裁剪图像方案（已弃用）
├── step3_full_39.py             # v2: 全 39 题，代码驱动
├── step4_full_39_v4.py          # v4: 复杂策略改进（已弃用）
├── step5_react_raw.py           # v5: 裸工具定义
├── step6_skill_guided.py        # v6: 技能引导+工具（工具最优方案）
├── step7_text_skill.py          # v7: 纯文字技能（无工具）
├── skills/                      # 工具相关技能文档
│   ├── tool_query_guide.md      # 通用工具使用知识
│   ├── position_left_right.md   # 位置判断技能（含"请先用工具"指令）
│   ├── color_detection.md       # 颜色检测技能（旧版）
│   ├── no_tool_trust_self.md    # 属性题"禁止调工具"技能
│   ├── general_detection.md     # 通用属性识别技能
│   ├── count_objects.md         # 物体计数技能（含"请先用工具"指令）
│   └── detect_query_tips.md     # 物体计数技能（旧版）
├── skills/text_only/            # 纯文字技能文档（无工具版）
│   ├── position_left_right.md   # 位置推理策略
│   ├── color_detection.md       # 颜色判断策略
│   ├── general_detection.md     # 材质/姿态判断策略
│   └── count_objects.md         # 物体计数策略
├── results/                     # 实验结果 JSON
│   ├── manual_tool_comparison.json      # v1 结果
│   ├── manual_tool_comparison_v2.json   # v2 结果（6 题）
│   ├── manual_tool_comparison_v3.json   # v3 结果
│   ├── full_39_v2.json                  # v2 全 39 题结果（qwen-vl-max）
│   ├── full_39_v4.json                  # v4 全 39 题结果
│   ├── full_39_v5_react.json            # v5 全 39 题结果（qwen3-vl-flash）
│   ├── full_39_v6_skill.json            # v6 全 39 题结果（技能驱动）
│   └── full_39_v7_text_skill.json       # v7 全 39 题结果（纯文字技能）
└── assets/log/                  # 运行日志
    ├── test_detect.log
    ├── step1.log / step1_v2.log
    ├── step2_v3.log
    ├── step3_full39.log
    ├── step4_v4.log
    ├── step5_react.log                    # qwen-vl-max 旧结果
    ├── step5_react_flash.log              # qwen3-vl-flash 结果
    ├── step5_verify.log                   # 重跑验证（OOM）
    ├── step6_skill_flash.log              # qwen3-vl-flash 多次尝试（均 OOM）
    ├── step6_cpu_run.log                  # step6 旧 find_color CPU 跑成功
    ├── step6_v2_vlm_color.log             # step6 VLM 颜色方案跑成功
    ├── step6_selective_skill.log          # 选择性技能注入（R15）
    ├── step6_skill_driven.log             # 技能驱动最优方案（R16）
    ├── step7_text_skill.log               # 纯文字技能 v1
    ├── step7_text_skill_v2.log            # 纯文字技能 v2/v3
    ├── test_vlm_color.log                 # VLM 裁剪颜色测试
    ├── test_crop_image.log                # 裁剪图/标注图反馈测试
    ├── test_expand_region.log             # 小区域扩展测试
    ├── test_model_thinking.log            # 模型思考过程捕获
    └── test_single.log                    # 单题内存调试
```

## 下一步

1. **换 benchmark**: VStarBench 太吃视觉定位能力，不适合验证"技能+工具"框架。应换不需要精确定位的视觉推理 benchmark（如 MathVista、RealWorldQA、MMMU 等）
2. **换更强的检测器**: 如需继续在定位类任务上测试，考虑 GroundingDINO 2、Florence-2 等（需 GPU 资源）
3. **技能自动生成**: 验证自动生成的技能能否达到手写的效果
