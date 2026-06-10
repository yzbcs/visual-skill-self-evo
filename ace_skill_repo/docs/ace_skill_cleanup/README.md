# Ace-Skill 运行环境清理与基准测试

## 修复内容

### 1. 运行目录污染问题修复

**问题**: `code_interpreter` 的 `work_dir: ""` 导致 UUID runtime 目录出现在 repo 根目录。

**修复**:
- 修改 `eval/configs/tool_configs.yaml`:
  ```yaml
  code_interpreter:
    work_dir: "/tmp/ace_skill_code_interpreter"
    output_timeout: 30

  zoom:
    work_dir: "/tmp/ace_skill_zoom"
    output_timeout: 30
  ```

- 修改 `eval/tools/code_interpreter.py` 的 `__init__`:
  ```python
  if config and config.get('work_dir'):  # 原来是 'work_dir' in config
  ```

- 修改 `eval/tools/zoom.py` 的 `__init__`:
  ```python
  if config and config.get('work_dir'):  # 原来是 'work_dir' in config
  ```

**效果**: repo 根目录不再生成 UUID runtime 目录，文件写入 `/tmp/ace_skill_code_interpreter/<uuid>/`

### 2. 运行参数环境变量化

修改 `run_ace_skill.sh`，以下参数现在可以用环境变量覆盖:

```bash
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-65536}"
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-16384}"
MAX_TURNS="${MAX_TURNS:-10}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-8}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-32}"
TRAIN_ROLLOUTS_PER_SAMPLE="${TRAIN_ROLLOUTS_PER_SAMPLE:-4}"
INFER_ROLLOUTS_PER_SAMPLE="${INFER_ROLLOUTS_PER_SAMPLE:-4}"
```

---

## 测试结果

### 测试配置

| 配置 | qwen-vl-plus-latest | qwen3.5-35b-a3b |
|------|---------------------|------------------|
| 样本数 | 5 | 20 |
| Rollouts/sample | 4 | 4 |
| MAX_COMPLETION_TOKENS | 8192 | 16384 |
| 总Rollouts | 20 | 80 |

### 最终对比表

```
model                 | completed | pass@1 | pass@4 | avg@1 | avg@4 | avg_turns | tool_timeouts | api_errors | notes
qwen-vl-plus-latest  | 20        | 0.00   | 0.00   | 0.00  | 0.00  | 1.95      | 0           | 0         | VL模型,非推理模型,不适配TIR-Bench
qwen3.5-35b-a3b      | 80        | 0.25   | 0.50   | 0.25  | 0.29  | 7.15      | 47          | 35        | 推理模型,工具使用能力有限
```

### qwen3.5-35b-a3b 按题型分析 (20样本)

| 题型 | 样本数 | Rollouts正确率 | 样本正确率 | 备注 |
|------|--------|---------------|-----------|------|
| maze | 4 | 11/16 (69%) | 4/4 (100%) | 最佳题型,迷宫路径推理能力强 |
| math | 1 | 3/4 (75%) | 1/1 (100%) | 小样本,表现好 |
| contrast | 1 | 2/4 (50%) | 1/1 (100%) | 小样本 |
| refcoco | 2 | 3/8 (38%) | 1/2 (50%) | 指代理解一般 |
| color | 2 | 2/8 (25%) | 1/2 (50%) | 颜色比例估计困难 |
| visual_search | 2 | 1/8 (12%) | 1/2 (50%) | 空间搜索能力弱 |
| jigsaw | 6 | 1/24 (4%) | 1/6 (17%) | 拼图最差,边缘匹配算法不够鲁棒 |
| instrument | 1 | 0/4 (0%) | 0/1 (0%) | 小样本,仪表读数困难 |
| spot_difference | 1 | 0/4 (0%) | 0/1 (0%) | 小样本,找不同困难 |

### 失败模式分析

1. **API错误 (35次)**: 模型输出被截断或API返回空内容,影响答案完整性
2. **工具超时 (47次)**: 代码执行时间超过30秒output_timeout,主要发生在复杂图像处理(jigsaw, instrument)
3. **模型答错**: 即使有工具辅助,jigsaw/visual_search/instrument题型正确率仍很低

---

## 结论与建议

### 哪个模型继续扩大测试

**推荐继续测试 qwen3.5-35b-a3b**:
- qwen-vl-plus-latest 是VL模型,不适合TIR-Bench的推理任务
- qwen3.5-35b-a3b 有一定基础能力,pass@4达到50%

### 哪些题型最值得优化

1. **优先优化 jigsaw** (6样本,4%准确率): 拼图问题算法需要更鲁棒的边缘匹配策略
2. **其次优化 visual_search** (2样本,12%准确率): 空间搜索任务需要更好的视觉定位能力
3. **instrument** (1样本,0%准确率): 仪表读数需要提升OCR和几何推理能力

### 待解决问题

1. API错误率高(35/80=44% rollout受影响) - 需要检查API稳定性或增加重试机制
2. 工具超时频繁(47次) - 复杂代码执行需要更长的output_timeout或优化算法效率
