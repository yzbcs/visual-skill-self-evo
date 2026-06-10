# Benchmark 错题筛选

## 评测结果汇总

| Benchmark | 准确率 | 错题数 | 总题数 | 状态 |
|-----------|--------|--------|--------|------|
| V\*Bench | 79.6% | 39 | 191 | ✅ 已完成 |
| MathVista | 78.7% | 213 | 1000 | ✅ 已完成 |
| MathVision-Mini | 38.5% | 127 | 304 | ✅ 已完成 |

## 目标

使用 **qwen-vl-max** 跑以下 benchmark，收集模型做错的题目，输出结构化错题集用于后续分析和技能生成。

## 使用的 Benchmark

| Benchmark | 描述 | 数据量 | 来源 | 状态 |
|-----------|------|--------|------|------|
| MathVista | 数学视觉推理基准 | ~1k | https://mathvista.github.io/ | 待下载 |
| V\*Bench | 视觉中心任务评测 | 191 | https://github.com/VAST-AI-Research/V-Bench | ✅ 已下载+已跑完 |
| MathVision-Mini | 数学视觉基准（精简版） | 304 | https://mathvision-bench.github.io/ | ✅ 已下载+已跑完 |
| HR-Bench 4K | 高分辨率图像理解基准 | ~4k | 待下载 | 待下载 |
| HR-Bench 8K | 高分辨率图像理解基准（8K） | ~8k | 待下载 | 待下载 |
| RealWorldQA | 真实世界视觉问答 | 765 | https://huggingface.co/datasets/lmms-lab/RealWorldQA | ✅ 已下载+已跑完 |
| HR-Bench 4K | 高分辨率图像理解基准（4K） | 待下载 | https://huggingface.co/datasets/DreamMr/HR-Bench | 待下载 |

## 数据下载说明

WSL2 无法直接访问 huggingface.co（网络隔离），需在 **Windows CMD** 下载后再拷贝到 WSL：

```
python -c "from datasets import load_dataset; ds = load_dataset('<dataset_name>'); ds.save_to_disk(r'E:\<folder_name>')"
```

下载完成后，在 WSL 里拷贝：
```bash
cp -r /mnt/e/<folder_name> /home/sun/skillthinker/data/benchmarks/<folder_name>
```

Windows 删除（CMD）：
```
rmdir /s /q E:\<folder_name>
```

## 模型

- **qwen-vl-max**：阿里千问视觉语言模型，通过 DashScope API 调用
- API Key：`DASHSCOPE_API_KEY` 环境变量
- WSL2 网络：WSL2 无法直连外网，但 curl 可通过 Windows 自动路由；Python 库需在 Windows 下载数据

## 数据流

```
下载 benchmark 数据集
        ↓
用 qwen-vl-max 推理每个题目
        ↓
对比预测答案与标准答案
        ↓
收集做错的题目 → JSONL 输出
        ↓
错题集用于 SkillThinker 分析和技能生成
```

## 输出格式

每条错题记录为 JSONL 一行：

```json
{
  "benchmark": "MathVista",
  "pid": "1",
  "question": "...",
  "image_path": "...",
  "answer": "...",
  "prediction": "...",
  "correct": false,
  "response": "...",
  "model": "qwen-vl-max",
  "timestamp": "2026-04-20T..."
}
```

## 输出路径

- 错题集：`/home/sun/skillthinker/data/wrong_answers/`
- 按 benchmark 分子目录存储：`wrong_answers/mathvista.jsonl`、`wrong_answers/vstarbench.jsonl` 等

## V\*Bench 数据格式

已下载到 `/home/sun/skillthinker/data/benchmarks/vstar-bench/`，共 191 条，HuggingFace `datasets` 格式。

| 字段 | 说明 |
|------|------|
| `image` | PIL 图片对象（需转 base64） |
| `text` | 问题文本，含选项如 `(A) rubber\n(B) cotton...`，末尾附官方指令 `Answer with the option's letter...` |
| `category` | `direct_attributes`（115条）或 `relative_position`（76条） |
| `question_id` | 问题 ID（字符串，如 `0`, `115`） |
| `label` | 标准答案字母，如 `A` |

加载方式：
```python
from datasets import load_from_disk
ds = load_from_disk('/home/sun/skillthinker/data/benchmarks/vstar-bench')
```

**官方评测方式**：模型直接输出选项字母，与 `label` 比对计算准确率。

### V\*Bench 评测结果

| 指标 | 值 |
|------|-----|
| 准确率 | 79.6%（152/191） |
| 错题数 | 39 |
| 模型 | qwen-vl-max |
| 日期 | 2026-04-20 |

**错题分布**：`direct_attributes` 22道，`relative_position` 17道。

**输出文件**：
- `data/wrong_answers/vstarbench.jsonl` — 错题完整记录
- `data/wrong_answers/vstarbench_wrong_ids.txt` — 错题编号列表

## 推理脚本

`run_vstar_bench.py` — 用 qwen-vl-max 跑 V\*Bench，输出错题编号。

核心逻辑：
1. 加载本地 dataset（PIL Image → base64）
2. 每条数据构造消息：system_prompt + base64图片 + question
3. 调用 qwen-vl-max，取回复中第一个选项字母与 `label` 比对
4. 错题写入 JSONL，同时输出错题编号列表

输出路径：
- 错题 JSONL：`/home/sun/skillthinker/data/wrong_answers/vstarbench.jsonl`
- 错题编号列表：`/home/sun/skillthinker/data/wrong_answers/vstarbench_wrong_ids.txt`（每行一个 `question_id`）

## MathVision-Mini 数据格式

已下载到 `/home/sun/skillthinker/data/benchmarks/mathvision-mini/`，共 304 条。

| 字段 | 说明 |
|------|------|
| `id` | 问题 ID |
| `question` | 问题文本，含 `<image1>` 占位符 |
| `options` | 选项列表（可空，有则为选择题 A-E） |
| `decoded_image` | PIL 图片对象 |
| `answer` | 标准答案（字母或数字） |
| `subject` | 学科，如 `counting`, `logic`, `topology` |
| `level` | 难度 1-5 |

两种题型：选择题（options 非空）和数值题（options 为空）。

### MathVision-Mini 评测结果

| 指标 | 值 |
|------|-----|
| 准确率 | 38.5%（117/304） |
| 错题数 | 127 |
| 模型 | qwen-vl-max |
| 日期 | 2026-04-21 |

**注意**：结果混合了 k=3 majority vote 和 k=1 两个版本的数据。如需纯 k=1 结果，清空 `mathvision_mini.jsonl` 重跑。

**学科覆盖**：16个学科，每科19题，各学科准确率差异不大（10.5%-42.1%）。

**输出文件**：
- `data/wrong_answers/mathvision_mini.jsonl` — 错题完整记录（含 responses）
- `data/wrong_answers/mathvision_mini_wrong_ids.txt` — 错题编号列表

## RealWorldQA 评测结果

| 指标 | 值 |
|------|-----|
| 准确率 | 74.8%（572/765） |
| 错题数 | 193 |
| 选择题错 | 93 |
| 自由问答错 | 100 |
| 模型 | qwen-vl-max |
| 日期 | 2026-04-21 |

**输出文件**：
- `data/wrong_answers/realworldqa.jsonl` — 错题完整记录（含 responses）
- `data/wrong_answers/realworldqa_wrong_ids.txt` — 错题编号列表

## 待办

- [ ] 下载 MathVista 数据集和图片
- [x] 下载 V\*Bench 数据集和图片
- [x] 下载 MathVision-Mini 数据集和图片
- [x] 下载 RealWorldQA 数据集和图片
- [ ] 下载 HR-Bench 4K 数据集（DreamMr/HR-Bench，只有完整版 9.8GB）
- [ ] 写 run_vstar_bench.py 推理脚本
- [x] 跑 V\*Bench 推理，收集错题编号
- [x] 写 run_mathvision_mini.py 推理脚本
- [x] 跑 MathVision-Mini 推理，收集错题编号
- [x] 写 run_realworldqa.py 推理脚本
- [x] 跑 RealWorldQA 推理，收集错题编号
- [ ] 跑其他 benchmark 推理，收集错题编号
