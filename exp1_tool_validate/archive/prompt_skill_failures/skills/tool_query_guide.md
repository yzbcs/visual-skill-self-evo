# 工具使用通用知识

以下规则适用于所有工具调用场景。

## detect_objects 的 query 写法

### 必须遵守
- **加 "the" 前缀**：写 "the bicycle" 而非 "bicycle"，写 "the dog" 而非 "dog"
  - 原因：GroundingDINO 对单个单词匹配效果差，加冠词后检测率显著提升
  - 已验证："bicycle" → 0个检测结果，"the bicycle" → 7个

### 不要做
- **不要用 "." 分隔多个物体在一次调用中**：如 "dog . bicycle" 效果差
  - 应分开两次调用：第一次 "the dog"，第二次 "the bicycle"
- **不要写太复杂的描述**：保持简洁，如 "the person in blue" 而非更长的句子

## 阈值设置
- box_threshold 建议用 0.20（默认 0.35 太高，会漏掉很多物体）
- text_threshold 建议用 0.15

## 检测结果解读
- 置信度低于 0.25 的检测结果可靠性较低
- 面积超过图像 30% 的框很可能是误检
- 多个检测结果互相重叠时，通常只需关注置信度最高的一个
