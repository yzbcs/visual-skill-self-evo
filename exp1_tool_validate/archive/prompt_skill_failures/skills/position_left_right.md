# 技能：左右位置判断

## 适用场景
题目形式为"Is X on the left or right side of Y?"，需要判断两个物体的空间位置关系。

## 重要提醒
模型自身对左右判断不可靠（实验中系统性搞反），必须依赖工具的几何计算结果。

请先使用工具获取需要的信息，然后给出最终答案。

## 工具使用策略

### 第一步：分别检测两个物体
使用 detect_objects 工具，分两次调用分别查找物体A和物体B。

参数设置：
- box_threshold: 0.20（低于默认值0.35，因为VStarBench中物体可能较小）
- text_threshold: 0.15

query 写法规则：
- 必须加 "the" 前缀。例如查找 "bicycle" 应写 "the bicycle"，查找 "person in blue" 应写 "the person in blue"
- 不加 "the" 可能导致检测不到任何物体（已验证）
- 不要用 "." 分隔多个物体在一次调用中，应分开调用

### 第二步：比较位置
使用 compare_positions 工具，传入两个物体的 bbox。

参数：
- object_a: {"bbox": [物体A的bbox], "name": "物体A名称"}
- object_b: {"bbox": [物体B的bbox], "name": "物体B名称"}
- dimension: "horizontal"

## 检测结果选择
当检测到多个候选框时：
- 过滤掉面积超过图像30%的异常大框（通常是误检）
- 在剩余框中选置信度最高的
- 如果两个物体的 bbox 重叠度很高（IoU>50%），说明可能检测到了同一个区域，该配对不可靠

## 信任判断
- compare_positions 的几何计算结果是可靠的
- 不要用自己的直觉去修正工具的位置判断
