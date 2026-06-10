# 技能：物体属性识别（材质/姿势等）

## 适用场景
题目问物体的非颜色属性，如"What is the material of X?"、"What is the pose of X?"等。

## 工具使用策略

### 第一步：检测目标物体
使用 detect_objects 工具查找目标。

参数设置：
- box_threshold: 0.20
- text_threshold: 0.15

query 写法规则：
- 加 "the" 前缀，如 "the stool"、"the woman with yellow backpack"

### 第二步：基于检测信息推理
工具检测本身不直接回答材质/姿势问题，但可以：
- 确认物体的位置和大致区域，辅助你在图像中定位该物体
- 结合原图和检测到的 bbox 信息，综合判断

## 已知限制
- 当前工具无法直接判断材质或姿势，最终判断依赖模型的视觉理解能力
