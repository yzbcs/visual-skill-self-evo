# 技能：左右位置判断

## 常见陷阱

VLM 在判断左右时容易犯系统性的错误——倾向于从"自己的视角"或"物体的视角"判断，而不是从**图像坐标系**判断。

## 推理策略

1. **以图像为参考系**：图像的左边就是 left，右边就是 right，和你面对屏幕的方向一致
2. **找到两个物体**：先在图中分别定位物体 X 和物体 Y
3. **比较水平位置**：X 的中心点在 Y 的中心点的左边还是右边？
4. **不要想当然**：如果直觉说是 left，再检查一遍是否真的是从图像角度出发

## 示例

题目："Is the dog on the left or right side of the bicycle?"
- 在图中找到 dog 和 bicycle
- dog 的中心 x 坐标 vs bicycle 的中心 x 坐标
- 如果 dog 在图像的左侧、bicycle 在右侧 → dog is on the left side
