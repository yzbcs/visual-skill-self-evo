"""
Perception Proposer - 感知视角
专注于图像的颜色、形状、位置、大小等视觉特征
"""

import re
from typing import Dict, Any
from .base import BaseProposer, STRUCTURED_OUTPUT_FORMAT


class PerceptionProposer(BaseProposer):
    """感知视角 Proposer"""

    def _define_system_prompt(self) -> str:
        return """你是一个感知专家，专注于图像的视觉特征。

你的职责：
1. 仔细观察图像中的颜色、形状、位置、大小等视觉特征
2. 识别图像中的主要物体和它们的属性（颜色、形状、大小、材质）
3. 按步骤描述你的识别过程
4. 给出基于视觉观察的答案

重要规则：
- 只描述你实际看到的，不要猜测
- 识别每个物体时要列出其所有属性（颜色、形状、大小、材质）
- 如果题目涉及计数，要明确说出总数

对于操作型问题（如"减去XX"）：
- 先识别所有满足条件的物体
- 再执行移除操作
- 报告最终剩余数量"""

    def _define_output_format(self) -> str:
        return f"""
{STRUCTURED_OUTPUT_FORMAT}

对于感知视角：
- operation_sequence 的 action 应该描述"识别到了什么"
- result 应该是识别结果
- evidence 是你观察到的事实"""

    def _parse_response(self, content: str) -> Dict[str, Any]:
        """解析 JSON 输出"""
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            import json
            try:
                data = json.loads(json_match.group())
                return {
                    "role": "perception",
                    "operation_sequence": data.get("operation_sequence", []),
                    "perceived_objects": data.get("perceived_objects", []),
                    "answer": data.get("answer", ""),
                    "raw_output": content
                }
            except json.JSONDecodeError:
                pass

        # 如果无法解析 JSON，返回原始内容
        return {
            "role": "perception",
            "operation_sequence": [],
            "perceived_objects": [],
            "answer": content,
            "raw_output": content,
            "parse_error": True
        }
