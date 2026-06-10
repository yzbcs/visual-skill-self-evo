"""
位置比较工具
"""

from typing import Any, Dict

from ..base import Tool, ToolResult
from ..utils import decode_image


class ComparePositionsTool(Tool):
    """比较两个物体的左右/上下位置关系

    输入: object_a={bbox, name}, object_b={bbox, name}, dimension="horizontal"|"vertical"|"both"
    输出: result={left_right, up_down}, confidence
    """

    name = "compare_positions"
    description = "比较两个物体左右/上下位置关系"
    category = "special"

    input_schema = {
        "object_a": {
            "type": "dict",
            "description": "物体A {bbox: [x1,y1,x2,y2], name: '名称'}",
            "required": True
        },
        "object_b": {
            "type": "dict",
            "description": "物体B {bbox: [x1,y1,x2,y2], name: '名称'}",
            "required": True
        },
        "dimension": {
            "type": "str",
            "enum": ["horizontal", "vertical", "both"],
            "default": "horizontal",
            "description": "比较维度"
        }
    }

    output_schema = {
        "result": {
            "type": "dict",
            "description": "{left_right: 'A在B左边'|'A在B右边', up_down: 'A在B上面'|...}"
        },
        "confidence": {"type": "float"}
    }

    def execute(self, image: str, **kwargs) -> ToolResult:
        object_a = kwargs.get("object_a", {})
        object_b = kwargs.get("object_b", {})
        dimension = kwargs.get("dimension", "horizontal")

        bbox_a = object_a.get("bbox", [])
        bbox_b = object_b.get("bbox", [])

        if len(bbox_a) != 4 or len(bbox_b) != 4:
            return ToolResult(success=False, error="Invalid bbox format")

        # 计算中心点
        center_a_x = (bbox_a[0] + bbox_a[2]) / 2
        center_a_y = (bbox_a[1] + bbox_a[3]) / 2
        center_b_x = (bbox_b[0] + bbox_b[2]) / 2
        center_b_y = (bbox_b[1] + bbox_b[3]) / 2

        result = {}
        confidence = 1.0

        # 水平方向（左右）
        if dimension in ["horizontal", "both"]:
            if center_a_x < center_b_x:
                result["left_right"] = f"{object_a.get('name', 'A')} 在 {object_b.get('name', 'B')} 左边"
            else:
                result["left_right"] = f"{object_a.get('name', 'A')} 在 {object_b.get('name', 'B')} 右边"

        # 垂直方向（上下）
        if dimension in ["vertical", "both"]:
            if center_a_y < center_b_y:
                result["up_down"] = f"{object_a.get('name', 'A')} 在 {object_b.get('name', 'B')} 上面"
            else:
                result["up_down"] = f"{object_a.get('name', 'A')} 在 {object_b.get('name', 'B')} 下面"

        return ToolResult(
            success=True,
            result={
                "result": result,
                "confidence": confidence,
                "debug": {
                    "center_a": [center_a_x, center_a_y],
                    "center_b": [center_b_x, center_b_y]
                }
            }
        )
