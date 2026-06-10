"""
共享工具定义和工具调用循环

供 MoA 框架和实验脚本复用
"""

import json
import time
from typing import List, Tuple, Optional

from .registry import ToolRegistry


# =============================================================================
# 工具 Schema（OpenAI compatible 格式）
# =============================================================================

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "detect_objects",
            "description": "检测图像中的目标物体，返回边界框",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要检测的目标描述，用'and'连接多个目标"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_positions",
            "description": "比较两个物体的左右/上下位置关系",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_a": {
                        "type": "object",
                        "properties": {
                            "bbox": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "[x1,y1,x2,y2]"
                            },
                            "name": {"type": "string"}
                        },
                        "required": ["bbox", "name"]
                    },
                    "object_b": {
                        "type": "object",
                        "properties": {
                            "bbox": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "[x1,y1,x2,y2]"
                            },
                            "name": {"type": "string"}
                        },
                        "required": ["bbox", "name"]
                    },
                    "dimension": {
                        "type": "string",
                        "enum": ["horizontal", "vertical"]
                    }
                },
                "required": ["object_a", "object_b", "dimension"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_color_dominant",
            "description": "找出区域的主色调",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "[x1,y1,x2,y2]"
                    }
                },
                "required": ["region"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "crop",
            "description": "裁剪图像指定区域",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "[x1,y1,x2,y2]"
                    }
                },
                "required": ["region"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "enhance",
            "description": "增强图像对比度/锐化/饱和度",
            "parameters": {
                "type": "object",
                "properties": {
                    "operations": {
                        "type": "array",
                        "items": {"type": "string"},
                        "enum": ["contrast", "sharpen", "saturate", "brightness"]
                    },
                    "strength": {"type": "number"}
                },
                "required": ["operations"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "zoom",
            "description": "放大图像的指定区域以查看更多细节",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "要放大的区域 [x1, y1, x2, y2]"
                    },
                    "scale": {
                        "type": "number",
                        "description": "放大倍数 (1.0-5.0)",
                        "default": 2.0
                    }
                },
                "required": ["region"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "count_objects",
            "description": "计数图像中指定类别的目标物体数量",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要计数的目标描述，如 'triangle . square . red circle'"
                    },
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选：只在指定区域 [x1, y1, x2, y2] 内计数"
                    },
                    "min_area": {
                        "type": "integer",
                        "description": "最小面积阈值(像素)，小于该面积的物体被过滤",
                        "default": 100
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "ocr",
            "description": "从图像中识别文字",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选：识别区域 [x1, y1, x2, y2]，不传则识别全图"
                    },
                    "min_confidence": {
                        "type": "number",
                        "description": "最低置信度阈值 (0-1)",
                        "default": 0.5
                    }
                },
                "required": []
            }
        }
    }
]


# =============================================================================
# 工具调用循环
# =============================================================================

def call_with_tools(
    model,
    messages: List,
    image_b64: str,
    registry: ToolRegistry,
    max_turns: int = 10,
    verbose: bool = True,
) -> Tuple[str, List[dict]]:
    """调用模型，支持多轮工具调用

    Args:
        model: QwenClient 实例
        messages: 消息列表
        image_b64: 图片 base64
        registry: ToolRegistry 实例
        max_turns: 最大工具调用轮次
        verbose: 是否打印工具调用日志

    Returns:
        (最终文本响应, 工具调用记录列表)
    """
    tool_call_records = []

    for turn in range(max_turns):
        response = model.chat(
            messages,
            temperature=0.0,
            max_tokens=1024,
            tools=TOOLS_SCHEMA,
            tool_choice="auto"
        )

        content = response.get("content", "") if isinstance(response, dict) else ""
        tool_calls = response.get("tool_calls", []) if isinstance(response, dict) else []

        if not tool_calls:
            return content, tool_call_records

        for tc in tool_calls:
            func = tc.get("function", {})
            tool_name = func.get("name", "")
            try:
                args = json.loads(func.get("arguments", "{}"))
            except json.JSONDecodeError:
                args = {}

            if verbose:
                print(f"  [Turn {turn+1}] {tool_name}: {str(args)[:100]}")

            # 执行工具
            result = registry.call(tool_name, image_b64, **args)

            # 记录工具调用
            tool_call_records.append({
                "turn": turn + 1,
                "tool": tool_name,
                "args": args,
                "success": result.success,
                "result": result.result if result.success else None,
                "error": result.error if not result.success else None,
            })

            if result.success:
                if result.image:
                    image_b64 = result.image

                messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "content": json.dumps(result.result)
                })
            else:
                messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "content": f"Error: {result.error}"
                })

        time.sleep(0.5)

    return content, tool_call_records
