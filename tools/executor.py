"""
技能执行器 - 解释并执行技能中的工具调用
"""

import copy
from typing import Any, Dict, List, Optional

from .base import ToolResult
from .registry import ToolRegistry


class SkillExecutor:
    """执行技能中的工具调用序列"""

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute_skill(self, skill: dict, context: dict) -> dict:
        """执行技能中的工具调用序列

        Args:
            skill: 技能 dict，包含 tool_calls 字段
            context: 执行上下文，包含 image, question 等

        Returns:
            {"success": bool, "context": dict, "error": str, "use_fallback": bool}
        """
        context = copy.deepcopy(context)
        tool_calls = skill.get("tool_calls", [])

        if not tool_calls:
            return {"success": False, "error": "No tool_calls in skill", "use_fallback": True}

        for i, tool_call in enumerate(tool_calls):
            tool_name = tool_call.get("tool_name", "")
            input_binding = tool_call.get("input_binding", {})
            output_handling = tool_call.get("output_handling", {})
            trigger_condition = tool_call.get("trigger_condition", "")

            # 检查触发条件（目前先默认都执行，后续可以加 LLM 判断）
            # TODO: 用 LLM 判断 trigger_condition 是否满足

            # 从 context 提取输入参数
            params = self._resolve_input_binding(input_binding, context)

            # 调用工具
            result = self.registry.call(
                tool_name=tool_name,
                image=context.get("image", ""),
                **params
            )

            if not result.success:
                # 工具失败，使用 fallback
                return {
                    "success": False,
                    "error": f"Tool {tool_name} failed: {result.error}",
                    "use_fallback": True,
                    "guidance": skill.get("fallback_guidance", "")
                }

            # 将结果注入 context
            result_key = f"{tool_name}_result"
            context[result_key] = result.result
            context[f"{tool_name}_objects"] = result.result.get("objects", [])
            context[f"{tool_name}_count"] = result.result.get("count", 0)

            if result.image:
                context["image"] = result.image

            # 处理输出
            next_action = output_handling.get("next_action", "")
            if next_action == "use_bbox":
                # 从检测结果中提取第一个物体的 bbox
                objects = result.result.get("objects", [])
                if objects:
                    context["current_bbox"] = objects[0].get("bbox", [])
                    context["current_object"] = objects[0]

            elif next_action == "use_color":
                # 提取主色调
                color_info = result.result.get("dominant_color", {})
                context["current_color"] = color_info.get("name", "")
                context["current_color_rgb"] = color_info.get("rgb", {})

        return {"success": True, "context": context}

    def _resolve_input_binding(self, binding: dict, context: dict) -> dict:
        """解析输入绑定，从 context 中提取参数

        支持三种来源：
        - source="context": 从 context 中提取
        - source="value": 直接使用 value
        - source="question": 从问题中解析
        """
        params = {}
        for key, spec in binding.items():
            if isinstance(spec, dict):
                source = spec.get("source", "value")
            else:
                source = "value"
                spec = {"value": spec}

            if source == "context":
                field = spec.get("field", key)
                value = self._get_nested(context, field)
                params[key] = value
            elif source == "value":
                params[key] = spec.get("value")
            elif source == "question":
                parser = spec.get("parser", "raw")
                params[key] = self._parse_from_question(context.get("question", ""), parser)

        return params

    def _get_nested(self, obj: dict, path: str) -> Any:
        """从嵌套 dict 中获取值，支持 a.b.c 语法"""
        keys = path.split(".")
        value = obj
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return None
        return value

    def _parse_from_question(self, question: str, parser: str) -> str:
        """从问题中解析信息"""
        # 简单实现，后续可以加 LLM 解析
        if parser == "raw":
            return question
        elif parser == "extract_object_name":
            # 简单正则：提取 "the XXX" 后的名词
            import re
            match = re.search(r'the\s+(\w+)', question)
            if match:
                return match.group(1)
        return question


def execute_with_fallback(
    skill: dict,
    context: dict,
    registry: ToolRegistry,
    fallback_guidance: str = ""
) -> dict:
    """执行技能，失败时返回 fallback guidance"""
    executor = SkillExecutor(registry)
    result = executor.execute_skill(skill, context)

    if result.get("use_fallback"):
        # 返回原始 context 和 fallback guidance
        return {
            "context": context,
            "guidance": fallback_guidance or skill.get("guidance", ""),
            "used_fallback": True
        }

    return result
