"""
Success Analyst - 成功轨迹分析
"""

from __future__ import annotations

import json
import re
from typing import Dict, Any

from utils.qwen_client import QwenClient
from ..memory.schema import VisualReasoningTrace
from .base import BaseAnalyst


# Success Analyst 系统提示
SUCCESS_ANALYST_SYSTEMS = [
    """You are Success Analyst (A⁺_step). Analyze the successful trajectory and extract CONCRETE tool usage experience.

Above you can see the "Tool Call Details" section showing what tools were called, with what parameters, and what results were returned.
Focus on extracting reusable tool usage best practices from these actual tool call results.

Available tools:
- "detect_objects": detect objects in the image and return bounding boxes
- "compare_positions": compare horizontal/vertical positions of two objects
- "find_color_dominant": find dominant color in a region
- "crop": crop a region of the image
- "enhance": enhance image contrast/sharpness

Output ONLY valid JSON:
{
    "analyst_type": "success_step",
    "trigger": "When does this skill apply? Be specific about the task type (e.g., 'counting objects with similar colors', 'determining left/right position of two objects')",
    "action_rule": "What specific steps led to success? Include concrete actions, not abstract principles.",
    "verification": "How to verify the result is correct? What checks were done?",
    "effective_pattern": "Brief description of what worked",
    "transfer_scope": "What other tasks could benefit from this?",
    "confidence": 0.0-1.0,
    "tool_guidance": {
        "tools": ["list of tool names"],
        "when_to_use": "Specific scenario description",
        "how_to_use": ["Step-by-step instructions with concrete examples"],
        "query_rules": [
            "Queries must use simple nouns: person, car, dog, bicycle",
            "Do NOT use complex descriptions: woman with yellow backpack, tall man",
            "Query one target at a time, do not combine multiple targets",
            "If detecting multiple objects, call detect_objects separately for each"
        ],
        "fallback": "What to try when a tool returns empty: simplify query, try a broader category, or use a different tool combination"
    }
}

IMPORTANT RULES for query_rules:
- Only include rules that are RELEVANT to this specific success case
- Rules should be based on what actually worked in the tool calls above
- If tool calls were NOT used in this trajectory, set tool_guidance to {}

If tools are not relevant to this task, leave tool_guidance as {}.""",

    """You are Success Analyst (A⁺_principle). Focus on identifying the underlying principles of success.

Output ONLY valid JSON:
{
    "analyst_type": "success_principle",
    "trigger": "When does this principle apply? (e.g., 'geometry calculation', 'spatial reasoning')",
    "action_rule": "What principle made this succeed? (the core rule)",
    "verification": "How to check this principle is applied correctly?",
    "key_principle": "Brief principle description",
    "applicability": "What tasks does this apply to?",
    "confidence": 0.0-1.0,
    "tool_guidance": {}
}""",

    """You are Success Analyst (A⁺_pattern). Focus on identifying recurring success patterns.

Output ONLY valid JSON:
{
    "analyst_type": "success_pattern",
    "trigger": "When does this pattern apply? (e.g., 'counting problems', 'triangle detection')",
    "action_rule": "How to generalize this pattern? (actionable steps)",
    "verification": "How to verify the pattern is correctly applied?",
    "pattern": "Brief pattern description",
    "generalization": "How can this be applied to other tasks?",
    "confidence": 0.0-1.0
}""",
]


class SuccessAnalyst(BaseAnalyst):
    """成功轨迹分析器（MoA驱动）"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        super().__init__(model)
        self.clients = [QwenClient(model=model) for _ in SUCCESS_ANALYST_SYSTEMS]

    def analyze(self, trace: VisualReasoningTrace) -> Dict[str, Any]:
        """分析成功轨迹"""
        if trace.outcome != "success":
            return {"error": "Not a success trace"}

        # 并行调用3个Analyst
        analyses = []
        for i, (client, system) in enumerate(zip(self.clients, SUCCESS_ANALYST_SYSTEMS)):
            user_prompt = self.build_analysis_prompt(trace, system)
            try:
                content = client.ask(
                    user_prompt,
                    system=system,
                    max_tokens=512,
                    temperature=0.3
                )

                # 解析JSON
                parsed = self._parse_json(content)
                if parsed:
                    parsed["analyst_index"] = i
                    analyses.append(parsed)
            except Exception as e:
                analyses.append({"error": str(e), "analyst_index": i})

        # 合并分析结果
        return self._merge_analyses(analyses, trace)

    def _parse_json(self, content: str) -> Dict[str, Any]:
        """解析JSON输出"""
        try:
            # 尝试直接解析
            return json.loads(content)
        except json.JSONDecodeError:
            # 尝试提取JSON块
            match = re.search(r'\{[\s\S]*\}', content)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return {}

    def _merge_analyses(self, analyses: list, trace: VisualReasoningTrace) -> Dict[str, Any]:
        """合并多个Analyst的分析结果"""
        if not analyses:
            return {"error": "No analyses available"}

        # 提取有效分析
        valid = [a for a in analyses if "error" not in a]

        if not valid:
            return {"error": "All analyses failed"}

        # 综合输出 - 提取关键的 trigger 和 action_rule
        first_with_trigger = next((a for a in valid if a.get("trigger")), valid[0])
        merged = {
            "analyst_type": "success_moa",
            "trace_id": trace.task_id,
            "outcome": "success",
            "trigger": first_with_trigger.get("trigger", ""),
            "action_rule": first_with_trigger.get("action_rule", ""),
            "verification": first_with_trigger.get("verification", ""),
            "effective_pattern": " | ".join([a.get("effective_pattern", "") or a.get("key_principle", "") or a.get("pattern", "") for a in valid if any([a.get("effective_pattern"), a.get("key_principle"), a.get("pattern")])]),
            "transfer_scope": first_with_trigger.get("transfer_scope", "") or first_with_trigger.get("applicability", "") or first_with_trigger.get("generalization", ""),
            "confidence": sum(a.get("confidence", 0.5) for a in valid) / len(valid),
            "source_analyses": analyses,
        }

        # 合并 tool_guidance（从 step analyst 提取，包含 query_rules 和 fallback）
        for a in valid:
            tg = a.get("tool_guidance")
            if tg and isinstance(tg, dict) and tg.get("tools"):
                merged["tool_guidance"] = tg
                break

        return merged
