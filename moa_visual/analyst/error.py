"""
Error Analyst - 失败轨迹分析
"""

from __future__ import annotations

import json
import re
from typing import Dict, Any

from utils.qwen_client import QwenClient
from ..memory.schema import VisualReasoningTrace
from .base import BaseAnalyst


# Error Analyst 系统提示
ERROR_ANALYST_SYSTEMS = [
    """You are Error Analyst (A⁻_pattern). Analyze the failed trajectory and identify tool usage mistakes.

Above you can see the "Tool Call Details" section showing what tools were called, with what parameters, and what results were returned.
Focus on identifying WHY the tool calls failed or produced unhelpful results.

Available tools:
- "detect_objects": detect objects in the image and return bounding boxes
- "compare_positions": compare horizontal/vertical positions of two objects
- "find_color_dominant": find dominant color in a region
- "crop": crop a region of the image
- "enhance": enhance image contrast/sharpness

Output ONLY valid JSON:
{
    "analyst_type": "error_pattern",
    "failure_signature": "What type of error occurred? (perception_error, calculation_error, logic_error, tool_error, etc.)",
    "pattern_description": "Describe the failure pattern in detail",
    "confidence": 0.0-1.0,
    "query_mistake": "What was wrong with the tool query? (e.g., 'used complex description instead of simple noun')",
    "better_query": "What query should have been used instead? (e.g., 'person' instead of 'woman with yellow backpack')",
    "tool_guidance": {
        "tools": ["list of tools that WOULD have helped"],
        "when_to_use": "When to use these tools for this type of task",
        "how_to_use": ["Correct step-by-step usage instructions"],
        "query_rules": [
            "Queries must use simple nouns: person, car, dog, bicycle",
            "Do NOT use complex descriptions: woman with yellow backpack, tall man",
            "Query one target at a time, do not combine multiple targets"
        ],
        "bad_examples": ["Examples of BAD queries that failed or returned empty"],
        "fallback": "What to try when a tool returns empty: simplify query word, try broader category, use crop+detect combo"
    }
}

IMPORTANT: Look at the actual tool calls and their results above. If detect_objects returned empty (0 results), the query was likely too complex. Extract what went wrong.

If this is NOT a tool-related error (e.g., pure calculation error), leave tool_guidance as {} and explain in pattern_description.""",

    """You are Error Analyst (A⁻_rootcause). Focus on tracing the root cause of failures.

Output ONLY valid JSON:
{
    "analyst_type": "error_rootcause",
    "root_cause": "What is the root cause of the failure?",
    "error_chain": "How did the error propagate?",
    "confidence": 0.0-1.0
}""",

    """You are Error Analyst (A⁻_prevention). Focus on suggesting how to prevent future failures.

Output ONLY valid JSON:
{
    "analyst_type": "error_prevention",
    "prevention_steps": ["step1", "step2", "step3"],
    "guard_conditions": ["condition1", "condition2"],
    "confidence": 0.0-1.0
}""",
]


class ErrorAnalyst(BaseAnalyst):
    """失败轨迹分析器（MoA驱动）"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        super().__init__(model)
        self.clients = [QwenClient(model=model) for _ in ERROR_ANALYST_SYSTEMS]

    def analyze(self, trace: VisualReasoningTrace) -> Dict[str, Any]:
        """分析失败轨迹"""
        if trace.outcome == "success":
            return {"error": "Not a failure trace"}

        # 并行调用3个Analyst
        analyses = []
        for i, (client, system) in enumerate(zip(self.clients, ERROR_ANALYST_SYSTEMS)):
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
            return json.loads(content)
        except json.JSONDecodeError:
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

        valid = [a for a in analyses if "error" not in a]

        if not valid:
            return {"error": "All analyses failed"}

        # 提取failure_signature（从pattern analyst）
        failure_signature = None
        for a in valid:
            if a.get("analyst_type") == "error_pattern" and a.get("failure_signature"):
                failure_signature = a["failure_signature"]
                break

        # 如果没有，从trace继承
        if not failure_signature:
            failure_signature = trace.failure_signature or "unknown"

        merged = {
            "analyst_type": "error_moa",
            "trace_id": trace.task_id,
            "outcome": "failure",
            "failure_signature": failure_signature,
            "failure_pattern": " | ".join([a.get("pattern_description", "") for a in valid if a.get("pattern_description")]),
            "root_cause": " | ".join([a.get("root_cause", "") for a in valid if a.get("root_cause")]),
            "query_mistake": "",
            "better_query": "",
            "prevention_steps": [],
            "guard_conditions": [],
            "confidence": sum(a.get("confidence", 0.5) for a in valid) / len(valid),
            "source_analyses": analyses,
        }

        # 合并 tool_guidance（从 pattern analyst 提取，含 query_rules/bad_examples/fallback）
        for a in valid:
            tg = a.get("tool_guidance")
            if tg and isinstance(tg, dict) and tg.get("tools"):
                merged["tool_guidance"] = tg
                break

        # 合并 query_mistake 和 better_query
        for a in valid:
            if a.get("query_mistake"):
                merged["query_mistake"] = a["query_mistake"]
            if a.get("better_query"):
                merged["better_query"] = a["better_query"]

        # 收集预防措施
        for a in valid:
            if a.get("prevention_steps"):
                merged["prevention_steps"].extend(a["prevention_steps"])
            if a.get("guard_conditions"):
                merged["guard_conditions"].extend(a["guard_conditions"])

        return merged
