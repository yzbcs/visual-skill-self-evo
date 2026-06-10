"""
Gatekeeper - 技能写入过滤（LLM-based）
"""

from __future__ import annotations

import json
import re
from typing import Dict, Any

from utils.qwen_client import QwenClient


GATEKEEPER_SYSTEM = """You are a skill gatekeeper. Decide whether the analyst outputs justify writing any reusable skill.

Your job is to evaluate if the analyst's output contains a reusable operational rule that can transfer to similar future tasks.

CRITICAL - Reject if:
- action_rule is vague like "be careful", "check thoroughly", "think step by step", or "use common sense"
- action_rule is task-specific like "implement X", "edit file Y", or "answer question Z"
- The skill only applies to this exact question/task
- trigger is too specific (mentions exact task names, numbers, or filenames)

CRITICAL - Accept if:
- action_rule describes a concrete operational pattern (with if/when conditions)
- trigger is generalizable to a category of tasks
- The skill could apply to 3+ different questions

Output EXACT JSON:
{
    "decision": "accept" or "reject",
    "reason": "Brief reason for decision",
    "reusability": 0.0-1.0,
    "abstraction_level": "pattern-level" or "task-level"
}

GOOD Examples:
- trigger: "When determining left/right spatial relationships between objects"
- action_rule: "First detect both objects, then compare their horizontal center positions, map result to left/right answer"
- → decision: accept

- trigger: "When identifying colors of objects in images"
- action_rule: "Use find_color_dominant tool on the object's bounding box region to get objective color"
- → decision: accept

BAD Examples:
- trigger: "Question 123 about the red car"
- action_rule: "Look at the image carefully"
- → decision: reject (too vague)

- trigger: "This specific geometry problem"
- action_rule: "Count the triangles and add them up"
- → decision: reject (task-specific)"""


class Gatekeeper:
    """技能写入过滤门卫 - 基于 LLM 判断"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        self.client = QwenClient(model=model)

    def should_write(self, analyst_output: Dict[str, Any], task_outcome: str = "success") -> Dict[str, Any]:
        """
        判断是否值得写入

        Args:
            analyst_output: Analyst输出
            task_outcome: 任务结果 "success" | "failure"
        Returns:
            {"decision": "accept" | "reject", "reason": str, "reusability": float}
        """
        prompt = self._build_prompt(analyst_output, task_outcome)
        response = self.client.ask(prompt, system=GATEKEEPER_SYSTEM, max_tokens=512, temperature=0.1)

        # 解析 JSON
        match = re.search(r'\{[\s\S]*\}', response)
        if not match:
            return {
                "decision": "reject",
                "reason": "No JSON in LLM response",
                "reusability": 0.0,
            }

        try:
            data = json.loads(match.group())
            decision = str(data.get("decision", "reject")).strip().lower()

            if decision not in ("accept", "reject"):
                return {
                    "decision": "reject",
                    "reason": f"Invalid decision: {decision}",
                    "reusability": 0.0,
                }

            return {
                "decision": decision,
                "reason": data.get("reason", ""),
                "reusability": float(data.get("reusability", 0.0)),
                "abstraction_level": data.get("abstraction_level", "unknown"),
            }
        except json.JSONDecodeError:
            return {
                "decision": "reject",
                "reason": "JSON parse error",
                "reusability": 0.0,
            }

    def _build_prompt(self, analyst_output: Dict[str, Any], task_outcome: str) -> str:
        """构建 prompt"""
        analyst_type = analyst_output.get("analyst_type", "unknown")
        trigger = analyst_output.get("trigger", "")
        action_rule = analyst_output.get("action_rule", "")
        verification = analyst_output.get("verification", "")
        failure_pattern = analyst_output.get("failure_pattern", "")
        failure_signature = analyst_output.get("failure_signature", "")
        root_cause = analyst_output.get("root_cause", "")

        return f"""Analyst output to evaluate:
- Type: {analyst_type}
- Outcome: {task_outcome}
- Trigger: {trigger}
- Action Rule: {action_rule}
- Verification: {verification}
- Failure Pattern: {failure_pattern}
- Failure Signature: {failure_signature}
- Root Cause: {root_cause}

Output JSON decision now."""
