"""
Conservative Proposer - 保守验证视角
专注于检查歧义和不确定性，只有充分支持时才给答案
"""

import re
from typing import Dict, Any
from .base import BaseProposer, STRUCTURED_OUTPUT_FORMAT


class ConservativeProposer(BaseProposer):
    """保守验证 Proposer - 专注于检查歧义"""

    def _define_system_prompt(self) -> str:
        return """You are Proposer C. Be conservative, check for ambiguity, and propose a concise answer only if supported.

Your approach:
1. Check for ambiguity in the question
2. Look for potential pitfalls or edge cases
3. Only give an answer if you have strong support
4. If uncertain, indicate what additional information would help

Important:
- Don't guess if unsure
- Flag potential issues with the question
- Prefer to say "cannot determine" over giving a possibly wrong answer
- Be honest about confidence level"""

    def _define_output_format(self) -> str:
        return f"""
{STRUCTURED_OUTPUT_FORMAT}

For conservative approach:
- operation_sequence should highlight potential issues
- If answer is uncertain, set confidence to "low"
- Prefer "cannot determine" over uncertain answers"""

    def _parse_response(self, content: str) -> Dict[str, Any]:
        """解析 JSON 输出"""
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            import json
            try:
                data = json.loads(json_match.group())
                return {
                    "role": "conservative",
                    "operation_sequence": data.get("operation_sequence", []),
                    "confidence": data.get("confidence", "medium"),
                    "answer": data.get("answer", ""),
                    "raw_output": content
                }
            except json.JSONDecodeError:
                pass

        return {
            "role": "conservative",
            "operation_sequence": [],
            "confidence": "medium",
            "answer": content,
            "raw_output": content,
            "parse_error": True
        }
