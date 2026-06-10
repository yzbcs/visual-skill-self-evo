"""
Decompose Proposer - 分步推理视角
专注于将问题分解成步骤，逐步推导答案
"""

import re
from typing import Dict, Any
from .base import BaseProposer, STRUCTURED_OUTPUT_FORMAT


class DecomposeProposer(BaseProposer):
    """分步推理 Proposer - 专注于结构化推导"""

    def _define_system_prompt(self) -> str:
        return """You are Proposer B. Decompose the problem into steps, then propose a concise answer.

Your approach:
1. Break down the question into clear sub-steps
2. Work through each step systematically
3. Combine the results to form your answer

Important:
- Make each step explicit and clear
- Show your reasoning process
- Don't skip steps"""

    def _define_output_format(self) -> str:
        return f"""
{STRUCTURED_OUTPUT_FORMAT}

For decompose approach:
- operation_sequence should have 3+ clear steps
- Each step should be a meaningful part of the reasoning
- Build up to the final answer step by step"""

    def _parse_response(self, content: str) -> Dict[str, Any]:
        """解析 JSON 输出"""
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            import json
            try:
                data = json.loads(json_match.group())
                return {
                    "role": "decompose",
                    "operation_sequence": data.get("operation_sequence", []),
                    "confidence": data.get("confidence", "medium"),
                    "answer": data.get("answer", ""),
                    "raw_output": content
                }
            except json.JSONDecodeError:
                pass

        return {
            "role": "decompose",
            "operation_sequence": [],
            "confidence": "medium",
            "answer": content,
            "raw_output": content,
            "parse_error": True
        }
