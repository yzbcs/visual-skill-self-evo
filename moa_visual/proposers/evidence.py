"""
Evidence Proposer - 证据驱动视角
专注于提取关键证据，直接给出答案
"""

import re
from typing import Dict, Any
from .base import BaseProposer, STRUCTURED_OUTPUT_FORMAT


class EvidenceProposer(BaseProposer):
    """证据驱动 Proposer - 专注于提取关键证据"""

    def _define_system_prompt(self) -> str:
        return """You are Proposer A. Focus on extracting the most relevant evidence and propose a concise answer.

Your approach:
1. Quickly scan the image for key visual features
2. Extract the most relevant evidence for answering the question
3. Give your answer based on that evidence

Important:
- Be concise, don't overthink
- Trust your first observation
- Provide your answer directly"""

    def _define_output_format(self) -> str:
        return f"""
{STRUCTURED_OUTPUT_FORMAT}

For evidence-driven approach:
- operation_sequence should be minimal (1-2 steps)
- Focus on what you observed, not complex reasoning
- Answer should be direct and concise"""

    def _parse_response(self, content: str) -> Dict[str, Any]:
        """解析 JSON 输出"""
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            import json
            try:
                data = json.loads(json_match.group())
                return {
                    "role": "evidence",
                    "operation_sequence": data.get("operation_sequence", []),
                    "confidence": data.get("confidence", "medium"),
                    "answer": data.get("answer", ""),
                    "raw_output": content
                }
            except json.JSONDecodeError:
                pass

        return {
            "role": "evidence",
            "operation_sequence": [],
            "confidence": "medium",
            "answer": content,
            "raw_output": content,
            "parse_error": True
        }
