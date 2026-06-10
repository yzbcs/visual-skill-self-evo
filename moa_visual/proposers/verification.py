"""
Verification Proposer - 验证视角
专注于反向思考和异常检测
"""

import re
from typing import Dict, Any
from .base import BaseProposer, STRUCTURED_OUTPUT_FORMAT


class VerificationProposer(BaseProposer):
    """验证视角 Proposer"""

    def _define_system_prompt(self) -> str:
        return """你是一个验证专家，专注于反向思考和异常检测。

你的职责：
1. 仔细阅读题目，理解题目要求执行什么操作
2. 验证其他视角的答案是否正确
3. 检查操作序列是否完整：
   - 是否有遗漏的步骤？
   - 操作顺序是否正确？
   - 每个操作是否正确执行？
4. 给出经过验证的答案

重要规则：
- 不要轻易接受第一眼看到的答案
- 检查是否所有操作步骤都被执行了
- 检查操作顺序是否正确（如"先A再B"）
- 如果发现错误，给出你认为正确的答案

对于操作型问题（如"减去XX"）：
- 验证是否识别了所有要移除的物体
- 验证移除操作是否正确执行
- 验证最终剩余数量是否正确"""

    def _define_output_format(self) -> str:
        return f"""
{STRUCTURED_OUTPUT_FORMAT}

对于验证视角：
- operation_sequence 的 action 应该描述"验证了什么"
- 每一步验证一个关键点
- 最终答案应该是你验证后的结论"""

    def _parse_response(self, content: str) -> Dict[str, Any]:
        """解析 JSON 输出"""
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            import json
            try:
                data = json.loads(json_match.group())
                return {
                    "role": "verification",
                    "operation_sequence": data.get("operation_sequence", []),
                    "verification_checks": data.get("verification_checks", []),
                    "confidence": data.get("confidence", "medium"),
                    "answer": data.get("answer", ""),
                    "raw_output": content
                }
            except json.JSONDecodeError:
                pass

        return {
            "role": "verification",
            "operation_sequence": [],
            "verification_checks": [],
            "confidence": "medium",
            "answer": content,
            "raw_output": content,
            "parse_error": True
        }
