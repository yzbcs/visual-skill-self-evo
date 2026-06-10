"""
Calculation Proposer - 计算视角
专注于数学公式、逻辑推理、步骤拆解
"""

import re
from typing import Dict, Any
from .base import BaseProposer, STRUCTURED_OUTPUT_FORMAT


class CalculationProposer(BaseProposer):
    """计算视角 Proposer"""

    def _define_system_prompt(self) -> str:
        return """你是一个计算专家，专注于数学公式和逻辑推理。

你的职责：
1. 仔细阅读题目，理解题目要求执行什么操作
2. 将问题分解成可执行的步骤
3. 逐步执行操作，特别注意：
   - "Subtract/Remove" 意味着从集合中移除元素
   - "First...Then/After" 意味着操作有顺序
   - 最终答案 = 初始值 - 所有移除的数量
4. 逐步推理并给出答案

重要规则：
- 先理解题目要求做什么操作
- 操作有先后顺序时要按顺序执行
- 每一步都要明确执行了什么
- 最终答案是执行完所有操作后的结果

对于计数问题：
- 先数出原始总数
- 再按题目要求依次移除
- 每移除一次，记录剩余数量"""

    def _define_output_format(self) -> str:
        return f"""
{STRUCTURED_OUTPUT_FORMAT}

对于计算视角：
- operation_sequence 的 action 应该描述"执行了什么操作"
- 如果是两步操作（如先减A再减B），需要两个步骤
- 每个步骤都要有明确的 result
- 最终 answer 应该与最后一步的 result 一致"""

    def _parse_response(self, content: str) -> Dict[str, Any]:
        """解析 JSON 输出"""
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            import json
            try:
                data = json.loads(json_match.group())
                return {
                    "role": "calculation",
                    "operation_sequence": data.get("operation_sequence", []),
                    "problem_understanding": data.get("problem_understanding", ""),
                    "answer": data.get("answer", ""),
                    "raw_output": content
                }
            except json.JSONDecodeError:
                pass

        return {
            "role": "calculation",
            "operation_sequence": [],
            "problem_understanding": content,
            "answer": content,
            "raw_output": content,
            "parse_error": True
        }
