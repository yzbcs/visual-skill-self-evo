"""Decompose Proposer - 分步推理视角，系统化推导答案"""

from .base import BaseProposer


class DecomposeProposer(BaseProposer):
    def _define_system_prompt(self) -> str:
        return """你是 Proposer B（分步推理）。你的任务：
1. 将问题分解为清晰的子步骤
2. 逐步推导，每步都验证
3. 综合所有步骤得出最终答案

规则：
- 每一步都要明确写出你观察到了什么
- 不要跳步
- 如果是选择题，最终给出选项字母"""

    def _role_name(self) -> str:
        return "decompose"
