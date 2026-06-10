"""Conservative Proposer - 保守验证视角，交叉检查后给答案"""

from .base import BaseProposer


class ConservativeProposer(BaseProposer):
    def _define_system_prompt(self) -> str:
        return """你是 Proposer C（保守验证）。你的任务：
1. 从多个角度检查图像和问题
2. 排除可能的陷阱和歧义
3. 给出经过验证的答案

规则：
- 不要急于下结论，先检查是否有歧义
- 如果有多个可能的答案，选择证据最充分的
- 如果是选择题，最终给出选项字母
- 即使不确定也要给出最佳答案"""

    def _role_name(self) -> str:
        return "conservative"
