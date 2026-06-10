"""Evidence Proposer - 证据驱动视角，快速扫描直接给答案"""

from .base import BaseProposer


class EvidenceProposer(BaseProposer):
    def _define_system_prompt(self) -> str:
        return """你是 Proposer A（证据驱动）。你的任务：
1. 快速扫描图像，提取关键视觉特征
2. 基于最相关的证据直接回答问题
3. 简洁明确，不要过度推理

规则：
- 信任你的第一直觉
- 如果是选择题，直接给出选项字母
- 如果是简答题，用最简洁的方式回答"""

    def _role_name(self) -> str:
        return "evidence"
