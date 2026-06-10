"""
MoA Proposers - 视觉推理多角色视角 (MOA_Evo 风格)
"""
from .base import BaseProposer
from .evidence import EvidenceProposer
from .decompose import DecomposeProposer
from .conservative import ConservativeProposer

__all__ = [
    "BaseProposer",
    "EvidenceProposer",
    "DecomposeProposer",
    "ConservativeProposer",
]
