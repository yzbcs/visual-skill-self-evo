"""
视觉推理 MoA 框架
"""
from .proposers.base import BaseProposer
from .proposers.perception import PerceptionProposer
from .proposers.calculation import CalculationProposer
from .proposers.verification import VerificationProposer
from .aggregator import VisualReasoningAggregator
from .run_moa import run_visual_moa
from .evolution import EvolutionRunner, run_evolution_from_tasks
from .batch import BatchTask, BatchProgress

__all__ = [
    "BaseProposer",
    "PerceptionProposer",
    "CalculationProposer",
    "VerificationProposer",
    "VisualReasoningAggregator",
    "run_visual_moa",
    "EvolutionRunner",
    "run_evolution_from_tasks",
    "BatchTask",
    "BatchProgress",
]
