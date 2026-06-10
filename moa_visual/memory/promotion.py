"""
Promotion - 技能晋升机制
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .store import MemoryStore


def should_promote(
    *,
    support_count: int,
    confidence: float,
    failure_streak: int,
    min_support: int = 3,
    min_confidence: float = 0.75,
) -> bool:
    """
    判断技能是否应该晋升

    晋升条件（参考MOA_Evo）：
    - success_count >= min_support (默认3)
    - confidence >= min_confidence (默认0.75)
    - failure_streak < 2
    """
    return (
        support_count >= min_support
        and confidence >= min_confidence
        and failure_streak < 2
    )


def apply_promotion(skill) -> None:
    """
    应用晋升 - 更新技能状态

    晋升后的变化：
    - confidence 提升
    - 可能升级为更高级别的技能
    """
    # confidence 提升
    skill.confidence = min(1.0, skill.confidence + 0.05)
    skill.memory_score = min(2.0, skill.memory_score + 0.25)


def apply_decay(store: "MemoryStore", factor: float = 0.97) -> None:
    """
    对所有技能应用衰减

    衰减机制（参考MOA_Evo）：
    - memory_score *= factor (默认0.97)
    - harm_rate > 0.25 → inactive
    - usage_count > 10 且 success_rate < 0.45 → confidence -0.1
    """
    for bucket_name in ["plan_templates", "procedural_skills", "failure_guards", "repair_operators"]:
        bucket = getattr(store, bucket_name, {})
        if not bucket:
            continue

        for item in bucket.values():
            # 检查 harm_rate
            if hasattr(item, 'harm_rate') and item.harm_rate > 0.25:
                if hasattr(item, 'active'):
                    item.active = False

            # 检查成功率
            usage_count = getattr(item, 'usage_count', 0)
            if usage_count > 10:
                success_rate = getattr(item, 'success_count', 0) / max(usage_count, 1)
                if success_rate < 0.45:
                    item.confidence = max(0.0, item.confidence - 0.1)


def promote_skill(store: "MemoryStore", skill_id: str, success: bool = True) -> None:
    """
    晋升/降级单个技能

    成功时：usage_count++, success_count++, confidence+0.02, memory_score+0.25
    失败时：usage_count++, confidence-0.03, memory_score-0.35, failure_streak++
    """
    skill = _find_skill_by_id(store, skill_id)
    if not skill:
        return

    skill.usage_count += 1

    if success:
        skill.success_count += 1
        skill.confidence = min(1.0, skill.confidence + 0.02)
        skill.memory_score = min(2.0, skill.memory_score + 0.25)
        skill.failure_streak = 0
        skill.frozen = False
        skill.frozen_reason = ""
        skill.last_outcome = "success"
    else:
        skill.confidence = max(0.05, skill.confidence - 0.03)
        skill.memory_score = max(-2.0, skill.memory_score - 0.35)
        skill.failure_streak += 1
        skill.last_outcome = "failure"

        # 冻结检查
        if skill.failure_streak >= 2 and skill.usage_count >= 2:
            skill.frozen = True
            skill.frozen_reason = "repeated_negative_outcomes"


def _find_skill_by_id(store: "MemoryStore", skill_id: str):
    """根据 ID 查找技能"""
    for bucket_name in ["plan_templates", "procedural_skills", "failure_guards", "repair_operators"]:
        bucket = getattr(store, bucket_name, {})
        if skill_id in bucket:
            return bucket[skill_id]
    return None
