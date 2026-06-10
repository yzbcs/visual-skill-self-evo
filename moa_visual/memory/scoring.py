"""
Scoring - 技能检索评分函数
"""

from __future__ import annotations

from typing import Any, Dict, Iterable


def _safe_set(values: Iterable[str]) -> set:
    return {str(v).strip().lower() for v in values if str(v).strip()}


def overlap_score(lhs: Iterable[str], rhs: Iterable[str]) -> float:
    """计算两个集合的重叠分数"""
    a = _safe_set(lhs)
    b = _safe_set(rhs)
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def family_match(query_ctx: Dict[str, Any], trigger_signature: Dict[str, Any], fallback_family: str = "") -> float:
    """task_family 匹配分数"""
    query_family = str(query_ctx.get("task_family", "")).strip().lower()
    candidate_family = str(trigger_signature.get("task_family", fallback_family)).strip().lower()

    if not query_family or not candidate_family:
        return 0.0
    if query_family == candidate_family:
        return 1.0
    return 0.0


def visual_feature_match(query_ctx: Dict[str, Any], trigger_signature: Dict[str, Any]) -> float:
    """视觉特征匹配分数"""
    query_features = _safe_set(query_ctx.get("visual_features", []))
    candidate_features = _safe_set(trigger_signature.get("visual_features", []))

    if not query_features or not candidate_features:
        return 0.0
    return len(query_features & candidate_features) / max(len(query_features), 1)


def recency_or_support(support_count: int, usage_count: int) -> float:
    """支持和使用频率分数"""
    return min(max(support_count, usage_count) / 10.0, 1.0)


def hybrid_score(
    *,
    query_ctx: Dict[str, Any],
    trigger_signature: Dict[str, Any],
    stage: str,
    candidate_stage: str,
    confidence: float,
    support_count: int,
    usage_count: int,
    harm_rate: float = 0.0,
    conflict_penalty: float = 0.0,
    failure_signature_match: float = 0.0,
    fallback_family: str = "",
) -> float:
    """
    计算技能检索的综合分数

    权重分配（参考MOA_Evo）：
    - family_match: 35%
    - overlap_score (operation_family): 20%
    - visual_feature_match: 15%
    - stage_match: 10%
    - confidence: 10%
    - recency_or_support: 10%

    减分项：
    - harm_rate: 25%
    - conflict_penalty: 10%
    - failure_signature_match加分: 25%
    """
    score = (
        0.35 * family_match(query_ctx, trigger_signature, fallback_family=fallback_family)
        + 0.20 * overlap_score(query_ctx.get("operation_family", []), trigger_signature.get("operation_family", []))
        + 0.15 * visual_feature_match(query_ctx, trigger_signature)
        + 0.10 * (1.0 if stage and stage == candidate_stage else 0.0)
        + 0.10 * max(min(confidence, 1.0), 0.0)
        + 0.10 * recency_or_support(support_count, usage_count)
    )

    score -= 0.25 * max(min(harm_rate, 1.0), 0.0)
    score -= 0.10 * max(min(conflict_penalty, 1.0), 0.0)
    score += 0.25 * max(min(failure_signature_match, 1.0), 0.0)

    return score
