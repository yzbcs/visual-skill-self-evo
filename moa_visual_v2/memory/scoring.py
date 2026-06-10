from __future__ import annotations

from typing import Any, Dict, Iterable


def _safe_set(values: Iterable[str]) -> set[str]:
    return {str(v).strip().lower() for v in values if str(v).strip()}


def overlap_score(lhs: Iterable[str], rhs: Iterable[str]) -> float:
    a = _safe_set(lhs)
    b = _safe_set(rhs)
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def family_match(query_ctx: Dict[str, Any], trigger_signature: Dict[str, Any], fallback_family: str = "") -> float:
    query_family = str(query_ctx.get("task_family", "")).strip().lower()
    candidate_family = str(trigger_signature.get("task_family", fallback_family)).strip().lower()
    if not query_family or not candidate_family:
        return 0.0
    if query_family == candidate_family:
        return 1.0
    # 宽松匹配：同属一大类（如 direct_attributes 匹配 attributes）
    if query_family in candidate_family or candidate_family in query_family:
        return 0.6
    return 0.0


def visual_feature_match(query_ctx: Dict[str, Any], trigger_signature: Dict[str, Any]) -> float:
    """匹配视觉特征（color, position, shape, counting 等）"""
    query_vf = query_ctx.get("visual_features", {}) or {}
    candidate_vf = trigger_signature.get("visual_features", {}) or {}
    matched = 0
    total = 0
    for key in ["has_color_analysis", "has_position_analysis", "has_counting",
                "has_shape_analysis", "has_text_analysis", "object_complexity"]:
        if key in query_vf or key in candidate_vf:
            total += 1
            if query_vf.get(key) == candidate_vf.get(key):
                matched += 1
    return matched / total if total else 0.0


def recency_or_support(support_count: int, usage_count: int) -> float:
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
