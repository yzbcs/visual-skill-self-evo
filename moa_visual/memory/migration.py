"""
Migration - 技能迁移到不同桶

根据 memory_type 将技能分发到不同的桶：
- plan_seed → PlanTemplate + FailureGuard + ProceduralSkill
- repair_case → FailureGuard + RepairOperator
"""

from __future__ import annotations

from typing import List, Optional
import hashlib

from .schema import (
    PlanTemplate,
    ProceduralSkill,
    FailureGuard,
    RepairOperator,
    VisualReasoningSkill,
)


def generate_id(prefix: str, seed: str) -> str:
    """生成带前缀的内存ID"""
    short_hash = hashlib.md5(seed.encode()).hexdigest()[:8]
    return f"{prefix}:{short_hash}"


def _infer_operation_family(question: str) -> List[str]:
    """从问题文本提取操作类型（用于构建 query_ctx）"""
    q = question.lower()
    ops = []
    for kw in ["count", "detect", "compare", "measure", "identify", "find", "calculate", "sort", "match", "locate"]:
        if kw in q:
            ops.append(kw)
    return ops or ["general"]


def _infer_visual_features(question: str) -> List[str]:
    """从问题文本提取视觉特征（用于构建 query_ctx）"""
    q = question.lower()
    feats = []
    for kw in ["color", "colour", "shape", "size", "position", "distance", "count", "number", "area", "length", "width", "height", "pixel"]:
        if kw in q:
            feats.append(kw)
    return feats


def _extract_skill_operations(skill: VisualReasoningSkill) -> List[str]:
    """从技能的 trigger/action_rule/procedure_steps 等自身文本提取技能能做什么操作"""
    text = " ".join([
        skill.trigger or "",
        skill.action_rule or "",
        skill.verification or "",
        skill.failure_pattern or "",
    ]).lower()
    ops = []
    for kw in ["count", "detect", "compare", "measure", "identify", "find", "calculate", "sort", "match", "locate", "read", "filter"]:
        if kw in text:
            ops.append(kw)
    return ops or ["general"]


def _extract_skill_visual_features(skill: VisualReasoningSkill) -> List[str]:
    """从技能的自身文本提取视觉特征"""
    text = " ".join([
        skill.trigger or "",
        skill.action_rule or "",
        skill.verification or "",
    ]).lower()
    feats = []
    for kw in ["color", "colour", "shape", "size", "position", "distance", "count", "number", "area", "length", "width", "height", "pixel", "object"]:
        if kw in text:
            feats.append(kw)
    return feats


def migrate_skill(
    skill: VisualReasoningSkill,
    task_family: str = "general",
    operation_family: List[str] = None,
    visual_features: List[str] = None,
) -> List[object]:
    """
    根据 memory_type 将技能分发到不同的桶

    Args:
        skill: 技能对象
        task_family: 任务家族
        operation_family: (废弃，已忽略) 从技能自身文本提取
        visual_features: (废弃，已忽略) 从技能自身文本提取

    Returns:
        迁移后的对象列表
    """
    migrated: List[object] = []
    task_family = task_family or skill.domain or "general"

    # 从技能自身文本提取（而非从问题提取）
    operation_family = _extract_skill_operations(skill)
    visual_features = _extract_skill_visual_features(skill)

    # 通用触发签名
    common_trigger = {
        "task_family": task_family,
        "domain": skill.domain,
        "memory_type": skill.memory_type,
        "operation_family": operation_family,
        "visual_features": visual_features,
    }

    if skill.memory_type == "plan_seed":
        # 成功案例 → 三个桶
        migrated.append(_as_plan_template(skill, task_family, common_trigger))
        migrated.append(_as_failure_guard(skill, task_family, common_trigger, prefix="planner"))
        migrated.append(_as_procedural_skill(skill, task_family, common_trigger, stage="planner"))

    elif skill.memory_type == "repair_case":
        # 失败案例 → failure_guards + repair_operators
        migrated.append(_as_failure_guard(skill, task_family, common_trigger, prefix="repair"))
        migrated.append(_as_repair_operator(skill, task_family, common_trigger))

    return migrated


def _as_plan_template(skill: VisualReasoningSkill, task_family: str, common_trigger: dict) -> PlanTemplate:
    """将技能转换为 PlanTemplate — 宏观策略：什么场景用什么工具组合"""
    source_ids = skill.source_patches or []
    # PlanTemplate 只保留宏观工具策略，不保留具体操作细节
    plan_tg = {}
    full_tg = getattr(skill, 'tool_guidance', {})
    if full_tg:
        plan_tg = {
            "tools": full_tg.get("tools", []),
            "when_to_use": full_tg.get("when_to_use", ""),
        }
    return PlanTemplate(
        memory_id=f"plan_template:{skill.memory_id}",
        name=skill.name or "Unnamed Plan",
        task_family=task_family,
        trigger=skill.trigger or "",
        trigger_signature=common_trigger,
        plan_outline=[skill.action_rule] if skill.action_rule else [],
        required_checks=[skill.verification] if skill.verification else [],
        anti_goals=[skill.failure_pattern] if skill.failure_pattern else [],
        support_count=getattr(skill, 'support_count', len(source_ids)),
        success_rate=getattr(skill, 'success_rate', 0.0),
        source_case_ids=source_ids[:],
        tags=[task_family],
        confidence=skill.confidence,
        usage_count=skill.usage_count,
        tool_guidance=plan_tg,
    )


def _as_failure_guard(
    skill: VisualReasoningSkill,
    task_family: str,
    common_trigger: dict,
    prefix: str = "planner"
) -> FailureGuard:
    """将技能转换为 FailureGuard — 反面教训：什么查询会失败、什么情况不要用工具"""
    source_ids = skill.source_patches or []
    # FailureGuard 只保留反面教训和查询避坑规则
    guard_tg = {}
    full_tg = getattr(skill, 'tool_guidance', {})
    if full_tg:
        guard_tg = {}
        if full_tg.get("bad_examples"):
            guard_tg["bad_examples"] = full_tg["bad_examples"]
        if full_tg.get("query_rules"):
            guard_tg["query_rules"] = full_tg["query_rules"]
        if full_tg.get("fallback"):
            guard_tg["fallback"] = full_tg["fallback"]
    # 额外从 tool_guidance 中的 query_mistake/better_query 构建 anti_pattern
    query_mistake = full_tg.get("query_mistake", "") if full_tg else ""
    better_query = full_tg.get("better_query", "") if full_tg else ""
    anti_pattern = skill.failure_pattern or ""
    if query_mistake:
        anti_pattern = f"{anti_pattern}; 查询错误: {query_mistake}".strip("; ")

    return FailureGuard(
        memory_id=f"failure_guard:{prefix}:{skill.memory_id}",
        name=f"{skill.name} Guard" if skill.name else "Unnamed Guard",
        stage=prefix,
        trigger_signature=common_trigger,
        failure_signature=getattr(skill, 'failure_signature', skill.failure_pattern) or "",
        anti_pattern=anti_pattern,
        constraint=better_query or skill.action_rule or "",
        rationale=skill.verification or "",
        scope=task_family,
        support_count=getattr(skill, 'support_count', len(source_ids)),
        confidence=skill.confidence,
        usage_count=skill.usage_count,
        tool_guidance=guard_tg,
    )


def _as_procedural_skill(
    skill: VisualReasoningSkill,
    task_family: str,
    common_trigger: dict,
    stage: str = "planner"
) -> ProceduralSkill:
    """将技能转换为 ProceduralSkill — 具体操作手册：how_to_use + query_rules + fallback"""
    source_ids = skill.source_patches or []
    # ProceduralSkill 保留完整的工具操作细节（how_to_use, query_rules, fallback）
    proc_tg = {}
    full_tg = getattr(skill, 'tool_guidance', {})
    if full_tg:
        proc_tg = {
            "tools": full_tg.get("tools", []),
            "when_to_use": full_tg.get("when_to_use", ""),
            "how_to_use": full_tg.get("how_to_use", []),
            "query_rules": full_tg.get("query_rules", []),
            "fallback": full_tg.get("fallback", ""),
        }
        # 清理空值
        proc_tg = {k: v for k, v in proc_tg.items() if v}
    return ProceduralSkill(
        memory_id=f"procedural_skill:{stage}:{skill.memory_id}",
        name=skill.name or "Unnamed Skill",
        stage=stage,
        trigger_signature=common_trigger,
        action_rule=skill.action_rule or "",
        verification=skill.verification or "",
        failure_pattern=skill.failure_pattern or "",
        domain=skill.domain,
        memory_type="procedural_skill",
        scope=task_family,
        support_count=getattr(skill, 'support_count', len(source_ids)),
        success_rate=getattr(skill, 'success_rate', 0.0),
        source_patches=source_ids[:],
        confidence=skill.confidence,
        usage_count=skill.usage_count,
        frozen=skill.frozen,
        tool_guidance=proc_tg,
    )


def _as_repair_operator(
    skill: VisualReasoningSkill,
    task_family: str,
    common_trigger: dict
) -> RepairOperator:
    """将技能转换为 RepairOperator"""
    source_ids = skill.source_patches or []
    return RepairOperator(
        memory_id=f"repair_operator:{skill.memory_id}",
        name=skill.name or "Unnamed Repair",
        failure_signature=getattr(skill, 'failure_signature', skill.failure_pattern) or "unknown",
        applicable_scope=task_family,
        trigger_conditions=[skill.trigger] if skill.trigger else [],
        repair_actions=[skill.action_rule] if skill.action_rule else [],
        patch_rules=[skill.action_rule] if skill.action_rule else [],
        verification_steps=[skill.verification] if skill.verification else [],
        support_count=getattr(skill, 'support_count', len(source_ids)),
        success_rate=getattr(skill, 'success_rate', 0.0),
        confidence=skill.confidence,
        usage_count=skill.usage_count,
        tool_guidance=getattr(skill, 'tool_guidance', {}),
    )
