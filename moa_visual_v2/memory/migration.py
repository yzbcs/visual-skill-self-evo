from __future__ import annotations

from typing import Dict, List

from .objects import (
    EpisodeCase,
    FailureGuard,
    FailureGuardCandidate,
    PlanTemplate,
    ProceduralSkill,
    RepairOperator,
    RepairOperatorCandidate,
)
from .schema import infer_failure_signature, normalize_failure_signature


def migrate_skill(skill, task_family: str = "general", operation_family: List[str] | None = None) -> List[object]:
    """将 Skill 对象迁移到 typed memory objects"""
    operation_family = operation_family or []
    checks = list(dict.fromkeys(skill.self_check or ([skill.verification] if skill.verification else [])))
    negative_signals = list(dict.fromkeys(getattr(skill, "negative_signal", []) or []))
    common_trigger = {
        "task_family": task_family,
        "operation_family": operation_family,
        "visual_features": {},
        "memory_type": getattr(skill, "memory_type", ""),
    }
    migrated: List[object] = []
    if skill.memory_type == "plan_seed":
        migrated.append(
            PlanTemplate(
                memory_id=f"plan_template:{skill.skill_id}",
                name=skill.name or skill.skill_id,
                task_family=task_family,
                trigger_signature=common_trigger,
                plan_outline=[step for step in [skill.edit_intent, skill.action_rule] if step],
                required_checks=checks,
                anti_goals=list(dict.fromkeys(skill.negative_signal)),
                support_count=max(skill.usage_count, len(skill.source_patches)),
                success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                confidence=skill.confidence,
                source_case_ids=skill.source_patches[:],
                tags=skill.transfer_scope[:],
                usage_count=skill.usage_count,
                win_count=skill.success_count,
                loss_count=max(skill.usage_count - skill.success_count, 0),
                active=not skill.frozen,
            )
        )
        for idx, anti_goal in enumerate(skill.negative_signal or []):
            migrated.append(
                FailureGuard(
                    memory_id=f"failure_guard:planner:{skill.skill_id}:{idx}",
                    name=f"{skill.name or skill.skill_id} guard",
                    stage="planner",
                    trigger_signature=common_trigger,
                    anti_pattern=skill.failure_pattern or anti_goal,
                    constraint=anti_goal,
                    rationale=skill.action_rule or skill.verification,
                    scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                    support_case_ids=skill.source_patches[:],
                    support_count=max(skill.usage_count, len(skill.source_patches)),
                    confidence=skill.confidence,
                    usage_count=skill.usage_count,
                    win_count=skill.success_count,
                    loss_count=max(skill.usage_count - skill.success_count, 0),
                    active=not skill.frozen,
                )
            )
        for stage in ["planner", "executor"]:
            migrated.append(
                ProceduralSkill(
                    memory_id=f"procedural_skill:{stage}:{skill.skill_id}",
                    name=skill.name or skill.skill_id,
                    stage=stage,
                    trigger_signature=common_trigger,
                    execution_mode="guideline",
                    preconditions=[skill.trigger] if skill.trigger else [],
                    applicability_checks=[skill.trigger] if skill.trigger else [],
                    procedure_steps=[step for step in [skill.action_rule, *skill.repair_template] if step],
                    required_lookup_order=list(dict.fromkeys(skill.repair_template[:3])),
                    required_variables=[],
                    invariants=checks,
                    forbidden_patterns=negative_signals,
                    postchecks=checks,
                    scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                    support_case_ids=skill.source_patches[:],
                    support_count=max(skill.usage_count, len(skill.source_patches)),
                    success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                    confidence=skill.confidence,
                    usage_count=skill.usage_count,
                    win_count=skill.success_count,
                    loss_count=max(skill.usage_count - skill.success_count, 0),
                    active=not skill.frozen,
                )
            )
    if skill.memory_type in {"repair_case", "verifier_fix"}:
        for stage in ["executor", "repair"]:
            for idx, anti_goal in enumerate(skill.negative_signal or ([skill.failure_pattern] if skill.failure_pattern else [])):
                migrated.append(
                    FailureGuard(
                        memory_id=f"failure_guard:{stage}:{skill.skill_id}:{idx}",
                        name=f"{skill.name or skill.skill_id} {stage} guard",
                        stage=stage,
                        trigger_signature=common_trigger,
                        anti_pattern=skill.failure_pattern or anti_goal,
                        constraint=anti_goal,
                        rationale=skill.repair_action or skill.action_rule or skill.verification,
                        scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                        support_case_ids=skill.source_patches[:],
                        support_count=max(skill.usage_count, len(skill.source_patches)),
                        confidence=skill.confidence,
                        usage_count=skill.usage_count,
                        win_count=skill.success_count,
                        loss_count=max(skill.usage_count - skill.success_count, 0),
                        active=not skill.frozen,
                    )
                )
        migrated.append(
            RepairOperator(
                memory_id=f"repair_operator:{skill.skill_id}",
                name=skill.name or skill.skill_id,
                failure_signature=normalize_failure_signature(
                    infer_failure_signature([], skill.verifier_symptom or skill.failure_pattern, {})
                ),
                applicable_scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                trigger_conditions=[item for item in [skill.trigger, skill.failure_pattern, skill.verifier_symptom] if item],
                repair_actions=[item for item in [skill.repair_action, skill.action_rule, *skill.repair_template] if item],
                patch_rules=[item for item in [skill.repair_action, *skill.repair_template] if item],
                must_preserve=checks,
                forbidden_patterns=negative_signals,
                verification_steps=checks,
                support_case_ids=skill.source_patches[:],
                success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                confidence=skill.confidence,
                verifier_specific=(skill.memory_type == "verifier_fix"),
                usage_count=skill.usage_count,
                win_count=skill.success_count,
                loss_count=max(skill.usage_count - skill.success_count, 0),
                active=not skill.frozen,
            )
        )
    return migrated
