"""
Memory Retriever - 技能检索
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any

from .schema import (
    PlanTemplate,
    ProceduralSkill,
    FailureGuard,
    RepairOperator,
    TASK_FAMILIES,
)
from .scoring import hybrid_score
from .store import MemoryStore


class MemoryRetriever:
    """技能检索器"""

    def __init__(self, store: MemoryStore):
        self.store = store

    def _minimum_score(self, kind: str, query_ctx: Dict[str, object], *, exact_failure_match: bool = False) -> float:
        """获取最小分数阈值"""
        thresholds = {
            "plan_template": 0.50,
            "procedural_skill": 0.50,
            "failure_guard": 0.45,
            "repair_operator": 0.60 if exact_failure_match else 0.70,
        }
        return thresholds.get(kind, 0.5)

    def _has_structured_procedure(self, item: ProceduralSkill) -> bool:
        """检查是否有结构化的步骤"""
        control_fields = [
            item.applicability_checks,
            item.required_lookup_order,
            item.required_variables,
            item.invariants,
            item.forbidden_patterns,
            item.postchecks,
        ]
        nonempty_fields = sum(1 for value in control_fields if any(str(part).strip() for part in value))
        return any(str(step).strip() for step in item.procedure_steps) and nonempty_fields >= 2

    def _family_compatible(self, query_ctx: Dict[str, object], trigger_signature: Dict[str, object], fallback_family: str = "") -> bool:
        """检查family是否兼容"""
        query_family = str(query_ctx.get("task_family", "")).strip().lower()
        candidate_family = str(trigger_signature.get("task_family", fallback_family)).strip().lower()
        return True if not query_family else (query_family == candidate_family)

    def retrieve_procedural_skills(
        self,
        query_ctx: Dict[str, object],
        stage: str,
        top_k: int = 3,
    ) -> List[ProceduralSkill]:
        """检索程序化技能"""
        scored = []
        for item in self.store.procedural_skills.values():
            if getattr(item, 'frozen', False):
                continue
            if not self._family_compatible(query_ctx, item.trigger_signature, fallback_family=item.scope):
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=stage,
                candidate_stage=item.stage,
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
            )
            if score < self._minimum_score("procedural_skill", query_ctx):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_plan_templates(
        self,
        query_ctx: Dict[str, object],
        stage: str,
        top_k: int = 3,
    ) -> List[PlanTemplate]:
        """检索计划模板 - 对齐 MOA_Evo"""
        scored = []
        for item in self.store.plan_templates.values():
            if getattr(item, 'frozen', False):
                continue
            if not self._family_compatible(query_ctx, item.trigger_signature, fallback_family=item.task_family):
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=stage,
                candidate_stage=stage,
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
            )
            if score < self._minimum_score("plan_template", query_ctx):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_failure_guards(
        self,
        query_ctx: Dict[str, object],
        stage: str,
        top_k: int = 5,
    ) -> List[FailureGuard]:
        """检索失败防护"""
        scored = []
        for item in self.store.failure_guards.values():
            if getattr(item, 'frozen', False):
                continue
            if item.stage != stage:
                continue
            if not self._family_compatible(query_ctx, item.trigger_signature, fallback_family=item.scope):
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=stage,
                candidate_stage=item.stage,
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
                harm_rate=getattr(item, 'harm_rate', 0.0),
                conflict_penalty=min(len(getattr(item, 'conflict_keys', [])), 5) / 5.0,
            )
            if score < self._minimum_score("failure_guard", query_ctx):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_repair_operators(
        self,
        query_ctx: Dict[str, object],
        failure_signature: str,
        top_k: int = 3,
    ) -> List[RepairOperator]:
        """检索修复操作符"""
        scored = []
        for item in self.store.repair_operators.values():
            if getattr(item, 'frozen', False):
                continue

            # failure_signature 匹配
            match = 1.0 if item.failure_signature and item.failure_signature.lower() == failure_signature.lower() else 0.0

            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature={"task_family": item.applicable_scope},
                stage="repair",
                candidate_stage="repair",
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
                failure_signature_match=match,
            )
            if score < self._minimum_score("repair_operator", query_ctx, exact_failure_match=match >= 1.0):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_episode_cases(
        self,
        query_ctx: Dict[str, object],
        failure_signature: str,
        top_k: int = 3,
    ) -> List[Dict]:
        """检索历史失败案例用于修复参考 - 对齐 MOA_Evo"""
        # 移除硬过滤：即使 failure_signature 是 UNKNOWN_FAILURE 也允许检索
        # 只要 task_family 匹配就可能被检索到

        scored = []
        query_family = str(query_ctx.get("task_family", "")).strip().lower()

        for case_id, case in self.store.episode_cases.items():
            score = 0.0

            # 1. failure_signature 匹配: 40%
            case_sig = case.get("failure_signature", "").lower()
            if case_sig == failure_signature.lower():
                score += 0.40
            elif failure_signature.lower() == "unknown_failure" and case_sig:
                # 对于 UNKNOWN_FAILURE，降低匹配要求，只要有 failure_signature 就行
                score += 0.15

            # 2. task_family 匹配: 25%
            case_family = str(case.get("task_family", "")).strip().lower()
            if query_family and query_family == case_family:
                score += 0.25
            elif not query_family:
                # 如果没有指定 task_family，只要 case 有 failure_signature 就给基础分
                score += 0.10

            # 3. utility_score: 20%
            score += 0.20 * case.get("utility_score", 0.5)

            # 4. recency: 15%
            use_count = case.get("use_count", 0)
            recency_bonus = 1.0 / (1.0 + use_count * 0.1)
            score += 0.15 * recency_bonus

            # 调整：降低失败案例的折扣从 0.3 改为 0.5（对齐 MOA_Evo）
            # 失败案例仍有价值，可以提供 repair_hints
            if not case.get("success_after_repair", False):
                score *= 0.5

            if score > 0.15:
                scored.append((score, case))

        scored.sort(key=lambda x: -x[0])
        return [case for _, case in scored[:top_k]]

    def retrieve_for_all_proposers(
        self,
        query_ctx: Dict[str, object],
        top_k_per: int = 2,
    ) -> Dict[str, List[Any]]:
        """差异化检索：每个Proposer获取不同类型的skill - 对齐 MOA_Evo 风格
        - Proposer_A: plan_templates (证据驱动)
        - Proposer_B: procedural_skills (分步推理)
        - Proposer_C: failure_guards (保守验证)
        """
        return {
            "Proposer_A": self.retrieve_plan_templates(query_ctx, stage="planner", top_k=top_k_per),
            "Proposer_B": self.retrieve_procedural_skills(query_ctx, stage="planner", top_k=top_k_per),
            "Proposer_C": self.retrieve_failure_guards(query_ctx, stage="planner", top_k=top_k_per),
        }

    def retrieve_repair_bundle(
        self,
        query_ctx: Dict[str, object],
        failure_signature: str,
        verifier_feedback: str = "",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """检索完整的修复bundle（与MOA_Evo一致）"""
        operators = self.retrieve_repair_operators(query_ctx, failure_signature, top_k=top_k)
        guards = self.retrieve_failure_guards(query_ctx, stage="repair", top_k=4)
        episode_cases = self.retrieve_episode_cases(query_ctx, failure_signature, top_k=2)

        return {
            "failure_signature": failure_signature,
            "primary_operator": operators[0] if operators else None,
            "supporting_operators": operators[1:3] if len(operators) > 1 else [],
            "repair_guards": guards,
            "verifier_feedback": verifier_feedback,
            "episode_cases": episode_cases,
        }
