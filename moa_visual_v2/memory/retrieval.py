from __future__ import annotations

from typing import Dict, List, Optional

from .objects import EpisodeCase, FailureGuard, PlanTemplate, ProceduralSkill, RepairOperator
from .schema import normalize_failure_signature
from .scoring import hybrid_score
from .store import MemoryStore


class MemoryRetriever:
    def __init__(self, store: MemoryStore):
        self.store = store

    def _minimum_score(self, kind: str, *, exact_failure_match: bool = False) -> float:
        thresholds = {
            "plan_template": 0.45,
            "episode_case": 0.60,
            "failure_guard": 0.50,
            "procedural_skill": 0.50,
            "repair_operator": 0.60 if exact_failure_match else 0.75,
        }
        return thresholds.get(kind, 0.0)

    def retrieve_plan_templates(self, query_ctx: Dict[str, object], top_k: int = 3) -> List[PlanTemplate]:
        scored = []
        for item in self.store.plan_templates.values():
            if not item.active:
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=str(query_ctx.get("stage", "")),
                candidate_stage="planner",
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
                fallback_family=item.task_family,
            )
            if score < self._minimum_score("plan_template"):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_episode_cases(
        self,
        query_ctx: Dict[str, object],
        stage: Optional[str] = None,
        top_k: int = 3,
        exclude_task_id: Optional[str] = None,
        exclude_family_id: Optional[str] = None,
    ) -> List[EpisodeCase]:
        scored = []
        query_family = str(query_ctx.get("task_family", "")).strip().lower()
        for item in self.store.episode_cases.values():
            if not item.active:
                continue
            if exclude_task_id and item.task_id == exclude_task_id:
                continue
            if exclude_family_id and item.task_family == exclude_family_id:
                continue
            if query_family and str(item.task_family).strip().lower() != query_family:
                continue
            candidate_stage = item.failure_stage or stage or str(query_ctx.get("stage", ""))
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature={
                    "task_family": item.task_family,
                    "operation_family": item.operation_family,
                    "visual_features": item.sheet_signature,
                },
                stage=str(query_ctx.get("stage", "")),
                candidate_stage=candidate_stage,
                confidence=item.confidence,
                support_count=1,
                usage_count=item.usage_count,
                fallback_family=item.task_family,
            )
            if score < self._minimum_score("episode_case"):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_failure_guards(self, query_ctx: Dict[str, object], stage: str, top_k: int = 5) -> List[FailureGuard]:
        scored = []
        for item in self.store.failure_guards.values():
            if not item.active or item.stage != stage:
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=stage,
                candidate_stage=item.stage,
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
                harm_rate=item.harm_rate,
                conflict_penalty=min(len(item.conflict_keys), 5) / 5.0,
            )
            if score < self._minimum_score("failure_guard"):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_procedural_skills(self, query_ctx: Dict[str, object], stage: str, top_k: int = 3) -> List[ProceduralSkill]:
        scored = []
        for item in self.store.procedural_skills.values():
            if not item.active or item.stage != stage:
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
            if score < self._minimum_score("procedural_skill"):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_repair_operators(self, query_ctx: Dict[str, object], failure_signature: str, top_k: int = 3) -> List[RepairOperator]:
        scored = []
        normalized_signature = normalize_failure_signature(failure_signature)
        for item in self.store.repair_operators.values():
            if not item.active:
                continue
            match = 1.0 if normalized_signature and normalize_failure_signature(item.failure_signature) == normalized_signature else 0.0
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature={
                    "task_family": item.applicable_scope,
                    "operation_family": query_ctx.get("operation_family", []),
                },
                stage="repair",
                candidate_stage="repair",
                confidence=item.confidence,
                support_count=len(item.support_case_ids),
                usage_count=item.usage_count,
                failure_signature_match=match,
            )
            if score < self._minimum_score("repair_operator", exact_failure_match=match >= 1.0):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_for_proposers(self, query_ctx: Dict[str, object], top_k_per: int = 2) -> Dict[str, List]:
        """为所有 Proposer 检索技能，返回 {proposer_key: [skills]} 映射"""
        result = {}
        for proposer_key in ["Proposer_A", "Proposer_B", "Proposer_C"]:
            stage = "planner"
            skills = self.retrieve_procedural_skills(
                {**query_ctx, "stage": stage}, stage=stage, top_k=top_k_per
            )
            guards = self.retrieve_failure_guards(
                {**query_ctx, "stage": stage}, stage=stage, top_k=top_k_per
            )
            combined = list(skills) + list(guards)
            result[proposer_key] = combined[:top_k_per * 2]
        return result

    def retrieve_repair_bundle(
        self,
        query_ctx: Dict[str, object],
        failure_signature: str,
        top_k: int = 3,
    ) -> Dict[str, object]:
        """获取修复所需的所有资源"""
        operators = self.retrieve_repair_operators(
            {**query_ctx, "stage": "repair"}, failure_signature, top_k=top_k
        )
        guards = self.retrieve_failure_guards(
            {**query_ctx, "stage": "repair"}, stage="repair", top_k=3
        )
        episodes = self.retrieve_episode_cases(
            {**query_ctx, "stage": "repair"}, stage="repair", top_k=2,
            exclude_task_id=str(query_ctx.get("task_id", "")) or None,
        )
        return {
            "primary_operator": operators[0] if operators else None,
            "supporting_operators": operators[1:3] if len(operators) > 1 else [],
            "repair_guards": guards,
            "episode_cases": episodes,
        }
