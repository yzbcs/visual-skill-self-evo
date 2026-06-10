"""
Skill Writer - 技能写入 (MOA_Evo 风格)

根据 memory_type 使用 migrate_skill() 分发技能到不同桶：
- plan_seed → PlanTemplate + FailureGuard + ProceduralSkill
- repair_case → FailureGuard + RepairOperator
"""

from __future__ import annotations

import uuid
from typing import Dict, Any, Optional, List

from .schema import (
    VisualReasoningSkill,
)
from .store import MemoryStore
from .migration import migrate_skill


class SkillWriter:
    """技能写入器 (MOA_Evo 迁移风格)"""

    def __init__(self, store: MemoryStore):
        self.store = store

    def write(
        self,
        analyst_output: Dict[str, Any],
        trace_id: str = "",
        task_family: str = "",
    ) -> List[VisualReasoningSkill]:
        """
        将Analyst输出写入为结构化技能，并分发到对应桶

        Args:
            analyst_output: Analyst分析结果
            trace_id: 关联的轨迹ID
            task_family: 任务家族

        Returns:
            迁移后的技能对象列表
        """
        memory_type = analyst_output.get("memory_type", "plan_seed")
        memory_id = analyst_output.get("memory_id") or f"{memory_type}_{uuid.uuid4().hex[:8]}"

        # 去重检查：如果存在相似 trigger 的技能，更新 source_patches
        trigger = analyst_output.get("trigger", "")
        if trigger:
            existing = self._find_by_trigger(trigger)
            if existing:
                if hasattr(existing, 'source_patches') and trace_id:
                    if trace_id not in existing.source_patches:
                        existing.source_patches.append(trace_id)
                        self.store.save_object(existing)
                # 返回已有的技能（已经是迁移后的对象）
                return [existing]

        # 构建 VisualReasoningSkill 基类对象
        base_skill = self._build_base_skill(analyst_output, memory_id, trace_id, task_family)

        # 使用 migrate_skill() 分发到对应桶
        migrated = migrate_skill(base_skill, task_family)

        # 保存所有迁移后的对象
        for obj in migrated:
            self.store.save_object(obj)

        return migrated

    def _build_base_skill(
        self,
        analyst_output: Dict[str, Any],
        memory_id: str,
        trace_id: str,
        task_family: str,
    ) -> VisualReasoningSkill:
        """构建 VisualReasoningSkill 基类对象"""
        memory_type = analyst_output.get("memory_type", "plan_seed")
        task_family = task_family or analyst_output.get("task_family", "general")

        def _as_str(val):
            if isinstance(val, list):
                return "; ".join(str(v) for v in val)
            return str(val) if val else ""

        # 把 Analyst 顶层的 query_mistake/better_query 合并进 tool_guidance
        tool_guidance = dict(analyst_output.get("tool_guidance", {}))
        query_mistake = analyst_output.get("query_mistake", "")
        better_query = analyst_output.get("better_query", "")
        if query_mistake:
            tool_guidance["query_mistake"] = query_mistake
        if better_query:
            tool_guidance["better_query"] = better_query

        return VisualReasoningSkill(
            memory_id=memory_id,
            name=analyst_output.get("name", "Unnamed Skill"),
            trigger=_as_str(analyst_output.get("trigger", "")),
            failure_pattern=_as_str(analyst_output.get("failure_pattern", "")),
            failure_signature=_as_str(analyst_output.get("failure_signature", "")),
            action_rule=_as_str(analyst_output.get("action_rule", analyst_output.get("action", ""))),
            verification=_as_str(analyst_output.get("verification", "")),
            domain="visual_reasoning",
            memory_type=memory_type,
            source_patches=[trace_id] if trace_id else [],
            tool_guidance=tool_guidance,
            confidence=analyst_output.get("confidence", 0.5),
        )

    def _find_by_trigger(self, trigger: str) -> Optional[VisualReasoningSkill]:
        """根据 trigger 查找已存在的技能（检查所有桶）"""
        trigger_lower = trigger.lower()[:100]

        # 检查 plan_templates
        for template in self.store.plan_templates.values():
            if template.trigger and template.trigger.lower()[:100] == trigger_lower:
                return template

        # 检查 procedural_skills
        for skill in self.store.procedural_skills.values():
            if skill.trigger and skill.trigger.lower()[:100] == trigger_lower:
                return skill

        # 检查 failure_guards
        for guard in self.store.failure_guards.values():
            if guard.trigger and guard.trigger.lower()[:100] == trigger_lower:
                return guard

        # 检查 repair_operators
        for op in self.store.repair_operators.values():
            if op.trigger and op.trigger.lower()[:100] == trigger_lower:
                return op

        return None
