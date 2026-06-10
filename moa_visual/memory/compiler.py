"""
Context Compiler - 技能上下文编译
"""

from __future__ import annotations

from typing import Dict, List, Any

from .schema import ProceduralSkill, FailureGuard, RepairOperator
from .retriever import MemoryRetriever


class ContextCompiler:
    """上下文编译器 - 将技能编译为LLM可读的prompt片段"""

    def __init__(self, retriever: MemoryRetriever):
        self.retriever = retriever

    def has_tool_guidance(self, skills: List) -> bool:
        """检查技能列表中是否有任何技能包含 tool_guidance"""
        return any(
            getattr(s, 'tool_guidance', None) and s.tool_guidance
            for s in skills
        )

    def compile_for_planner(self, skills: List) -> str:
        """为Planner编译技能上下文"""
        if not skills:
            return ""

        sections = ["[PLANNING MEMORY]", ""]

        for skill in skills:
            sections.append(f"- {skill.name}")
            # 核心内容：触发条件 + 动作规则 + 验证
            if getattr(skill, 'trigger', ''):
                sections.append(f"  when: {skill.trigger}")
            if getattr(skill, 'action_rule', ''):
                sections.append(f"  action: {skill.action_rule}")
            if getattr(skill, 'verification', ''):
                sections.append(f"  verify: {skill.verification}")
            # ProceduralSkill: steps
            if getattr(skill, 'procedure_steps', None):
                sections.append(f"  steps: {' | '.join(skill.procedure_steps[:3])}")
            # FailureGuard: anti_pattern + constraint
            if getattr(skill, 'anti_pattern', ''):
                sections.append(f"  avoid: {skill.anti_pattern}")
            if getattr(skill, 'constraint', ''):
                sections.append(f"  enforce: {skill.constraint}")
            if getattr(skill, 'rationale', ''):
                sections.append(f"  rationale: {skill.rationale}")
            # ProceduralSkill 特定字段
            if getattr(skill, 'applicability_checks', None):
                sections.append(f"  apply when: {' | '.join(skill.applicability_checks[:2])}")
            if getattr(skill, 'forbidden_patterns', None):
                sections.append(f"  avoid patterns: {' | '.join(skill.forbidden_patterns[:2])}")
            # Tool guidance
            if getattr(skill, 'tool_guidance', None) and skill.tool_guidance:
                tg = skill.tool_guidance
                sections.append(f"  [TOOL GUIDANCE]")
                if tg.get('when_to_use'):
                    sections.append(f"    when: {tg['when_to_use']}")
                if tg.get('how_to_use'):
                    for i, step in enumerate(tg['how_to_use'], 1):
                        sections.append(f"    step {i}: {step}")
                if tg.get('tools'):
                    sections.append(f"    available tools: {', '.join(tg['tools'])}")
            sections.append("")

        return "\n".join(sections)

    def compile_for_executor(self, skills: List) -> str:
        """为Executor编译技能上下文"""
        if not skills:
            return ""

        sections = ["[EXECUTION MEMORY]", ""]

        for skill in skills:
            sections.append(f"- {skill.name}")
            # 核心内容
            if getattr(skill, 'trigger', ''):
                sections.append(f"  when: {skill.trigger}")
            if getattr(skill, 'action_rule', ''):
                sections.append(f"  action: {skill.action_rule}")
            if getattr(skill, 'verification', ''):
                sections.append(f"  verify: {skill.verification}")
            # ProceduralSkill: steps
            if getattr(skill, 'procedure_steps', None):
                sections.append(f"  procedure: {' | '.join(skill.procedure_steps)}")
            # FailureGuard
            if getattr(skill, 'anti_pattern', ''):
                sections.append(f"  anti-pattern: {skill.anti_pattern}")
            if getattr(skill, 'constraint', ''):
                sections.append(f"  constraint: {skill.constraint}")
            # ProceduralSkill 特定字段
            if getattr(skill, 'invariants', None):
                sections.append(f"  invariants: {' | '.join(skill.invariants)}")
            if getattr(skill, 'postchecks', None):
                sections.append(f"  postchecks: {' | '.join(skill.postchecks)}")
            sections.append("")

        return "\n".join(sections)

    def compile_for_repair(
        self,
        guards: List[FailureGuard],
        operators: List[RepairOperator],
        failure_signature: str = "",
        episode_cases: List[Dict] = None,
    ) -> str:
        """为Repair编译技能上下文（与MOA_Evo一致）"""
        sections = ["[REPAIR MEMORY]", ""]

        if failure_signature:
            sections.append(f"Failure signature: {failure_signature}")
            sections.append("")

        # 1. Episode Cases (历史修复案例)
        # 注意：EpisodeCase 不记录答案（防止答案泄漏）
        if episode_cases:
            sections.append("[HISTORIC REPAIR CASES]")
            for i, case in enumerate(episode_cases[:2], 1):
                sections.append(f"\nCase {i}:")
                sections.append(f"  Task family: {case.get('task_family', 'unknown')}")
                failed_trace = case.get('failed_trace', '')
                if failed_trace:
                    sections.append(f"  Failed trace: {failed_trace[:200]}")
                repair_hints = case.get('repair_hints', '')
                if repair_hints:
                    sections.append(f"  Repair hints: {repair_hints[:200]}")
                sections.append(f"  Repair actions: {' | '.join(case.get('repair_actions', [])[:3])}")
                sections.append(f"  Outcome: {'SUCCESS' if case.get('success_after_repair') else 'FAILED'}")
            sections.append("")

        # 2. Failure Guards
        if guards:
            sections.append("[FAILURE GUARDS]")
            for guard in guards:
                sections.append(f"- {guard.name}: avoid {guard.anti_pattern}")
                if guard.constraint:
                    sections.append(f"  enforce: {guard.constraint}")
            sections.append("")

        # 3. Repair Operators
        if operators:
            sections.append("[REPAIR OPERATORS]")
            for op in operators:
                sections.append(f"- {op.name}")
                if op.repair_actions:
                    sections.append(f"  actions: {' | '.join(op.repair_actions[:3])}")
                if op.verification_steps:
                    sections.append(f"  verify: {' | '.join(op.verification_steps[:2])}")
            sections.append("")

        return "\n".join(sections)

    def build_planner_context(self, query_ctx: Dict[str, object]) -> Dict[str, Any]:
        """构建Planner上下文"""
        skills = self.retriever.retrieve_procedural_skills(query_ctx, stage="planner", top_k=3)
        guards = self.retriever.retrieve_failure_guards(query_ctx, stage="planner", top_k=3)

        return {
            "active_procedural_skills": skills,
            "active_failure_guards": guards,
            "compiled_memory": self.compile_for_planner(skills),
        }

    def build_executor_context(self, query_ctx: Dict[str, object], current_subgoal: str = "") -> Dict[str, Any]:
        """构建Executor上下文"""
        skills = self.retriever.retrieve_procedural_skills(query_ctx, stage="executor", top_k=3)

        return {
            "active_procedural_skills": skills,
            "compiled_memory": self.compile_for_executor(skills),
        }

    def build_repair_context(
        self,
        query_ctx: Dict[str, object],
        failure_signature: str,
        verifier_feedback: str = "",
    ) -> Dict[str, Any]:
        """构建Repair上下文"""
        guards = self.retriever.retrieve_failure_guards(query_ctx, stage="repair", top_k=3)
        operators = self.retriever.retrieve_repair_operators(query_ctx, failure_signature, top_k=3)

        return {
            "active_failure_guards": guards,
            "active_repair_operators": operators,
            "failure_signature": failure_signature,
            "compiled_memory": self.compile_for_repair(guards, operators, failure_signature),
        }
