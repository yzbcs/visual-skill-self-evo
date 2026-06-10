from __future__ import annotations

from typing import Dict, List

from .retrieval import MemoryRetriever


class ContextCompiler:
    """将检索到的技能编译为 Proposer 可用的 prompt 片段"""

    def __init__(self, retriever: MemoryRetriever):
        self.retriever = retriever

    def build_planner_context(self, query_ctx: Dict[str, object]) -> Dict[str, object]:
        templates = self.retriever.retrieve_plan_templates(query_ctx, top_k=3)
        skills = self.retriever.retrieve_procedural_skills(
            {**query_ctx, "stage": "planner"}, stage="planner", top_k=3,
        )
        guards = self.retriever.retrieve_failure_guards(
            {**query_ctx, "stage": "planner"}, stage="planner", top_k=5,
        )
        episodes = self.retriever.retrieve_episode_cases(
            {**query_ctx, "stage": "planner"}, stage="planner", top_k=2,
            exclude_task_id=str(query_ctx.get("task_id", "")) or None,
        )
        return {
            "task_summary": query_ctx.get("user_goal_signature", {}),
            "active_plan_templates": templates,
            "active_procedural_skills": skills,
            "active_failure_guards": guards,
            "episodic_exemplars": episodes[:2],
        }

    def compile_for_planner(self, skills: List[object]) -> str:
        """将检索到的技能列表编译为 Proposer prompt 片段"""
        fragments = []
        for skill in skills:
            name = getattr(skill, "name", "")
            steps = getattr(skill, "procedure_steps", [])
            guards_text = ""
            if hasattr(skill, "anti_pattern"):
                guards_text = f"  避免模式: {skill.anti_pattern}\n"
                if getattr(skill, "constraint", ""):
                    guards_text += f"  约束: {skill.constraint}\n"
            tool_guidance = getattr(skill, "tool_guidance", None)

            parts = [f"技能: {name}"]
            if steps:
                parts.append("步骤:")
                for i, step in enumerate(steps[:6], 1):
                    if str(step).strip():
                        parts.append(f"  {i}. {step}")
            if guards_text:
                parts.append(guards_text.rstrip())
            if tool_guidance:
                parts.append(f"工具指导: {tool_guidance}")
            fragments.append("\n".join(parts))

        return "\n\n".join(fragments) if fragments else ""

    def build_repair_context(
        self,
        query_ctx: Dict[str, object],
        failure_signature: str,
        verifier_feedback: str,
    ) -> Dict[str, object]:
        operators = self.retriever.retrieve_repair_operators(
            {**query_ctx, "stage": "repair"}, failure_signature, top_k=3,
        )
        guards = self.retriever.retrieve_failure_guards(
            {**query_ctx, "stage": "repair"}, stage="repair", top_k=4,
        )
        exemplars = self.retriever.retrieve_episode_cases(
            {**query_ctx, "stage": "repair"}, stage="repair", top_k=1,
            exclude_task_id=str(query_ctx.get("task_id", "")) or None,
        )
        primary_operator = operators[0] if operators else None
        return {
            "failure_signature": failure_signature,
            "primary_operator": primary_operator,
            "supporting_operators": operators[1:3] if len(operators) > 1 else [],
            "patch_rules": list(dict.fromkeys((primary_operator.patch_rules if primary_operator else [])))[:6],
            "must_preserve": list(dict.fromkeys((primary_operator.must_preserve if primary_operator else [])))[:6],
            "forbidden_patterns": list(dict.fromkeys((primary_operator.forbidden_patterns if primary_operator else [])))[:6],
            "repair_guards": guards,
            "verifier_feedback": verifier_feedback,
            "repair_exemplar": exemplars[0] if exemplars else None,
        }
