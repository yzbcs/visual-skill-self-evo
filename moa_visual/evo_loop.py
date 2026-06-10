"""
Evo Loop - 三阶段闭环
Stage 1: 轨迹生成
Stage 2: Analyst Patches
Stage 3: Skill Consolidation
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Any, Optional, List

sys.path.insert(0, str(Path(__file__).parent.parent))

from moa_visual.proposers import (
    EvidenceProposer,
    DecomposeProposer,
    ConservativeProposer
)
from moa_visual.aggregator import VisualReasoningAggregator
from moa_visual.memory import (
    MemoryStore,
    MemoryRetriever,
    ContextCompiler,
    Gatekeeper,
    SkillWriter,
    promote_skill,
    apply_decay,
    ProceduralSkill,
    FailureGuard,
    RepairOperator,
)
from moa_visual.trace import TraceCollector
from moa_visual.analyst import SuccessAnalyst, ErrorAnalyst
from moa_visual.repair import RepairAgent
from moa_visual.verifier import FinalAnswerVerifier
from moa_visual.memory.schema import infer_failure_signature
from moa_visual.memory.migration import _infer_operation_family, _infer_visual_features
from utils.qwen_client import QwenClient


class VisualMoAEvo:
    """视觉推理 MoA + Evo 三阶段闭环系统"""

    def __init__(self, model: str = "qwen3-vl-flash", benchmark: str = None):
        self.model = model
        self.benchmark = benchmark
        self.verbose = True

        # Stage 1 组件（Proposer 需要支持 tool calling 的模型）- MOA_Evo 风格
        self.proposers = {
            "evidence": EvidenceProposer(model=model),        # 证据驱动
            "decompose": DecomposeProposer(model=model),     # 分步推理
            "conservative": ConservativeProposer(model=model), # 保守验证
        }
        self.aggregator = VisualReasoningAggregator(model=model)
        self.verifier = FinalAnswerVerifier()

        # Memory 系统（按benchmark分离）
        self.store = MemoryStore.get_instance(benchmark=benchmark)
        self.retriever = MemoryRetriever(self.store)
        self.compiler = ContextCompiler(self.retriever)
        self.gatekeeper = Gatekeeper()
        self.writer = SkillWriter(self.store)

        # Trace 收集（按benchmark分离）
        self.trace_collector = TraceCollector.get_instance(benchmark=benchmark)

        # Analyst 系统
        self.success_analyst = SuccessAnalyst(model=model)
        self.error_analyst = ErrorAnalyst(model=model)

        # Repair 系统
        self.repair_agent = RepairAgent(model=model, retriever=self.retriever)

        self.failure_classifier = QwenClient(model="qwen3-vl-flash")

        # 工具系统（懒加载，但线程安全）
        self._tool_registry = None
        self._tool_registry_lock = __import__('threading').Lock()

    @property
    def tool_registry(self):
        if self._tool_registry is None:
            with self._tool_registry_lock:
                if self._tool_registry is None:  # double-check
                    from tools import setup_tools
                    self._tool_registry = setup_tools()
        return self._tool_registry

    def run(
        self,
        question: str,
        image_path: Optional[str] = None,
        ground_truth: Optional[str] = None,
        task_family: str = "general",
        task_id: Optional[str] = None,
        use_skills: bool = True,
        verbose: bool = True,
        benchmark: str = None,
    ) -> Dict[str, Any]:
        """
        运行完整的 MoA + Evo 流程

        Returns:
            {
                "answer": str,
                "outcome": "success" | "failure",
                "trace_id": str,
                "used_repair": bool,
                "repaired_answer": Optional[str]
            }
        """
        # ========== Stage 1: Trajectory Generation ==========
        if verbose:
            print(f"\n{'='*60}")
            print(f"[Stage 1] 轨迹生成")
            print(f"{'='*60}")

        # 检索技能
        skills_context = ""
        retrieved_skill_ids = []  # 记录被检索到的技能ID，用于追踪usage
        if use_skills:
            query_ctx = {"task_family": task_family, "operation_family": _infer_operation_family(question), "visual_features": _infer_visual_features(question)}
            proposer_skills = self.retriever.retrieve_for_all_proposers(query_ctx, top_k_per=2)
            if any(proposer_skills.values()):
                skill_fragments = []
                for role, skills in proposer_skills.items():
                    if skills:
                        compiled = self.compiler.compile_for_planner(skills)
                        if compiled:
                            skill_fragments.append(compiled)
                        # 追踪技能使用
                        for skill in skills:
                            if hasattr(skill, 'memory_id'):
                                retrieved_skill_ids.append(skill.memory_id)
                skills_context = "\n".join(skill_fragments)
                if verbose:
                    total_skills = sum(len(s) for s in proposer_skills.values())
                    print(f"[技能检索] 匹配到 {total_skills} 个技能")

        # 角色名 → Proposer key 映射 - MOA_Evo 风格
        role_to_proposer_key = {
            "evidence": "Proposer_A",
            "decompose": "Proposer_B",
            "conservative": "Proposer_C",
        }

        # 并行运行3个Proposer
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _run_proposer(role, proposer):
            if verbose:
                print(f"[{role.upper()}] 正在分析...")
            tool_guidance = None
            proposer_key = role_to_proposer_key.get(role, "")
            if use_skills and proposer_key in proposer_skills and proposer_skills[proposer_key]:
                for skill in proposer_skills[proposer_key]:
                    tg = getattr(skill, 'tool_guidance', None)
                    if tg:
                        tool_guidance = tg
                        if verbose:
                            print(f"  [{role.upper()}] 检测到 tool_guidance: {tg}")
                        break
            result = proposer.run(
                question, image_path, skills_context,
                tool_guidance=tool_guidance,
                tool_registry=self.tool_registry if use_skills else None,
            )
            result["role"] = role
            if verbose:
                answer = result.get('answer', '')
                print(f"[{role.upper()}] 答案: {str(answer)[:80]}...")
            return result

        proposals = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            futures = {
                pool.submit(_run_proposer, role, proposer): role
                for role, proposer in self.proposers.items()
            }
            for future in as_completed(futures):
                proposals.append(future.result())

        # Aggregator 综合
        if verbose:
            print(f"\n[AGGREGATOR] 综合结论...")

        aggregated = self.aggregator.aggregate(proposals, question, image_path)

        if verbose:
            print(f"[AGGREGATOR] 共识答案: {aggregated.get('consensus_answer', '')}")
            print(f"[AGGREGATOR] 置信度: {aggregated.get('confidence', 0):.2f}")

        final_answer = aggregated.get("consensus_answer", "")

        # 验证答案
        is_correct = False
        if ground_truth:
            is_correct = self.verifier.verify(final_answer, ground_truth)

        # ========== Stage 2: Repair (if needed) ==========
        used_repair = False
        repaired_answer = None

        if not is_correct and ground_truth:
            if verbose:
                print(f"\n[REPAIR] 触发修复...")

            failure_sig = self._infer_failure(proposals, aggregated, question, ground_truth, final_answer)

            # 获取修复上下文（包含历史案例）
            query_ctx = {"task_family": task_family, "operation_family": _infer_operation_family(question), "visual_features": _infer_visual_features(question)}
            repair_bundle = self.retriever.retrieve_repair_bundle(
                query_ctx, failure_sig, top_k=3
            )
            episode_cases = repair_bundle.get("episode_cases", [])

            repair_result = self.repair_agent.repair(
                self._build_trace(task_id, task_family, question, proposals, aggregated, final_answer, ground_truth),
                failure_sig,
                skills=(repair_bundle.get("supporting_operators", []) +
                        ([repair_bundle.get("primary_operator")] if repair_bundle.get("primary_operator") else []) +
                        repair_bundle.get("repair_guards", [])),
                episode_cases=episode_cases,
            )

            if repair_result.get("success"):
                repaired_answer = repair_result.get("repaired_answer")
                if repaired_answer:
                    is_correct = self.verifier.verify(repaired_answer, ground_truth)
                    used_repair = True
                    if verbose:
                        print(f"[REPAIR] 修复后答案: {repaired_answer}")

                # 记录 episode_case（无论修复是否成功，不含答案防止泄漏）
                self._record_episode_case(
                    task_family=task_family,
                    failure_sig=failure_sig,
                    repair_actions=repair_result.get("repair_steps", []),
                    success=is_correct,
                    trace_id=task_id or f"task_{hash(question) % 1000000}",
                )

        outcome = "success" if is_correct else "failure"

        # 构建推理链
        reasoning_trace = []
        for p in proposals:
            reasoning_trace.append({
                "role": p.get("role", ""),
                "answer": p.get("answer", ""),
                "steps": p.get("reasoning_steps", []),
                "observation": p.get("observation", ""),
            })

        # ========== 收集轨迹 ==========
        # 提取 Proposer 中的 tool_calls
        all_tool_calls = []
        for p in proposals:
            all_tool_calls.extend(p.get("tool_calls", []))

        trace = self.trace_collector.collect(
            task_id=task_id or f"task_{hash(question) % 1000000}",
            task_family=task_family,
            question=question,
            proposals=proposals,
            aggregator_output=aggregated,
            tool_calls=all_tool_calls,
            final_answer=repaired_answer if used_repair else final_answer,
            ground_truth=ground_truth or "",
            reasoning_trace=reasoning_trace,
        )

        # ========== Stage 2: Analyst Patches ==========
        if verbose:
            print(f"\n[Stage 2] Analyst Patches")

        analyst_output = None
        if outcome == "success":
            analyst_output = self.success_analyst.analyze(trace)
        else:
            analyst_output = self.error_analyst.analyze(trace)

        if verbose and analyst_output:
            print(f"[Analyst] 类型: {analyst_output.get('analyst_type', 'N/A')}")
            print(f"[Analyst] 置信度: {analyst_output.get('confidence', 0):.2f}")

        # 失败时：从 Analyst 结果提取 failed_trace 和 repair_hints
        if outcome == "failure" and analyst_output and "error" not in analyst_output:
            failed_trace = analyst_output.get("failure_pattern", "")
            repair_hints = analyst_output.get("root_cause", "")

            # 更新最新的 EpisodeCase（使用刚创建的 case_id）
            # 注意：这个更新需要找到对应的 case
            latest_case = self._get_latest_episode_case(trace.task_id)
            if latest_case:
                latest_case["failed_trace"] = failed_trace
                latest_case["repair_hints"] = repair_hints
                self.store.save_episode_case(latest_case)

        # ========== Stage 3: Skill Consolidation ==========
        if verbose:
            print(f"\n[Stage 3] Skill Consolidation")

        extracted_skills = []
        if analyst_output and "error" not in analyst_output:
            # Gatekeeper 检查
            gate_result = self.gatekeeper.should_write(analyst_output, task_outcome=outcome)

            if gate_result.get("decision") == "accept":
                # memory_type 决定分发到哪个桶
                memory_type = analyst_output.get("memory_type", "plan_seed")
                if not memory_type:
                    memory_type = "plan_seed" if outcome == "success" else "repair_case"
                analyst_output["memory_type"] = memory_type

                # 调用 writer.write() 会自动分发到对应桶
                written = self.writer.write(
                    analyst_output, trace.task_id,
                    task_family=task_family,
                )
                if written:
                    extracted_skills = written if isinstance(written, list) else [written]
                    if verbose:
                        print(f"[Skill] 写入成功: {len(extracted_skills)} 个技能")
                        for obj in extracted_skills:
                            print(f"  - {type(obj).__name__}: {obj.memory_id}")
                else:
                    if verbose:
                        print(f"[Skill] 写入失败")
            else:
                if verbose:
                    print(f"[Gatekeeper] 拒绝写入: {gate_result.get('reason')}")

        # 晋升所有迁移后的技能
        for skill in extracted_skills:
            promote_skill(self.store, skill.memory_id, success=(outcome == "success"))

        # 定期衰减
        apply_decay(self.store)

        # ========== 结果 ==========
        result = {
            "answer": repaired_answer if used_repair else final_answer,
            "outcome": outcome,
            "trace_id": trace.task_id,
            "used_repair": used_repair,
            "repaired_answer": repaired_answer if used_repair else None,
            "is_correct": is_correct,
        }

        if verbose:
            print(f"\n{'='*60}")
            print(f"最终答案: {result['answer']}")
            print(f"正确答案: {ground_truth}")
            print(f"结果: {'✅ 正确' if is_correct else '❌ 错误'}")
            if used_repair:
                print(f"修复: 是 (原始答案: {final_answer})")
            print(f"{'='*60}\n")

        return result

    def _infer_failure(
        self,
        proposals: List[Dict[str, Any]],
        aggregator_output: Dict[str, Any],
        question: str = "",
        ground_truth: str = "",
        final_answer: str = "",
    ) -> str:
        """
        推断失败类型 - 使用 LLM 分类 + 规则回退
        对齐 MOA_Evo 的实现
        """
        return infer_failure_signature(
            question=question,
            ground_truth=ground_truth,
            final_answer=final_answer,
            proposals=proposals,
            aggregator_output=aggregator_output,
            llm_client=self.failure_classifier,
        )

    def _build_trace(
        self,
        task_id: str,
        task_family: str,
        question: str,
        proposals: List[Dict[str, Any]],
        aggregator_output: Dict[str, Any],
        final_answer: str,
        ground_truth: str,
    ):
        """构建轨迹对象"""
        from moa_visual.memory.schema import VisualReasoningTrace

        return VisualReasoningTrace(
            task_id=task_id or f"task_{hash(question) % 1000000}",
            task_family=task_family,
            question=question,
            proposals=proposals,
            aggregator_output=aggregator_output,
            final_answer=final_answer,
            ground_truth=ground_truth,
            outcome="failure" if not self.verifier.verify(final_answer, ground_truth) else "success",
            failure_signature=self._infer_failure(
                proposals, aggregator_output, question, ground_truth, final_answer
            ),
        )

    def _record_episode_case(
        self,
        task_family: str,
        failure_sig: str,
        repair_actions: List[str],
        success: bool,
        trace_id: str,
        failed_trace: str = "",
        repair_hints: str = "",
    ) -> None:
        """记录失败案例到 episode_cases（不含答案，防止泄漏）"""
        import time
        case_id = f"case_{trace_id}_{int(time.time() * 1000)}"
        case = {
            "case_id": case_id,
            "task_family": task_family,
            "failure_signature": failure_sig or "unknown",
            "failed_trace": failed_trace,
            "repair_hints": repair_hints,
            "repair_actions": repair_actions,
            "verifier_feedback": "",
            "success_after_repair": success,
            "created_at": time.time(),
            "use_count": 0,
            "utility_score": 0.5 if success else 0.0,
            "source_trace_id": trace_id,
        }
        self.store.save_episode_case(case)
        if self.verbose:
            print(f"[EpisodeCase] recorded: {case_id}")

    def _get_latest_episode_case(self, trace_id: str) -> Optional[Dict]:
        """获取最新的 episode case"""
        cases = self.store.episode_cases
        if not cases:
            return None
        # 找到 source_trace_id 匹配的 case
        for case in cases.values():
            if case.get("source_trace_id") == trace_id:
                return case
        return None


def run_visual_moa_evo(
    question: str,
    image_path: Optional[str] = None,
    ground_truth: Optional[str] = None,
    task_family: str = "general",
    model: str = "qwen3-vl-flash",
    verbose: bool = True,
) -> Dict[str, Any]:
    """便捷函数：运行视觉推理 MoA + Evo"""
    evo = VisualMoAEvo(model=model)
    return evo.run(
        question=question,
        image_path=image_path,
        ground_truth=ground_truth,
        task_family=task_family,
        verbose=verbose,
    )


if __name__ == "__main__":
    # 测试
    result = run_visual_moa_evo(
        question="If one removes some 1x1x1 cubes from a 5x5x5 cube, you obtain the solid shown. How many little cubes have been removed? Options: [36, 48, 64, 76]",
        ground_truth="64",
        task_family="geometry",
        verbose=True
    )
    print(f"结果: {result}")
