"""
Evolution Runner - 多轮进化器
负责多轮迭代的技能进化
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from moa_visual.batch import BatchTask, BatchProgress
from moa_visual.batch.batch_runner import BatchRunner
from moa_visual.memory import MemoryStore
from moa_visual.memory.retriever import MemoryRetriever
from moa_visual.memory.gatekeeper import Gatekeeper
from moa_visual.memory.writer import SkillWriter
from moa_visual.memory.schema import ProceduralSkill, FailureGuard, RepairOperator
from moa_visual.memory.promotion import apply_decay, promote_skill
from moa_visual.analyst import SuccessAnalyst, ErrorAnalyst
from moa_visual.trace import TraceCollector


@dataclass
class EvolutionResult:
    """进化结果"""
    rounds: List[Dict] = field(default_factory=list)
    total_tasks: int = 0
    final_stats: Dict[str, Any] = field(default_factory=dict)


class EvolutionRunner:
    """多轮进化器 - 对齐 MOA_Evo 的 EvoEvaluator"""

    def __init__(
        self,
        model: str = "qwen3-vl-flash",
        max_rounds: int = 3,
        store_dir: str = None,
    ):
        # 共享的技能库（单例）
        self.store = MemoryStore.get_instance(store_dir)
        self.retriever = MemoryRetriever(self.store)
        self.gatekeeper = Gatekeeper()
        self.writer = SkillWriter(self.store)

        # Batch Runner
        self.batch_runner = BatchRunner(model=model)

        # 进化参数
        self.max_rounds = max_rounds
        self.model = model

        # 进化结果
        self.rounds: List[Dict] = []

    def evolve(
        self,
        tasks: List[BatchTask],
        verbose: bool = True,
        progress_callback: Optional[Callable] = None,
    ) -> EvolutionResult:
        """
        进化主循环

        Args:
            tasks: 任务列表
            verbose: 是否打印详细信息
            progress_callback: 进度回调

        Returns:
            EvolutionResult: 进化结果
        """
        total_tasks = len(tasks)
        print(f"\n{'='*60}")
        print(f"Evolution Start: {total_tasks} tasks, max {self.max_rounds} rounds")
        print(f"{'='*60}")

        all_task_results = []
        skill_library_snapshots = []

        for round_num in range(1, self.max_rounds + 1):
            round_start_time = time.time()

            # 打印技能库状态
            lib_stats_before = self.store.get_stats()
            print(f"\n{'='*60}")
            print(f"Round {round_num}")
            print(f"Skills before: {lib_stats_before}")
            print(f"{'='*60}")

            # 运行一轮
            round_result = self._run_round(
                tasks=tasks,
                round_num=round_num,
                verbose=verbose,
            )

            # 收集本轮结果
            all_task_results.extend(round_result)

            # 收集轨迹，提取 patches
            self._consolidate_round(
                round_result=round_result,
                round_num=round_num,
                verbose=verbose,
            )

            # 衰减
            apply_decay(self.store)

            lib_stats_after = self.store.get_stats()
            round_elapsed = time.time() - round_start_time

            # 构建 round 结果
            round_success_count = sum(1 for r in round_result if r.get("is_correct"))
            round_summary = {
                "round": round_num,
                "tasks": total_tasks,
                "success_count": round_success_count,
                "failed_count": len(round_result) - round_success_count,
                "success_rate": round_success_count / total_tasks if total_tasks > 0 else 0,
                "skill_library_before": lib_stats_before,
                "skill_library_after": lib_stats_after,
                "elapsed_seconds": round_elapsed,
                "task_results": round_result,
            }
            self.rounds.append(round_summary)

            if verbose:
                print(f"\nRound {round_num} summary:")
                print(f"  Success: {round_summary['success_count']}/{total_tasks} ({round_summary['success_rate']:.2%})")
                print(f"  Skills after: {lib_stats_after}")
                print(f"  Time: {round_elapsed:.1f}s")

            # 回调
            if progress_callback:
                progress_callback(round_num, round_summary)

        # 最终结果
        final_stats = {
            "total_rounds": len(self.rounds),
            "total_tasks": total_tasks,
            "final_success_count": sum(1 for r in all_task_results if r.get("is_correct")),
            "final_success_rate": sum(1 for r in all_task_results if r.get("is_correct")) / total_tasks if total_tasks > 0 else 0,
            "skill_library_final": self.store.get_stats(),
        }

        return EvolutionResult(
            rounds=self.rounds,
            total_tasks=total_tasks,
            final_stats=final_stats,
        )

    def _run_round(
        self,
        tasks: List[BatchTask],
        round_num: int,
        verbose: bool = True,
    ) -> List[Dict]:
        """
        运行一轮 - 类似 MOA_Evo 的 run_round()
        """
        # 使用 BatchRunner 运行所有任务
        progress = self.batch_runner.run(
            tasks=tasks,
            resume=False,  # 每轮都是新跑
            verbose=verbose,
        )

        # 收集任务结果
        task_results = []
        for task_data in progress.results:
            task_results.append({
                "task_id": task_data.get("task_id"),
                "question": task_data.get("question"),
                "ground_truth": task_data.get("ground_truth"),
                "is_correct": task_data.get("is_correct", False),
                "answer": task_data.get("answer", ""),
                "status": task_data.get("status"),
                "trace_id": task_data.get("trace_id"),
            })

        return task_results

    def _consolidate_round(
        self,
        round_result: List[Dict],
        round_num: int,
        verbose: bool = True,
    ):
        """
        收集轨迹，提取 patches，合并到技能库
        对齐 MOA_Evo 的 _consolidate_patches()
        """
        # 加载轨迹，分析失败任务
        all_patches = []

        for task_result in round_result:
            if not task_result.get("is_correct"):
                # 分析失败轨迹
                patches = self._extract_patches_from_trajectory(
                    task_id=task_result.get("task_id"),
                    trace_id=task_result.get("trace_id"),
                    outcome="failure",
                )
                all_patches.extend(patches)

        if verbose and all_patches:
            print(f"\n[Evolution] Collected {len(all_patches)} patches from Round {round_num}")

        # 合并 patches
        if all_patches:
            consolidated_count = self._consolidate_patches(all_patches, verbose=verbose)
            if verbose:
                print(f"[Evolution] Consolidated {consolidated_count} skills")

    def _extract_patches_from_trajectory(
        self,
        task_id: str,
        trace_id: str,
        outcome: str,
    ) -> List[Dict]:
        """
        从轨迹提取 patches
        对齐 MOA_Evo 的 _extract_patches_from_trajectory_moa()
        """
        # 加载轨迹
        trace_path = Path(__file__).parent.parent / "data" / "traces" / f"{trace_id}.json"
        if not trace_path.exists():
            return []

        with open(trace_path, 'r', encoding='utf-8') as f:
            trace_data = json.load(f)

        # 使用 ErrorAnalyst 分析
        analyst = ErrorAnalyst(model=self.model)
        from moa_visual.memory.schema import VisualReasoningTrace
        trace = VisualReasoningTrace(
            task_id=trace_data.get("task_id", ""),
            task_family=trace_data.get("task_family", "general"),
            question=trace_data.get("question", ""),
            proposals=trace_data.get("proposals", []),
            aggregator_output=trace_data.get("aggregator_output", {}),
            final_answer=trace_data.get("final_answer", ""),
            ground_truth=trace_data.get("ground_truth", ""),
            outcome=outcome,
            failure_signature=trace_data.get("failure_signature"),
        )

        analyst_output = analyst.analyze(trace)

        # 构建 patch
        if analyst_output:
            return [{
                "analyst_type": analyst_output.get("analyst_type", "error"),
                "task_id": task_id,
                "outcome": outcome,
                "analyst_output": analyst_output,
                "trace": trace_data,
            }]

        return []

    def _consolidate_patches(
        self,
        patches: List[Dict],
        verbose: bool = True,
    ) -> int:
        """
        合并 patches 到技能库
        对齐 MOA_Evo 的 _consolidate_patches()
        """
        consolidated_count = 0

        for patch in patches:
            analyst_output = patch.get("analyst_output", {})
            outcome = patch.get("outcome", "failure")

            # Gatekeeper 判断
            gate_result = self.gatekeeper.should_write(
                analyst_output,
                task_outcome=outcome,
            )

            if gate_result.get("decision") == "accept":
                # 确定技能类型
                skill_type = "procedural_skill" if outcome == "success" else "repair_operator"

                # 写入技能库
                try:
                    task_family = patch.get("trace", {}).get("task_family", "")
                    extracted = self.writer.write(
                        analyst_output,
                        trace_id=patch.get("task_id", ""),
                        task_family=task_family,
                    )
                    # writer.write() 返回 List[object]，需要遍历晋升
                    if extracted:
                        for skill in extracted:
                            promote_skill(
                                self.store,
                                skill.memory_id,
                                success=(outcome == "success"),
                            )
                        consolidated_count += len(extracted)
                        if verbose:
                            for skill in extracted:
                                print(f"  [Writer] Wrote skill: {skill.memory_id}")
                except Exception as e:
                    if verbose:
                        print(f"  [Writer] Failed to write: {e}")

        return consolidated_count

    def save_checkpoint(self, output_path: str) -> bool:
        """
        保存检查点
        """
        checkpoint_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rounds": self.rounds,
            "skill_library": self.store.export_items(),
            "config": {
                "max_rounds": self.max_rounds,
                "model": self.model,
            },
        }

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f"[Evolution] Failed to save checkpoint: {e}")
            return False

    @classmethod
    def restore_from_checkpoint(cls, checkpoint_path: str) -> "EvolutionRunner":
        """
        从检查点恢复
        """
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)

        # 创建新的 runner
        config = checkpoint_data.get("config", {})
        runner = cls(
            model=config.get("model", "qwen3-vl-flash"),
            max_rounds=config.get("max_rounds", 3),
        )

        # 恢复技能库
        if "skill_library" in checkpoint_data:
            runner.store.clear()
            runner.store.load_from_export(checkpoint_data["skill_library"])

        # 恢复 rounds
        runner.rounds = checkpoint_data.get("rounds", [])

        return runner


def run_evolution_from_tasks(
    tasks: List[Dict],
    max_rounds: int = 3,
    model: str = "qwen3-vl-flash",
    output_path: Optional[str] = None,
    verbose: bool = True,
) -> EvolutionResult:
    """
    便捷函数：从任务列表运行进化

    Args:
        tasks: 任务列表 (dict with question, image_path, ground_truth, etc.)
        max_rounds: 最大轮数
        model: 模型名
        output_path: 检查点保存路径
        verbose: 是否打印详细信息

    Returns:
        EvolutionResult: 进化结果
    """
    # 转换为 BatchTask
    batch_tasks = []
    for i, task in enumerate(tasks):
        bt = BatchTask(
            task_id=task.get("task_id", f"task_{i}"),
            question=task.get("question", ""),
            image_path=task.get("image_path"),
            ground_truth=task.get("ground_truth", ""),
            task_family=task.get("task_family", "general"),
        )
        batch_tasks.append(bt)

    # 创建 runner
    runner = EvolutionRunner(
        model=model,
        max_rounds=max_rounds,
    )

    # 运行进化
    result = runner.evolve(batch_tasks, verbose=verbose)

    # 保存检查点
    if output_path:
        runner.save_checkpoint(output_path)

    return result
