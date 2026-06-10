"""
EvoBenchmarkRunner - 主接口，处理选定错题的迭代运行和结果对比
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from moa_visual.batch import BatchTask, BatchProgress
from moa_visual.batch.progress import ProgressManager
from moa_visual.evo_loop import VisualMoAEvo
from moa_visual.memory import MemoryStore


@dataclass
class RoundResult:
    """单轮结果"""
    round_num: int
    total: int
    success: int
    failed: int
    accuracy: float
    skill_count: int
    used_skills_count: int
    batch_id: str
    duration_seconds: float
    task_results: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # 不序列化大型 task_results
        d["task_results"] = "..."  # 简化表示
        return d


@dataclass
class EvolutionReport:
    """迭代报告"""
    benchmark: str
    task_ids: List[str]
    total_rounds: int
    rounds: List[RoundResult] = field(default_factory=list)
    initial_skill_count: int = 0
    final_skill_count: int = 0
    final_accuracy: float = 0.0
    best_round: int = 0
    best_accuracy: float = 0.0
    skill_progression: List[int] = field(default_factory=list)
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "task_ids": self.task_ids,
            "total_rounds": self.total_rounds,
            "rounds": [r.to_dict() for r in self.rounds],
            "initial_skill_count": self.initial_skill_count,
            "final_skill_count": self.final_skill_count,
            "final_accuracy": self.final_accuracy,
            "best_round": self.best_round,
            "best_accuracy": self.best_accuracy,
            "skill_progression": self.skill_progression,
            "created_at": self.created_at,
        }

    def print_summary(self) -> str:
        """打印报告摘要"""
        lines = [
            f"\n{'='*60}",
            f"EvoBenchmarkRunner 迭代报告",
            f"{'='*60}",
            f"Benchmark: {self.benchmark}",
            f"任务数: {len(self.task_ids)}",
            f"迭代轮数: {self.total_rounds}",
            f"",
            f"{'Round':<8}{'正确':<10}{'错误':<10}{'准确率':<12}{'技能数':<10}{'用时':<10}",
            f"{'-'*60}",
        ]

        for r in self.rounds:
            lines.append(
                f"{r.round_num:<8}{r.success:<10}{r.failed:<10}"
                f"{r.accuracy*100:>6.1f}%{'':>6}{r.skill_count:<10}{r.duration_seconds:.1f}s"
            )

        lines.extend([
            f"{'-'*60}",
            f"初始技能数: {self.initial_skill_count}",
            f"最终技能数: {self.final_skill_count}",
            f"最佳轮次: Round {self.best_round} ({self.best_accuracy*100:.1f}%)",
            f"最终准确率: {self.final_accuracy*100:.1f}%",
            f"{'='*60}\n",
        ])

        return "\n".join(lines)


@dataclass
class ComparisonReport:
    """轮次对比报告"""
    rounds: List[Dict[str, Any]]
    improved_rounds: List[int]  # 比上一轮更好的轮次
    best_task_improvements: List[Dict[str, Any]]  # 任务级别的改进

    def print_table(self) -> str:
        """打印对比表格"""
        lines = [
            f"\n{'='*80}",
            f"轮次对比报告",
            f"{'='*80}",
            f"{'Round':<8}{'准确率':<12}{'变化':<12}{'技能数':<10}{'说明':<30}",
            f"{'-'*80}",
        ]

        prev_accuracy = 0.0
        for i, r in enumerate(self.rounds):
            change = r["accuracy"] - prev_accuracy
            change_str = f"+{change*100:.1f}%" if change >= 0 else f"{change*100:.1f}%"
            improved = "✓ 提升" if i in self.improved_rounds else ""
            lines.append(
                f"{r['round_num']:<8}{r['accuracy']*100:>6.1f}%{'':>6}"
                f"{change_str:<12}{r['skill_count']:<10}{improved:<30}"
            )
            prev_accuracy = r["accuracy"]

        lines.append(f"{'='*80}\n")
        return "\n".join(lines)


class EvoBenchmarkRunner:
    """主接口：处理选定错题的迭代运行"""

    def __init__(
        self,
        model: str = "qwen3-vl-flash",
        benchmark_dir: str = None,
        output_dir: str = None,
        verbose: bool = True,
        benchmark: str = None,
    ):
        self.model = model
        self.benchmark = benchmark  # 当前运行的 benchmark
        self.benchmark_dir = Path(benchmark_dir) if benchmark_dir else None
        self.output_dir = Path(output_dir) if output_dir else None
        self.verbose = verbose

        # 技能库（按benchmark分离）
        self.store = MemoryStore.get_instance(benchmark=benchmark)

        # 进度管理器（按benchmark分离）
        self.progress_manager = ProgressManager.get_instance(benchmark=benchmark)

        # 结果目录
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_wrong_answers(
        self,
        benchmark: str,
        task_ids: List[str] = None,
        wrong_answers_dir: str = None,
    ) -> List[BatchTask]:
        """
        从错题文件加载任务

        Args:
            benchmark: benchmark 名称 (如 "mathvision-mini", "realworldqa")
            task_ids: 指定的任务 ID 列表，None 表示全部错题
            wrong_answers_dir: 错题文件目录

        Returns:
            List[BatchTask]: 任务列表
        """
        if wrong_answers_dir:
            wrong_dir = Path(wrong_answers_dir)
        else:
            wrong_dir = Path(__file__).parent.parent / "data" / "wrong_answers"

        # 查找对应的错题文件
        jsonl_path = wrong_dir / f"{benchmark}.jsonl"
        if not jsonl_path.exists():
            # 尝试其他命名格式
            for f in wrong_dir.glob(f"*{benchmark}*.jsonl"):
                jsonl_path = f
                break

        if not jsonl_path.exists():
            raise FileNotFoundError(f"找不到错题文件: {jsonl_path}")

        if self.verbose:
            print(f"[EvoBenchmarkRunner] 加载错题: {jsonl_path}")

        # 加载任务
        tasks = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)

                question_id = str(data.get("question_id", ""))
                if task_ids and question_id not in task_ids:
                    continue

                task = BatchTask(
                    task_id=f"{benchmark}_{question_id}",
                    question=data.get("question", ""),
                    ground_truth=str(data.get("answer", "")).strip(),
                    task_family=data.get("task_family", self._infer_task_family(data)),
                    image_path=data.get("image_path"),
                )
                tasks.append(task)

        if self.verbose:
            print(f"[EvoBenchmarkRunner] 加载了 {len(tasks)} 个任务")

        return tasks

    def _infer_task_family(self, data: Dict) -> str:
        """根据数据结构推断 task_family - 更精确的分类"""
        question = data.get("question", "").lower()
        answer = str(data.get("answer", "")).lower()
        category = data.get("category", "").lower()

        # 颜色类
        if "color" in question or "what is the color" in question:
            return "color"

        # 位置类 (left/right)
        if any(kw in question for kw in ["left or right", "on the left", "on the right", "left side", "right side"]):
            return "position"

        # 姿态类
        if any(kw in question for kw in ["pose", "squatting", "standing", "walking", "running"]):
            return "pose"

        # 计数类
        if "how many" in question or "number of" in question:
            return "counting"

        # 材质类
        if "material" in question:
            return "material"

        # 是/否类
        if "is the" in question and answer in ["a", "b", "yes", "no", "true", "false"]:
            return "yesno"

        # multiple_choice
        options = data.get("options", [])
        if options:
            return "multiple_choice"

        # 默认
        return "general"

    def run_iterations(
        self,
        tasks: List[BatchTask],
        max_iterations: int = 3,
        resume: bool = False,
        force_rerun: bool = False,
        max_workers: int = 1,
        progress_callback: Optional[Callable[[int, "RoundResult"], None]] = None,
    ) -> EvolutionReport:
        """
        迭代运行多轮

        Args:
            tasks: 任务列表
            max_iterations: 最大迭代轮数
            resume: 是否从断点恢复（跳过已成功完成的任务）
            force_rerun: 强制重新运行所有任务（忽略已有结果）
            max_workers: 并行worker数（默认1表示串行）
            progress_callback: 进度回调函数

        Returns:
            EvolutionReport: 迭代报告
        """
        if not tasks:
            raise ValueError("任务列表为空")

        benchmark = tasks[0].task_id.split("_")[0] if "_" in tasks[0].task_id else "unknown"
        task_ids = [t.task_id for t in tasks]

        # 初始技能数
        initial_skill_count = len(self.store.procedural_skills)

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"[EvoBenchmarkRunner] 开始迭代")
            print(f"任务数: {len(tasks)}, 最大轮数: {max_iterations}")
            print(f"初始技能数: {initial_skill_count}")
            print(f"{'='*60}")

        report = EvolutionReport(
            benchmark=benchmark,
            task_ids=task_ids,
            total_rounds=max_iterations,
        )

        for round_num in range(1, max_iterations + 1):
            round_start_time = time.time()

            if self.verbose:
                print(f"\n{'='*60}")
                print(f"[Round {round_num}] 开始")
                print(f"{'='*60}")

            # 当前技能数
            skill_count_before = len(self.store.procedural_skills)
            if self.verbose:
                print(f"技能库状态: {skill_count_before} 个技能")

            # 运行一轮
            round_result = self._run_single_round(
                tasks=tasks,
                round_num=round_num,
                resume=resume,
                force_rerun=force_rerun,
                max_workers=max_workers,
                verbose=self.verbose,
            )

            round_duration = time.time() - round_start_time

            # 记录结果
            result = RoundResult(
                round_num=round_num,
                total=round_result["total"],
                success=round_result["success"],
                failed=round_result["failed"],
                accuracy=round_result["success"] / max(round_result["total"], 1),
                skill_count=len(self.store.procedural_skills),
                used_skills_count=round_result.get("used_skills_count", 0),
                batch_id=round_result.get("batch_id", ""),
                duration_seconds=round_duration,
                task_results=round_result.get("task_results", []),
            )
            report.rounds.append(result)

            # 更新技能进度
            report.skill_progression.append(len(self.store.procedural_skills))

            # 更新最佳轮次
            if result.accuracy > report.best_accuracy:
                report.best_accuracy = result.accuracy
                report.best_round = round_num

            if self.verbose:
                print(f"\n[Round {round_num}] 完成:")
                print(f"  准确率: {result.accuracy*100:.1f}%")
                print(f"  技能数: {result.skill_count}")
                print(f"  用时: {round_duration:.1f}s")

            # 回调
            if progress_callback:
                progress_callback(round_num, result)

        # 最终统计
        report.initial_skill_count = initial_skill_count
        report.final_skill_count = len(self.store.procedural_skills)
        report.final_accuracy = report.rounds[-1].accuracy if report.rounds else 0.0

        return report

    def _run_single_round(
        self,
        tasks: List[BatchTask],
        round_num: int,
        resume: bool = False,
        force_rerun: bool = False,
        max_workers: int = 1,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        运行单轮

        Args:
            tasks: 任务列表
            round_num: 轮次编号
            resume: 是否从断点恢复（跳过已完成的任务）
            force_rerun: 强制重新运行（忽略已有结果）
            max_workers: 并行worker数
            verbose: 是否打印详细信息
        """
        # 创建 batch
        benchmark_prefix = f"{self.benchmark}_" if self.benchmark else ""
        batch_id = f"{benchmark_prefix}evo_round{round_num}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # 如果不是强制重跑，尝试恢复已有进度
        if resume and not force_rerun:
            existing = self.progress_manager.exists(batch_id)
            if existing:
                loaded = self.progress_manager.load_progress(batch_id)
                if loaded and loaded.get_pending_tasks():
                    if verbose:
                        print(f"[Batch] 从断点恢复: {batch_id}")
                    progress = loaded
                else:
                    progress = self.progress_manager.create_batch(tasks, batch_id)
            else:
                progress = self.progress_manager.create_batch(tasks, batch_id)
        else:
            # 新建或强制重跑
            progress = self.progress_manager.create_batch(tasks, batch_id)

        # 获取待处理任务
        pending = progress.get_pending_tasks()
        if not pending:
            if verbose:
                print(f"[Round {round_num}] 所有任务已完成，跳过")
            return {
                "total": len(tasks),
                "success": sum(1 for r in progress.results if r.get("is_correct")),
                "failed": sum(1 for r in progress.results if r.get("status") == "failed"),
                "batch_id": batch_id,
                "used_skills_count": 0,
                "task_results": progress.results,
            }

        # 并行处理
        if max_workers > 1:
            return self._run_parallel(pending, batch_id, max_workers, verbose)
        else:
            return self._run_sequential(pending, batch_id, verbose)

    def _run_sequential(
        self,
        pending: List[Dict],
        batch_id: str,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """串行处理任务"""
        success_count = 0
        failed_count = 0
        used_skills_count = 0
        task_results = []
        lock = threading.Lock()

        for i, task_data in enumerate(pending):
            task = BatchTask.from_dict(task_data)
            task.status = "running"
            task.started_at = datetime.now().isoformat()

            self.progress_manager.save_result(batch_id, task)

            if verbose:
                print(f"\n[{i+1}/{len(pending)}] 处理: {task.task_id}")

            try:
                evo = VisualMoAEvo(model=self.model, benchmark=self.benchmark)
                evo.verbose = verbose

                result = evo.run(
                    question=task.question,
                    image_path=task.image_path,
                    ground_truth=task.ground_truth,
                    task_family=task.task_family,
                    task_id=task.task_id,
                    use_skills=True,
                    verbose=verbose,
                    benchmark=self.benchmark,
                )

                task.status = "success" if result.get("is_correct") else "failed"
                task.answer = result.get("answer", "")
                task.is_correct = result.get("is_correct", False)
                task.used_repair = result.get("used_repair", False)
                task.repaired_answer = result.get("repaired_answer")
                task.trace_id = result.get("trace_id", "")
                task.completed_at = datetime.now().isoformat()

                if result.get("is_correct"):
                    success_count += 1
                else:
                    failed_count += 1

                if result.get("used_skills"):
                    used_skills_count += len(result.get("used_skills", []))

            except Exception as e:
                task.status = "failed"
                task.error = str(e)
                task.completed_at = datetime.now().isoformat()
                failed_count += 1

                if verbose:
                    print(f"[错误] {e}")

            self.progress_manager.save_result(batch_id, task)
            task_results.append(task.to_dict())

        return {
            "total": len(pending),
            "success": success_count,
            "failed": failed_count,
            "batch_id": batch_id,
            "used_skills_count": used_skills_count,
            "task_results": task_results,
        }

    def _run_parallel(
        self,
        pending: List[Dict],
        batch_id: str,
        max_workers: int,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """并行处理任务"""
        # 使用可变容器来跟踪计数，避免Python闭包作用域问题
        counts = {"success": 0, "failed": 0, "used_skills": 0}
        task_results = []
        lock = threading.Lock()

        def process_task(task_data: Dict, index: int, total: int) -> BatchTask:
            task = BatchTask.from_dict(task_data)
            task.status = "running"
            task.started_at = datetime.now().isoformat()

            with lock:
                self.progress_manager.save_result(batch_id, task)

            if verbose:
                print(f"\n[{index+1}/{total}] 处理: {task.task_id} [并行 worker]")

            try:
                evo = VisualMoAEvo(model=self.model, benchmark=self.benchmark)
                evo.verbose = False  # 并行时关闭详细输出避免混乱

                result = evo.run(
                    question=task.question,
                    image_path=task.image_path,
                    ground_truth=task.ground_truth,
                    task_family=task.task_family,
                    task_id=task.task_id,
                    use_skills=True,
                    verbose=False,
                    benchmark=self.benchmark,
                )

                task.status = "success" if result.get("is_correct") else "failed"
                task.answer = result.get("answer", "")
                task.is_correct = result.get("is_correct", False)
                task.used_repair = result.get("used_repair", False)
                task.repaired_answer = result.get("repaired_answer")
                task.trace_id = result.get("trace_id", "")
                task.completed_at = datetime.now().isoformat()

                with lock:
                    if result.get("is_correct"):
                        counts["success"] += 1
                    else:
                        counts["failed"] += 1

                    if result.get("used_skills"):
                        counts["used_skills"] += len(result.get("used_skills", []))

            except Exception as e:
                task.status = "failed"
                task.error = str(e)
                task.completed_at = datetime.now().isoformat()

                with lock:
                    counts["failed"] += 1

                if verbose:
                    print(f"[错误] {task.task_id}: {e}")

            with lock:
                self.progress_manager.save_result(batch_id, task)
                task_results.append(task.to_dict())

            return task

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_task, task_data, i, len(pending)): task_data
                for i, task_data in enumerate(pending)
            }

            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    if verbose:
                        print(f"[并行任务错误] {e}")

        return {
            "total": len(pending),
            "success": counts["success"],
            "failed": counts["failed"],
            "batch_id": batch_id,
            "used_skills_count": counts["used_skills"],
            "task_results": task_results,
        }

    def compare_rounds(self, report: EvolutionReport) -> ComparisonReport:
        """
        对比每次迭代的结果

        Args:
            report: 迭代报告

        Returns:
            ComparisonReport: 轮次对比报告
        """
        rounds_data = []
        improved_rounds = []
        prev_accuracy = 0.0

        for i, r in enumerate(report.rounds):
            accuracy = r.accuracy
            rounds_data.append({
                "round_num": r.round_num,
                "accuracy": accuracy,
                "skill_count": r.skill_count,
                "success": r.success,
                "failed": r.failed,
            })

            if i > 0 and accuracy > prev_accuracy:
                improved_rounds.append(r.round_num)

            prev_accuracy = accuracy

        # 找出任务级别的改进
        best_task_improvements = self._find_task_improvements(report)

        return ComparisonReport(
            rounds=rounds_data,
            improved_rounds=improved_rounds,
            best_task_improvements=best_task_improvements,
        )

    def _find_task_improvements(self, report: EvolutionReport) -> List[Dict[str, Any]]:
        """找出有改进的任务"""
        improvements = []

        # 比较第一轮和最后一轮的任务结果
        if len(report.rounds) < 2:
            return improvements

        first_round = report.rounds[0]
        last_round = report.rounds[-1]

        # 建立 task_id -> 结果的映射
        first_results = {r["task_id"]: r for r in first_round.task_results}
        last_results = {r["task_id"]: r for r in last_round.task_results}

        for task_id, last_result in last_results.items():
            first_result = first_results.get(task_id)
            if first_result and not first_result.get("is_correct") and last_result.get("is_correct"):
                improvements.append({
                    "task_id": task_id,
                    "first_answer": first_result.get("answer", ""),
                    "last_answer": last_result.get("answer", ""),
                })

        return improvements

    def save_report(self, report: EvolutionReport, path: str = None) -> str:
        """
        保存报告到文件

        Args:
            report: 迭代报告
            path: 保存路径，默认保存到 output_dir

        Returns:
            str: 保存的文件路径
        """
        if not path:
            if not self.output_dir:
                self.output_dir = Path(__file__).parent.parent / "data" / "evolution_reports"
            self.output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            benchmark = report.benchmark or "unknown"
            path = str(self.output_dir / f"evolution_{benchmark}_{timestamp}.json")

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)

        if self.verbose:
            print(f"[EvoBenchmarkRunner] 报告已保存: {path}")

        return path

    def save_comparison(self, comparison: ComparisonReport, path: str = None) -> str:
        """保存对比报告到文件"""
        if not path:
            if not self.output_dir:
                self.output_dir = Path(__file__).parent.parent / "data" / "evolution_reports"
            self.output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = str(self.output_dir / f"comparison_{timestamp}.json")

        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                "rounds": comparison.rounds,
                "improved_rounds": comparison.improved_rounds,
                "best_task_improvements": comparison.best_task_improvements,
            }, f, ensure_ascii=False, indent=2)

        return path


def run_evolution_from_wrong_answers(
    benchmark: str,
    task_ids: List[str] = None,
    max_iterations: int = 3,
    model: str = "qwen3-vl-flash",
    output_dir: str = None,
    verbose: bool = True,
    resume: bool = False,
    force_rerun: bool = False,
    max_workers: int = 1,
) -> EvolutionReport:
    """
    便捷函数：从错题运行迭代进化

    Args:
        benchmark: benchmark 名称 (如 "mathvision-mini", "realworldqa")
        task_ids: 指定的任务 ID 列表，None 表示全部错题
        max_iterations: 最大迭代轮数
        model: 模型名称
        output_dir: 输出目录
        verbose: 是否打印详细信息
        resume: 是否从断点恢复
        force_rerun: 强制重新运行所有任务
        max_workers: 并行worker数

    Returns:
        EvolutionReport: 迭代报告
    """
    runner = EvoBenchmarkRunner(
        model=model,
        output_dir=output_dir,
        verbose=verbose,
        benchmark=benchmark,  # 传入benchmark用于分离存储
    )

    # 加载错题
    tasks = runner.load_wrong_answers(benchmark, task_ids)

    if not tasks:
        print(f"[EvoBenchmarkRunner] 没有找到错题: benchmark={benchmark}")
        return None

    # 运行迭代
    report = runner.run_iterations(
        tasks,
        max_iterations=max_iterations,
        resume=resume,
        force_rerun=force_rerun,
        max_workers=max_workers,
    )

    # 保存报告
    runner.save_report(report)

    # 打印摘要
    print(report.print_summary())

    # 对比轮次
    comparison = runner.compare_rounds(report)
    print(comparison.print_table())

    # 打印改进的任务
    if comparison.best_task_improvements:
        print(f"\n改进的任务 ({len(comparison.best_task_improvements)} 个):")
        for imp in comparison.best_task_improvements[:10]:
            print(f"  - {imp['task_id']}: {imp['first_answer']} → {imp['last_answer']}")

    return report


# 快捷别名
run = run_evolution_from_wrong_answers


if __name__ == "__main__":
    # 示例用法
    import argparse

    parser = argparse.ArgumentParser(description="EvoBenchmarkRunner - 错题迭代进化")
    parser.add_argument("--benchmark", "-b", required=True, help="Benchmark 名称")
    parser.add_argument("--task-ids", "-t", nargs="+", help="指定的任务 ID")
    parser.add_argument("--max-iterations", "-i", type=int, default=3, help="最大迭代轮数")
    parser.add_argument("--model", "-m", default="qwen3-vl-flash", help="模型名称")
    parser.add_argument("--output", "-o", help="输出目录")
    parser.add_argument("--resume", "-r", action="store_true", help="从断点恢复")
    parser.add_argument("--force-rerun", "-f", action="store_true", help="强制重新运行所有任务")
    parser.add_argument("--workers", "-w", type=int, default=1, help="并行worker数")

    args = parser.parse_args()

    run(
        benchmark=args.benchmark,
        task_ids=args.task_ids,
        max_iterations=args.max_iterations,
        model=args.model,
        output_dir=args.output,
        resume=args.resume,
        force_rerun=args.force_rerun,
        max_workers=args.workers,
        verbose=True,
    )