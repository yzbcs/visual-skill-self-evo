"""
Batch Runner - 批量处理器
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any, Callable
from datetime import datetime
import logging

from ..evo_loop import run_visual_moa_evo
from .batch_task import BatchTask, BatchProgress
from .progress import ProgressManager

logger = logging.getLogger(__name__)


class BatchRunner:
    """批量处理器"""

    def __init__(
        self,
        progress_dir: str = None,
        model: str = "qwen3-vl-flash",
        max_workers: int = 1,
    ):
        self.progress_manager = ProgressManager(progress_dir)
        self.model = model
        self.max_workers = max_workers  # 暂时只支持1，VLM调用是同步的

    def run(
        self,
        tasks: List[BatchTask],
        batch_id: Optional[str] = None,
        resume: bool = True,
        verbose: bool = True,
        progress_callback: Optional[Callable[[BatchTask, BatchProgress], None]] = None,
    ) -> BatchProgress:
        """
        运行批量任务

        Args:
            tasks: 任务列表
            batch_id: 批次ID，不指定则自动生成
            resume: 是否从断点继续
            verbose: 是否打印详细信息
            progress_callback: 进度回调函数

        Returns:
            BatchProgress: 最终进度
        """
        # 创建或恢复批次
        if resume and batch_id and self.progress_manager.exists(batch_id):
            progress = self.progress_manager.load_progress(batch_id)
            if progress:
                if verbose:
                    print(f"[Batch] 从断点恢复: {batch_id}")
                    print(f"[Batch] 待处理任务: {len(progress.get_pending_tasks())}")
        else:
            progress = self.progress_manager.create_batch(tasks, batch_id)
            batch_id = progress.batch_id
            if verbose:
                print(f"[Batch] 新建批次: {batch_id}")
                print(f"[Batch] 总任务数: {progress.total}")

        # 获取待处理任务
        pending = progress.get_pending_tasks()

        # 逐个处理
        for i, task_data in enumerate(pending):
            task = BatchTask.from_dict(task_data)
            task.status = "running"
            task.started_at = datetime.now().isoformat()

            # 更新状态为running
            self.progress_manager.save_result(batch_id, task)

            if verbose:
                print(f"\n[{i+1}/{len(pending)}] 处理任务: {task.task_id}")
                print(f"问题: {task.question[:60]}...")

            try:
                # 执行推理
                result = run_visual_moa_evo(
                    question=task.question,
                    image_path=task.image_path,
                    ground_truth=task.ground_truth,
                    task_family=task.task_family,
                    model=self.model,
                    verbose=verbose,
                )

                # 更新任务结果
                task.status = "success" if result.get("is_correct") else "failed"
                task.answer = result.get("answer", "")
                task.is_correct = result.get("is_correct", False)
                task.used_repair = result.get("used_repair", False)
                task.repaired_answer = result.get("repaired_answer")
                task.trace_id = result.get("trace_id", "")
                task.completed_at = datetime.now().isoformat()

                if verbose:
                    print(f"[结果] {'✅ 正确' if task.is_correct else '❌ 错误'}")

            except Exception as e:
                task.status = "failed"
                task.error = str(e)
                task.completed_at = datetime.now().isoformat()

                if verbose:
                    print(f"[错误] {e}")

            # 保存结果
            self.progress_manager.save_result(batch_id, task)

            # 回调
            if progress_callback:
                progress = self.progress_manager.load_progress(batch_id)
                progress_callback(task, progress)

        # 加载最终进度
        progress = self.progress_manager.load_progress(batch_id)

        if verbose:
            stats = progress.get_stats()
            print(f"\n{'='*60}")
            print(f"批次 {batch_id} 完成")
            print(f"总计: {stats['total']}")
            print(f"成功: {stats['success_with_correct_answer']}")
            print(f"失败: {stats['failed']}")
            print(f"正确率: {stats['success_rate']:.2%}")
            print(f"{'='*60}")

        return progress

    def run_from_jsonl(
        self,
        input_path: str,
        batch_id: Optional[str] = None,
        resume: bool = True,
        verbose: bool = True,
    ) -> BatchProgress:
        """
        从JSONL文件运行批量任务

        Args:
            input_path: 输入文件路径 (.jsonl)
            batch_id: 批次ID
            resume: 是否从断点继续
            verbose: 是否打印详细信息
        """
        tasks = self.load_tasks_from_jsonl(input_path)
        return self.run(tasks, batch_id, resume, verbose)

    def load_tasks_from_jsonl(self, path: str) -> List[BatchTask]:
        """从JSONL文件加载任务"""
        import json

        tasks = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    task = BatchTask(
                        task_id=data.get("task_id", f"task_{uuid.uuid4().hex[:8]}"),
                        question=data["question"],
                        ground_truth=data.get("ground_truth", ""),
                        task_family=data.get("task_family", "general"),
                        image_path=data.get("image_path"),
                    )
                    tasks.append(task)
        return tasks

    def save_results(
        self,
        progress: BatchProgress,
        output_path: str,
        include_all: bool = False,
    ):
        """
        保存结果到文件

        Args:
            progress: 进度对象
            output_path: 输出文件路径
            include_all: 是否包含所有任务，False则只保存成功和失败的
        """
        import json

        results = progress.results
        if not include_all:
            results = [r for r in results if r["status"] in ("success", "failed")]

        output_data = {
            "batch_id": progress.batch_id,
            "summary": progress.get_stats(),
            "results": results,
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
