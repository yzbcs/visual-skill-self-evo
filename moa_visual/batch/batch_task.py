"""
Batch Task - 批量任务数据类
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from datetime import datetime


@dataclass
class BatchTask:
    """批量任务"""
    task_id: str
    question: str
    ground_truth: str = ""
    task_family: str = "general"
    image_path: Optional[str] = None

    # 执行结果
    status: str = "pending"  # pending | running | success | failed
    answer: str = ""
    error: str = ""
    is_correct: bool = False
    used_repair: bool = False
    repaired_answer: Optional[str] = None
    trace_id: str = ""

    # 时间戳
    created_at: str = ""
    started_at: str = ""
    completed_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BatchTask":
        return cls(**data)


@dataclass
class BatchProgress:
    """批量进度"""
    batch_id: str
    total: int = 0
    completed: int = 0
    failed: int = 0
    start_time: str = ""
    last_update: str = ""
    results: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if not self.start_time:
            self.start_time = datetime.now().isoformat()
        self.last_update = datetime.now().isoformat()

    def update_task(self, task: BatchTask):
        """更新任务结果"""
        # 找到已存在的任务或追加
        found = False
        for i, r in enumerate(self.results):
            if r.get("task_id") == task.task_id:
                self.results[i] = task.to_dict()
                found = True
                break

        if not found:
            self.results.append(task.to_dict())

        # 更新统计
        self.completed = sum(1 for r in self.results if r["status"] in ("success", "failed"))
        self.failed = sum(1 for r in self.results if r["status"] == "failed")
        self.last_update = datetime.now().isoformat()

    def get_pending_tasks(self) -> List[Dict[str, Any]]:
        """获取待处理任务"""
        return [r for r in self.results if r["status"] == "pending"]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        success = sum(1 for r in self.results if r["status"] == "success" and r.get("is_correct"))
        return {
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "success_with_correct_answer": success,
            "success_rate": success / max(self.completed - self.failed, 1),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "start_time": self.start_time,
            "last_update": self.last_update,
            "results": self.results,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BatchProgress":
        progress = cls(
            batch_id=data["batch_id"],
            total=data.get("total", 0),
            completed=data.get("completed", 0),
            failed=data.get("failed", 0),
            start_time=data.get("start_time", ""),
            last_update=data.get("last_update", ""),
        )
        progress.results = data.get("results", [])
        return progress
