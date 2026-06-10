"""
Progress Manager - 进度管理
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any

from .batch_task import BatchProgress, BatchTask


class ProgressManager:
    """进度管理器（按benchmark分离）"""

    _instances: Dict[str, "ProgressManager"] = {}

    @classmethod
    def get_instance(cls, progress_dir: str = None, benchmark: str = None) -> "ProgressManager":
        """获取实例，按benchmark分离存储

        Args:
            progress_dir: 存储根目录
            benchmark: benchmark名称，用于按目录分离
        """
        if benchmark:
            key = benchmark
            if progress_dir is None:
                progress_dir = Path(__file__).parent.parent.parent / "data" / "batch_progress" / benchmark
            else:
                progress_dir = Path(progress_dir) / benchmark
        else:
            key = "default"
            if progress_dir is None:
                progress_dir = Path(__file__).parent.parent.parent / "data" / "batch_progress"

        if key not in cls._instances:
            cls._instances[key] = cls(progress_dir, benchmark)
        return cls._instances[key]

    @classmethod
    def reset_instance(cls, benchmark: str = None):
        """重置单例（用于从零开始）"""
        if benchmark:
            key = benchmark
        else:
            key = "default"

        if key in cls._instances:
            del cls._instances[key]

    def __init__(self, progress_dir: str = None, benchmark: str = None):
        if progress_dir is None:
            progress_dir = Path(__file__).parent.parent.parent / "data" / "batch_progress"
            if benchmark:
                progress_dir = progress_dir / benchmark
        self.progress_dir = Path(progress_dir)
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark = benchmark

    def _get_progress_path(self, batch_id: str) -> Path:
        return self.progress_dir / f"{batch_id}.json"

    def save_progress(self, progress: BatchProgress):
        """保存进度"""
        path = self._get_progress_path(progress.batch_id)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(progress.to_dict(), f, ensure_ascii=False, indent=2)

    def load_progress(self, batch_id: str) -> Optional[BatchProgress]:
        """加载进度"""
        path = self._get_progress_path(batch_id)
        if not path.exists():
            return None

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return BatchProgress.from_dict(data)

    def exists(self, batch_id: str) -> bool:
        """检查进度是否存在"""
        return self._get_progress_path(batch_id).exists()

    def delete_progress(self, batch_id: str):
        """删除进度"""
        path = self._get_progress_path(batch_id)
        if path.exists():
            path.unlink()

    def list_batches(self) -> List[str]:
        """列出所有批次"""
        return [p.stem for p in self.progress_dir.glob("*.json")]

    def create_batch(
        self,
        tasks: List[BatchTask],
        batch_id: Optional[str] = None,
    ) -> BatchProgress:
        """创建新批次"""
        if batch_id is None:
            batch_id = f"batch_{uuid.uuid4().hex[:8]}"

        progress = BatchProgress(
            batch_id=batch_id,
            total=len(tasks),
            results=[t.to_dict() for t in tasks],
        )
        self.save_progress(progress)
        return progress

    def save_result(self, batch_id: str, task: BatchTask):
        """保存单个任务结果（增量保存）"""
        progress = self.load_progress(batch_id)
        if progress is None:
            return

        progress.update_task(task)
        self.save_progress(progress)
