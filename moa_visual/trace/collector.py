"""
Trace Collector - 轨迹收集器
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

from ..memory.schema import VisualReasoningTrace


class TraceCollector:
    """轨迹收集器（按benchmark分离）"""

    _instances: Dict[str, "TraceCollector"] = {}

    @classmethod
    def get_instance(cls, trace_dir: str = None, benchmark: str = None) -> "TraceCollector":
        """获取实例，按benchmark分离存储

        Args:
            trace_dir: 存储根目录
            benchmark: benchmark名称，用于按目录分离
        """
        if benchmark:
            key = benchmark
            if trace_dir is None:
                trace_dir = Path(__file__).parent.parent.parent / "data" / "traces" / benchmark
            else:
                trace_dir = Path(trace_dir) / benchmark
        else:
            key = "default"
            if trace_dir is None:
                trace_dir = Path(__file__).parent.parent.parent / "data" / "traces"

        if key not in cls._instances:
            cls._instances[key] = cls(trace_dir, benchmark)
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

    def __init__(self, trace_dir: str = None, benchmark: str = None):
        if trace_dir is None:
            trace_dir = Path(__file__).parent.parent.parent / "data" / "traces"
            if benchmark:
                trace_dir = trace_dir / benchmark
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark = benchmark

        self.traces: Dict[str, VisualReasoningTrace] = {}

    def collect(
        self,
        task_id: str,
        task_family: str,
        question: str,
        proposals: List[Dict[str, Any]],
        aggregator_output: Dict[str, Any],
        tool_calls: List[Dict[str, Any]],
        final_answer: str,
        ground_truth: str,
        image: Optional[bytes] = None,
        reasoning_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> VisualReasoningTrace:
        """收集轨迹"""
        if not task_id:
            task_id = f"trace_{uuid.uuid4().hex[:8]}"

        outcome = "success" if self._check_answer(final_answer, ground_truth) else "failure"
        failure_signature = None
        if outcome == "failure":
            failure_signature = self._infer_failure_signature(proposals, aggregator_output)

        trace = VisualReasoningTrace(
            task_id=task_id,
            task_family=task_family,
            question=question,
            image=image,
            proposals=proposals,
            aggregator_output=aggregator_output,
            tool_calls=tool_calls,
            final_answer=final_answer,
            ground_truth=ground_truth,
            outcome=outcome,
            failure_signature=failure_signature,
            reasoning_trace=reasoning_trace or [],
        )

        self.traces[task_id] = trace
        self._save_trace(trace)

        return trace

    def _check_answer(self, predicted: str, ground_truth: str) -> bool:
        """检查答案是否正确"""
        pred = str(predicted).strip().lower()
        gt = str(ground_truth).strip().lower()

        if pred == gt:
            return True
        if gt in pred or pred in gt:
            return True

        import re
        pred_nums = re.findall(r'\d+\.?\d*', pred)
        gt_nums = re.findall(r'\d+\.?\d*', gt)

        if pred_nums and gt_nums:
            for pn in pred_nums:
                for gn in gt_nums:
                    if abs(float(pn) - float(gn)) < 0.01:
                        return True
        return False

    def _infer_failure_signature(
        self,
        proposals: List[Dict[str, Any]],
        aggregator_output: Dict[str, Any],
    ) -> str:
        """推断失败类型"""
        # 简化的失败推断
        # 后续可以通过Analyst更准确地分析

        consensus = aggregator_output.get("consensus_answer", "")
        disagreement = aggregator_output.get("has_disagreement", False)

        if disagreement:
            return "logic_error"

        # 检查是否是感知相关错误
        for proposal in proposals:
            if proposal.get("role") == "perception":
                observation = proposal.get("observation", "")
                if "可能" in observation or "大概" in observation or "估计" in observation:
                    return "perception_error"

        return "unknown"

    def _save_trace(self, trace: VisualReasoningTrace):
        """保存轨迹到文件"""
        trace_file = self.trace_dir / f"{trace.task_id}.json"

        data = {
            "task_id": trace.task_id,
            "task_family": trace.task_family,
            "question": trace.question,
            "proposals": trace.proposals,
            "aggregator_output": trace.aggregator_output,
            "tool_calls": trace.tool_calls,
            "final_answer": trace.final_answer,
            "ground_truth": trace.ground_truth,
            "outcome": trace.outcome,
            "failure_signature": trace.failure_signature,
            "reasoning_trace": trace.reasoning_trace,
            "timestamp": datetime.now().isoformat(),
        }

        with open(trace_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def get_trace(self, task_id: str) -> Optional[VisualReasoningTrace]:
        """获取轨迹"""
        return self.traces.get(task_id)

    def get_all_traces(self) -> List[VisualReasoningTrace]:
        """获取所有轨迹"""
        return list(self.traces.values())

    def get_traces_by_outcome(self, outcome: str) -> List[VisualReasoningTrace]:
        """按结果筛选轨迹"""
        return [t for t in self.traces.values() if t.outcome == outcome]

    def get_traces_by_family(self, task_family: str) -> List[VisualReasoningTrace]:
        """按任务家族筛选轨迹"""
        return [t for t in self.traces.values() if t.task_family == task_family]
