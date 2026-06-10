"""
Base Analyst - 轨迹分析器基类
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Dict, Any, List

from ..memory.schema import VisualReasoningTrace


class BaseAnalyst(ABC):
    """轨迹分析器基类"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        self.model = model

    @abstractmethod
    def analyze(self, trace: VisualReasoningTrace) -> Dict[str, Any]:
        """
        分析轨迹并返回分析结果

        Returns:
            {
                "analyst_type": str,
                "pattern": str,
                "root_cause": str,
                "fix_suggestion": str,
                "confidence": float
            }
        """
        pass

    def build_analysis_prompt(self, trace: VisualReasoningTrace, system_prompt: str) -> str:
        """构建分析prompt，包含推理过程和工具调用详情"""
        proposals_text = self._format_proposals(trace.proposals)
        reasoning_text = self._format_reasoning_trace(trace.reasoning_trace)
        tool_calls_text = self._format_tool_calls(trace.tool_calls)

        prompt = f"""
## 轨迹分析

### 任务信息
- Task ID: {trace.task_id}
- Task Family: {trace.task_family}
- 问题: {trace.question[:200]}...

### 推理过程
{reasoning_text}

### 3个Proposer的输出
{proposals_text}

### Aggregator输出
- 共识答案: {trace.aggregator_output.get('consensus_answer', 'N/A')}
- 置信度: {trace.aggregator_output.get('confidence', 0):.2f}
- 有分歧: {trace.aggregator_output.get('has_disagreement', False)}

### 工具调用详情
{tool_calls_text}

### 最终答案
- 预测答案: {trace.final_answer}
- 正确答案: {trace.ground_truth}
- 结果: {'正确' if trace.outcome == 'success' else '错误'}

"""
        return prompt

    def _format_tool_calls(self, tool_calls):
        """格式化工具调用记录，展示每个工具的参数和返回结果"""
        if not tool_calls:
            return "无工具调用"

        lines = []
        for tc in tool_calls:
            tool_name = tc.get("tool", "unknown")
            args = tc.get("args", {})
            success = tc.get("success", False)
            result = tc.get("result", None)
            error = tc.get("error", None)
            turn = tc.get("turn", "?")

            lines.append(f"\n[Turn {turn}] {tool_name}")
            lines.append(f"  参数: {json.dumps(args, ensure_ascii=False)[:200]}")
            if success:
                r_str = json.dumps(result, ensure_ascii=False) if result else "空结果"
                # 截断过长的结果
                if len(r_str) > 300:
                    r_str = r_str[:300] + "..."
                lines.append(f"  结果: {r_str}")
                # 标注空检测
                if tool_name == "detect_objects" and result is not None:
                    if isinstance(result, list) and len(result) == 0:
                        lines.append("  ⚠️ 检测返回空!")
            else:
                lines.append(f"  错误: {error}")
        return "\n".join(lines)

    def _format_reasoning_trace(self, reasoning_trace: List[Dict[str, Any]]) -> str:
        """格式化推理链"""
        if not reasoning_trace:
            return "无详细推理步骤"

        lines = []
        for i, step in enumerate(reasoning_trace):
            role = step.get("role", f"Step {i+1}")
            lines.append(f"\n--- {role} ---")
            steps = step.get("steps", [])
            if steps:
                lines.append("推理步骤:")
                for j, s in enumerate(steps):
                    lines.append(f"  {j+1}. {s}")
            answer = step.get("answer", "")
            if answer:
                lines.append(f"答案: {answer}")
            obs = step.get("observation", "")
            if obs:
                lines.append(f"观察: {obs[:100]}")
        return "\n".join(lines) if lines else "无详细推理步骤"

    def _format_proposals(self, proposals: List[Dict[str, Any]]) -> str:
        """格式化Proposer输出"""
        lines = []
        for i, p in enumerate(proposals):
            role = p.get("role", f"Proposer_{i}")
            lines.append(f"\n--- {role} ---")
            lines.append(f"答案: {p.get('answer', 'N/A')}")
            if "observation" in p:
                lines.append(f"观察: {p.get('observation', '')[:100]}")
            if "reasoning_steps" in p:
                lines.append(f"推理步骤: {' | '.join(p.get('reasoning_steps', [])[:3])}")