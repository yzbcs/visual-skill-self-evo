"""
Repair Agent - 修复智能体
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional

from utils.qwen_client import QwenClient
from ..memory.schema import VisualReasoningTrace, RepairOperator, FailureGuard
from ..memory.retriever import MemoryRetriever
from .templates import get_repair_template


class RepairAgent:
    """修复智能体"""

    def __init__(self, model: str = "qwen3-vl-flash", retriever: Optional[MemoryRetriever] = None):
        self.model = model
        self.client = QwenClient(model=model)
        self.retriever = retriever

    def repair(
        self,
        trace: VisualReasoningTrace,
        failure_signature: str,
        skills: Optional[List[RepairOperator]] = None,
        episode_cases: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        执行修复

        Args:
            trace: 失败轨迹
            failure_signature: 失败类型
            skills: 可选的修复技能
            episode_cases: 历史失败案例

        Returns:
            {
                "repaired_answer": str,
                "repair_steps": List[str],
                "success": bool
            }
        """
        # 获取修复模板
        template = get_repair_template(failure_signature)

        # 构建修复prompt
        repair_prompt = self._build_repair_prompt(trace, template, skills, episode_cases)

        # 调用LLM进行修复
        system_prompt = """You are a Repair Agent specialized in fixing visual reasoning errors.

Your task is to analyze the failure and provide a corrected answer based on the repair template."""

        try:
            content = self.client.ask(
                repair_prompt,
                system=system_prompt,
                max_tokens=1024,
                temperature=0.3
            )

            # 解析修复结果
            repaired_answer = self._extract_answer(content)

            return {
                "repaired_answer": repaired_answer,
                "repair_steps": template.get("repair_actions", []),
                "original_answer": trace.final_answer,
                "failure_signature": failure_signature,
                "success": True,
                "raw_response": content,
            }
        except Exception as e:
            return {
                "repaired_answer": trace.final_answer,
                "repair_steps": [],
                "original_answer": trace.final_answer,
                "failure_signature": failure_signature,
                "success": False,
                "error": str(e),
            }

    def _build_repair_prompt(
        self,
        trace: VisualReasoningTrace,
        template: Dict[str, Any],
        skills: Optional[List[RepairOperator]] = None,
        episode_cases: Optional[List[Dict]] = None,
    ) -> str:
        """构建修复prompt"""
        proposals_text = self._format_proposals(trace.proposals)

        # 构建动态修复上下文
        compiled_memory = ""
        if self.retriever and (skills or episode_cases):
            from moa_visual.memory.compiler import ContextCompiler
            compiler = ContextCompiler(self.retriever)
            guards = [s for s in skills if isinstance(s, FailureGuard)] if skills else []
            operators = [s for s in skills if isinstance(s, RepairOperator)] if skills else []
            compiled_memory = compiler.compile_for_repair(
                guards, operators,
                failure_signature=trace.failure_signature or "",
                episode_cases=episode_cases,
            )

        # Fallback 模板（当 memory 为空时使用）
        fallback_template = template.get('repair_actions', [])

        prompt = f"""
## 失败轨迹

### 任务信息
- Task ID: {trace.task_id}
- Task Family: {trace.task_family}
- 问题: {trace.question}

### 原始Proposer输出
{proposals_text}

### Aggregator输出
- 共识答案: {trace.aggregator_output.get('consensus_answer', 'N/A')}
- 置信度: {trace.aggregator_output.get('confidence', 0):.2f}

### 失败信息
- 原始答案: {trace.final_answer}
- 失败类型: {trace.failure_signature}

{compiled_memory if compiled_memory else ''}

## 任务
请根据上述失败案例和修复指导，分析原始答案的问题，并给出正确的修复答案。

{fallback_template and "修复建议: " + " | ".join(fallback_template[:3]) or ""}

输出格式：
修复后的答案: [你的答案]
修复理由: [简要说明]

"""

        return prompt

    def _format_proposals(self, proposals: List[Dict[str, Any]]) -> str:
        """格式化Proposer输出"""
        lines = []
        for i, p in enumerate(proposals):
            role = p.get("role", f"Proposer_{i}")
            lines.append(f"\n--- {role} ---")
            lines.append(f"答案: {p.get('answer', 'N/A')}")
            if "observation" in p:
                lines.append(f"观察: {p.get('observation', '')}")
            if "reasoning_steps" in p:
                lines.append(f"推理: {' | '.join(p.get('reasoning_steps', []))}")
        return "\n".join(lines)

    def _extract_answer(self, content: str) -> str:
        """从修复响应中提取答案"""
        import re

        # 尝试匹配 "修复后的答案: XXX" 格式
        match = re.search(r'修复后的答案[：:]\s*(.+)', content)
        if match:
            return match.group(1).strip()

        # 尝试匹配选项格式
        match = re.search(r'\b([A-E])\b', content)
        if match:
            return match.group(1)

        # 尝试匹配数字答案
        match = re.search(r'\b(\d+(?:\.\d+)?)\b', content)
        if match:
            return match.group(1)

        # 返回整个内容（清理后）
        return content.strip()[:100]
