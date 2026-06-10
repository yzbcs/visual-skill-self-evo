"""
Visual Reasoning Aggregator
综合多角色 Proposer 的结论
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.qwen_client import QwenClient


class VisualReasoningAggregator:
    """视觉推理 Aggregator"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        self.client = QwenClient(model=model)

    def aggregate(self, proposals: List[Dict[str, Any]],
                 question: str,
                 image_path: Optional[str] = None) -> Dict[str, Any]:
        """
        综合多个 Proposer 的结论

        Args:
            proposals: [perception_result, calculation_result, verification_result]
            question: 原始问题
            image_path: 图片路径

        Returns:
            dict: {
                "consensus_answer": str,     # 共识答案
                "confidence": float,        # 置信度
                "has_disagreement": bool,    # 是否有分歧
                "disagreement_reason": str,   # 分歧原因（如果有）
                "reasoning_summary": str,   # 推理总结
                "voting_result": dict        # 投票详情
                "reasoning_chain_issues": list  # 推理链问题（新增）
            }
        """
        # 方案 D：检查推理链完整性
        chain_issues = self._check_reasoning_chain(proposals, question)
        has_chain_issues = len(chain_issues) > 0

        # 提取所有答案
        answers = []
        for p in proposals:
            answer = p.get("answer", "")
            if answer:
                answers.append({
                    "role": p.get("role", "unknown"),
                    "answer": answer,
                    "confidence": p.get("confidence", "medium"),
                    "has_operation_sequence": bool(p.get("operation_sequence", []))
                })

        # 简单投票
        answer_counts = {}
        for a in answers:
            ans = str(a["answer"]).strip()
            if ans:
                answer_counts[ans] = answer_counts.get(ans, 0) + 1

        # 按票数排序
        sorted_answers = sorted(answer_counts.items(), key=lambda x: -x[1])
        top_answer, top_count = sorted_answers[0] if sorted_answers else ("", 0)

        # 判断是否有共识（2/3 以上同意）
        has_consensus = top_count >= len(answers) * 2 / 3

        # 如果有共识
        if has_consensus:
            return {
                "consensus_answer": top_answer,
                "confidence": top_count / len(answers) if answers else 0,
                "has_disagreement": False,
                "disagreement_reason": "",
                "reasoning_summary": self._summarize_agreement(proposals, top_answer),
                "voting_result": {
                    "counts": answer_counts,
                    "total_voters": len(answers)
                },
                "reasoning_chain_issues": chain_issues  # 新增
            }

        # 没有共识，使用 LLM 综合
        result = self._llm_aggregate(proposals, question, image_path)
        result["reasoning_chain_issues"] = chain_issues  # 新增
        return result

    def _summarize_agreement(self, proposals: List[Dict], consensus_answer: str) -> str:
        """总结共识情况"""
        agreeing = [p.get("role", "?") for p in proposals
                   if str(p.get("answer", "")) == consensus_answer]
        return f"{', '.join(agreeing)} 达成共识：{consensus_answer}"

    def _check_reasoning_chain(self, proposals: List[Dict[str, Any]], question: str) -> List[str]:
        """
        检查推理链完整性（方案 D）
        返回发现的问题列表
        """
        issues = []
        question_lower = question.lower()

        # 检查是否是操作型问题
        is_operation_question = any(
            keyword in question_lower
            for keyword in ["subtract", "remove", "first", "then", "after", "before", "add", "plus"]
        )

        for p in proposals:
            role = p.get("role", "unknown")
            steps = p.get("operation_sequence", [])

            # 如果是操作型问题但没有推理链
            if is_operation_question and not steps:
                issues.append(f"{role}: 缺少推理步骤")
                continue

            # 如果有推理链，检查步骤数量
            if steps:
                if len(steps) < 2 and is_operation_question:
                    issues.append(f"{role}: 推理步骤不足（只有{len(steps)}步，应至少2步）")

                # 检查步骤是否有明确的 action
                for i, step in enumerate(steps):
                    if not step.get("action"):
                        issues.append(f"{role}: Step {i+1} 缺少操作描述")

        # 检查是否所有 Proposer 都有推理链
        missing_chain = sum(
            1 for p in proposals
            if not p.get("operation_sequence", [])
        )
        if missing_chain > 0:
            issues.append(f"警告: {missing_chain}个Proposer缺少推理链")

        return issues

    def _llm_aggregate(self, proposals: List[Dict[str, Any]],
                       question: str,
                       image_path: Optional[str] = None) -> Dict[str, Any]:
        """使用 LLM 综合多个结论"""

        # 构建总结
        summary_parts = []
        for p in proposals:
            role = p.get("role", "unknown")
            summary_parts.append(f"【{role.upper()}视角】\n{p.get('raw_output', str(p))}\n")

        summary_text = "\n".join(summary_parts)

        prompt = f"""你是一个综合专家，需要从多个视角的分析中得出最终答案。

原始问题：{question}

各视角分析：
{summary_text}

你的任务：
1. 分析各视角的观点
2. 找出共同点和分歧
3. 综合得出最合理的答案

输出格式（JSON）：
{{
    "consensus_answer": "最终答案",
    "confidence": 0.0-1.0之间的置信度,
    "has_disagreement": true/false,
    "disagreement_reason": "如果分歧大，说明原因",
    "reasoning_summary": "综合推理过程"
}}"""

        messages = [{"role": "system", "content": prompt}]

        if image_path:
            import base64
            from PIL import Image

            img = Image.open(image_path)
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            img_path = f"/tmp/aggregator.jpg"
            img.save(img_path, 'JPEG')

            with open(img_path, 'rb') as f:
                img_b64 = base64.b64encode(f.read()).decode()

            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": "请综合上述分析，给出最终答案。"}
                ]
            })
        else:
            messages.append({"role": "user", "content": "请综合上述分析，给出最终答案。"})

        response = self.client.chat(messages)
        content = response.get("content", "")

        return self._parse_llm_response(content, proposals)

    def _parse_llm_response(self, content: str, proposals: List[Dict]) -> Dict[str, Any]:
        """解析 LLM 综合结果"""
        import re
        import json

        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return {
                    "consensus_answer": data.get("consensus_answer", ""),
                    "confidence": float(data.get("confidence", 0.5)),
                    "has_disagreement": data.get("has_disagreement", False),
                    "disagreement_reason": data.get("disagreement_reason", ""),
                    "reasoning_summary": data.get("reasoning_summary", content),
                    "voting_result": {
                        "counts": {},
                        "total_voters": len(proposals),
                        "aggregated_by": "llm"
                    }
                }
            except (json.JSONDecodeError, ValueError):
                pass

        # 无法解析，返回原始内容作为答案
        return {
            "consensus_answer": content.strip(),
            "confidence": 0.3,
            "has_disagreement": True,
            "disagreement_reason": "无法解析 LLM 输出",
            "reasoning_summary": content,
            "voting_result": {
                "counts": {},
                "total_voters": len(proposals),
                "aggregated_by": "raw"
            }
        }
