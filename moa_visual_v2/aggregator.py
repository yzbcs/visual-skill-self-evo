"""
Visual Reasoning Aggregator v2

简化为选项投票机制：3 个 Proposer 输出 → 多数投票 → 平局时 LLM 仲裁
"""

import re
import base64
from typing import List, Dict, Any, Optional
from io import BytesIO

from utils.qwen_client import QwenClient


class VisualReasoningAggregator:
    def __init__(self, model: str = "qwen3-vl-flash"):
        self.client = QwenClient(model=model)

    def aggregate(self, proposals: List[Dict[str, Any]],
                  question: str,
                  image_path: Optional[str] = None) -> Dict[str, Any]:
        """
        综合多个 Proposer 的结论：先投票，平局时 LLM 仲裁

        Returns:
            dict: {
                "consensus_answer": str,
                "confidence": float,
                "has_disagreement": bool,
                "voting_result": dict,
            }
        """
        # 提取各 Proposer 的答案
        answer_map = {}
        for p in proposals:
            role = p.get("role", "unknown")
            answer = str(p.get("answer", "")).strip()
            if answer:
                answer_map[role] = answer

        if not answer_map:
            return {
                "consensus_answer": "",
                "confidence": 0.0,
                "has_disagreement": True,
                "voting_result": {},
            }

        # 投票
        vote_counts: Dict[str, int] = {}
        for ans in answer_map.values():
            vote_counts[ans] = vote_counts.get(ans, 0) + 1

        sorted_votes = sorted(vote_counts.items(), key=lambda x: -x[1])
        top_answer, top_count = sorted_votes[0]
        total = len(answer_map)

        # 有多数共识（≥2/3）
        if top_count >= total * 2 / 3:
            return {
                "consensus_answer": top_answer,
                "confidence": top_count / total,
                "has_disagreement": False,
                "voting_result": {"counts": vote_counts, "total_voters": total},
            }

        # 平局或分歧 → LLM 仲裁
        consensus = self._llm_arbitrate(proposals, question, image_path)
        return {
            "consensus_answer": consensus,
            "confidence": 0.5,
            "has_disagreement": True,
            "voting_result": {"counts": vote_counts, "total_voters": total, "resolved_by": "llm"},
        }

    def _llm_arbitrate(self, proposals: List[Dict[str, Any]],
                       question: str,
                       image_path: Optional[str] = None) -> str:
        """LLM 仲裁分歧"""
        parts = []
        for p in proposals:
            role = p.get("role", "unknown")
            answer = str(p.get("answer", ""))[:200]
            parts.append(f"【{role}】答案: {answer}")

        proposals_text = "\n".join(parts)
        prompt = f"""三个分析者对同一个问题给出了不同的答案，请综合判断哪个最正确。

问题：{question}

各分析者的答案：
{proposals_text}

请给出你认为最正确的答案。直接输出答案，不要解释。"""

        messages = [{"role": "system", "content": prompt}]

        if image_path:
            from PIL import Image
            img = Image.open(image_path)
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            img_b64 = base64.b64encode(buf.getvalue()).decode()
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": "请给出最终答案。"},
                ]
            })
        else:
            messages.append({"role": "user", "content": "请给出最终答案。"})

        response = self.client.chat(messages)
        return response.get("content", "").strip()
