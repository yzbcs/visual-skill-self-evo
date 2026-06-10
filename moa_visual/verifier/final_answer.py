"""
Final Answer Verifier - 最终答案验证
"""

from __future__ import annotations

import re
from typing import Optional


class FinalAnswerVerifier:
    """最终答案验证器"""

    def verify(self, answer: str, ground_truth: str) -> bool:
        """
        验证答案是否正确

        Args:
            answer: 预测答案
            ground_truth: 正确答案

        Returns:
            True if correct, False otherwise
        """
        pred = str(answer).strip().lower()
        gt = str(ground_truth).strip().lower()

        # 直接相等
        if pred == gt:
            return True

        # 检查答案是否在预测中
        if gt in pred or pred in gt:
            return True

        # 提取数字比较
        pred_nums = re.findall(r'\d+\.?\d*', pred)
        gt_nums = re.findall(r'\d+\.?\d*', gt)

        if pred_nums and gt_nums:
            for pn in pred_nums:
                for gn in gt_nums:
                    try:
                        if abs(float(pn) - float(gn)) < 0.01:
                            return True
                    except ValueError:
                        continue

        # 选项字母匹配
        pred_opt = self._extract_option_letter(pred)
        gt_opt = self._extract_option_letter(gt)
        if pred_opt and gt_opt and pred_opt == gt_opt:
            return True

        return False

    def _extract_option_letter(self, text: str) -> Optional[str]:
        """提取选项字母"""
        text = text.strip().upper()
        # 匹配单个字母选项
        match = re.match(r'^([A-E])\s*$', text)
        if match:
            return match.group(1)
        # 匹配 "答案是A" 格式
        match = re.search(r'\b([A-E])\b', text)
        if match:
            return match.group(1)
        return None

    def get_match_type(self, answer: str, ground_truth: str) -> str:
        """
        获取匹配类型

        Returns:
            "exact" | "partial" | "numeric" | "option" | "mismatch"
        """
        pred = str(answer).strip().lower()
        gt = str(ground_truth).strip().lower()

        if pred == gt:
            return "exact"
        if gt in pred or pred in gt:
            return "partial"

        pred_nums = re.findall(r'\d+\.?\d*', pred)
        gt_nums = re.findall(r'\d+\.?\d*', gt)
        if pred_nums and gt_nums:
            for pn in pred_nums:
                for gn in gt_nums:
                    try:
                        if abs(float(pn) - float(gn)) < 0.01:
                            return "numeric"
                    except ValueError:
                        continue

        pred_opt = self._extract_option_letter(pred)
        gt_opt = self._extract_option_letter(gt)
        if pred_opt and gt_opt and pred_opt == gt_opt:
            return "option"

        return "mismatch"
