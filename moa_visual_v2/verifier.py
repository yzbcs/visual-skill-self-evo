"""
Final Answer Verifier
比对模型输出和 ground truth
"""

import re


class FinalAnswerVerifier:
    def verify(self, predicted: str, ground_truth: str) -> bool:
        if not predicted or not ground_truth:
            return False
        p = self._normalize(predicted)
        g = self._normalize(ground_truth)
        if not p or not g:
            return False
        # 精确匹配
        if p == g:
            return True
        # 包含匹配
        if g in p or p in g:
            return True
        return False

    def _normalize(self, text: str) -> str:
        text = str(text).strip()
        # 提取选项字母
        if len(text) == 1 and text.upper() in "ABCDE":
            return text.upper()
        m = re.search(r'\(([A-E])\)', text)
        if m:
            return m.group(1).upper()
        m = re.search(r'([A-E])[)\.]', text)
        if m:
            return m.group(1).upper()
        # 提取数字
        m = re.search(r'-?\d+\.?\d*', text)
        if m:
            return m.group()
        # 取第一个有效字符
        for ch in text.upper():
            if ch in "ABCDE0123456789":
                return ch
        return text[:10].lower().strip()
