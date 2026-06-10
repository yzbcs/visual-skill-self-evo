"""
Base Proposer for Visual Reasoning MoA v2

简化设计：
- 纯推理路径：直接输出答案，不要求 JSON 格式
- 工具调用路径：保留 tool calling 能力
"""

import sys
import base64
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from io import BytesIO

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils.qwen_client import QwenClient


class BaseProposer(ABC):
    """视觉推理 Proposer 基类"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        self.client = QwenClient(model=model)
        self._system_prompt = self._define_system_prompt()

    @abstractmethod
    def _define_system_prompt(self) -> str:
        pass

    def run(self, question: str, image_path: Optional[str] = None,
            skills_context: str = "",
            tool_guidance: Optional[Dict] = None,
            tool_registry=None) -> Dict[str, Any]:
        if tool_registry:
            return self._run_with_tools(question, image_path, skills_context, tool_registry, tool_guidance)
        return self._run_pure(question, image_path, skills_context)

    def _run_pure(self, question: str, image_path: Optional[str],
                  skills_context: str) -> Dict[str, Any]:
        skill_hint = f"\n\n相关技能提示：\n{skills_context}" if skills_context else ""
        prompt = f"{self._system_prompt}{skill_hint}"

        messages = [{"role": "system", "content": prompt}]

        if image_path:
            img = Image.open(image_path)
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            max_dim = 2048
            w, h = img.size
            if max(w, h) > max_dim:
                ratio = max_dim / max(w, h)
                img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            img_b64 = base64.b64encode(buf.getvalue()).decode()

            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": f"问题：{question}\n\n请分析这张图像并回答问题。"}
                ]
            })
        else:
            messages.append({"role": "user", "content": f"问题：{question}"})

        response = self.client.chat(messages)
        content = response.get("content", "")

        return {
            "role": self._role_name(),
            "answer": content.strip(),
            "observation": content.strip()[:300],
            "raw_output": content,
        }

    def _run_with_tools(self, question: str, image_path: Optional[str],
                        skills_context: str, registry, tool_guidance: Dict = None) -> Dict[str, Any]:
        from tools.tool_schema import call_with_tools

        tool_guidance_text = ""
        if tool_guidance:
            parts = []
            if tool_guidance.get('when_to_use'):
                parts.append(f"何时使用工具：{tool_guidance['when_to_use']}")
            if tool_guidance.get('how_to_use'):
                for i, step in enumerate(tool_guidance['how_to_use'], 1):
                    parts.append(f"使用步骤{i}：{step}")
            if tool_guidance.get('query_rules'):
                parts.append(f"查询规则：{'；'.join(tool_guidance['query_rules'])}")
            if tool_guidance.get('tools'):
                parts.append(f"可用工具：{', '.join(tool_guidance['tools'])}")
            if tool_guidance.get('fallback'):
                parts.append(f"失败回退：{tool_guidance['fallback']}")
            if parts:
                tool_guidance_text = "\n\n[工具使用指导]\n" + "\n".join(parts)
        else:
            tool_guidance_text = """
[工具可用]
你可以使用以下工具来辅助视觉分析：
- detect_objects: 检测图像中的目标物体（查询用简单名词，如 person, car, dog）
- compare_positions: 比较两个物体的左右/上下位置
- find_color_dominant: 查找区域的 dominant color
- crop: 裁剪图像的某个区域
- enhance: 增强图像对比度/清晰度

注意：detect_objects 的查询必须使用简单名词（如 person, car），不要使用复杂描述。"""

        skill_hint = f"\n相关技能提示：{skills_context}" if skills_context else ""
        prompt = f"{self._system_prompt}{skill_hint}{tool_guidance_text}\n\n你可以使用工具来辅助分析。请先用工具获取需要的信息，然后给出最终答案。"

        messages = [{"role": "system", "content": prompt}]

        img_b64 = ""
        if image_path:
            img = Image.open(image_path)
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            max_dim = 2048
            w, h = img.size
            if max(w, h) > max_dim:
                ratio = max_dim / max(w, h)
                img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            img_b64 = base64.b64encode(buf.getvalue()).decode()

            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": f"问题：{question}\n\n请分析这张图像并回答问题。"}
                ]
            })
        else:
            messages.append({"role": "user", "content": f"问题：{question}"})

        content, tool_calls = call_with_tools(
            self.client, messages, img_b64, registry, max_turns=5, verbose=True
        )

        return {
            "role": self._role_name(),
            "answer": content.strip(),
            "observation": content.strip()[:300],
            "raw_output": content,
            "tool_calls": tool_calls,
        }

    @abstractmethod
    def _role_name(self) -> str:
        pass
