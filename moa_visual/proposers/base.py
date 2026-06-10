"""
Base Proposer for Visual Reasoning MoA
"""

import sys
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from utils.qwen_client import QwenClient
from skill_verification.skill_loader import get_skill_for_question
from skill_verification.skill_agent import BASE_SYSTEM_PROMPT


# 通用的结构化输出格式（方案 D：推理链）
STRUCTURED_OUTPUT_FORMAT = """
用 JSON 格式输出，字段说明：
{
    "operation_sequence": [
        {
            "step": 1,
            "action": "执行的具体操作描述",
            "result": "操作结果",
            "evidence": "支撑这个步骤的证据"
        },
        {
            "step": 2,
            "action": "下一步操作描述",
            "result": "操作结果",
            "evidence": "支撑这个步骤的证据"
        }
    ],
    "answer": "最终答案"
}

重要：
- operation_sequence 必须包含完整的推理/操作步骤
- 每个步骤都要清晰描述做了什么
- 步骤之间要有逻辑顺序
- 最终答案必须与操作序列的结果一致"""


class BaseProposer(ABC):
    """视觉推理 Proposer 基类"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        self.client = QwenClient(model=model)
        self._system_prompt = self._define_system_prompt()
        self._output_format = self._define_output_format()

    @abstractmethod
    def _define_system_prompt(self) -> str:
        """定义该角色的系统提示"""
        pass

    @abstractmethod
    def _define_output_format(self) -> str:
        """定义输出格式"""
        pass

    def build_prompt(self, question: str, skills: str = "") -> str:
        """构建发送给 VLM 的完整 prompt"""
        format_hint = f"\n\n输出格式要求：\n{self._output_format}"
        skill_hint = f"\n\n相关技能提示：\n{skills}" if skills else ""

        return f"""{self._system_prompt}

问题：{question}
{skill_hint}
{format_hint}

请严格按照上述格式输出，不要输出其他内容。"""

    def run(self, question: str, image_path: Optional[str] = None,
             skills_context: str = "",
             tool_guidance: Optional[Dict] = None,
             tool_registry=None) -> Dict[str, Any]:
        """
        运行 Proposer

        Args:
            question: 问题
            image_path: 图片路径（可选）
            skills_context: 技能上下文
            tool_guidance: 工具调用引导（可选，来自技能的 tool_guidance 字段）
            tool_registry: 工具注册表（可选，来自 tools.setup_tools()）

        Returns:
            dict: 包含 reasoning、answer，以及可选的 tool_calls
        """
        # 有 tool_registry 就走工具调用路径（有引导或无引导都行）
        if tool_registry:
            return self._run_with_tools(question, image_path, skills_context, tool_registry, tool_guidance)

        # 无 registry 时走纯推理路径
        prompt = self.build_prompt(question, skills_context)

        messages = [{"role": "system", "content": prompt}]

        if image_path:
            import base64
            from PIL import Image
            from io import BytesIO

            img = Image.open(image_path)
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            # 超大图才压缩（VStarBench 原图 1500-5700px，不能压太狠）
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
                    {"type": "text", "text": "请分析这张图像并回答问题。"}
                ]
            })
        else:
            messages.append({"role": "user", "content": question})

        response = self.client.chat(messages)
        content = response.get("content", "")

        return self._parse_response(content)

    def _run_with_tools(self, question: str, image_path: Optional[str],
                        skills_context: str, registry, tool_guidance: Dict = None) -> Dict[str, Any]:
        """多轮工具调用路径：有 tool_guidance 时注入技能引导，无引导时让模型自主决定工具使用"""
        from tools.tool_schema import call_with_tools, TOOLS_SCHEMA

        # 构建工具引导文本（有 skill-based guidance 时注入）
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

        # 无引导时的提示
        if not tool_guidance:
            tool_guidance_text = """
[工具可用]
你可以使用以下工具来辅助视觉分析，如果认为工具能帮助你更准确地回答问题，请主动调用：
- detect_objects: 检测图像中的目标物体（查询用简单名词，如 person, car, dog）
- compare_positions: 比较两个物体的左右/上下位置
- find_color_dominant: 查找区域的 dominant color
- crop: 裁剪图像的某个区域
- enhance: 增强图像对比度/清晰度

注意：detect_objects 的查询必须使用简单名词（如 person, car），不要使用复杂描述（如 woman with yellow backpack）。"""

        # 工具路径用精简 prompt，去掉 JSON 输出格式要求（避免与 tool calling 冲突）
        tool_prompt = f"""{self._system_prompt}

问题：{question}
{f"相关技能提示：{skills_context}" if skills_context else ""}{tool_guidance_text}

你可以使用工具来辅助分析。请先用工具获取需要的信息，然后给出最终答案。"""
        messages = [{"role": "system", "content": tool_prompt}]

        img_b64 = ""
        if image_path:
            import base64
            from PIL import Image
            from io import BytesIO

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
                    {"type": "text", "text": "请分析这张图像并回答问题。"}
                ]
            })
        else:
            messages.append({"role": "user", "content": question})

        content, tool_calls = call_with_tools(
            self.client, messages, img_b64, registry, max_turns=5, verbose=True
        )

        print(f"  [TOOL PATH] tool_calls: {len(tool_calls)}, content[:80]: {str(content)[:80]}")

        result = self._parse_response(content)
        result["tool_calls"] = tool_calls
        return result

    @abstractmethod
    def _parse_response(self, content: str) -> Dict[str, Any]:
        """解析 VLM 输出"""
        pass
