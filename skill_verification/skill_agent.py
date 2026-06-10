"""
技能 Agent - 串联 VLM、解析器、执行器
"""

import os
import sys
import base64
from pathlib import Path
from io import BytesIO

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image

from utils.qwen_client import QwenClient
from skill_verification.parser import parse_tool_call
from skill_verification.executor import SkillExecutor
from skill_verification.skill_loader import get_skill_for_question


# System Prompt
BASE_SYSTEM_PROMPT = """你是一个视觉推理助手。

可用的工具：
- compare_values(a, b, operator): 比较两个值，operator 可以是 ">", "<", ">=", "<=", "=="
- calculate_with_unit(value, from_unit, to_unit): 单位换算
- count_blocks_3d(dimensions, holes): 3D 方块计数，dimensions 是列表如 [5,5,5]
- trace_rolling_object(sides_count, path_sides, roll_count): 追踪滚动物体
- trace_path_length(square_side, triangle_side, point_type, num_rolls): 计算滚动轨迹长度
- build_visual_scratchpad(image_path, output_path=None, crop_ratio=0.62): 把原图、增强图、边缘图和中心裁剪图合成一张视觉 scratchpad
- match_to_options(value, options): 将计算结果与选项匹配
- count_frogs_on_island(image_path): 统计岛屿上的青蛙数量
- count_string_pieces(image_path): 统计图像中绳子的段数

重要规则：
1. 你**必须先调用工具获取计算结果**，才能回答问题
2. 输出格式：只输出工具调用，不要输出其他内容
3. 格式示例：compare_values(15, 12, ">")
4. 先调用工具，等拿到结果后，再用结果继续推理或输出最终答案
5. 如果不需要工具，直接输出答案
6. 对于图像相关问题，可以使用工具分析图像
"""


class SkillAgent:
    """技能 Agent"""

    def __init__(self, work_dir="/tmp/skill_agent", model="qwen3-vl-flash"):
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)

        self.client = QwenClient(model=model)
        self.executor = SkillExecutor(work_dir=work_dir)
        self.current_image_path = None

    def run(self, question: str, image=None, max_turns=5, skill_context: str = ""):
        """
        运行 Agent

        Args:
            question: 问题
            image: PIL Image 或 None
            max_turns: 最大轮次
            skill_context: 仅用于技能匹配的上下文，不会发给 VLM

        Returns:
            str: 最终答案
        """
        # 加载技能
        skill_match_text = f"{skill_context}\n{question}" if skill_context else question
        matched_skills, skill_prompt = get_skill_for_question(skill_match_text)

        # 构建 system prompt
        system_prompt = BASE_SYSTEM_PROMPT + skill_prompt
        messages = [{"role": "system", "content": system_prompt}]

        # 处理初始图片
        if image:
            self.current_image_path = f"{self.work_dir}/current.jpg"
            image.save(self.current_image_path)

            # 转 base64
            with open(self.current_image_path, 'rb') as f:
                img_b64 = base64.b64encode(f.read()).decode()

            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": question}
                ]
            })
        else:
            messages.append({"role": "user", "content": question})

        # 主循环
        for turn in range(max_turns):
            # 调用 VLM
            response = self.client.chat(messages)
            content = response.get("content", "")

            # 尝试解析工具调用
            tool_call = parse_tool_call(content)

            if tool_call:
                tool_name = tool_call["name"]
                args = tool_call["args"]

                # 路径替换：如果 args 中包含 image_path 等占位符，替换为当前图片路径
                if isinstance(args, str) and args in ['image_path', 'image', 'img', 'path']:
                    args = self.current_image_path
                elif isinstance(args, dict):
                    for k in ['image_path', 'image', 'img', 'path']:
                        if k in args and isinstance(args[k], str) and args[k] in ['image_path', 'image', 'img', 'path']:
                            args[k] = self.current_image_path

                # 执行工具
                result = self.executor.execute(tool_name, args)

                # 记录 VLM 的输出
                messages.append({"role": "assistant", "content": content})

                # 反馈结果
                if "error" in result:
                    feedback = f"工具执行错误: {result['error']}"
                else:
                    tool_result_str = result['result']

                    # 如果是 match_to_options 的结果且精确匹配，返回答案
                    if 'exact_match' in tool_result_str and 'True' in tool_result_str:
                        if 'answer' in tool_result_str:
                            import re
                            match = re.search(r"'answer':\s*(\d+)", tool_result_str)
                            if match:
                                self.executor.cleanup()
                                return match.group(1)

                    feedback = f"结果: {tool_result_str}"

                    # 如果有生成文件（图片），更新当前图片
                    if result.get("files"):
                        self.current_image_path = result["files"][0]
                    elif tool_name == "build_visual_scratchpad":
                        import re
                        match = re.search(r"['\"]scratchpad_path['\"]:\s*['\"]([^'\"]+)['\"]", tool_result_str)
                        if match and os.path.exists(match.group(1)):
                            self.current_image_path = match.group(1)

                messages.append({"role": "user", "content": feedback})

                # 如果有新图片，下一轮也要传给 VLM
                if self.current_image_path:
                    with open(self.current_image_path, 'rb') as f:
                        img_b64 = base64.b64encode(f.read()).decode()
                    messages.append({
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                            {"type": "text", "text": "（续）继续推理，或输出最终答案"}
                        ]
                    })
            else:
                # 没有工具调用，检查是否在推理文字中提到了工具
                # 如果有工具名但格式不对，提醒 VLM
                if any(tool in content for tool in ["trace_path_length", "match_to_options", "compare_values", "calculate_with_unit"]):
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": "请用正确的工具调用格式输出，例如：trace_path_length(1, 3.5, 'center', 3)"})
                elif turn < max_turns - 1:
                    # 还没到最后一轮，让 VLM 必须用工具
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": "你必须先调用工具计算结果才能回答。请输出工具调用格式。"})
                else:
                    # 最后一轮了，返回当前内容
                    self.executor.cleanup()
                    return content

        self.executor.cleanup()
        return "达到最大轮次"

    def cleanup(self):
        self.executor.cleanup()


def test_simple():
    """测试简单对话（无工具）"""
    agent = SkillAgent(work_dir="/tmp/skill_agent_test")

    # 测试不需要工具的问题
    question = "What is 2 + 2?"
    answer = agent.run(question)
    print(f"Q: {question}")
    print(f"A: {answer}")

    agent.cleanup()


def test_with_tool():
    """测试工具调用"""
    agent = SkillAgent(work_dir="/tmp/skill_agent_test2")

    # 测试需要工具的问题
    question = 'Is 15 greater than 12? Use compare_values tool.'
    answer = agent.run(question)
    print(f"Q: {question}")
    print(f"A: {answer}")

    agent.cleanup()


if __name__ == "__main__":
    test_simple()
