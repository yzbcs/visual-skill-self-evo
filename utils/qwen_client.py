"""
Qwen VL API Client + ReAct Agent

用途：SkillThinker 的 TrajectoryAnalyzer 等 Agent 的底层调用。

设计：
- QwenClient: 底层 API 调用，httpx 直连，支持 base64 图片
- Tool, ReActAgent: 多轮 ReAct 风格 agent，支持工具调用
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import httpx

# ──────────────────────────────────────────────────────────────────────────────
# QwenClient
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "qwen3-vl-flash"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class QwenClient:
    """Qwen VL API 调用封装。"""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 120.0,
        max_retries: int = 5,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        extra_payload: dict[str, Any] | None = None,
        return_full_response: bool = False,
    ) -> dict[str, Any]:
        """
        发一次 chat/completions 请求，返回 parsed JSON。

        Args:
            messages: [{role: "user"|"assistant"|"tool", content: ...}]
            tools: OpenAI-style tool definitions
        Returns:
            By default: {"role": "assistant", "content": "...", "tool_calls": [...]}
            If return_full_response=True: full JSON response from the API.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        if extra_payload:
            payload.update(extra_payload)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        for attempt in range(self.max_retries):
            try:
                resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
                if resp.status_code == 429 and attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
                data = resp.json()
                if return_full_response:
                    return data
                return data["choices"][0]["message"]
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429 and attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise

        raise RuntimeError("All retries failed")

    def ask(
        self,
        prompt: str,
        *,
        system: str = "",
        image_path: str | Path | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        """单轮简单调用。"""
        messages = self._build_messages(prompt, system, image_path)
        msg = self.chat(messages, temperature=temperature, max_tokens=max_tokens)
        return msg.get("content") or ""

    def _build_messages(
        self,
        prompt: str,
        system: str,
        image_path: str | Path | None,
    ) -> list[dict[str, Any]]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        content: list[dict[str, Any]] = []
        if image_path:
            img_b64 = _encode_image(image_path)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}})
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        return messages


def _encode_image(path: str | Path) -> str:
    """将图片文件转为 base64 字符串。"""
    import base64
    from io import BytesIO
    from PIL import Image
    img = Image.open(path).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# Tool definition
# ──────────────────────────────────────────────────────────────────────────────

class Tool:
    """ReAct Agent 工具定义。"""

    def __init__(
        self,
        name: str,
        description: str,
        params_schema: dict[str, Any],
        fn: Callable[..., str],
    ):
        self.name = name
        self.description = description
        self.params_schema = params_schema
        self.fn = fn

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.params_schema,
                    "required": list(self.params_schema.keys()),
                },
            },
        }

    def run(self, arguments: dict[str, Any]) -> str:
        """执行工具，返回字符串结果。"""
        return self.fn(**arguments)


# ──────────────────────────────────────────────────────────────────────────────
# 内置工具
# ──────────────────────────────────────────────────────────────────────────────

def _read_file_impl(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return f"[Error] File not found: {path}"
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        import pandas as pd
        xl = pd.ExcelFile(str(p))
        parts = []
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            parts.append(f"Sheet: {sheet}\nShape: {df.shape}\n{df.head(20).to_string()}")
        return "\n\n".join(parts)
    elif suffix in (".json", ".jsonl"):
        if suffix == ".jsonl":
            lines = p.read_text(encoding="utf-8").splitlines()
            return f"[{len(lines)} lines]\n" + "\n".join(lines[:10])
        else:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                keys = list(d.keys())[:5]
                return f"JSON dict with keys: {keys} (total {len(d)} entries)"
            elif isinstance(d, list):
                return f"JSON list with {len(d)} items"
            return str(d)[:500]
    else:
        try:
            text = p.read_text(encoding="utf-8")
            return text[:2000] + ("\n[TRUNCATED]" if len(text) > 2000 else "")
        except UnicodeDecodeError:
            return f"[Binary file, cannot read as text: {path}]"


def _exec_code_impl(code: str) -> str:
    """用 python3 执行代码，超时 30s。"""
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.stderr:
            return f"[stdout]\n{result.stdout}\n[stderr]\n{result.stderr}"
        return result.stdout or "(no output)"
    except subprocess.TimeoutExpired:
        return "[Error] Execution timed out after 30s"
    except Exception as e:
        return f"[Error] {type(e).__name__}: {e}"


def _search_trajectories_impl(query: str, data_dir: str = "") -> str:
    """在 trajectories 目录搜索包含关键词的轨迹。"""
    traj_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent / "data" / "trajectories"
    results = []
    for f in sorted(traj_dir.glob("*.jsonl")):
        lines = f.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            try:
                d = json.loads(line)
                if query.lower() in d.get("question", "").lower() or query.lower() in d.get("response", "").lower():
                    results.append(
                        f"=== {f.name}#pid={d['pid']} correct={d['correct']} skills={d.get('activated_skills',[])} ===\n"
                        f"Q: {d['question'][:150]}\n"
                        f"A: {d['answer']} | Pred: {d['prediction']}\n"
                        f"Response: {d.get('response','')[:300]}"
                    )
            except Exception:
                pass
        if len(results) >= 10:
            break
    if not results:
        return "No matching trajectories found."
    return "\n\n".join(results[:5])


# 预构建工具实例
TOOL_READ_FILE = Tool(
    name="read_file",
    description="Read the contents of a file. Supports txt, json, jsonl, xlsx.",
    params_schema={"path": {"type": "string", "description": "Absolute path to the file."}},
    fn=_read_file_impl,
)

TOOL_EXEC_CODE = Tool(
    name="exec_code",
    description="Execute Python code and return output. Has pandas, openpyxl available.",
    params_schema={"code": {"type": "string", "description": "The Python code to execute."}},
    fn=_exec_code_impl,
)

TOOL_SEARCH = Tool(
    name="search_trajectories",
    description="Search MathVista trajectory JSONL files for entries matching a query string.",
    params_schema={"query": {"type": "string", "description": "Search keyword (matches question or response)."}},
    fn=_search_trajectories_impl,
)

DEFAULT_TOOLS = [TOOL_READ_FILE, TOOL_EXEC_CODE, TOOL_SEARCH]


# ──────────────────────────────────────────────────────────────────────────────
# ReAct Agent
# ──────────────────────────────────────────────────────────────────────────────

class ReActAgent:
    """
    ReAct 风格多轮 Agent。

    每次迭代：
    1. 发消息给 Qwen（带工具定义）
    2. 若模型输出 tool_calls → 执行工具 → 追加结果 → 继续
    3. 若模型输出纯文本 → 返回结果
    4. 达到 max_turns → 返回
    """

    def __init__(
        self,
        client: QwenClient,
        tools: list[Tool] | None = None,
        system_prompt: str = "",
        max_turns: int = 5,
    ):
        self.client = client
        self.tools = tools or DEFAULT_TOOLS
        self.system_prompt = system_prompt
        self.max_turns = max_turns

    def run(self, user_message: str, *, image_path: str | Path | None = None) -> str:
        """
        运行 ReAct 循环，返回最终文本回复。
        """
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        # 初始用户消息
        content: list[dict[str, Any]] = []
        if image_path:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{_encode_image(image_path)}"},
            })
        content.append({"type": "text", "text": user_message})
        messages.append({"role": "user", "content": content})

        tool_schemas = [t.to_openai_schema() for t in self.tools]
        turn = 0

        while turn < self.max_turns:
            turn += 1
            msg = self.client.chat(messages, tools=tool_schemas)

            # 追加 assistant 消息
            messages.append(msg)

            # 无 tool_calls → 最终回复
            if "tool_calls" not in msg:
                return msg.get("content") or ""

            # 有 tool_calls → 执行并追加结果
            for tc in msg["tool_calls"]:
                func = tc["function"]
                name = func["name"]
                args = json.loads(func["arguments"]) if isinstance(func["arguments"], str) else func["arguments"]

                tool = next((t for t in self.tools if t.name == name), None)
                if tool:
                    result = tool.run(args)
                else:
                    result = f"[Error] Unknown tool: {name}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{turn}"),
                    "content": result,
                })

        # max_turns 到达
        final = messages[-1].get("content", "")
        return (f"[Max turns ({self.max_turns}) reached]\n{final}" if final else
                f"[Max turns ({self.max_turns}) reached]")


# ──────────────────────────────────────────────────────────────────────────────
# 快速入口
# ──────────────────────────────────────────────────────────────────────────────

def ask_analyzer(
    prompt: str,
    trajectory_path: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    max_turns: int = 5,
) -> str:
    """
    快速调用 TrajectoryAnalyzer 的入口。

    自动注入 system_prompt + 工具，读取指定轨迹文件。
    """
    client = QwenClient(model=model)
    agent = ReActAgent(
        client=client,
        tools=DEFAULT_TOOLS,
        system_prompt=_ANALYZER_SYSTEM_PROMPT,
        max_turns=max_turns,
    )
    return agent.run(prompt)


_ANALYZER_SYSTEM_PROMPT = """You are a MathVista trajectory analysis expert.

You are analyzing a model execution trajectory (question, model response, ground truth).
Your goal: find the root cause of failure and suggest a skill that would prevent it.

You have tools:
- read_file(path): Read any file (trajectories, skills, scores)
- exec_code(code): Execute Python code
- search_trajectories(query): Search for similar trajectories

Process:
1. Read the trajectory file to understand the problem
2. Compare prediction vs ground truth
3. Identify failure type: visual_reading_error / calculation_error / reasoning_hop / format_error
4. Find what skill is missing
5. Output structured analysis

Output format:
```json
{
  "failure_type": "...",
  "root_cause": "...",
  "missing_skill": "...",
  "suggested_fix": "..."
}
```"""
