"""
AutoGen 执行器 - 执行技能工具调用
"""

import os
import sys
import importlib.util
import inspect
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from autogen.coding import CodeBlock
from autogen.coding.jupyter import JupyterCodeExecutor, LocalJupyterServer


class SkillExecutor:
    """技能工具执行器"""

    def __init__(self, work_dir="/tmp/skill_exec", tools_dir=None, use_jupyter=None):
        """
        初始化执行器

        Args:
            work_dir: 工作目录，存放临时文件
            tools_dir: 工具代码目录，默认从 skills/tools/reasoning 加载
            use_jupyter: 是否使用 JupyterCodeExecutor。默认只在环境变量
                SKILL_EXECUTOR_USE_JUPYTER=1 时启用。
        """
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)

        self.tools_dir = tools_dir or str(
            Path(__file__).parent / "skills" / "tools" / "reasoning"
        )

        self.server = None
        self.executor = None
        self.direct_tools = {}
        if use_jupyter is None:
            use_jupyter = os.environ.get("SKILL_EXECUTOR_USE_JUPYTER") == "1"

        if not use_jupyter:
            self._load_direct_tools()
            return

        try:
            # 初始化 Jupyter 环境
            self.server = LocalJupyterServer()
            self.executor = JupyterCodeExecutor(self.server, output_dir=work_dir)

            # 加载工具代码
            self._init_environment()
        except Exception as e:
            # Sandbox/local binding can block Jupyter gateway startup. For this
            # project we only need known local tool functions, so fall back to a
            # direct function registry instead of starting a kernel server.
            print(f"Warning: Jupyter executor unavailable, using direct tool executor: {e}")
            self.server = None
            self.executor = None
            self._load_direct_tools()

    def _init_environment(self):
        """初始化 Jupyter 环境，加载所有工具代码"""
        init_code = self._load_tools_code()

        if init_code:
            result = self.executor.execute_code_blocks([
                CodeBlock(language="python", code=init_code)
            ])
            if result.exit_code != 0:
                print(f"Warning: 环境初始化有错误: {result.output}")

    def _load_tools_code(self) -> str:
        """从工具目录加载所有工具代码"""
        tools_path = Path(self.tools_dir)

        if not tools_path.exists():
            return ""

        code_parts = []
        code_parts.append("# 加载技能工具")

        # 导入基础模块
        code_parts.append("import sys")
        code_parts.append("import os")
        code_parts.append("import math")
        code_parts.append("import json")

        # 加载每个工具文件
        for tool_file in sorted(tools_path.glob("*.py")):
            if tool_file.name == "__init__.py":
                continue

            tool_name = tool_file.stem
            code_parts.append(f"\n# 加载 {tool_name}")
            code_parts.append(f"sys.path.insert(0, r'{tool_file.parent}')")
            code_parts.append(f"from {tool_file.stem} import *")

        return "\n".join(code_parts)

    def execute(self, tool_name: str, args):
        """
        执行工具

        Args:
            tool_name: 工具名
            args: 参数（可以是 dict, list, 或单个值）

        Returns:
            dict: {"result": str, "files": list} 或 {"error": str}
        """
        if self.executor is None:
            return self._execute_direct(tool_name, args)

        # 构造调用代码
        if isinstance(args, dict):
            if "args" in args:
                # 混合模式：位置参数 + 关键字参数
                pos_args = args["args"]
                kwargs = {k: v for k, v in args.items() if k != "args"}
                args_str = ", ".join([self._format_arg(a) for a in pos_args])
                if kwargs:
                    args_str += ", " + ", ".join([f"{k}={self._format_arg(v)}" for k, v in kwargs.items()])
                code = f"result = {tool_name}({args_str})"
            else:
                # 纯关键字参数
                code = f"result = {tool_name}(**{self._format_args_dict(args)})"
        elif isinstance(args, (list, tuple)):
            # 位置参数列表
            args_str = ", ".join([self._format_arg(a) for a in args])
            code = f"result = {tool_name}({args_str})"
        else:
            # 单个参数
            code = f"result = {tool_name}({self._format_arg(args)})"

        # 执行代码
        # 先执行用户代码
        code_with_print = code + "\nprint(f'__RESULT__: {result}')"
        result = self.executor.execute_code_blocks([
            CodeBlock(language="python", code=code_with_print)
        ])

        if result.exit_code != 0:
            return {
                "error": result.output,
                "code": code
            }

        # 从 output 中提取结果
        output = result.output or ""
        result_value = output

        # 查找 __RESULT__ 标记
        if "__RESULT__:" in output:
            parts = output.split("__RESULT__:")
            result_value = parts[-1].strip()
            # 去掉可能的多余输出
            if "\n" in result_value:
                result_value = result_value.split("\n")[0].strip()

        return {
            "result": result_value,
            "files": result.output_files or [],
            "code": code
        }

    def _load_direct_tools(self):
        """Load known tool functions directly from tools_dir."""
        tools_path = Path(self.tools_dir)
        if not tools_path.exists():
            return

        for tool_file in sorted(tools_path.glob("*.py")):
            if tool_file.name == "__init__.py":
                continue
            module_name = f"_skill_tool_{tool_file.stem}"
            spec = importlib.util.spec_from_file_location(module_name, tool_file)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            for name, value in vars(module).items():
                if inspect.isfunction(value) and not name.startswith("_"):
                    self.direct_tools[name] = value

    def _split_direct_args(self, args):
        if isinstance(args, dict):
            if "args" in args:
                pos_args = args["args"]
                kwargs = {k: v for k, v in args.items() if k != "args"}
                return list(pos_args), kwargs
            return [], args
        if isinstance(args, (list, tuple)):
            return list(args), {}
        if args == {}:
            return [], {}
        return [args], {}

    def _execute_direct(self, tool_name: str, args):
        fn = self.direct_tools.get(tool_name)
        if fn is None:
            return {
                "error": f"Unknown tool: {tool_name}",
                "available_tools": sorted(self.direct_tools),
            }

        pos_args, kwargs = self._split_direct_args(args)
        try:
            result_value = fn(*pos_args, **kwargs)
        except Exception as e:
            return {
                "error": f"{type(e).__name__}: {e}",
                "code": f"{tool_name}(... direct)",
            }

        files = []
        if isinstance(result_value, dict):
            for key in ("scratchpad_path", "output_path", "image_path"):
                path = result_value.get(key)
                if isinstance(path, str) and os.path.exists(path):
                    files.append(path)

        return {
            "result": repr(result_value),
            "files": files,
            "code": f"{tool_name}(... direct)",
        }

    def _format_arg(self, arg) -> str:
        """格式化单个参数"""
        if arg is None:
            return "None"
        elif isinstance(arg, bool):
            return "True" if arg else "False"
        elif isinstance(arg, (int, float)):
            return str(arg)
        elif isinstance(arg, str):
            # 检查是否需要引号
            if arg.startswith("/") or arg.startswith("."):
                # 文件路径不需要引号
                return f'"{arg}"'
            else:
                return f'"{arg}"'
        elif isinstance(arg, (list, tuple)):
            items = ", ".join([self._format_arg(a) for a in arg])
            if isinstance(arg, tuple):
                return f"({items})"
            return f"[{items}]"
        elif isinstance(arg, dict):
            return self._format_args_dict(arg)
        else:
            return f'"{str(arg)}"'

    def _format_args_dict(self, args: dict) -> str:
        """格式化参数字典"""
        items = []
        for k, v in args.items():
            items.append(f'"{k}": {self._format_arg(v)}')
        return "{" + ", ".join(items) + "}"

    def cleanup(self):
        """清理资源"""
        if self.server is not None:
            try:
                self.server.stop()
            except Exception:
                pass


def test():
    """测试执行器"""
    executor = SkillExecutor(work_dir="/tmp/skill_exec_test")

    # 测试 compare_values
    print("=== 测试 compare_values ===")
    result = executor.execute("compare_values", {"args": [15, 12], "operator": ">"})
    print(f"结果: {result}")

    # 测试 calculate_with_unit
    print("\n=== 测试 calculate_with_unit ===")
    result = executor.execute("calculate_with_unit", [100, "cm", "m"])
    print(f"结果: {result}")

    executor.cleanup()
    print("\n测试完成")


if __name__ == "__main__":
    test()
