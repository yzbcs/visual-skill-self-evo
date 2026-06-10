"""
工具注册表 - 管理所有可用工具
"""

from typing import Dict, List, Optional, Any
from .base import Tool, ToolResult


class ToolRegistry:
    """工具注册表（单例）"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tools: Dict[str, Tool] = {}
            cls._instance._categories: Dict[str, List[str]] = {}
        return cls._instance

    def register(self, tool: Tool) -> None:
        """注册工具"""
        self._tools[tool.name] = tool
        if tool.category not in self._categories:
            self._categories[tool.category] = []
        if tool.name not in self._categories[tool.category]:
            self._categories[tool.category].append(tool.name)

    def get(self, name: str) -> Optional[Tool]:
        """获取工具"""
        return self._tools.get(name)

    def call(self, tool_name: str, image: str, **kwargs) -> ToolResult:
        """调用工具"""
        tool = self._tools.get(tool_name)
        if not tool:
            return ToolResult(success=False, error=f"Tool '{tool_name}' not found")

        # 验证输入
        valid, msg = tool.validate_input(**kwargs)
        if not valid:
            return ToolResult(success=False, error=f"Invalid input: {msg}")

        try:
            return tool.execute(image, **kwargs)
        except Exception as e:
            return ToolResult(success=False, error=str(e))

    def list_tools(self, category: str = None) -> List[str]:
        """列出工具"""
        if category:
            return self._categories.get(category, [])
        return list(self._tools.keys())

    def get_all_metadata(self) -> List[Dict[str, Any]]:
        """获取所有工具的元信息"""
        return [tool.get_metadata() for tool in self._tools.values()]

    def clear(self) -> None:
        """清空注册表（用于测试）"""
        self._tools.clear()
        self._categories.clear()


# 全局注册表实例
_registry: Optional[ToolRegistry] = None


def get_registry() -> ToolRegistry:
    """获取全局注册表"""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry


def register_tool(tool: Tool) -> None:
    """注册工具到全局注册表"""
    get_registry().register(tool)


def call_tool(tool_name: str, image: str, **kwargs) -> ToolResult:
    """调用工具"""
    return get_registry().call(tool_name, image, **kwargs)
