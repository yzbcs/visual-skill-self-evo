"""
工具基类定义
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool
    result: Optional[Dict[str, Any]] = None
    image: Optional[str] = None  # base64 编码的返回图像
    error: Optional[str] = None


class Tool(ABC):
    """工具基类"""

    name: str = ""
    description: str = ""
    category: str = ""  # basic | advanced | visual | stats | special

    input_schema: Dict[str, Any] = {}
    output_schema: Dict[str, Any] = {}

    def validate_input(self, **kwargs) -> tuple[bool, str]:
        """验证输入参数，返回 (是否有效, 错误信息)"""
        return True, ""

    @abstractmethod
    def execute(self, image: str, **kwargs) -> ToolResult:
        """执行工具"""
        raise NotImplementedError

    def get_metadata(self) -> Dict[str, Any]:
        """获取工具元信息"""
        return {
            "name": self.name,
            "description": self.description,
            "category": category,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
        }
