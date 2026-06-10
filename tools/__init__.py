"""
工具模块 - 视觉推理技能系统的可调用工具

使用方式：
    from tools import setup_tools, get_registry, call_tool

    # 初始化
    registry = setup_tools()

    # 调用工具
    result = registry.call("crop", image=img_b64, region=[100, 100, 200, 200])
"""

from .base import Tool, ToolResult
from .registry import ToolRegistry, get_registry, register_tool, call_tool
from .executor import SkillExecutor, execute_with_fallback
from .impl import (
    GridCropTool,
    DetectObjectsTool,
    CountObjectsTool,
    ComparePositionsTool,
    FindColorDominantTool,
    PixelStatsTool,
    CropTool,
    EnhanceTool,
    RotateTool,
    ZoomTool,
    OCRTool,
)

__all__ = [
    # 基类
    "Tool",
    "ToolResult",
    # 注册表
    "ToolRegistry",
    "get_registry",
    "register_tool",
    "call_tool",
    # 执行器
    "SkillExecutor",
    "execute_with_fallback",
    # 工具实现
    "GridCropTool",
    "DetectObjectsTool",
    "CountObjectsTool",
    "ComparePositionsTool",
    "FindColorDominantTool",
    "PixelStatsTool",
    "CropTool",
    "EnhanceTool",
    "RotateTool",
    "ZoomTool",
    "OCRTool",
]


def setup_tools(vlm_client=None, device=None) -> ToolRegistry:
    """初始化所有工具并注册到全局注册表

    Args:
        vlm_client: 保留参数（兼容旧调用），不再使用
        device: GroundingDINO 推理设备，None 表示自动选择

    Returns:
        ToolRegistry: 已注册所有工具的注册表
    """
    registry = get_registry()

    # 基础图像处理
    registry.register(GridCropTool())
    registry.register(CropTool())
    registry.register(EnhanceTool())
    registry.register(RotateTool())
    registry.register(ZoomTool())

    # 目标检测（GroundingDINO）
    registry.register(DetectObjectsTool(device=device))

    # 计数工具（复用 GroundingDINO）
    registry.register(CountObjectsTool(device=device))

    # 视觉特殊操作
    registry.register(ComparePositionsTool())
    registry.register(FindColorDominantTool(vlm_model="qwen3-vl-flash"))
    registry.register(PixelStatsTool())

    # OCR 工具（EasyOCR）— CPU 模式，避免显存不足
    registry.register(OCRTool(gpu=False))

    return registry
