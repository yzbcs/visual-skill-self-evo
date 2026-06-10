"""
裁剪和基础图像处理工具
"""

from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from ..base import Tool, ToolResult
from ..utils import decode_image, encode_image, crop_image, clamp_bbox


class GridCropTool(Tool):
    """将图像切分成 rows x cols 网格，返回每格的裁剪图。

    用于在不依赖目标检测器的情况下，通过网格裁剪放大让 VLM 直接识别小物体。

    输入: rows=2, cols=2, overlap=0.1
    输出: cells=[{row, col, bbox, image(base64)}, ...]
    """

    name = "grid_crop"
    description = "将图像切分为网格，返回每格的放大裁剪图"
    category = "basic"

    input_schema = {
        "rows": {
            "type": "int",
            "description": "行数（垂直方向切几份）",
            "required": True
        },
        "cols": {
            "type": "int",
            "description": "列数（水平方向切几份）",
            "required": True
        },
        "overlap": {
            "type": "float",
            "default": 0.1,
            "description": "相邻格子的重叠比例 (0.0-0.3)"
        }
    }

    output_schema = {
        "cells": {"type": "list[dict]", "description": "每格的 {row, col, bbox, image}"},
        "grid_size": {"type": "tuple", "description": "(rows, cols)"},
        "original_size": {"type": "tuple", "description": "原图 (w, h)"}
    }

    def execute(self, image: str, **kwargs) -> ToolResult:
        rows = max(1, min(5, kwargs.get("rows", 2)))
        cols = max(1, min(5, kwargs.get("cols", 2)))
        overlap = max(0.0, min(0.3, kwargs.get("overlap", 0.1)))

        img = decode_image(image)
        h, w = img.shape[:2]

        cell_h = h / rows
        cell_w = w / cols
        # overlap 在像素层面的外扩
        oh = int(cell_h * overlap)
        ow = int(cell_w * overlap)

        cells = []
        for r in range(rows):
            for c in range(cols):
                y1 = max(0, int(r * cell_h) - oh)
                y2 = min(h, int((r + 1) * cell_h) + oh)
                x1 = max(0, int(c * cell_w) - ow)
                x2 = min(w, int((c + 1) * cell_w) + ow)

                cropped = img[y1:y2, x1:x2]
                cells.append({
                    "row": r,
                    "col": c,
                    "bbox": [x1, y1, x2, y2],
                    "image": encode_image(cropped),
                })

        # 将所有裁剪图 b64 存入 result，由调用方提取
        return ToolResult(
            success=True,
            result={
                "cells": cells,  # 每个 cell 含 row, col, bbox, image
                "grid_size": (rows, cols),
                "original_size": (w, h),
            },
        )


class CropTool(Tool):
    """裁剪图像指定区域

    输入: region=[x1,y1,x2,y2], padding_ratio=0.1
    输出: image=base64
    """

    name = "crop"
    description = "裁剪图像指定区域"
    category = "basic"

    input_schema = {
        "region": {
            "type": "list[float]",
            "description": "裁剪区域 [x1, y1, x2, y2]",
            "required": True
        },
        "padding_ratio": {
            "type": "float",
            "default": 0.0,
            "description": "外扩比例 (0.0-0.5)"
        }
    }

    output_schema = {
        "image": {"type": "base64", "description": "裁剪后的图像"},
        "region": {"type": "list[float]", "description": "实际裁剪区域"},
        "original_size": {"type": "tuple", "description": "原图尺寸 (w, h)"}
    }

    def execute(self, image: str, **kwargs) -> ToolResult:
        region = kwargs.get("region", [])
        padding_ratio = kwargs.get("padding_ratio", 0.0)

        if len(region) != 4:
            return ToolResult(success=False, error="Invalid region format")

        img = decode_image(image)
        h, w = img.shape[:2]

        # 裁剪
        cropped = crop_image(img, region, padding_ratio)

        return ToolResult(
            success=True,
            result={
                "region": region,
                "original_size": (w, h)
            },
            image=encode_image(cropped)
        )


class EnhanceTool(Tool):
    """增强图像对比度/锐化/饱和度

    输入: operations=["contrast", "sharpen", "saturate"], strength=1.5, region=[x1,y1,x2,y2]
    输出: image=base64
    """

    name = "enhance"
    description = "增强图像对比度/锐化/饱和度"
    category = "basic"

    input_schema = {
        "operations": {
            "type": "list[str]",
            "enum": ["contrast", "sharpen", "saturate", "brightness", "edge"],
            "description": "增强操作列表",
            "required": True
        },
        "strength": {
            "type": "float",
            "default": 1.5,
            "description": "增强强度 (0.5-3.0)"
        },
        "region": {
            "type": "list[float]",
            "description": "可选：只增强指定区域 [x1, y1, x2, y2]"
        }
    }

    output_schema = {
        "image": {"type": "base64", "description": "增强后的图像"},
        "applied_operations": {"type": "list[str]", "description": "实际执行的操作"}
    }

    def execute(self, image: str, **kwargs) -> ToolResult:
        operations = kwargs.get("operations", ["contrast"])
        strength = kwargs.get("strength", 1.5)
        region = kwargs.get("region")

        img = decode_image(image)

        # 如果指定了区域，先裁剪
        if region and len(region) == 4:
            img = crop_image(img, region)

        pil_img = Image.fromarray(img.astype(np.uint8))
        applied = []

        for op in operations:
            if op == "contrast":
                enhancer = ImageEnhance.Contrast(pil_img)
                pil_img = enhancer.enhance(strength)
                applied.append("contrast")
            elif op == "sharpen":
                from PIL.ImageFilter import UnsharpMask
                pil_img = pil_img.filter(UnsharpMask(radius=2, percent=int(strength * 150)))
                applied.append("sharpen")
            elif op == "saturate":
                enhancer = ImageEnhance.Color(pil_img)
                pil_img = enhancer.enhance(strength)
                applied.append("saturate")
            elif op == "brightness":
                enhancer = ImageEnhance.Brightness(pil_img)
                pil_img = enhancer.enhance(strength)
                applied.append("brightness")
            elif op == "edge":
                pil_img = pil_img.filter(ImageFilter.FIND_EDGES)
                applied.append("edge")

        return ToolResult(
            success=True,
            result={"applied_operations": applied},
            image=encode_image(np.array(pil_img))
        )


class RotateTool(Tool):
    """旋转图像

    输入: angle=45, expand=True
    输出: image=base64
    """

    name = "rotate"
    description = "旋转图像到正确方向"
    category = "basic"

    input_schema = {
        "angle": {
            "type": "float",
            "description": "旋转角度 (度)",
            "required": True
        },
        "expand": {
            "type": "bool",
            "default": True,
            "description": "是否扩展画布以容纳旋转后的图像"
        }
    }

    output_schema = {
        "image": {"type": "base64", "description": "旋转后的图像"},
        "angle": {"type": "float", "description": "实际旋转角度"}
    }

    def execute(self, image: str, **kwargs) -> ToolResult:
        angle = kwargs.get("angle", 0)
        expand = kwargs.get("expand", True)

        img = decode_image(image)
        pil_img = Image.fromarray(img.astype(np.uint8))

        rotated = pil_img.rotate(angle, expand=expand, fillcolor=(255, 255, 255))

        return ToolResult(
            success=True,
            result={"angle": angle},
            image=encode_image(np.array(rotated))
        )


class ZoomTool(Tool):
    """放大图像的指定区域以查看更多细节

    输入: region=[x1,y1,x2,y2], scale=2.0
    输出: image=base64
    """

    name = "zoom"
    description = "放大图像的指定区域以查看更多细节"
    category = "basic"

    input_schema = {
        "region": {
            "type": "list[float]",
            "description": "要放大的区域 [x1, y1, x2, y2]",
            "required": True
        },
        "scale": {
            "type": "float",
            "default": 2.0,
            "description": "放大倍数 (1.0-5.0)"
        }
    }

    output_schema = {
        "image": {"type": "base64", "description": "放大后的图像"},
        "scale": {"type": "float", "description": "实际放大倍数"},
        "original_size": {"type": "list[int]", "description": "原始尺寸 [w, h]"},
        "zoomed_size": {"type": "list[int]", "description": "放大后尺寸 [w, h]"}
    }

    def execute(self, image: str, **kwargs) -> ToolResult:
        region = kwargs.get("region", [])
        scale = kwargs.get("scale", 2.0)

        if len(region) != 4:
            return ToolResult(success=False, error="Invalid region format")

        scale = max(1.0, min(5.0, scale))

        img = decode_image(image)
        h, w = img.shape[:2]

        # 裁剪目标区域
        x1, y1, x2, y2 = region
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        cropped = img[y1:y2, x1:x2]
        pil_cropped = Image.fromarray(cropped.astype(np.uint8))

        # 放大
        orig_w, orig_h = pil_cropped.size
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        zoomed = pil_cropped.resize((new_w, new_h), Image.LANCZOS)

        return ToolResult(
            success=True,
            result={
                "scale": scale,
                "original_size": [orig_w, orig_h],
                "zoomed_size": [new_w, new_h]
            },
            image=encode_image(np.array(zoomed))
        )
