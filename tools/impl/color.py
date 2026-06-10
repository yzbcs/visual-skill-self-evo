"""
颜色提取工具

FindColorDominantTool: VLM 裁剪判断 + 像素统计参考
PixelStatsTool: 区域像素统计
"""

import os
from typing import Any, Dict, Optional

import cv2
import numpy as np
import httpx
from io import BytesIO
import base64
from PIL import Image

from ..base import Tool, ToolResult
from ..utils import decode_image, encode_image, crop_image, clamp_bbox


class FindColorDominantTool(Tool):
    """通过 VLM 看裁剪区域判断颜色，同时提供像素统计作参考。

    流程：
    1. 裁剪指定区域（加 padding）
    2. 发给 VLM 问"这个区域物体是什么颜色"
    3. 同时做像素级 HSV 分析作为辅助参考
    4. 返回 VLM 判断 + 像素统计

    输入: region=[x1,y1,x2,y2]
    输出: {vlm_color, region_info, pixel_analysis}
    """

    name = "find_color_dominant"
    description = "通过 VLM 分析裁剪区域的物体颜色，同时提供像素统计参考"
    category = "special"

    input_schema = {
        "region": {
            "type": "list[float]",
            "description": "区域 [x1, y1, x2, y2]",
            "required": True
        }
    }

    output_schema = {
        "vlm_color": {"type": "str", "description": "VLM 判断的颜色"},
        "region_info": {"type": "dict", "description": "区域信息"},
        "pixel_analysis": {"type": "dict", "description": "像素统计参考"}
    }

    COLOR_RANGES = {
        "red": {"lower": np.array([0, 50, 50]), "upper": np.array([10, 255, 255])},
        "orange": {"lower": np.array([10, 50, 50]), "upper": np.array([25, 255, 255])},
        "yellow": {"lower": np.array([26, 50, 50]), "upper": np.array([35, 255, 255])},
        "green": {"lower": np.array([36, 50, 50]), "upper": np.array([85, 255, 255])},
        "cyan": {"lower": np.array([86, 50, 50]), "upper": np.array([100, 255, 255])},
        "blue": {"lower": np.array([101, 50, 50]), "upper": np.array([130, 255, 255])},
        "purple": {"lower": np.array([131, 50, 50]), "upper": np.array([165, 255, 255])},
        "pink": {"lower": np.array([166, 50, 50]), "upper": np.array([180, 255, 255])},
    }

    def __init__(self, vlm_model: str = "qwen3-vl-flash"):
        self._vlm_model = vlm_model
        self._api_key = os.environ.get("DASHSCOPE_API_KEY", "")
        self._base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    def _call_vlm(self, crop_b64: str) -> Optional[str]:
        """发裁剪图给 VLM 问颜色，返回颜色词"""
        prompt = (
            "Look at this cropped region of an image. "
            "What is the dominant/main color of the object visible here? "
            "Reply with ONE color word only (e.g. red, blue, green, yellow, orange, "
            "purple, pink, white, black, gray, brown, silver, gold)."
        )
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
            {"type": "text", "text": prompt},
        ]}]
        payload = {
            "model": self._vlm_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 32,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = httpx.post(
                f"{self._base_url}/chat/completions",
                json=payload, headers=headers, timeout=60,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"].get("content", "").strip()
        except Exception:
            return None

    def _pixel_analysis(self, cropped: np.ndarray) -> Dict[str, Any]:
        """像素级 HSV 分析作为辅助参考"""
        hsv = cv2.cvtColor(cropped, cv2.COLOR_RGB2HSV)
        mean_rgb = cropped.mean(axis=(0, 1)).astype(int)
        mean_hsv = hsv.mean(axis=(0, 1)).astype(int)
        dominant = self._find_dominant_in_hsv(hsv)
        return {
            "rgb": {"R": int(mean_rgb[0]), "G": int(mean_rgb[1]), "B": int(mean_rgb[2])},
            "hsv": {"H": int(mean_hsv[0]), "S": int(mean_hsv[1]), "V": int(mean_hsv[2])},
            "name": dominant,
        }

    def execute(self, image: str, **kwargs) -> ToolResult:
        region = kwargs.get("region", [])

        if len(region) != 4:
            return ToolResult(success=False, error="Invalid region format")

        img = decode_image(image)
        h, w = img.shape[:2]

        region = clamp_bbox(region, w, h)
        rw, rh = int(region[2] - region[0]), int(region[3] - region[1])

        # 裁剪（加 15% padding）
        cropped = crop_image(img, region, padding_ratio=0.15)
        crop_b64 = encode_image(cropped)

        # VLM 判断颜色
        vlm_color = self._call_vlm(crop_b64)

        # 像素分析作参考
        pixel = self._pixel_analysis(cropped)

        result = {
            "vlm_color": vlm_color or "unknown",
            "region_info": {
                "bbox": [int(v) for v in region],
                "size": f"{rw}×{rh}px",
                "small_region": rw < 50 or rh < 50,
            },
            "pixel_analysis": pixel,
        }

        return ToolResult(success=True, result=result)

    def _find_dominant_in_hsv(self, hsv: np.ndarray) -> str:
        """在 HSV 空间找主色调（像素级辅助分析）"""
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        mask = (s > 30) & (v > 30)

        if not mask.any():
            if v.mean() < 50:
                return "black"
            elif v.mean() > 200:
                return "white"
            else:
                return "gray"

        color_counts = {}
        for color_name, ranges in self.COLOR_RANGES.items():
            lower, upper = ranges["lower"], ranges["upper"]
            if color_name == "red":
                color_mask = mask & ((h <= upper[0]) | (h >= 170))
            else:
                color_mask = mask & (h >= lower[0]) & (h <= upper[0])
            color_counts[color_name] = color_mask.sum()

        if color_counts:
            return max(color_counts, key=color_counts.get)
        return "unknown"


class PixelStatsTool(Tool):
    """计算区域的像素统计信息"""

    name = "pixel_stats"
    description = "计算区域的像素统计信息"
    category = "stats"

    input_schema = {
        "region": {
            "type": "list[float]",
            "description": "区域 [x1, y1, x2, y2]",
            "required": True
        },
        "stat": {
            "type": "str",
            "enum": ["mean", "std", "histogram", "dominant_color", "all"],
            "default": "all"
        }
    }

    output_schema = {
        "mean": {"type": "dict"},
        "std": {"type": "dict"},
        "histogram": {"type": "dict"},
        "dominant_color": {"type": "dict"}
    }

    def execute(self, image: str, **kwargs) -> ToolResult:
        region = kwargs.get("region", [])
        stat = kwargs.get("stat", "all")

        if len(region) != 4:
            return ToolResult(success=False, error="Invalid region format")

        img = decode_image(image)
        h, w = img.shape[:2]
        region = clamp_bbox(region, w, h)
        cropped = crop_image(img, region)

        result = {}

        if stat in ["mean", "all"]:
            mean_rgb = cropped.mean(axis=(0, 1))
            result["mean"] = {
                "R": float(mean_rgb[0]),
                "G": float(mean_rgb[1]),
                "B": float(mean_rgb[2])
            }

        if stat in ["std", "all"]:
            std_rgb = cropped.std(axis=(0, 1))
            result["std"] = {
                "R": float(std_rgb[0]),
                "G": float(std_rgb[1]),
                "B": float(std_rgb[2])
            }

        if stat in ["histogram", "all"]:
            result["histogram"] = {}
            for i, ch in enumerate(["R", "G", "B"]):
                hist = np.histogram(cropped[:, :, i], bins=32, range=(0, 256))[0]
                result["histogram"][ch] = [int(x) for x in hist]

        if stat in ["dominant_color", "all"]:
            color_tool = FindColorDominantTool()
            color_result = color_tool.execute(image, region=region)
            if color_result.success:
                result["dominant_color"] = color_result.result.get("vlm_color", "unknown")

        return ToolResult(success=True, result=result)
