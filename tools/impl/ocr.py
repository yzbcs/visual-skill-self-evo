"""
OCR 工具 - 使用 EasyOCR 识别图像中的文字

支持全图识别和区域识别，返回文字内容和位置。
"""

import os
import tempfile
from typing import Optional, List

from ..base import Tool, ToolResult
from ..utils import decode_image, crop_image, clamp_bbox


# ---------- 共享 EasyOCR Reader ----------

_shared_reader = None
_ocr_lock = __import__('threading').Lock()


def _get_shared_reader(gpu: bool = True):
    """获取共享的 EasyOCR Reader 实例（单例模式，线程安全）"""
    global _shared_reader

    if _shared_reader is not None:
        return _shared_reader

    with _ocr_lock:
        if _shared_reader is not None:
            return _shared_reader

        import easyocr
        _shared_reader = easyocr.Reader(["en"], gpu=gpu)

    return _shared_reader


# ---------- OCR 工具实现 ----------


class OCRTool(Tool):
    """从图像中识别文字

    基于 EasyOCR，支持全图识别和区域识别。
    输入: region=[x1,y1,x2,y2]（可选，不传则识别全图）
    输出: text=识别文字, confidence=平均置信度, results=详细结果
    """

    name = "ocr"
    description = "从图像中识别文字"
    category = "advanced"

    input_schema = {
        "region": {
            "type": "list[float]",
            "description": "可选：识别区域 [x1, y1, x2, y2]，不传则识别全图"
        },
        "languages": {
            "type": "list[str]",
            "default": ["en"],
            "description": "语言列表，默认 ['en']"
        },
        "min_confidence": {
            "type": "float",
            "default": 0.5,
            "description": "最低置信度阈值，低于此值的识别结果会被过滤"
        }
    }

    output_schema = {
        "text": {
            "type": "str",
            "description": "所有识别结果拼接成的完整文字"
        },
        "confidence": {
            "type": "float",
            "description": "平均置信度 (0-1)"
        },
        "results": {
            "type": "list[dict]",
            "description": "每个识别结果详情",
            "items": {
                "text": {"type": "str", "description": "识别出的文字"},
                "confidence": {"type": "float", "description": "置信度"},
                "bbox": {"type": "list[float]", "description": "[x1, y1, x2, y2]"}
            }
        },
        "count": {
            "type": "int",
            "description": "识别出的文字片段数量"
        }
    }

    def __init__(self, gpu: bool = True):
        self._gpu = gpu
        self._reader = None

    def _load_reader(self):
        return _get_shared_reader(self._gpu)

    def execute(self, image: str, **kwargs) -> ToolResult:
        region = kwargs.get("region")
        min_confidence = kwargs.get("min_confidence", 0.5)

        img_np = decode_image(image)
        h, w = img_np.shape[:2]

        # 如果指定了区域，先裁剪
        if region and len(region) == 4:
            region = clamp_bbox(region, w, h)
            img_np = crop_image(img_np, region)
            h, w = img_np.shape[:2]

        # 保存为临时文件供 EasyOCR 读取
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            from PIL import Image as PILImage
            PILImage.fromarray(img_np).save(f, format="JPEG")
            temp_path = f.name

        try:
            reader = self._load_reader()

            with _ocr_lock:
                results = reader.readtext(temp_path)

            # 解析结果
            parsed_results = []
            confidences = []
            texts = []

            for item in results:
                bbox, text, confidence = item

                # 过滤低置信度
                if confidence < min_confidence:
                    continue

                # bbox 格式: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                # 转换为 [x1, y1, x2, y2]
                if len(bbox) >= 2:
                    x1 = min(point[0] for point in bbox)
                    y1 = min(point[1] for point in bbox)
                    x2 = max(point[0] for point in bbox)
                    y2 = max(point[1] for point in bbox)
                    bbox_out = [float(x1), float(y1), float(x2), float(y2)]
                else:
                    bbox_out = [0, 0, 0, 0]

                parsed_results.append({
                    "text": text.strip(),
                    "confidence": float(confidence),
                    "bbox": bbox_out
                })
                confidences.append(confidence)
                texts.append(text.strip())

            # 拼接所有文字
            full_text = " ".join(texts)

            # 计算平均置信度
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            return ToolResult(
                success=True,
                result={
                    "text": full_text,
                    "confidence": avg_confidence,
                    "results": parsed_results,
                    "count": len(parsed_results)
                }
            )

        except Exception as e:
            return ToolResult(success=False, error=str(e))
        finally:
            os.unlink(temp_path)
