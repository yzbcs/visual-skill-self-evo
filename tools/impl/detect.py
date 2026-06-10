"""
目标检测工具 - 使用 GroundingDINO 实现

将图像编码为 base64 传入 execute()，返回像素级 [x1, y1, x2, y2] 边界框。
GroundingDINO 模型在首次调用时懒加载（GPU 优先，回退 CPU）。
"""

import os
import tempfile
from typing import Any, Dict, List, Optional

from ..base import Tool, ToolResult
from ..utils import decode_image

# ---------- GroundingDINO 兼容性修补 ----------

_BERT_LOCAL = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir,
    "GroundingDINO", "weights", "AI-ModelScope", "GroundingDINO", "bert-base-uncased",
)
_BERT_LOCAL = os.path.normpath(_BERT_LOCAL)

_MODEL_CONFIG = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir,
    "GroundingDINO", "groundingdino", "config", "GroundingDINO_SwinT_OGC.py",
)
_MODEL_CONFIG = os.path.normpath(_MODEL_CONFIG)

_MODEL_WEIGHT = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir,
    "GroundingDINO", "weights", "AI-ModelScope", "GroundingDINO", "groundingdino_swint_ogc.pth",
)
_MODEL_WEIGHT = os.path.normpath(_MODEL_WEIGHT)


def _ensure_patches():
    """对 GroundingDINO 做 transformers 5.x 兼容性修补 + 本地路径映射（只执行一次）"""
    if getattr(_ensure_patches, "_done", False):
        return
    _ensure_patches._done = True

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    # Patch 1: BERT 本地路径
    import groundingdino.util.get_tokenlizer as gtl
    _orig_tok = gtl.get_tokenlizer
    _orig_lm = gtl.get_pretrained_language_model

    def _patched_tok(t):
        return _orig_tok(_BERT_LOCAL if t == "bert-base-uncased" else t)

    def _patched_lm(t):
        return _orig_lm(_BERT_LOCAL if t == "bert-base-uncased" else t)

    gtl.get_tokenlizer = _patched_tok
    gtl.get_pretrained_language_model = _patched_lm

    # Patch 2: BertModel.get_head_mask (removed in transformers>=5.0)
    from transformers import BertModel

    def _convert_head_mask_to_5d(head_mask, num_hidden_layers):
        if head_mask is not None:
            head_mask = head_mask.detach().clone()
            if head_mask.dim() == 1:
                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        return head_mask

    def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is not None:
            head_mask = _convert_head_mask_to_5d(head_mask, num_hidden_layers)
        else:
            head_mask = [None] * num_hidden_layers
        return head_mask

    if not hasattr(BertModel, "get_head_mask"):
        BertModel.get_head_mask = _get_head_mask

    # Patch 3: bertwarper.py forward() 调用 get_extended_attention_mask 时
    # 多传了 device 参数（新版 transformers 不再接受）
    import groundingdino.models.GroundingDINO.bertwarper as bw
    _orig_forward = bw.BertModelWarper.forward

    def _patched_forward(self, *args, **kwargs):
        # 临时替换 get_extended_attention_mask 为安全版本
        orig_fn = self.get_extended_attention_mask
        def _safe_extended_mask(attention_mask, input_shape, device=None):
            return orig_fn(attention_mask, input_shape)
        self.get_extended_attention_mask = _safe_extended_mask
        try:
            return _orig_forward(self, *args, **kwargs)
        finally:
            self.get_extended_attention_mask = orig_fn

    bw.BertModelWarper.forward = _patched_forward


# 在模块加载时立即执行修补，确保在任何 GroundingDINO 代码 import 前生效
_ensure_patches()


# ---------- 共享 GroundingDINO 模型 ----------

_shared_model = None
_shared_device = None
_inference_lock = __import__('threading').Lock()


def _get_shared_model(device: Optional[str] = None):
    """获取共享的 GroundingDINO 模型实例（单例模式，线程安全）

    默认使用 CPU 推理，避免在 4GB 显存 GPU 上 OOM。
    """
    global _shared_model, _shared_device

    if _shared_model is not None:
        return _shared_model, _shared_device

    with _inference_lock:
        if _shared_model is not None:
            return _shared_model, _shared_device

        import torch
        from groundingdino.util.inference import load_model as gd_load

        if device is None:
            device = "cpu"

        _shared_device = device
        _shared_model = gd_load(_MODEL_CONFIG, _MODEL_WEIGHT, device=device)
        _shared_model.eval()

    return _shared_model, _shared_device


# ---------- 工具实现 ----------

class DetectObjectsTool(Tool):
    """使用 GroundingDINO 检测图像中的目标物体

    输入: query="要检测的目标描述（英文，用 . 分隔多项）"
    输出: objects=[{bbox, label, confidence}]
    """

    name = "detect_objects"
    description = "检测图像中的目标物体，返回边界框"
    category = "advanced"

    input_schema = {
        "query": {
            "type": "str",
            "description": "要检测的目标描述，如 'cat . dog . red chair'",
            "required": True,
        },
        "top_k": {
            "type": "int",
            "default": 10,
            "description": "最多返回多少个目标",
        },
        "box_threshold": {
            "type": "float",
            "default": 0.35,
            "description": "检测框置信度阈值",
        },
        "text_threshold": {
            "type": "float",
            "default": 0.25,
            "description": "文本匹配阈值",
        },
    }

    output_schema = {
        "objects": {
            "type": "list[dict]",
            "description": "检测到的目标列表",
            "items": {
                "bbox": {"type": "list[float]", "description": "[x1, y1, x2, y2]"},
                "label": {"type": "str", "description": "目标标签"},
                "confidence": {"type": "float", "description": "置信度"},
            },
        },
        "count": {"type": "int", "description": "检测到的目标数量"},
    }

    def __init__(self, device: Optional[str] = None):
        self._device = device

    def _load_model(self):
        return _get_shared_model(self._device)

    def execute(self, image: str, **kwargs) -> ToolResult:
        query = kwargs.get("query", "")
        top_k = kwargs.get("top_k", 10)
        box_threshold = kwargs.get("box_threshold", 0.35)
        text_threshold = kwargs.get("text_threshold", 0.25)

        if not query:
            return ToolResult(success=False, error="query is required")

        try:
            model, device = self._load_model()
        except Exception as e:
            return ToolResult(success=False, error=f"Failed to load GroundingDINO: {e}")

        # 解码图像 → 临时文件 → GroundingDINO predict
        img_np = decode_image(image)
        h, w = img_np.shape[:2]

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            from PIL import Image as PILImage
            PILImage.fromarray(img_np).save(f, format="JPEG")
            temp_path = f.name

        try:
            from groundingdino.util.inference import load_image as gd_load_image, predict as gd_predict

            image_source, image_tensor = gd_load_image(temp_path)
            with _inference_lock:
                boxes, logits, phrases = gd_predict(
                    model=model,
                    image=image_tensor,
                    caption=query,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                    device=device,
                )

            objects = []
            for box, score, phrase in zip(boxes, logits, phrases):
                cx, cy, bw, bh = box.tolist()
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                objects.append({
                    "bbox": [x1, y1, x2, y2],
                    "label": phrase,
                    "confidence": round(score.item(), 3),
                })

            objects = objects[:top_k]

            return ToolResult(
                success=True,
                result={"objects": objects, "count": len(objects)},
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e))
        finally:
            os.unlink(temp_path)


class CountObjectsTool(Tool):
    """计数图像中指定类别的目标物体数量

    基于 GroundingDINO 检测，输入检测目标描述，返回计数结果。
    输入: query="要计数的目标描述，如 'triangle . square . point'"
    输出: count, objects=[{bbox, label, confidence}]
    """

    name = "count_objects"
    description = "计数图像中指定类别的目标物体数量"
    category = "stats"

    input_schema = {
        "query": {
            "type": "str",
            "description": "要计数的目标描述，如 'triangle . square . red circle'",
            "required": True,
        },
        "region": {
            "type": "list[float]",
            "description": "可选：只在指定区域 [x1, y1, x2, y2] 内计数"
        },
        "min_area": {
            "type": "int",
            "default": 100,
            "description": "最小面积阈值(像素)，小于该面积的物体被过滤"
        },
        "top_k": {
            "type": "int",
            "default": 50,
            "description": "最多返回多少个目标（用于密集场景）"
        },
        "box_threshold": {
            "type": "float",
            "default": 0.35,
            "description": "检测框置信度阈值"
        },
        "text_threshold": {
            "type": "float",
            "default": 0.25,
            "description": "文本匹配阈值"
        },
    }

    output_schema = {
        "count": {"type": "int", "description": "计数结果（过滤小物体后）"},
        "total_detected": {"type": "int", "description": "未过滤的总检测数"},
        "objects": {
            "type": "list[dict]",
            "description": "检测到的目标列表",
            "items": {
                "bbox": {"type": "list[float]", "description": "[x1, y1, x2, y2]"},
                "label": {"type": "str", "description": "目标标签"},
                "confidence": {"type": "float", "description": "置信度"},
            },
        },
    }

    def __init__(self, device: Optional[str] = None):
        self._device = device

    def _load_model(self):
        return _get_shared_model(self._device)

    def execute(self, image: str, **kwargs) -> ToolResult:
        query = kwargs.get("query", "")
        region = kwargs.get("region")
        min_area = kwargs.get("min_area", 100)
        top_k = kwargs.get("top_k", 50)
        box_threshold = kwargs.get("box_threshold", 0.35)
        text_threshold = kwargs.get("text_threshold", 0.25)

        if not query:
            return ToolResult(success=False, error="query is required")

        try:
            model, device = self._load_model()
        except Exception as e:
            return ToolResult(success=False, error=f"Failed to load GroundingDINO: {e}")

        img_np = decode_image(image)
        h, w = img_np.shape[:2]

        # 如果指定了区域，先裁剪图像
        if region and len(region) == 4:
            x1, y1, x2, y2 = [int(v) for v in region]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            img_np = img_np[y1:y2, x1:x2]
            h, w = img_np.shape[:2]

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            from PIL import Image as PILImage
            PILImage.fromarray(img_np).save(f, format="JPEG")
            temp_path = f.name

        try:
            from groundingdino.util.inference import load_image as gd_load_image, predict as gd_predict

            image_source, image_tensor = gd_load_image(temp_path)
            with _inference_lock:
                boxes, logits, phrases = gd_predict(
                    model=model,
                    image=image_tensor,
                    caption=query,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                    device=device,
                )

            all_objects = []
            for box, score, phrase in zip(boxes, logits, phrases):
                cx, cy, bw, bh = box.tolist()
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                area = (x2 - x1) * (y2 - y1)
                all_objects.append({
                    "bbox": [x1, y1, x2, y2],
                    "label": phrase,
                    "confidence": round(score.item(), 3),
                    "area": area,
                })

            total_detected = len(all_objects)

            # 按面积过滤
            filtered_objects = [obj for obj in all_objects if obj["area"] >= min_area]

            # 限制数量
            filtered_objects = filtered_objects[:top_k]

            # 清理输出，只保留需要字段
            result_objects = [
                {"bbox": obj["bbox"], "label": obj["label"], "confidence": obj["confidence"]}
                for obj in filtered_objects
            ]

            return ToolResult(
                success=True,
                result={
                    "count": len(result_objects),
                    "total_detected": total_detected,
                    "objects": result_objects,
                },
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e))
        finally:
            os.unlink(temp_path)
