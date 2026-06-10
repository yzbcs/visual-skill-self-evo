"""
工具通用函数
"""

import base64
import re
from io import BytesIO
from typing import List, Tuple, Union

import numpy as np
from PIL import Image


def decode_image(image_b64: str) -> np.ndarray:
    """base64 -> numpy array，大图自动压缩到 1024px 以内"""
    img_data = base64.b64decode(image_b64)
    img = Image.open(BytesIO(img_data)).convert("RGB")
    # 超大图才压缩，避免后续工具处理吃内存
    max_dim = 2048
    w, h = img.size
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    return np.array(img)


def encode_image(img: np.ndarray) -> str:
    """numpy array -> base64（JPEG quality=75，平衡质量和体积）"""
    pil_img = Image.fromarray(img.astype(np.uint8))
    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_bbox(text: str) -> Union[List[float], None]:
    """从文本中解析 bbox，尝试多种格式

    支持格式：
    - [x1, y1, x2, y2]
    - x1,y1,x2,y2
    - "x1 y1 x2 y2"
    """
    # 尝试 JSON 格式 [x1, y1, x2, y2]
    patterns = [
        r'\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]',
        r'[\[\(]?\s*(\d+\.?\d*)\s*[,\s]\s*(\d+\.?\d*)\s*[,\s]\s*(\d+\.?\d*)\s*[,\s]\s*(\d+\.?\d*)\s*[\]\)]?',
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return [float(x) for x in match.groups()]

    return None


def parse_bboxes_list(text: str) -> List[List[float]]:
    """从文本中解析多个 bbox"""
    bboxes = []

    # 尝试匹配所有 [x1, y1, x2, y2] 格式
    pattern = r'\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]'
    for match in re.finditer(pattern, text):
        bboxes.append([float(x) for x in match.groups()])

    return bboxes


def clamp_bbox(bbox: List[float], img_w: int, img_h: int) -> List[float]:
    """将 bbox 限制在图像范围内"""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, img_w))
    y1 = max(0, min(y1, img_h))
    x2 = max(0, min(x2, img_w))
    y2 = max(0, min(y2, img_h))
    return [x1, y1, x2, y2]


def bbox_area(bbox: List[float]) -> float:
    """计算 bbox 面积"""
    x1, y1, x2, y2 = bbox
    return (x2 - x1) * (y2 - y1)


def bbox_center(bbox: List[float]) -> Tuple[float, float]:
    """计算 bbox 中心点"""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def crop_image(img: np.ndarray, bbox: List[float], padding_ratio: float = 0.1) -> np.ndarray:
    """裁剪图像

    Args:
        img: 图像 numpy array
        bbox: [x1, y1, x2, y2]
        padding_ratio: 外扩比例
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox

    # 外扩
    if padding_ratio > 0:
        pad_w = int((x2 - x1) * padding_ratio)
        pad_h = int((y2 - y1) * padding_ratio)
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)

    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    return img[y1:y2, x1:x2]


def rgb_to_hsv(r: int, g: int, b: int) -> Tuple[int, int, int]:
    """RGB -> HSV（OpenCV 格式）"""
    import cv2
    return cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0][0]


def map_rgb_to_color_name(r: int, g: int, b: int) -> str:
    """将 RGB 映射到标准颜色名"""
    # 简单规则映射
    # HSV 色调判断更准确
    import cv2
    hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])

    # 灰度
    if s < 30:
        if v < 50:
            return "black"
        elif v > 200:
            return "white"
        else:
            return "gray"

    # 色调判断
    if h < 15 or h >= 165:  # 红色
        return "red"
    elif 15 <= h < 40:  # 橙色/黄色
        if s < 100:
            return "yellow"
        return "orange"
    elif 40 <= h < 75:  # 黄色/绿色
        if v < 100:
            return "green"
        return "yellow" if h < 55 else "green"
    elif 75 <= h < 130:  # 绿色/青色
        return "green"
    elif 130 <= h < 165:  # 蓝色
        return "blue"

    return "unknown"
