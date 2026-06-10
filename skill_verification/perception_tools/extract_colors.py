"""
Extract Colors Tool - 提取图像主色
使用 K-means 聚类提取主要颜色
"""

import numpy as np
from PIL import Image
from collections import Counter


def extract_dominant_colors(
    image: Image.Image,
    n_colors: int = 5,
    resize_to: int = 100
) -> list[tuple[int, int, int]]:
    """
    提取图像的主要颜色

    Args:
        image: 输入 PIL Image
        n_colors: 返回的颜色数量
        resize_to: 缩放大小（越小越快，但可能丢失细节）

    Returns:
        [(r, g, b), ...] 颜色列表，按出现频率排序
    """
    # 缩小图像加速处理
    img = image.resize((resize_to, resize_to), Image.LANCZOS)
    img = img.convert("RGB")
    pixels = np.array(img).reshape(-1, 3)

    # 简单聚类（无 cv2 时使用）
    try:
        import cv2
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        pixels = np.float32(pixels)
        _, labels, centers = cv2.kmeans(
            pixels, n_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        centers = centers.astype(int)
    except ImportError:
        # Fallback: 简单采样
        centers = _simple_cluster(pixels, n_colors)

    # 统计颜色频率
    color_counts = Counter(map(tuple, centers))
    dominant = [color for color, _ in color_counts.most_common(n_colors)]

    return dominant


def _simple_cluster(pixels: np.ndarray, k: int) -> np.ndarray:
    """简单聚类（无 cv2 时备用）"""
    np.random.seed(42)
    indices = np.random.choice(len(pixels), k, replace=False)
    centers = pixels[indices].astype(int)
    return centers


def colors_to_names(colors: list[tuple[int, int, int]]) -> list[str]:
    """将 RGB 颜色映射到颜色名称"""
    color_names = {
        (0, 0, 0): "black",
        (255, 255, 255): "white",
        (255, 0, 0): "red",
        (0, 255, 0): "green",
        (0, 0, 255): "blue",
        (255, 255, 0): "yellow",
        (255, 0, 255): "magenta",
        (0, 255, 255): "cyan",
        (128, 128, 128): "gray",
        (255, 165, 0): "orange",
        (128, 0, 128): "purple",
        (165, 42, 42): "brown",
    }

    names = []
    for r, g, b in colors:
        min_dist = float("inf")
        closest_name = "unknown"
        for color_rgb, name in color_names.items():
            dist = sum((a - b) ** 2 for a, b in zip(color_rgb, (r, g, b)))
            if dist < min_dist:
                min_dist = dist
                closest_name = name
        names.append(closest_name)

    return names
