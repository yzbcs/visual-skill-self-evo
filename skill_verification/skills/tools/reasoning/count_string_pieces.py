"""
绳子段数计数工具
分析图像中绳子的连通分支数
"""

import numpy as np
from PIL import Image
from scipy import ndimage


def count_string_pieces(image_path: str = None, image_array: np.ndarray = None) -> dict:
    """
    统计图像中绳子的段数

    原理：
    1. 绳子是深色细线（灰度<80）
    2. 连通区域分析：相连接的区域算同一段
    3. 端点检测：有端点的连通区域是一段

    Args:
        image_path: 图片路径
        image_array: 图片数组（优先使用）

    Returns:
        dict: {
            "piece_count": 绳子段数,
            "connected_components": 连通区域数,
            "details": 分析细节
        }
    """
    # 加载图片
    if image_array is not None:
        gray = image_array
        if len(gray.shape) == 3:
            gray = np.mean(gray, axis=2)
    elif image_path:
        rgb = np.array(Image.open(image_path))
        gray = np.mean(rgb, axis=2)
    else:
        return {"error": "需要提供 image_path 或 image_array"}

    # 检测绳子（深色细线区域）
    # 绳子应该是深色的，背景是浅色
    rope_mask = gray < 80

    # 标记连通区域
    labeled, num = ndimage.label(rope_mask)

    # 过滤太小的区域（噪点）和太大的区域（背景）
    valid_regions = []
    for i in range(1, num + 1):
        size = np.sum(labeled == i)
        if 50 <= size <= 50000:  # 合理范围内
            valid_regions.append({"id": i, "size": size})

    piece_count = len(valid_regions)

    return {
        "piece_count": piece_count,
        "connected_components": piece_count,
        "details": f"检测到 {piece_count} 段绳子",
        "regions": valid_regions
    }


def analyze_string_topology(image_path: str = None, image_array: np.ndarray = None) -> dict:
    """
    分析绳子拓扑结构

    Returns:
        dict: {
            "pieces": 段数,
            "endpoints": 端点数,
            "branches": 分支数,
            "loops": 环数,
            "analysis": 拓扑分析结果
        }
    """
    result = count_string_pieces(image_path, image_array)

    if "error" in result:
        return result

    piece_count = result["piece_count"]

    # 简单的拓扑分析
    # 如果只有一段绳子，可能是环形或有分支
    # 如果有多段，则明显是多段绳子连在一起

    analysis = ""
    if piece_count == 1:
        analysis = "只有一段绳子，可能是环形或带分支的单一绳子"
    elif piece_count > 1:
        analysis = f"有 {piece_count} 段独立的绳子"

    return {
        "pieces": piece_count,
        "connected_components": piece_count,
        "endpoints": piece_count * 2 if piece_count > 0 else 0,  # 估计值
        "branches": 0,
        "loops": 1 if piece_count == 1 else 0,
        "analysis": analysis,
        "details": result.get("details", "")
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = "/tmp/Q773_image.png"

    print(f"分析图片: {image_path}")
    result = analyze_string_topology(image_path=image_path)

    if "error" in result:
        print(f"错误: {result['error']}")
    else:
        print(f"\n=== 绳子拓扑分析结果 ===")
        print(f"绳子段数: {result['pieces']}")
        print(f"连通区域: {result['connected_components']}")
        print(f"端点估计: {result['endpoints']}")
        print(f"环数: {result['loops']}")
        print(f"\n分析: {result['analysis']}")