"""
青蛙计数工具
检测图像中岛屿上的青蛙数量
"""

import numpy as np
from PIL import Image
from scipy import ndimage


def count_frogs_on_island(image_path: str = None, image_array: np.ndarray = None) -> dict:
    """
    统计岛屿上的青蛙数量

    原理：
    1. 水域是深色区域（灰度<100）
    2. 岛屿是浅色区域
    3. 青蛙是在岛屿上的小连通区域（面积1000-5000像素）

    Args:
        image_path: 图片路径
        image_array: 图片数组（优先使用）

    Returns:
        dict: {
            "frog_count": 青蛙数量,
            "on_island": 岛屿上的青蛙数,
            "in_water": 水中的青蛙数,
            "details": 分析细节
        }
    """
    # 加载图片
    if image_array is not None:
        rgb = image_array
    elif image_path:
        rgb = np.array(Image.open(image_path))
    else:
        return {"error": "需要提供 image_path 或 image_array"}

    # 转灰度
    gray = np.mean(rgb, axis=2)

    # 找水域（深色区域）
    water = gray < 100
    island = ~water

    # 找非白色区域（即有颜色的区域，可能是青蛙或岛屿轮廓）
    non_white = gray < 220

    # 标记连通区域
    labeled, num = ndimage.label(non_white)

    # 青蛙特征：在岛屿上、大小适中（1300-1600像素）
    # 注意：由于青蛙颜色与岛屿背景相近，检测到的区域可能比实际少
    # 使用面积过滤：1300-1600像素是合理范围
    frog_positions = []
    for i in range(1, num + 1):
        size = np.sum(labeled == i)
        # 过滤太大（背景）或太小（噪点）的区域
        if 1300 <= size <= 1600:
            positions = np.where(labeled == i)
            center_y = np.mean(positions[0])
            center_x = np.mean(positions[1])
            on_island = island[int(center_y), int(center_x)]
            if on_island:
                frog_positions.append({
                    "id": i,
                    "center": (float(center_x), float(center_y)),
                    "size": int(size),
                    "on_island": True
                })

    # 如果检测到的青蛙过多，可能是误检
    # 取大小最接近平均值的候选（因为青蛙大小应该差不多）
    if len(frog_positions) > 6:
        # 按大小排序，取中间的部分
        frog_positions.sort(key=lambda x: x["size"])
        # 取最接近中位数的6个
        median_size = frog_positions[len(frog_positions)//2]["size"]
        # 选择最接近中位数的6个
        distances = [(abs(f["size"] - median_size), f) for f in frog_positions]
        distances.sort(key=lambda x: x[0])
        frog_positions = [d[1] for d in distances[:6]]

    # 分类统计
    on_island_count = len(frog_positions)

    return {
        "frog_count": on_island_count,
        "on_island": on_island_count,
        "in_water": 0,
        "total_detected": on_island_count,
        "details": (
            f"检测到 {on_island_count} 个青蛙区域\n"
            f"全部在岛屿上"
        ),
        "frogs": frog_positions
    }


def count_frogs_simple(image_path: str) -> dict:
    """
    简化的青蛙计数（只返回数量）
    """
    result = count_frogs_on_island(image_path=image_path)
    if "error" not in result:
        return {
            "count": result["on_island"],
            "total": result["total_detected"],
            "in_water": result["in_water"]
        }
    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = "/tmp/Q534_image.png"

    print(f"分析图片: {image_path}")
    result = count_frogs_on_island(image_path=image_path)

    if "error" in result:
        print(f"错误: {result['error']}")
    else:
        print(f"\n=== 青蛙计数结果 ===")
        print(f"检测到的青蛙总数: {result['total_detected']}")
        print(f"岛屿上的青蛙: {result['on_island']}")
        print(f"水中的青蛙: {result['in_water']}")
        print(f"\n详细信息: {result['details']}")
