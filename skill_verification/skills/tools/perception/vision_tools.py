"""
感知工具 - 通过图像处理提取信息
"""

from PIL import Image
import numpy as np


def get_image_colors(image_path: str, n_colors: int = 5) -> dict:
    """
    获取图片的主要颜色

    Args:
        image_path: 图片路径
        n_colors: 返回颜色数量

    Returns:
        dict: {"colors": [(r,g,b), ...], "names": ["yellow", ...]}
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((100, 100))

    # 简单的颜色提取
    pixels = np.array(img).reshape(-1, 3)

    # 简单聚类
    from collections import Counter
    colors = Counter(map(tuple, pixels)).most_common(n_colors)

    color_names = {
        (200, 200, 50): "yellow",
        (50, 50, 50): "dark/gray",
        (250, 250, 250): "white",
        (200, 50, 50): "red",
        (50, 50, 200): "blue",
    }

    result = []
    names = []
    for (r, g, b), count in colors:
        result.append((int(r), int(g), int(b)))
        name = "unknown"
        for c, n in color_names.items():
            dist = sum((a-b)**2 for a, b in zip(c, (r,g,b)))
            if dist < 10000:
                name = n
                break
        names.append(name)

    return {"colors": result, "names": names}


def analyze_brightness(image_path: str) -> dict:
    """
    分析图片亮度分布

    Returns:
        dict: {"dark_ratio": float, "bright_ratio": float, "dominant_brightness": str}
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((100, 100))
    pixels = np.array(img)

    brightness = pixels.mean(axis=2)
    dark = (brightness < 100).sum()
    bright = (brightness > 200).sum()
    total = brightness.size

    return {
        "dark_ratio": dark / total,
        "bright_ratio": bright / total,
        "dominant_brightness": "dark" if dark > total * 0.5 else "bright"
    }


def detect_color_bias(image_path: str) -> dict:
    """
    检测图片是否存在颜色偏色

    Returns:
        dict: {"has_blue_bias": bool, "has_yellow_bias": bool, "recommendation": str}
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((100, 100))
    pixels = np.array(img)

    avg_r = pixels[:,:,0].mean()
    avg_g = pixels[:,:,1].mean()
    avg_b = pixels[:,:,2].mean()

    recommendation = "normal"

    # 检测蓝色偏色
    if avg_b > avg_r * 1.2 and avg_b > avg_g * 1.2:
        recommendation = "has_blue_bias"

    # 检测黄色偏色（暖色）
    if avg_r > avg_g * 1.1 and avg_b < avg_g:
        recommendation = "has_yellow_bias"

    return {
        "avg_rgb": (avg_r, avg_g, avg_b),
        "recommendation": recommendation
    }


def crop_image_region(image_path: str, x: int, y: int, w: int, h: int, output_path: str = None) -> dict:
    """
    裁剪图片指定区域

    Args:
        image_path: 输入图片路径
        x, y: 左上角坐标
        w, h: 宽高
        output_path: 输出路径，默认覆盖原图

    Returns:
        dict: {"output_path": str, "size": (w, h)}
    """
    img = Image.open(image_path)
    cropped = img.crop((x, y, x+w, y+h))

    if output_path is None:
        output_path = image_path

    cropped.save(output_path)

    return {
        "output_path": output_path,
        "size": (w, h)
    }


if __name__ == "__main__":
    # 测试
    import sys
    if len(sys.argv) > 1:
        result = get_image_colors(sys.argv[1])
        print(result)
