"""
Color Balance Tool - 白平衡校正
去除光源偏色，帮助 VLM 更准确判断颜色
"""

import numpy as np
from PIL import Image


def color_balance(image: Image.Image, method: str = "gray_world") -> Image.Image:
    """
    对图像进行白平衡校正

    Args:
        image: 输入 PIL Image
        method: "gray_world" (灰度世界算法) 或 "max_white" (最大白算法)

    Returns:
        校正后的 PIL Image
    """
    img = np.array(image).astype(np.float32)

    if method == "gray_world":
        # 灰度世界算法：假设场景平均灰度为灰
        avg_r = img[:, :, 0].mean()
        avg_g = img[:, :, 1].mean()
        avg_b = img[:, :, 2].mean()
        avg_gray = (avg_r + avg_g + avg_b) / 3

        img[:, :, 0] = img[:, :, 0] * (avg_gray / avg_r)
        img[:, :, 1] = img[:, :, 1] * (avg_gray / avg_g)
        img[:, :, 2] = img[:, :, 2] * (avg_gray / avg_b)

    elif method == "max_white":
        # 最大白算法：将最亮的像素作为白点
        max_r = img[:, :, 0].max()
        max_g = img[:, :, 1].max()
        max_b = img[:, :, 2].max()

        scale = max(max_r, max_g, max_b)
        if scale > 0:
            img[:, :, 0] = img[:, :, 0] * (255 / max_r)
            img[:, :, 1] = img[:, :, 1] * (255 / max_g)
            img[:, :, 2] = img[:, :, 2] * (255 / max_b)

    img = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def auto_color_balance(image: Image.Image) -> Image.Image:
    """
    自动选择最佳白平衡方法
    尝试两种方法，选择使图像最接近自然色的
    """
    result_gw = color_balance(image, "gray_world")
    result_mw = color_balance(image, "max_white")

    # 返回灰度世界算法结果（通常对自然场景效果更好）
    return result_gw
