"""
Perception Tools - 感知增强工具
用于增强图像的饱和度、对比度，抑制高光
帮助 VLM 更准确感知颜色和细节
"""

import numpy as np
from PIL import Image
from PIL import ImageEnhance


def enhance_saturation(image: Image.Image, factor: float = 2.0) -> Image.Image:
    """
    增强图像饱和度，帮助分辨暗但鲜艳的颜色
    例如：暗黄色 -> 明亮黄色（避免误判为黑色）

    Args:
        image: 输入 PIL Image
        factor: 饱和度增强倍数，1.0=原图，2.0=双倍饱和度

    Returns:
        增强后的 PIL Image
    """
    enhancer = ImageEnhance.Color(image)
    return enhancer.enhance(factor)


def enhance_contrast(image: Image.Image, factor: float = 1.5) -> Image.Image:
    """
    增强图像对比度，帮助分辨相近亮度
    例如：深灰和浅灰对比更明显

    Args:
        image: 输入 PIL Image
        factor: 对比度增强倍数，1.0=原图，1.5=增强

    Returns:
        增强后的 PIL Image
    """
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)


def suppress_highlight(image: Image.Image, strength: float = 0.7) -> Image.Image:
    """
    抑制高光区域，帮助还原白金属等过曝区域
    例如：白色金属反光 -> 还原为白色

    Args:
        image: 输入 PIL Image
        strength: 抑制强度，0.0=不变，1.0=完全抑制

    Returns:
        处理后的 PIL Image
    """
    img = np.array(image).astype(np.float32)

    # 找到高光区域（RGB > 220）
    highlight_mask = np.all(img > 220, axis=2).astype(np.float32)

    # 向灰度偏移
    gray = img.mean(axis=2, keepdims=True)
    img = img * (1 - highlight_mask[:, :, np.newaxis] * strength) + \
          gray * (highlight_mask[:, :, np.newaxis] * strength)

    img = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def enhance_sharpness(image: Image.Image, factor: float = 1.5) -> Image.Image:
    """
    增强图像锐度，帮助分辨细节边缘

    Args:
        image: 输入 PIL Image
        factor: 锐度增强倍数

    Returns:
        增强后的 PIL Image
    """
    enhancer = ImageEnhance.Sharpness(image)
    return enhancer.enhance(factor)


def auto_enhance(image: Image.Image) -> Image.Image:
    """
    自动增强：饱和度+对比度组合
    适合大部分颜色感知问题

    Returns:
        增强后的 PIL Image
    """
    img = enhance_saturation(image, factor=1.8)
    img = enhance_contrast(img, factor=1.3)
    return img


def multi_scale_enhance(image: Image.Image) -> Image.Image:
    """
    多尺度增强：分别处理暗部、中间调、高光
    适合复杂光照场景

    Returns:
        增强后的 PIL Image
    """
    img = np.array(image).astype(np.float32)

    # 分解为暗部、中间调、高光
    brightness = img.max(axis=2) / 255.0

    # 暗部增强（< 0.3）
    dark_mask = (brightness < 0.3).astype(np.float32)
    img = img + (50 * dark_mask[:, :, np.newaxis])

    # 高光抑制（> 0.8）
    highlight_mask = (brightness > 0.8).astype(np.float32)
    gray = img.mean(axis=2, keepdims=True)
    img = img * (1 - highlight_mask[:, :, np.newaxis] * 0.5) + \
          gray * (highlight_mask[:, :, np.newaxis] * 0.5)

    img = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(img)