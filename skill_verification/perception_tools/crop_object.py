"""
Crop Object Tool - 裁剪聚焦目标区域
帮助 VLM 聚焦在特定区域
"""

from PIL import Image


def crop_object(
    image: Image.Image,
    bbox: tuple[int, int, int, int]
) -> Image.Image:
    """
    裁剪图像的指定区域

    Args:
        image: 输入 PIL Image
        bbox: (x1, y1, x2, y2) 裁剪区域

    Returns:
        裁剪后的 PIL Image
    """
    x1, y1, x2, y2 = bbox
    return image.crop((x1, y1, x2, y2))


def crop_center(
    image: Image.Image,
    width_ratio: float = 0.5,
    height_ratio: float = 0.5
) -> Image.Image:
    """
    裁剪图像中心区域

    Args:
        image: 输入 PIL Image
        width_ratio: 宽度比例 (0-1)
        height_ratio: 高度比例 (0-1)

    Returns:
        裁剪后的 PIL Image
    """
    w, h = image.size
    new_w = int(w * width_ratio)
    new_h = int(h * height_ratio)

    left = (w - new_w) // 2
    top = (h - new_h) // 2
    right = left + new_w
    bottom = top + new_h

    return image.crop((left, top, right, bottom))


def add_margin(
    image: Image.Image,
    margin: int = 10
) -> Image.Image:
    """
    给图像周围添加边距（白色边框）
    """
    w, h = image.size
    new_img = Image.new("RGB", (w + 2*margin, h + 2*margin), "white")
    new_img.paste(image, (margin, margin))
    return new_img
