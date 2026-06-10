"""
3D方块计数工具
"""


def count_blocks_3d(dimensions, holes=None):
    """
    3D方块计数

    Args:
        dimensions: tuple (长, 宽, 高)
        holes: list of tuple [(x,y,z), ...] 挖去的方块位置

    Returns:
        dict: 方块计数结果

    示例:
        count_blocks_3d((5, 5, 5), [(0,0,0), (4,4,4)])
        -> {"dimensions": (5,5,5), "total": 125, "remaining": 123, "holes_count": 2}
    """
    if holes is None:
        holes = []

    length, width, height = dimensions
    total = length * width * height
    holes_count = len(holes)
    remaining = total - holes_count

    # 计算每层方块数
    layers = []
    for h in range(height):
        layer_count = length * width
        if holes:
            layer_holes = sum(1 for (x, y, z) in holes if z == h)
            layer_count -= layer_holes
        layers.append({"layer": h, "count": layer_count})

    return {
        "dimensions": dimensions,
        "total": total,
        "remaining": remaining,
        "holes_count": holes_count,
        "layers": layers,
        "explanation": f"{length}x{width}x{height} 结构，总方块数={total}，挖去{holes_count}个，剩余={remaining}"
    }
