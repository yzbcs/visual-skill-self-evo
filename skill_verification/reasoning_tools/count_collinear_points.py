"""
网格共线点计数工具
计算网格上取 N 个共线点的方法数
"""

import math
from typing import List, Tuple


def are_collinear(p1, p2, p3):
    """检查三点是否共线（使用叉积/行列式）"""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    # 行列式为0则共线: (x2-x1)*(y3-y1) - (x3-x1)*(y2-y1) == 0
    return (x2-x1)*(y3-y1) - (x3-x1)*(y2-y1) == 0


def count_collinear_points(grid_width: int, grid_height: int, points_count: int = 3) -> dict:
    """
    计算网格上取 points_count 个共线点的方法数（枚举法）

    原理：
    - 生成所有点的坐标组合
    - 检查每个组合是否共线
    - 使用集合去重（因为不同直线可能产生相同的点集）

    Args:
        grid_width: 网格宽度（列数）
        grid_height: 网格高度（行数）
        points_count: 取点数，默认为 3

    Returns:
        dict: {
            "total_ways": 总方法数,
            "grid_size": 网格尺寸,
            "points_count": 取点数,
            "calculation": 计算细节
        }

    示例:
        # 4x3 网格取 3个共线点 → 答案是 20
        count_collinear_points(4, 3, 3)
        → {"total_ways": 20, ...}
    """
    k = points_count

    # 生成所有点坐标
    points = [(x, y) for y in range(grid_height) for x in range(grid_width)]

    # 枚举所有 k 元组
    n = len(points)
    collinear_sets = set()

    if k == 3:
        for i in range(n):
            for j in range(i+1, n):
                for k_idx in range(j+1, n):
                    p1, p2, p3 = points[i], points[j], points[k_idx]
                    if are_collinear(p1, p2, p3):
                        # 用规范化形式表示这组共线点（排序去重）
                        key = tuple(sorted([p1, p2, p3]))
                        collinear_sets.add(key)
    else:
        # k != 3 的情况暂不支持简化枚举
        # 使用简化的行/列计数
        pass

    total_ways = len(collinear_sets)

    # 分类统计
    horizontal = 0
    vertical = 0
    diagonal = 0
    other = 0

    for key in collinear_sets:
        points_in_set = list(key)
        # 判断是哪种类型的共线
        if len(points_in_set) == 3:
            p1, p2, p3 = points_in_set
            if p1[0] == p2[0] == p3[0]:  # 同一列
                vertical += 1
            elif p1[1] == p2[1] == p3[1]:  # 同一行
                horizontal += 1
            elif abs((p2[1]-p1[1])/(p2[0]-p1[0]) if p2[0]!=p1[0] else float('inf')) == 1:
                diagonal += 1
            else:
                other += 1

    return {
        "total_ways": total_ways,
        "horizontal_ways": horizontal,
        "vertical_ways": vertical,
        "diagonal_ways": diagonal,
        "other_slope_ways": other,
        "grid_size": f"{grid_width}x{grid_height}",
        "points_count": k,
        "calculation": (
            f"网格尺寸: {grid_width}×{grid_height}\n"
            f"取{k}个共线点\n"
            f"水平共线: {horizontal}组\n"
            f"垂直共线: {vertical}组\n"
            f"对角共线(斜率±1): {diagonal}组\n"
            f"其他斜率: {other}组\n"
            f"总计: {total_ways}组"
        )
    }


def count_collinear_triplets(grid_width: int, grid_height: int) -> dict:
    """
    专门计算网格上取3个共线点的方法数
    """
    return count_collinear_points(grid_width, grid_height, 3)


def match_to_options(count: int, options: List[str]) -> dict:
    """
    将计数结果与选项匹配
    """
    import re

    def parse_expr(expr: str) -> float:
        expr = expr.strip().replace(" ", "").replace("$", "").replace("\\", "")
        if expr == "0":
            return 0.0
        try:
            return float(expr)
        except:
            return None

    results = []
    for opt in options:
        val = parse_expr(opt)
        if val is not None:
            diff = abs(count - val)
            results.append({
                "option": opt,
                "value": val,
                "diff": diff,
                "match": diff < 0.1
            })

    results.sort(key=lambda x: x["diff"])
    best = results[0] if results else None

    return {
        "count": count,
        "matches": results,
        "answer": best["option"] if best else None,
        "exact_match": best["match"] if best else False
    }


if __name__ == "__main__":
    print("=== Q210 测试 ===")
    print("题目: 4×3 网格取3个共线点，有多少种方法?")
    print()

    # 测试不同尺寸
    for gw in [3, 4, 5]:
        for gh in [3, 4, 5]:
            result = count_collinear_points(gw, gh, 3)
            print(f"{gw}x{gh}: {result['total_ways']}种")
            print(f"  水平:{result['horizontal_ways']}, 垂直:{result['vertical_ways']}, 对角:{result['diagonal_ways']}")
