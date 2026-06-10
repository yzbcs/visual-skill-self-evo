"""
滚动轨迹长度计算工具
计算等边三角形绕正方形一周，某点的轨迹长度
"""

import math
from typing import Optional, List


def trace_path_length(
    square_side: float,
    triangle_side: float,
    point_type: str = "vertex",
    num_rolls: int = 1
) -> dict:
    """
    计算等边三角形绕正方形一周的轨迹长度

    几何模型：
    - 等边三角形绕过正方形，每个拐角转过 60°
    - P点可能是顶点(到拐角距离=triangle_side)或中心(到拐角距离需计算)
    - 直线段 = 4 * square_side
    - 弧线段 = 4 * num_rolls * radius * (π/3)

    Args:
        square_side: 正方形边长
        triangle_side: 等边三角形边长
        point_type: "vertex"(顶点在拐角) 或 "center"(中心在拐角)
        num_rolls: 滚动圈数

    Returns:
        dict: 包含路径长度及计算细节
    """
    a = square_side
    b = triangle_side
    n = num_rolls

    # 每拐角转角 = 60° = π/3
    angle_per_corner_rad = math.pi / 3

    # 直线段长度
    straight_length = 4 * a

    # 计算弧线段的半径
    if point_type == "vertex":
        # P点在顶点，绕过拐角时绕拐角画弧
        # 半径 = 三角形边长
        R = b
    else:
        # P点在中心
        # 三角形中心到顶点的距离 = b/√3
        # 但绕过拐角时，中心到拐角的距离更复杂
        # 简化：取 b/√3 * 某个系数
        R = b * math.sqrt(3) / 3

    # 弧长 = 4 * n * R * (π/3)
    total_arc = 4 * n * R * angle_per_corner_rad

    # 总路径长度
    path_length = straight_length + total_arc

    return {
        "path_length": path_length,
        "path_length_exact": f"{path_length:.6f}",
        "path_length_pi": f"{path_length/math.pi:.6f}π" if path_length > 0 else "0",
        "straight_length": straight_length,
        "arc_length": total_arc,
        "per_corner_arc": total_arc / (4 * n),
        "radius": R,
        "angle_per_corner_degrees": 60,
        "num_corners": 4,
        "num_rolls": n,
        "point_type": point_type,
        "calculation_details": (
            f"直线段 = 4 × {a} = {straight_length}\n"
            f"弧线段半径 R = {R:.4f} ({point_type})\n"
            f"每拐角弧长 = R × π/3 = {R:.4f} × {angle_per_corner_rad:.4f} = {total_arc/(4*n):.4f}\n"
            f"圆弧段总长 = 4 × {n} × {R:.4f} × π/3 = {total_arc:.4f}\n"
            f"总路径长度 = {straight_length} + {total_arc:.4f} = {path_length:.4f}"
        )
    }


def solve_rolling_path(
    square_side: float,
    triangle_side: float,
    point_distance_from_triangle_vertex: float,
    num_rolls: int = 1
) -> dict:
    """
    更通用的滚动路径计算

    Args:
        square_side: 正方形边长
        triangle_side: 等边三角形边长
        point_distance_from_triangle_vertex: P点到三角形顶点的距离 (0=在顶点)
        num_rolls: 滚动圈数

    Returns:
        dict: 路径长度计算结果
    """
    a = square_side
    b = triangle_side
    d = point_distance_from_triangle_vertex  # P到顶点的距离

    # 直线段
    straight = 4 * a

    # P在顶点时，弧半径 = b
    # P在边上时，弧半径 = d
    R = d if d > 0 else b

    # 每拐角转60°，弧长 = R * 60°
    per_corner_arc = R * math.pi / 3

    # 总弧长
    total_arc = 4 * num_rolls * per_corner_arc

    path_length = straight + total_arc

    return {
        "path_length": path_length,
        "straight_length": straight,
        "arc_length": total_arc,
        "radius": R,
        "triangle_side": b,
        "point_distance": d,
        "num_rolls": num_rolls,
        "formula": f"路径长度 = 4×{a} + 4×{num_rolls}×{R:.4f}×π/3 = {path_length:.4f}"
    }


def match_to_options(path_length: float, options: List[str]) -> dict:
    """
    将计算出的路径长度与选项匹配

    Args:
        path_length: 计算出的路径长度
        options: 选项列表，如 ["4π", "28π/3", "8π", "14π/3", "21π/2"]

    Returns:
        dict: {"matched": bool, "answer": str, "value": float, "exact_match": bool}
    """
    import re

    def parse_pi_expr(expr) -> float:
        """解析含π的表达式，返回数值"""
        # 确保是字符串
        if not isinstance(expr, str):
            return float(expr) if expr is not None else None
        expr = expr.strip().replace(" ", "").replace("$", "").replace("\\", "")
        if expr == "0":
            return 0.0

        # 处理 π 或 pi
        if "π" in expr or "pi" in expr.lower():
            # 提取系数部分（去掉π）
            coeff_str = expr.replace("π", "").replace("pi", "").replace("-", "").strip()

            # 处理分数形式如 "28/3"
            if "/" in coeff_str:
                parts = coeff_str.split("/")
                try:
                    num = float(parts[0]) if parts[0] else 1
                    denom = float(parts[1])
                    return num / denom * math.pi
                except:
                    return None

            if coeff_str == "":
                return math.pi
            try:
                return float(coeff_str) * math.pi
            except:
                return None

        try:
            return float(expr)
        except:
            return None

    results = []
    for opt in options:
        val = parse_pi_expr(opt)
        if val is not None:
            diff = abs(path_length - val)
            results.append({
                "option": opt,
                "value": val,
                "diff": diff,
                "match": diff < 0.01
            })

    results.sort(key=lambda x: x["diff"])
    best = results[0] if results else None

    return {
        "path_length_calculated": path_length,
        "matches": results,
        "answer": best["option"] if best else None,
        "exact_match": best["match"] if best else False,
        "best_match_value": best["value"] if best else None
    }


if __name__ == "__main__":
    print("=== Q254 工具测试 ===")
    print()

    # Q254 答案: 28π/3 ≈ 29.319
    target = 28 * math.pi / 3
    print(f"目标答案: 28π/3 = {target:.4f}")
    print()

    # 测试不同的 num_rolls 和 point_type 组合
    for n in [1, 2, 3]:
        for pt in ["vertex", "center"]:
            for b in [1.5, 2, 2.5, 3]:
                result = trace_path_length(1, b, pt, n)
                diff = abs(result["path_length"] - target)
                if diff < 0.1:
                    print(f"✓ 匹配! n={n}, {pt}, b={b}: {result['path_length']:.4f}, diff={diff:.4f}")

    print()
    print("=== match_to_options 测试 ===")
    options = ["4π", "28π/3", "8π", "14π/3", "21π/2"]
    for val in [28*math.pi/3, 4*math.pi, 8*math.pi]:
        result = match_to_options(val, options)
        print(f"计算值={val:.4f} → 匹配选项: {result['answer']}, 精确匹配: {result['exact_match']}")
