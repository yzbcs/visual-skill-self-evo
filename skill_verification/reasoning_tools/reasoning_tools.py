"""
Reasoning Tools - 推理工具
用于辅助视觉推理：单位换算、轨迹追踪、区域计数、值比较
"""

import math
from typing import Any


def calculate_with_unit(value: float, from_unit: str, to_unit: str) -> dict:
    """
    单位换算工具

    Args:
        value: 数值
        from_unit: 原始单位 (m, cm, mm, kg, g, etc.)
        to_unit: 目标单位

    Returns:
        {"original": value, "converted": result, "from": from_unit, "to": to_unit}
    """
    # 长度单位换算表（以米为基准）
    length_factors = {
        "m": 1.0, "meter": 1.0, "meters": 1.0,
        "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
        "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
        "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
        "in": 0.0254, "inch": 0.0254,
        "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    }

    # 质量单位换算表（以千克为基准）
    mass_factors = {
        "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0,
        "g": 0.001, "gram": 0.001, "grams": 0.001,
        "mg": 0.000001, "milligram": 0.000001,
        "lb": 0.453592, "pound": 0.453592,
    }

    # 时间单位换算表（以秒为基准）
    time_factors = {
        "s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
        "min": 60.0, "minute": 60.0, "minutes": 60.0,
        "h": 3600.0, "hr": 3600.0, "hour": 3600.0, "hours": 3600.0,
    }

    # 尝试长度单位
    for table in [length_factors, mass_factors, time_factors]:
        if from_unit.lower() in table and to_unit.lower() in table:
            base = value * table[from_unit.lower()]
            result = base / table[to_unit.lower()]
            return {
                "original": value,
                "converted": round(result, 6),
                "from": from_unit,
                "to": to_unit,
                "success": True
            }

    return {
        "original": value,
        "converted": value,
        "from": from_unit,
        "to": to_unit,
        "success": False,
        "error": f"Unknown unit conversion: {from_unit} -> {to_unit}"
    }


def compare_values(a: float, b: float, operator: str = ">") -> dict:
    """
    比较两个值

    Args:
        a: 第一个值
        b: 第二个值
        operator: 比较操作符 (">", "<", ">=", "<=", "==", "!=")

    Returns:
        {"a": a, "b": b, "operator": op, "result": bool, "explanation": str}
    """
    ops = {
        ">": lambda x, y: x > y,
        "<": lambda x, y: x < y,
        ">=": lambda x, y: x >= y,
        "<=": lambda x, y: x <= y,
        "==": lambda x, y: x == y,
        "!=": lambda x, y: x != y,
    }

    if operator not in ops:
        return {"error": f"Unknown operator: {operator}"}

    result = ops[operator](a, b)

    op_symbols = {">": "大于", "<": "小于", ">=": "大于等于", "<=": "小于等于", "==": "等于", "!=": "不等于"}
    explanation = f"{a} {op_symbols.get(operator, operator)} {b}，所以 {'是' if result else '否'}"

    return {
        "a": a,
        "b": b,
        "operator": operator,
        "result": result,
        "explanation": explanation
    }


def count_blocks_3d(dimensions: tuple[int, int, int], holes: list[tuple] = None) -> dict:
    """
    3D方块计数工具

    Args:
        dimensions: (长, 宽, 高) 方块尺寸
        holes: 挖去的方块位置列表 [(x,y,z), ...]

    Returns:
        {"total": int, "remaining": int, "holes_count": int, "layers": [...]}
    """
    length, width, height = dimensions
    total = length * width * height

    holes_count = len(holes) if holes else 0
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
        "layers": layers
    }


def trace_rolling_object(sides_count: int, path_sides: int, roll_count: int = 1) -> dict:
    """
    追踪滚动物体的位置和角度

    Args:
        sides_count: 滚动物体边数（如三角形=3，正方形=4）
        path_sides: 路径边数（如正方形路径=4）
        roll_count: 滚动圈数

    Returns:
        {"final_angle": int, "final_vertex": int, "total_rotation": int, "steps": [...]}
    """
    angle_per_side = 360 / sides_count
    total_rotation = angle_per_side * path_sides * roll_count

    final_angle = total_rotation % 360
    final_vertex = (path_sides * roll_count) % sides_count

    # 详细步骤
    steps = []
    for i in range(roll_count * path_sides):
        vertex = i % sides_count
        angle = (i + 1) * angle_per_side
        steps.append({
            "step": i + 1,
            "vertex_on_ground": vertex,
            "cumulative_angle": angle % 360
        })

    return {
        "object_sides": sides_count,
        "path_sides": path_sides,
        "roll_count": roll_count,
        "final_angle": int(final_angle),
        "final_vertex": final_vertex,
        "total_rotation_degrees": int(total_rotation),
        "steps": steps
    }


def count_connected_regions(image_analysis: dict) -> dict:
    """
    区域连通性计数（基于图像分析结果）

    Args:
        image_analysis: 图像分析结果，格式如：
            {"regions": [{"x": int, "y": int, "adjacent": [region_ids]}], ...}

    Returns:
        {"total_regions": int, "connected_groups": [...], "largest_group": int}
    """
    regions = image_analysis.get("regions", [])

    # 简单的连通性分析
    visited = set()
    connected_groups = []

    def dfs(region_id: int, group: list):
        if region_id in visited:
            return
        visited.add(region_id)
        group.append(region_id)

        region = next((r for r in regions if r.get("id") == region_id), None)
        if region:
            for adj in region.get("adjacent", []):
                dfs(adj, group)

    for region in regions:
        rid = region.get("id")
        if rid not in visited:
            group = []
            dfs(rid, group)
            connected_groups.append(group)

    largest_group = max(len(g) for g in connected_groups) if connected_groups else 0

    return {
        "total_regions": len(regions),
        "connected_groups": connected_groups,
        "group_count": len(connected_groups),
        "largest_group_size": largest_group
    }


def count_topology_connections(connections: list[tuple]) -> dict:
    """
    拓扑连通性计数（基于连线关系）

    Args:
        connections: 连线列表 [(from_id, to_id), ...]

    Returns:
        {"node_count": int, "connection_count": int, "isolated_nodes": [...], "connected_groups": [...]}
    """
    nodes = set()
    for a, b in connections:
        nodes.add(a)
        nodes.add(b)

    # BFS找连通分量
    visited = set()
    connected_groups = []

    def bfs(start):
        queue = [start]
        group = []
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            group.append(node)
            for a, b in connections:
                if a == node and b not in visited:
                    queue.append(b)
                if b == node and a not in visited:
                    queue.append(a)
        return group

    for node in nodes:
        if node not in visited:
            group = bfs(node)
            connected_groups.append(sorted(group))

    isolated = [n for n in nodes if all(n not in g for g in connected_groups)]

    return {
        "node_count": len(nodes),
        "connection_count": len(connections),
        "isolated_nodes": isolated,
        "connected_groups": connected_groups,
        "group_count": len(connected_groups)
    }