"""
滚动物体轨迹追踪工具
"""


def trace_rolling_object(sides_count, path_sides, roll_count=1):
    """
    追踪滚动物体的最终朝向

    Args:
        sides_count: 滚动物体的边数（如三角形=3，正方形=4）
        path_sides: 路径的边数（如正方形路径=4）
        roll_count: 滚动圈数

    Returns:
        dict: 轨迹追踪结果

    示例:
        trace_rolling_object(3, 4, 1)
        -> {"final_angle": 120, "final_vertex": 0, "total_rotation": 120}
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
            "cumulative_angle": int(angle % 360)
        })

    return {
        "object_sides": sides_count,
        "path_sides": path_sides,
        "roll_count": roll_count,
        "final_angle": int(final_angle),
        "final_vertex": final_vertex,
        "total_rotation_degrees": int(total_rotation),
        "steps": steps,
        "explanation": f"{sides_count}边形滚{path_sides}边形路径{roll_count}圈，最终角度={final_angle}°"
    }
