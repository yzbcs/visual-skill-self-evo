"""
单位换算工具
"""


def calculate_with_unit(value, from_unit, to_unit):
    """
    单位换算

    Args:
        value: 数值
        from_unit: 原始单位
        to_unit: 目标单位

    Returns:
        dict: {"original": float, "converted": float, "from": str, "to": str, "success": bool}

    支持的单位:
        长度: m, cm, mm, km, inch, ft
        质量: kg, g, mg, lb
        时间: s, min, h
    """
    # 长度单位换算表（以米为基准）
    length_factors = {
        "m": 1.0, "meter": 1.0, "meters": 1.0,
        "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
        "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
        "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
        "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
        "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    }

    # 质量单位换算表（以千克为基准）
    mass_factors = {
        "kg": 1.0, "kilogram": 1.0, "kilograms": 1.0,
        "g": 0.001, "gram": 0.001, "grams": 0.001,
        "mg": 0.000001, "milligram": 0.000001,
        "lb": 0.453592, "pound": 0.453592, "pounds": 0.453592,
    }

    # 时间单位换算表（以秒为基准）
    time_factors = {
        "s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0,
        "min": 60.0, "minute": 60.0, "minutes": 60.0,
        "h": 3600.0, "hr": 3600.0, "hour": 3600.0, "hours": 3600.0,
    }

    from_u = from_unit.lower()
    to_u = to_unit.lower()

    # 尝试各个单位表
    for table_name, table in [("length", length_factors), ("mass", mass_factors), ("time", time_factors)]:
        if from_u in table and to_u in table:
            base = float(value) * table[from_u]
            converted = base / table[to_u]
            return {
                "original": float(value),
                "converted": round(converted, 6),
                "from": from_unit,
                "to": to_unit,
                "success": True,
                "explanation": f"{value} {from_unit} = {round(converted, 6)} {to_unit}"
            }

    return {
        "original": float(value),
        "converted": float(value),
        "from": from_unit,
        "to": to_unit,
        "success": False,
        "error": f"Unknown unit conversion: {from_unit} -> {to_unit}"
    }
