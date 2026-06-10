"""
比较工具 - 比较两个值的大小关系
"""


def compare_values(a, b, operator):
    """
    比较两个值

    Args:
        a: 第一个值（数字或表达式字符串如 "15+12"）
        b: 第二个值（数字或表达式字符串）
        operator: 比较操作符，">", "<", ">=", "<=", "==", "!="

    Returns:
        dict: {"result": bool, "explanation": str}

    示例:
        compare_values(15, 12, ">") -> {"result": True, "explanation": "15 > 12 = True"}
        compare_values("15+12", 50, ">") -> {"result": False, "explanation": "27 < 50 = False"}
    """
    import re

    ops = {
        ">": lambda x, y: x > y,
        "<": lambda x, y: x < y,
        ">=": lambda x, y: x >= y,
        "<=": lambda x, y: x <= y,
        "==": lambda x, y: x == y,
        "!=": lambda x, y: x != y,
    }

    if operator not in ops:
        return {
            "result": None,
            "error": f"Unknown operator: {operator}. Must be one of: >, <, >=, <=, ==, !="
        }

    # 如果是字符串，尝试求值
    def to_number(val):
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            val = val.strip()
            # 尝试直接转换
            try:
                return float(val)
            except ValueError:
                pass
            # 尝试四则运算表达式
            try:
                # 只支持简单的加减乘除
                expr = val.replace(' ', '')
                # 安全检查：只允许数字和 +-*/()
                if re.match(r'^[\d\.\+\-\*\/\(\)]+$', expr):
                    result = eval(expr)
                    return float(result)
            except:
                pass
            return None
        return None

    a_num = to_number(a)
    b_num = to_number(b)

    if a_num is None:
        return {"result": None, "error": f"Cannot convert '{a}' to number"}
    if b_num is None:
        return {"result": None, "error": f"Cannot convert '{b}' to number"}

    a = a_num
    b = b_num

    result = ops[operator](a, b)

    op_symbols = {
        ">": "大于",
        "<": "小于",
        ">=": "大于等于",
        "<=": "小于等于",
        "==": "等于",
        "!=": "不等于"
    }

    return {
        "result": result,
        "explanation": f"{a} {op_symbols.get(operator, operator)} {b} = {result}"
    }
