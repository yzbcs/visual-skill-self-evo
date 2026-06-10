"""
解析器 - 从 VLM 输出中解析工具调用
"""

import re
import ast


def parse_tool_call(text: str):
    """
    从 VLM 输出中解析工具调用

    支持格式:
    - compare_values(15, 12, ">")
    - calculate_with_unit(100, "cm", "m")
    - count_blocks_3d((5,5,5), [(0,0,0), (4,4,4)])

    会在文本中搜索第一个匹配的工具调用。

    Args:
        text: VLM 输出的文本

    Returns:
        dict: {"name": str, "args": dict} 或 None
    """
    if not text:
        return None

    # 查找所有函数调用位置
    # 用括号匹配来找完整的工具调用
    tool_calls = find_all_tool_calls(text)

    if not tool_calls:
        return None

    # 取最后一个匹配（通常 VLM 会把工具调用放在最后）
    name, args_str = tool_calls[-1]

    try:
        args = parse_arguments(args_str)
        return {"name": name, "args": args}
    except Exception as e:
        return None


def find_all_tool_calls(text: str):
    """
    用括号匹配找到所有工具调用

    Returns:
        list of (tool_name, args_str)
    """
    result = []
    i = 0
    while i < len(text):
        # 找函数名
        match = re.match(r'(\w+)\s*\(', text[i:])
        if match:
            func_name = match.group(1)
            start = i + match.start()
            # start + len(func_name) 是 '(' 之前的位置
            # start + len(func_name) + 1 是 '(' 之后的位置（要传这个给 find_matching_paren）
            paren_start = start + len(func_name) + 1
            end_paren = find_matching_paren(text, paren_start)
            if end_paren != -1:
                args_str = text[paren_start:end_paren]
                result.append((func_name, args_str))
                i = end_paren + 1
            else:
                i += 1
        else:
            i += 1
    return result


def find_matching_paren(text: str, start: int):
    """
    找配对的括号位置
    """
    depth = 1
    i = start
    in_quote = False
    quote_char = None

    while i < len(text) and depth > 0:
        c = text[i]

        if c in '"\'"' and not in_quote:
            in_quote = True
            quote_char = c
        elif c == quote_char and in_quote:
            in_quote = False
            quote_char = None
        elif not in_quote:
            if c in '([{':
                depth += 1
            elif c in ')]}':
                depth -= 1

        i += 1

    if depth == 0:
        return i - 1
    return -1


def parse_arguments(args_str: str):
    """
    解析参数字符串，支持位置参数和关键字参数

    处理嵌套括号和列表：
    - count_blocks_3d((5,5,5), [(0,0,0), (4,4,4)])
    - compare_values(15, 12, ">")

    Args:
        args_str: 参数字符串，如 "15, 12, ">" 或 "(5,5,5), [(0,0,0), (4,4,4)]"

    Returns:
        dict: 参数字典
    """
    if not args_str.strip():
        return {}

    args = []
    kwargs = {}

    # 用括号匹配来分割参数
    tokens = split_args(args_str)

    # 解析每个 token
    for token in tokens:
        token = token.strip()
        if not token:
            continue

        if '=' in token:
            # 关键字参数
            key, value = token.split('=', 1)
            kwargs[key.strip()] = parse_value(value.strip())
        else:
            # 位置参数
            args.append(parse_value(token))

    if kwargs:
        if not args:
            return kwargs
        return {"args": args, **kwargs}

    return args if len(args) > 1 else (args[0] if args else {})


def split_args(args_str: str):
    """
    按逗号分割参数，但正确处理嵌套的括号、方括号、圆括号

    Args:
        args_str: 参数字符串

    Returns:
        list: 分割后的 token 列表
    """
    tokens = []
    current = ""
    depth = 0  # 括号深度
    in_quote = False
    quote_char = None

    i = 0
    while i < len(args_str):
        c = args_str[i]

        # 处理引号
        if c in '"\'"' and not in_quote:
            in_quote = True
            quote_char = c
            current += c
        elif c == quote_char and in_quote:
            in_quote = False
            quote_char = None
            current += c
        # 处理括号
        elif c in '([{' and not in_quote:
            depth += 1
            current += c
        elif c in ')]}' and not in_quote:
            depth -= 1
            current += c
        # 逗号分隔
        elif c == ',' and depth == 0 and not in_quote:
            tokens.append(current.strip())
            current = ""
        else:
            current += c

        i += 1

    if current.strip():
        tokens.append(current.strip())

    return tokens


def parse_value(s: str):
    """
    解析单个值

    Args:
        s: 值的字符串表示

    Returns:
        解析后的值（int, float, str, bool 等）
    """
    s = s.strip()

    # None
    if s == "None" or s == "null":
        return None

    # Bool
    if s == "True" or s == "true":
        return True
    if s == "False" or s == "false":
        return False

    # 数字
    try:
        if '.' in s:
            return float(s)
        return int(s)
    except ValueError:
        pass

    # 字符串（去掉引号）
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]

    # 元组 (1, 2, 3)
    if s.startswith('(') and s.endswith(')'):
        inner = s[1:-1]
        items = []
        for item in split_args(inner):
            item = item.strip()
            if item:
                items.append(parse_value(item))
        return tuple(items)

    # 列表 [1, 2, 3] 或 [(1,2,3), (4,5,6)]
    if s.startswith('[') and s.endswith(']'):
        inner = s[1:-1]
        items = []
        for item in split_args(inner):
            item = item.strip()
            if item:
                items.append(parse_value(item))
        return items

    return s


def test():
    """测试解析器"""
    test_cases = [
        'compare_values(15, 12, ">")',
        'calculate_with_unit(100, "cm", "m")',
        'enhance_saturation("/tmp/image.jpg", factor=2.0)',
        'count_blocks_3d((5, 5, 5), [(0,0,0), (4,4,4)])',
        'trace_rolling_object(3, 4, 1)',
    ]

    for tc in test_cases:
        result = parse_tool_call(tc)
        print(f"Input: {tc}")
        print(f"Output: {result}")
        print()


if __name__ == "__main__":
    test()
