"""
技能加载器 - 根据题目类型加载对应技能
"""

import json
import os
import re
from pathlib import Path
from typing import Optional


# 技能目录
SKILLS_DIR = Path(__file__).parent / "reasoning_skills_v2"


def load_skill(skill_name: str) -> Optional[dict]:
    """加载单个技能"""
    skill_path = SKILLS_DIR / f"{skill_name}.json"
    if not skill_path.exists():
        return None
    with open(skill_path, encoding="utf-8") as f:
        return json.load(f)


def load_all_skills() -> list[dict]:
    """加载所有技能"""
    skills = []
    for skill_file in SKILLS_DIR.glob("*.json"):
        with open(skill_file, encoding="utf-8") as f:
            skills.append(json.load(f))
    return skills


def match_skills(question: str, skills: list[dict] = None) -> list[dict]:
    """
    根据题目内容匹配技能

    Args:
        question: 问题文本
        skills: 可选，技能列表，默认加载所有

    Returns:
        匹配到的技能列表
    """
    if skills is None:
        skills = load_all_skills()

    question_lower = question.lower()
    matched = []

    def trigger_matches(trigger_text: str) -> bool:
        trigger_text = trigger_text.strip()
        if not trigger_text:
            return False
        # Short unit triggers such as "m" or "cm" must not match substrings
        # inside ordinary words like "Tom" or "Mary".
        if len(trigger_text) <= 3 and re.fullmatch(r"[a-z0-9]+", trigger_text):
            pattern = rf"(?<![a-z0-9]){re.escape(trigger_text)}(?![a-z0-9])"
            return re.search(pattern, question_lower) is not None
        return trigger_text in question_lower

    for skill in skills:
        # 检查 trigger 关键词
        triggers = skill.get("trigger", [])
        if isinstance(triggers, str):
            triggers = [triggers]
        for trigger in triggers:
            trigger_lower = trigger.lower()
            # 清理 trigger 中的特殊字符
            trigger_clean = re.sub(r'[,，\s]+', ' ', trigger_lower).strip()
            trigger_words = trigger_clean.split(' ')
            trigger_words = [w for w in trigger_words if len(w) > 1]  # 忽略单字符
            # 检查关键词是否在问题中（完整匹配或包含匹配）
            if trigger_matches(trigger_lower):
                matched.append(skill)
                break
            # 检查 trigger 词列表中是否有足够多的词在问题中
            if trigger_words and sum(1 for w in trigger_words if w in question_lower) >= min(2, len(trigger_words)):
                matched.append(skill)
                break

    return matched


def build_skill_prompt(skills: list[dict]) -> str:
    """
    根据技能列表构建提示文本

    Args:
        skills: 技能列表

    Returns:
        注入到 prompt 的文本
    """
    if not skills:
        return ""

    parts = []
    parts.append("\n\n=== 相关技能 ===")

    for i, skill in enumerate(skills, 1):
        parts.append(f"\n【技能 {i}】{skill.get('name', '')}")
        parts.append(f"触发词: {', '.join(skill.get('trigger', []))}")

        tools = skill.get("tools", [])
        if tools:
            parts.append(f"可用工具: {', '.join(tools)}")

        parts.append(f"指导: {skill.get('action', '')}")

    return "\n".join(parts)


def get_skill_for_question(question: str) -> tuple[list[dict], str]:
    """
    获取题目对应的技能和提示文本

    Args:
        question: 问题文本

    Returns:
        (匹配到的技能列表, 构建的提示文本)
    """
    matched = match_skills(question)
    prompt = build_skill_prompt(matched)
    return matched, prompt


def test():
    """测试技能加载和匹配"""
    # 测试加载
    print("=== 测试加载 ===")
    skills = load_all_skills()
    print(f"加载了 {len(skills)} 个技能")

    # 测试匹配
    print("\n=== 测试匹配 ===")
    test_questions = [
        "Is 15 greater than 12?",
        "What is the color of the bicycle?",
        "Is the sum of smallest two bar greater than the largest bar?",
        "How many blocks are there?",
    ]

    for q in test_questions:
        matched, _ = get_skill_for_question(q)
        print(f"\n问题: {q}")
        print(f"匹配技能: {[s['name'] for s in matched]}")


if __name__ == "__main__":
    test()
