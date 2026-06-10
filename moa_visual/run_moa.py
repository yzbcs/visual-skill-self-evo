"""
Visual Reasoning MoA 主入口
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, List

sys.path.insert(0, str(Path(__file__).parent.parent))

from moa_visual.proposers import (
    EvidenceProposer,
    DecomposeProposer,
    ConservativeProposer
)
from moa_visual.aggregator import VisualReasoningAggregator
from skill_verification.skill_loader import get_skill_for_question


class VisualMoA:
    """视觉推理 MoA 系统"""

    def __init__(self, model: str = "qwen3-vl-flash"):
        # 初始化三个 Proposer - MOA_Evo 风格
        self.proposers = {
            "evidence": EvidenceProposer(model=model),        # 证据驱动
            "decompose": DecomposeProposer(model=model),   # 分步推理
            "conservative": ConservativeProposer(model=model), # 保守验证
        }

        # 初始化 Aggregator
        self.aggregator = VisualReasoningAggregator(model=model)

    def run(self, question: str,
            image_path: Optional[str] = None,
            use_skills: bool = True,
            verbose: bool = True) -> Dict[str, Any]:
        """
        运行视觉推理 MoA

        Args:
            question: 问题
            image_path: 图片路径
            use_skills: 是否使用技能增强
            verbose: 是否输出详细信息

        Returns:
            dict: {
                "proposals": [各视角结论],
                "aggregated": 综合结论,
                "final_answer": 最终答案,
                "success": 是否成功
            }
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"问题: {question[:100]}...")
            print(f"{'='*60}\n")

        # 1. 检索相关技能
        skills_context = ""
        if use_skills:
            matched_skills, skill_prompt = get_skill_for_question(question)
            if matched_skills:
                skills_context = skill_prompt
                if verbose:
                    print(f"[技能匹配] 匹配到 {len(matched_skills)} 个技能")

        # 2. 并行运行三个 Proposer
        proposals = []
        for role, proposer in self.proposers.items():
            if verbose:
                print(f"[{role.upper()}] 正在分析...")

            result = proposer.run(question, image_path, skills_context)
            proposals.append(result)

            if verbose:
                answer = result.get('answer', '')
                print(f"[{role.upper()}] 答案: {str(answer)[:100]}")

        # 3. Aggregator 综合
        if verbose:
            print(f"\n[AGGREGATOR] 综合结论...")

        aggregated = self.aggregator.aggregate(proposals, question, image_path)

        if verbose:
            print(f"[AGGREGATOR] 共识答案: {aggregated.get('consensus_answer', '')}")
            print(f"[AGGREGATOR] 置信度: {aggregated.get('confidence', 0):.2f}")
            print(f"[AGGREGATOR] 有分歧: {aggregated.get('has_disagreement', False)}")

        return {
            "proposals": proposals,
            "aggregated": aggregated,
            "final_answer": aggregated.get("consensus_answer", ""),
            "success": True
        }


def run_visual_moa(question: str,
                   image_path: Optional[str] = None,
                   ground_truth: Optional[str] = None,
                   model: str = "qwen3-vl-flash",
                   verbose: bool = True) -> Dict[str, Any]:
    """
    便捷函数：运行视觉推理 MoA

    Args:
        question: 问题
        image_path: 图片路径
        ground_truth: 正确答案（用于评估）
        model: 模型名称
        verbose: 是否输出

    Returns:
        dict: 包含 final_answer, success, proposals, aggregated
    """
    moa = VisualMoA(model=model)
    result = moa.run(question, image_path, verbose=verbose)

    # 如果提供了正确答案，评估是否成功
    if ground_truth:
        result["ground_truth"] = ground_truth
        result["is_correct"] = _check_answer(result["final_answer"], ground_truth)
        if verbose:
            print(f"\n{'='*60}")
            print(f"最终答案: {result['final_answer']}")
            print(f"正确答案: {ground_truth}")
            print(f"结果: {'✅ 正确' if result['is_correct'] else '❌ 错误'}")
            print(f"{'='*60}\n")

    return result


def _check_answer(predicted: str, ground_truth: str) -> bool:
    """检查答案是否正确"""
    pred = str(predicted).strip().lower()
    gt = str(ground_truth).strip().lower()

    # 直接相等
    if pred == gt:
        return True

    # 检查答案是否在预测中
    if gt in pred or pred in gt:
        return True

    # 提取数字比较
    import re
    pred_nums = re.findall(r'\d+\.?\d*', pred)
    gt_nums = re.findall(r'\d+\.?\d*', gt)

    if pred_nums and gt_nums:
        for pn in pred_nums:
            for gn in gt_nums:
                if abs(float(pn) - float(gn)) < 0.01:
                    return True

    return False


def demo():
    """演示"""
    print("\n" + "="*60)
    print("视觉推理 MoA 演示")
    print("="*60)

    # 简单测试（无图片）
    result = run_visual_moa(
        question="If one removes some 1x1x1 cubes from a 5x5x5 cube, you obtain the solid shown. How many little cubes have been removed? Options: [36, 48, 64, 76]",
        ground_truth="64",
        verbose=True
    )

    return result


if __name__ == "__main__":
    demo()
