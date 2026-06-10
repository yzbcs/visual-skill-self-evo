"""
Repair Templates - MOA_Evo 风格
修复指导完全来自 memory 中的 RepairOperator，此文件仅作为 fallback
"""

from typing import Dict, List, Any


def get_repair_template(failure_signature: str) -> Dict[str, Any]:
    """
    获取修复模板（作为 fallback，当 memory 中没有 RepairOperator 时使用）

    真正的修复指导来自 memory 中的 RepairOperator.repair_actions
    此模板仅提供最基本的框架
    """
    return {
        "failure_signature": failure_signature,
        "description": f"Failure type: {failure_signature}",
        "repair_actions": [
            "Analyze the failure case carefully",
            "Consult repair operators from memory for specific guidance",
            "Apply the repair actions from matched operators",
            "Verify the repaired answer matches expected outcome",
        ],
        "verification_steps": [
            "Verify repaired answer matches expected outcome",
        ]
    }


def get_all_failure_signatures() -> List[str]:
    """获取所有失败签名"""
    return [
        "perception_error",
        "attribute_recognition_error",
        "calculation_error",
        "logic_error",
        "multi_step_execution_error",
        "operation_understanding_error",
        "reasoning_chain_incomplete",
        "parameter_error",
        "unit_conversion_error",
        "tool_error",
        "execution_order_error",
        "verification_error",
        "UNKNOWN_FAILURE",
    ]
