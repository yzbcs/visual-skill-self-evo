from __future__ import annotations

import json
import re
from typing import Any, Dict, List


FAILURE_SIGNATURES = [
    "OBJECT_NOT_DETECTED",
    "COLOR_MISCLASSIFIED",
    "POSITION_REVERSED",
    "COUNT_OFF_BY_ONE",
    "TOOL_CALL_INEFFECTIVE",
    "CROP_OUT_OF_BOUNDS",
    "ATTRIBUTE_CONFUSED",
    "SPATIAL_REASONING_ERROR",
    "OCCLUSION_MISREAD",
    "SCALE_MISJUDGED",
    "TEXT_UNRECOGNIZED",
    "AMBIGUOUS_ANSWER",
    "UNKNOWN_FAILURE",
]


def normalize_failure_signature(label: str) -> str:
    normalized = str(label or "").strip().upper()
    if normalized in FAILURE_SIGNATURES:
        return normalized
    if not normalized:
        return "UNKNOWN_FAILURE"
    return _fallback_rule_based_signature(label)


FAILURE_CLASSIFIER_SYSTEM = """You classify visual-reasoning failures into a fixed taxonomy.

Return JSON only:
{
  "primary_failure_signature": "ONE_OF_THE_ALLOWED_SIGNATURES",
  "secondary_failure_signatures": ["..."],
  "failure_stage": "planner|executor|repair|verify|unknown",
  "root_cause_hypothesis": "...",
  "confidence": 0.0,
  "why_not_others": "..."
}

Allowed signatures:
- OBJECT_NOT_DETECTED: Model failed to detect or identify a key object
- COLOR_MISCLASSIFIED: Color identification was wrong
- POSITION_REVERSED: Left/right or above/below was swapped
- COUNT_OFF_BY_ONE: Counting was incorrect by a small margin
- TOOL_CALL_INEFFECTIVE: A tool call returned no useful result
- CROP_OUT_OF_BOUNDS: Image crop missed the target region
- ATTRIBUTE_CONFUSED: Object attributes (size, shape, material) were mixed up
- SPATIAL_REASONING_ERROR: Spatial relationship between objects was wrong
- OCCLUSION_MISREAD: Model didn't account for partial occlusion
- SCALE_MISJUDGED: Object scale/size comparison was wrong
- TEXT_UNRECOGNIZED: OCR or text in image was misread
- AMBIGUOUS_ANSWER: Model gave an ambiguous or non-committal answer
- UNKNOWN_FAILURE: Cannot classify

Rules:
- Choose ONLY from the allowed signatures above.
- Output JSON only."""


def build_failure_evidence(
    proposals: List[Dict[str, Any]],
    aggregator_output: Dict[str, Any],
    question: str = "",
    ground_truth: str = "",
    final_answer: str = "",
) -> Dict[str, Any]:
    proposal_summaries = []
    for p in proposals[:3]:
        proposal_summaries.append({
            "role": p.get("role", ""),
            "answer": p.get("answer", ""),
            "observation": p.get("observation", "")[:300],
        })
    return {
        "question": question[:500],
        "ground_truth": ground_truth,
        "final_answer": final_answer,
        "proposals": proposal_summaries,
        "consensus_answer": aggregator_output.get("consensus_answer", ""),
        "confidence": aggregator_output.get("confidence", 0),
        "tool_calls_summary": [
            {"tool": tc.get("function", {}).get("name", ""), "result_preview": str(tc.get("result", ""))[:200]}
            for tc in (aggregator_output.get("tool_calls", []) or [])[:5]
        ],
    }


def _fallback_rule_based_signature(text: str) -> str:
    text_lower = str(text).lower()
    if any(t in text_lower for t in ["not detected", "no object", "cannot find", "failed to detect", "didn't see"]):
        return "OBJECT_NOT_DETECTED"
    if any(t in text_lower for t in ["color", "colour", "颜色"]):
        return "COLOR_MISCLASSIFIED"
    if any(t in text_lower for t in ["position", "left", "right", "above", "below", "位置", "左右"]):
        return "POSITION_REVERSED"
    if any(t in text_lower for t in ["count", "number", "how many", "数量", "计数"]):
        return "COUNT_OFF_BY_ONE"
    if any(t in text_lower for t in ["tool", "detect", "crop", "工具"]):
        return "TOOL_CALL_INEFFECTIVE"
    if any(t in text_lower for t in ["attribute", "size", "shape", "属性"]):
        return "ATTRIBUTE_CONFUSED"
    if any(t in text_lower for t in ["spatial", "relative", "between", "空间"]):
        return "SPATIAL_REASONING_ERROR"
    if any(t in text_lower for t in ["occlusion", "hidden", "遮挡"]):
        return "OCCLUSION_MISREAD"
    if any(t in text_lower for t in ["scale", "bigger", "smaller", "larger"]):
        return "SCALE_MISJUDGED"
    if any(t in text_lower for t in ["text", "ocr", "read", "文字"]):
        return "TEXT_UNRECOGNIZED"
    if any(t in text_lower for t in ["ambiguous", "unclear", "不确定"]):
        return "AMBIGUOUS_ANSWER"
    return "UNKNOWN_FAILURE"


def _llm_classify_failure(evidence: Dict[str, Any], llm_client: Any) -> Dict[str, Any] | None:
    user = "\n".join([
        "Allowed signatures:",
        json.dumps(FAILURE_SIGNATURES, ensure_ascii=False),
        "",
        "Failure evidence:",
        json.dumps(evidence, ensure_ascii=False, indent=2),
    ])
    try:
        messages = [
            {"role": "system", "content": FAILURE_CLASSIFIER_SYSTEM},
            {"role": "user", "content": user},
        ]
        response = llm_client.chat(messages)
        content = response.get("content", "") if isinstance(response, dict) else str(response)
    except Exception:
        return None
    match = re.search(r"\{[\s\S]*\}", content or "")
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    signature = str(data.get("primary_failure_signature", "")).strip().upper()
    confidence = float(data.get("confidence", 0.0))
    if signature not in FAILURE_SIGNATURES:
        return None
    data["primary_failure_signature"] = signature
    data["confidence"] = confidence
    return data


def infer_failure_signature(
    proposals: List[Dict[str, Any]] = None,
    verifier_feedback: Any = "",
    sheet_state: Any = None,
    llm_client: Any = None,
    question: str = "",
    ground_truth: str = "",
    final_answer: str = "",
    aggregator_output: Dict[str, Any] = None,
) -> str:
    """
    推断失败签名，支持两种调用方式：
    1. MOA_Evo 兼容: infer_failure_signature(execution_trace, verifier_feedback, sheet_state, llm_client)
    2. 视觉推理: infer_failure_signature(proposals=..., question=..., ground_truth=..., ...)
    """
    # 兼容 MOA_Evo 的位置参数调用
    if proposals is None:
        proposals = []
    if aggregator_output is None:
        aggregator_output = {}
    if isinstance(proposals, list) and len(proposals) > 0 and isinstance(proposals[0], dict):
        evidence = build_failure_evidence(proposals, aggregator_output, question, ground_truth, final_answer)
    else:
        # 简单文本回退
        evidence = {"text": str(verifier_feedback or ""), "question": question, "final_answer": final_answer}

    if llm_client is not None:
        result = _llm_classify_failure(evidence, llm_client)
        if result and result.get("confidence", 0.0) >= 0.6:
            return normalize_failure_signature(str(result["primary_failure_signature"]))
    return normalize_failure_signature(_fallback_rule_based_signature(
        str(verifier_feedback or "") + " " + question + " " + str(final_answer or "")
    ))


def build_query_context(
    *,
    task_id: str,
    task_family: str,
    operation_family: List[str],
    sheet_signature: Dict[str, Any],
    state_signature: Dict[str, Any],
    user_goal_signature: Dict[str, Any],
    stage: str,
) -> Dict[str, Any]:
    """Build a query context dict for memory retrieval (copied from MOA_Evo)."""
    return {
        "task_id": task_id,
        "task_family": task_family,
        "operation_family": operation_family,
        "sheet_signature": sheet_signature,
        "state_signature": state_signature,
        "user_goal_signature": user_goal_signature,
        "stage": stage,
    }


def _infer_operation_family(question: str) -> List[str]:
    """从问题文本推断操作族"""
    families = []
    text = str(question).lower()
    if any(t in text for t in ["color", "colour", "颜色", "什么颜色"]):
        families.append("color_analysis")
    if any(t in text for t in ["position", "where", "left", "right", "above", "below", "位置", "在哪", "在哪里"]):
        families.append("position_analysis")
    if any(t in text for t in ["how many", "count", "number of", "多少", "几个"]):
        families.append("counting")
    if any(t in text for t in ["shape", "形状"]):
        families.append("shape_analysis")
    if any(t in text for t in ["text", "read", "write", "say", "文字", "写"]):
        families.append("text_analysis")
    if any(t in text for t in ["attribute", "property", "特征"]):
        families.append("attribute_analysis")
    return families or ["general_visual"]


def _infer_visual_features(question: str) -> Dict[str, Any]:
    """从问题文本推断视觉特征"""
    text = str(question).lower()
    features = {}
    if any(t in text for t in ["color", "colour", "颜色"]):
        features["has_color_analysis"] = True
    if any(t in text for t in ["position", "where", "left", "right", "above", "below", "位置"]):
        features["has_position_analysis"] = True
    if any(t in text for t in ["how many", "count", "多少", "几个"]):
        features["has_counting"] = True
    if any(t in text for t in ["shape", "形状"]):
        features["has_shape_analysis"] = True
    if any(t in text for t in ["text", "read", "文字"]):
        features["has_text_analysis"] = True
    return features
