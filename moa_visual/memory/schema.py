"""
Memory Schema - 视觉推理技能数据类定义
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MemoryStats:
    """记忆统计信息"""
    usage_count: int = 0
    success_count: int = 0
    confidence: float = 0.5
    memory_score: float = 0.0
    failure_streak: int = 0
    frozen: bool = False
    frozen_reason: str = ""
    last_outcome: str = ""

    def record_success(self) -> None:
        """记录成功使用"""
        self.usage_count += 1
        self.success_count += 1
        self.confidence = min(1.0, self.confidence + 0.02)
        self.memory_score = min(2.0, self.memory_score + 0.25)
        self.failure_streak = 0
        self.last_outcome = "success"

    def record_failure(self) -> None:
        """记录失败使用"""
        self.usage_count += 1
        self.confidence = max(0.05, self.confidence - 0.03)
        self.memory_score = max(-2.0, self.memory_score - 0.35)
        self.failure_streak += 1
        self.last_outcome = "failure"
        if self.failure_streak >= 2 and self.usage_count >= 2:
            self.frozen = True
            self.frozen_reason = "repeated_negative_outcomes"


@dataclass
class VisualReasoningSkill(MemoryStats):
    """视觉推理技能基类"""
    memory_id: str = ""
    name: str = ""
    trigger: str = ""
    failure_pattern: str = ""
    failure_signature: str = ""  # 标准失败类型，如 "perception_error"
    action_rule: str = ""
    verification: str = ""
    domain: str = "visual_reasoning"
    memory_type: str = "plan_seed"  # plan_seed | repair_case | failure_guard
    source_patches: List[str] = field(default_factory=list)
    tool_guidance: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProceduralSkill(VisualReasoningSkill):
    """程序化技能 - 包含完整步骤结构"""
    stage: str = "planner"
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    preconditions: List[str] = field(default_factory=list)
    procedure_steps: List[str] = field(default_factory=list)
    applicability_checks: List[str] = field(default_factory=list)
    required_lookup_order: List[str] = field(default_factory=list)
    required_variables: List[str] = field(default_factory=list)
    invariants: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    postchecks: List[str] = field(default_factory=list)
    scope: str = "general"
    support_count: int = 0
    success_rate: float = 0.0


@dataclass
class PlanTemplate(MemoryStats):
    """计划模板 - 用于 Proposer_A 的证据驱动推理"""
    memory_id: str = ""
    name: str = ""
    task_family: str = ""
    trigger: str = ""
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    plan_outline: List[str] = field(default_factory=list)      # 计划步骤
    required_checks: List[str] = field(default_factory=list)    # 需要的检查
    anti_goals: List[str] = field(default_factory=list)        # 避免的目标
    support_count: int = 0
    success_rate: float = 0.0
    source_case_ids: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    tool_guidance: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FailureGuard(VisualReasoningSkill):
    """失败防护 - 描述要避免的模式"""
    stage: str = "planner"
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    anti_pattern: str = ""
    constraint: str = ""
    rationale: str = ""
    scope: str = "general"
    support_count: int = 0
    harm_rate: float = 0.0
    conflict_keys: List[str] = field(default_factory=list)
    harmful_count: int = 0


@dataclass
class RepairOperator(VisualReasoningSkill):
    """修复操作符 - 针对特定失败类型的修复"""
    failure_signature: str = ""
    applicable_scope: str = "general"
    trigger_conditions: List[str] = field(default_factory=list)
    repair_actions: List[str] = field(default_factory=list)
    patch_rules: List[str] = field(default_factory=list)
    must_preserve: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    verification_steps: List[str] = field(default_factory=list)
    rollback_advice: str = ""
    support_count: int = 0
    success_rate: float = 0.0


@dataclass
class VisualReasoningTrace:
    """视觉推理轨迹"""
    task_id: str
    task_family: str  # counting | geometry | topology | spatial | comparison
    question: str
    image: Optional[bytes] = None
    proposals: List[Dict[str, Any]] = field(default_factory=list)
    aggregator_output: Dict[str, Any] = field(default_factory=dict)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    ground_truth: str = ""
    outcome: str = ""  # success | failure
    failure_signature: Optional[str] = None
    analyst_outputs: Optional[List[Dict[str, Any]]] = None
    extracted_skills: Optional[List[Dict[str, Any]]] = None
    reasoning_trace: List[Dict[str, Any]] = field(default_factory=list)  # 推理步骤链

    @property
    def is_success(self) -> bool:
        return self.outcome == "success"


@dataclass
class EpisodeCase:
    """失败轨迹记录，供 Repair 检索历史诊断"""
    case_id: str = ""
    task_family: str = ""
    failure_signature: str = ""
    failed_trace: str = ""              # 分析出的错误推理步骤（不含答案）
    repair_hints: str = ""              # 修复提示
    repair_actions: List[str] = field(default_factory=list)  # 修复动作列表
    verifier_feedback: str = ""
    success_after_repair: bool = False
    created_at: float = 0.0
    use_count: int = 0
    utility_score: float = 0.5
    source_trace_id: str = ""


# 候选数据类型
@dataclass
class ProceduralSkillCandidate:
    """程序化技能候选"""
    candidate_id: str
    stage: str
    trigger_signature: Dict[str, Any]
    procedure_steps: List[str]
    execution_mode: str = "guideline"
    applicability_checks: List[str] = field(default_factory=list)
    required_lookup_order: List[str] = field(default_factory=list)
    required_variables: List[str] = field(default_factory=list)
    invariants: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    postchecks: List[str] = field(default_factory=list)
    support_case_ids: List[str] = field(default_factory=list)


@dataclass
class FailureGuardCandidate:
    """失败防护候选"""
    candidate_id: str
    stage: str
    trigger_signature: Dict[str, Any]
    anti_pattern: str
    constraint: str
    support_case_ids: List[str] = field(default_factory=list)


@dataclass
class RepairOperatorCandidate:
    """修复操作符候选"""
    candidate_id: str
    failure_signature: str
    applicable_scope: str
    trigger_conditions: List[str]
    repair_actions: List[str]
    patch_rules: List[str] = field(default_factory=list)
    must_preserve: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    verification_steps: List[str] = field(default_factory=list)
    support_case_ids: List[str] = field(default_factory=list)


# Task Family 定义
TASK_FAMILIES = ["counting", "geometry", "topology", "spatial", "comparison"]

# Operation Family 定义
OPERATION_FAMILIES = [
    "color_detection",
    "shape_analysis",
    "spatial_reasoning",
    "calculation",
    "trajectory_tracking",
    "unit_conversion",
    "pattern_recognition",
]

# Failure Signature 定义 - 对齐 MOA_Evo
FAILURE_SIGNATURES = [
    # 感知相关
    "perception_error",              # 感知错误（颜色、形状、大小等看错）
    "attribute_recognition_error",   # 属性识别错误（误判材质/大小/颜色）

    # 计算/推理相关
    "calculation_error",             # 计算错误（公式用错/算错了）
    "logic_error",                  # 逻辑错误（推理链有问题）
    "multi_step_execution_error",   # 多步骤执行错误（漏做某步）
    "operation_understanding_error", # 操作语义理解错误（不理解题目要求做什么）
    "reasoning_chain_incomplete",    # 推理链不完整（新增）

    # 参数/输入相关
    "parameter_error",               # 参数读错（读错了题目给的数字）
    "unit_conversion_error",        # 单位换算错误

    # 工具/执行相关
    "tool_error",                   # 工具调用错误
    "execution_order_error",        # 执行顺序错误（先做B再做A）

    # 验证相关
    "verification_error",           # 验证不充分

    # 未知
    "UNKNOWN_FAILURE",              # 未知错误（对齐 MOA_Evo）
]


# LLM 失败分类系统提示
FAILURE_CLASSIFIER_SYSTEM = """You are a failure analyst for visual reasoning tasks.
Your job is to classify why an AI model got a question wrong.

Return JSON only:
{
    "primary_failure_signature": "ONE_OF_THE_ALLOWED_SIGNATURES",
    "secondary_signatures": ["additional signatures if relevant"],
    "root_cause_hypothesis": "why do you think this failure happened?",
    "confidence": 0.0-1.0
}

Allowed signatures:
- perception_error: The model misidentified visual features (color, shape, size, position)
- attribute_recognition_error: The model misidentified object attributes (material, texture, count)
- calculation_error: The model made wrong mathematical calculations
- logic_error: The model's reasoning chain was flawed
- multi_step_execution_error: The model skipped or mishandled a step in multi-step reasoning
- operation_understanding_error: The model didn't understand what the question was asking (e.g., "subtract" means to remove from a set)
- parameter_error: The model misread a number or parameter from the question
- unit_conversion_error: The model failed to convert units correctly
- tool_error: A tool call failed or returned wrong results
- execution_order_error: The model performed operations in wrong order
- verification_error: The model didn't verify its answer thoroughly
- UNKNOWN_FAILURE: Cannot determine the failure type

Rules:
- Choose the most specific signature that matches the failure
- If the model misunderstood what operation to perform (e.g., thought "subtract" was just counting), use "operation_understanding_error"
- If the model saw the wrong thing (e.g., thought blue object was small when it's large), use "perception_error" or "attribute_recognition_error"
- If the model skipped a step in the reasoning, use "multi_step_execution_error"
- Output JSON only."""


def build_failure_evidence(
    question: str,
    ground_truth: str,
    final_answer: str,
    proposals: list,
    aggregator_output: dict,
) -> dict:
    """构建失败分析的证据"""
    proposal_summaries = []
    for p in proposals:
        role = p.get("role", "unknown")
        answer = p.get("answer", "")
        observation = str(p.get("observation", ""))[:300]
        steps = p.get("reasoning_steps", [])[:3]
        proposal_summaries.append({
            "role": role,
            "answer": answer,
            "observation": observation,
            "reasoning_steps": steps,
        })

    return {
        "question": question,
        "ground_truth": ground_truth,
        "final_answer": final_answer,
        "has_disagreement": aggregator_output.get("has_disagreement", False),
        "confidence": aggregator_output.get("confidence", 0.0),
        "proposals": proposal_summaries,
    }


def _llm_classify_failure(evidence: dict, llm_client: Any) -> dict | None:
    """使用 LLM 分类失败类型"""
    import json

    user_prompt = (
        "Failure evidence:\n" + json.dumps(evidence, ensure_ascii=False, indent=2)
    )

    try:
        response = llm_client.ask(
            user_prompt,
            system=FAILURE_CLASSIFIER_SYSTEM,
            max_tokens=512,
            temperature=0.1,
        )

        import re
        response_text = response if isinstance(response, str) else response.get("content", "")
        match = re.search(r'\{[\s\S]*\}', response_text)
        if not match:
            return None

        data = json.loads(match.group())
        signature = str(data.get("primary_failure_signature", "")).strip()
        confidence = float(data.get("confidence", 0.0))

        if signature not in FAILURE_SIGNATURES:
            return None

        return {
            "primary_failure_signature": signature,
            "confidence": confidence,
            "root_cause_hypothesis": data.get("root_cause_hypothesis", ""),
        }
    except Exception:
        return None


def infer_failure_signature(
    question: str,
    ground_truth: str,
    final_answer: str,
    proposals: list,
    aggregator_output: dict,
    llm_client: Any = None,
) -> str:
    """
    推断失败类型 - 对齐 MOA_Evo 的 LLM 分类 + 规则回退
    """
    evidence = build_failure_evidence(question, ground_truth, final_answer, proposals, aggregator_output)

    # 优先尝试 LLM 分类
    if llm_client is not None:
        result = _llm_classify_failure(evidence, llm_client)
        if result and result.get("confidence", 0.0) >= 0.65:
            return result["primary_failure_signature"]

    # 回退到规则匹配
    return _rule_based_fallback(evidence)


def _rule_based_fallback(evidence: dict) -> str:
    """基于规则的失败类型推断"""
    question = evidence.get("question", "").lower()
    proposals = evidence.get("proposals", [])

    # 检查是否是多步骤操作问题
    has_multi_step = any(
        keyword in question
        for keyword in ["subtract", "remove", "first", "then", "after", "before"]
    )

    if has_multi_step:
        # 检查是否有 Proposer 缺少推理链（方案 D 检查）
        missing_chain = sum(
            1 for p in proposals
            if not p.get("operation_sequence") and not p.get("reasoning_steps")
        )
        if missing_chain > 0:
            return "reasoning_chain_incomplete"

        # 检查是否漏做了某步
        for p in proposals:
            steps = p.get("operation_sequence", []) or p.get("reasoning_steps", [])
            if isinstance(steps, list) and len(steps) < 2:
                return "multi_step_execution_error"
            elif isinstance(steps, str):
                if "step 1" in steps and "step 2" not in steps and "step two" not in steps:
                    return "multi_step_execution_error"

        # 检查是否理解操作语义
        calc_answer = None
        for p in proposals:
            if p.get("role") == "calculation":
                calc_answer = p.get("answer")

        if calc_answer:
            try:
                # 如果计算答案就是总数，可能是没做减法
                if str(calc_answer).isdigit() and int(calc_answer) > int(evidence.get("ground_truth", "0")):
                    return "operation_understanding_error"
            except:
                pass

    # 检查感知是否有问题
    for p in proposals:
        if p.get("role") == "perception":
            obs = p.get("observation", "").lower()
            if any(word in obs for word in ["可能", "大概", "估计", "uncertain", "probably", "maybe"]):
                return "perception_error"

    # 检查是否有分歧
    if evidence.get("has_disagreement"):
        return "logic_error"

    return "UNKNOWN_FAILURE"


def normalize_failure_signature(label: str) -> str:
    """标准化失败签名"""
    normalized = str(label or "").strip()

    # 检查是否在允许列表中
    for sig in FAILURE_SIGNATURES:
        if sig.lower() == normalized.lower():
            return sig

    # 尝试模糊匹配
    normalized_lower = normalized.lower()
    if "perception" in normalized_lower:
        return "perception_error"
    if "attribute" in normalized_lower or "recognition" in normalized_lower:
        return "attribute_recognition_error"
    if "calculation" in normalized_lower or "calcu" in normalized_lower:
        return "calculation_error"
    if "logic" in normalized_lower:
        return "logic_error"
    if "multi" in normalized_lower and "step" in normalized_lower:
        return "multi_step_execution_error"
    if "operation" in normalized_lower or "understand" in normalized_lower:
        return "operation_understanding_error"
    if "parameter" in normalized_lower or "read" in normalized_lower:
        return "parameter_error"
    if "unit" in normalized_lower or "convert" in normalized_lower:
        return "unit_conversion_error"
    if "tool" in normalized_lower:
        return "tool_error"
    if "order" in normalized_lower or "sequence" in normalized_lower:
        return "execution_order_error"
    if "verify" in normalized_lower:
        return "verification_error"

    return "UNKNOWN_FAILURE"
