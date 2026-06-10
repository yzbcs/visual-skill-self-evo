"""
Visual MoA-Evo: Multi-Agent-of-Agents Evolution for Visual Reasoning

Adapted from MOA_Evo's exp_moa_evo_t2s/src/moa_evo_t2s.py.
Core mechanisms are copied verbatim; only domain-specific parts
(spreadsheet -> visual reasoning) are changed.

Three-stage pipeline:
  Stage 1: Trajectory Generation -- 3 Visual Proposers + Aggregator voting
  Stage 2: MoA Analyst -- 6 Analysts + Gatekeeper + Merge Agent -> typed Candidate
  Stage 3: Skill Consolidation -- domain grouping + typed candidate processing
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import time
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .proposers import EvidenceProposer, DecomposeProposer, ConservativeProposer
from .aggregator import VisualReasoningAggregator
from .verifier import FinalAnswerVerifier
from .skill_library import SkillLibrary
from .memory import MemoryStore, MemoryRetriever, ContextCompiler
from .memory.objects import (
    EpisodeCase,
    FailureGuard,
    FailureGuardCandidate,
    PlanTemplate,
    ProtoMemoryCandidate,
    ProceduralSkill,
    ProceduralSkillCandidate,
    RepairOperator,
    RepairOperatorCandidate,
)
from .memory.promotion import cluster_support_cases, should_promote
from .memory.decay import apply_decay
from .memory.schema import (
    FAILURE_SIGNATURES,
    infer_failure_signature,
    normalize_failure_signature,
    _infer_operation_family,
    _infer_visual_features,
)
from utils.qwen_client import QwenClient


# ---------------------------------------------------------------------------
# Data classes (copied from MOA_Evo, visual-adapted)
# ---------------------------------------------------------------------------

@dataclass
class Trajectory:
    """Single execution trajectory with domain annotation."""
    task_id: str
    domain: str
    task_input: str
    trajectory: List[Dict]  # [{"role": "user/assistant", "content": ...}]
    success: bool
    error: Optional[str] = None
    final_answer: Optional[str] = None
    step_types: List[str] = field(default_factory=list)
    task_family: str = ""
    operation_family: List[str] = field(default_factory=list)
    state_signature: Dict[str, Any] = field(default_factory=dict)
    used_memory_ids: List[str] = field(default_factory=list)
    used_memory_by_role: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class MemoryCandidateRecord:
    candidate_id: str
    candidate_type: str
    source_trajectory_id: str
    domain: str
    stage: str
    content: Dict[str, Any]
    confidence: float
    rationale: str
    support_case_ids: List[str] = field(default_factory=list)
    step_types: List[str] = field(default_factory=list)


@dataclass
class SkillGraphNode:
    """Skill graph node."""
    skill_id: str
    content: str
    domains: List[str]
    confidence: float
    usage_count: int = 0
    success_count: int = 0
    patch_ids: List[str] = field(default_factory=list)


@dataclass
class SkillGraphEdge:
    """Cross-domain edge in skill graph."""
    from_node: str
    to_node: str
    relation: str  # "cross_domain_pattern"
    domains: List[str]


# ---------------------------------------------------------------------------
# Visual MoA-Evo main class
# ---------------------------------------------------------------------------

class VisualMoAEvo:
    """
    Visual MoA-Evo: Three-stage closed-loop system for visual reasoning.

    Copies core mechanisms from MOA_Evo's MoAEvoT2S:
      - 6 Analyst system (3 Error + 3 Success, run sequentially)
      - Gatekeeper + Merge Agent with structured prompts
      - EpisodeCase recording, ProtoMemoryCandidate routing
      - _coerce_structured_candidate_payload with field normalization
      - _parse_llm_json_block for robust JSON parsing
      - _consolidate_patches + _intra_domain_merge for skill consolidation
    """

    # ── Proposer system prompts (visual-specific) ──
    PROPOSER_SYSTEMS = [
        "You are Proposer A. Focus on extracting the most relevant visual evidence from the image and propose a concise answer.",
        "You are Proposer B. Decompose the visual problem into steps, analyze each region, then propose a concise answer.",
        "You are Proposer C. Be conservative, check for ambiguity in the image, and propose a concise answer only if supported by clear evidence.",
    ]

    AGGREGATOR_SYSTEM = (
        "You are the final aggregator. You will see several candidate answers to the same visual question. "
        "Pick or synthesize the best final answer."
    )

    REPAIR_SYSTEM = (
        "You are a repair pass. You will be given a visual question, a draft final answer, targeted repair memories, "
        "and prior diagnoses. "
        "Revise the draft only if the memories clearly apply. Preserve correct parts, fix missing analysis, "
        "and obey the output contract exactly. "
        "When a repair template is present, follow its ordered structure instead of improvising. "
        "Do not ignore hard constraints from self-checks or diagnoses."
    )

    # ── Skill Merge System prompt (COPIED from MOA_Evo lines 553-589, adapted for visual) ──
    SKILL_MERGE_SYSTEM = """You are a Skill Architect. Synthesize multiple analyst outputs into one reusable skill.

Your job is not to restate the task. Your job is to extract the operational rule that would transfer to similar tasks.

CRITICAL:
- Prefer pattern-level or policy-level skills only.
- Do NOT output task-specific recipes such as "identify the red car in image X" or any advice tied to a specific image, object name, or benchmark task.
- Do NOT output vague advice such as "be careful", "look more closely", "analyze thoroughly", or "check carefully".
- action_rule must describe what the agent should concretely do.
- verification must describe a concrete check the agent can run mentally or operationally.

Output this EXACT JSON structure:
{
    "trigger": "When does this skill apply? (When X situation occurs...)",
    "failure_pattern": "What is the common failure mode?",
    "action_rule": "What should you do? (Concrete, operational rule)",
    "verification": "How to verify you did it right? (Concrete check)",
    "abstraction_level": "policy-level OR pattern-level OR task-level",
    "transfer_scope": ["generalized task types only"],
    "confidence": 0.0-1.0
}

GOOD EXAMPLES:
- trigger: "When counting objects in an image where objects may overlap"
- action_rule: "Identify distinct object boundaries first, separate overlapping regions by analyzing edge continuity, then count each complete object only once."
- verification: "Re-examine each region and verify no object was double-counted or missed."

BAD EXAMPLES:
- action_rule: "Identify the red car in the image"
- action_rule: "Look more carefully"
- transfer_scope: ["red car counting", "VStarBench task 42"]

REMEMBER:
- transfer_scope must contain generalized categories, not task names.
- If you cannot abstract beyond the specific task, output task-level and it will be filtered.
- Output ONLY the JSON, with no explanation."""

    # ── Error Analyst x MoA: 3 analysis perspectives (COPIED from MOA_Evo lines 592-596) ──
    ERROR_ANALYST_SYSTEMS = [
        "You are Error Analyst (A⁻_pattern). Focus on identifying failure patterns in the trajectory.",
        "You are Error Analyst (A⁻_rootcause). Focus on tracing the root cause of failures.",
        "You are Error Analyst (A⁻_prevention). Focus on suggesting how to prevent future failures.",
    ]

    # ── Success Analyst x MoA: 3 analysis perspectives (COPIED from MOA_Evo lines 599-603) ──
    SUCCESS_ANALYST_SYSTEMS = [
        "You are Success Analyst (A⁺_step). Focus on the key steps that led to success.",
        "You are Success Analyst (A⁺_principle). Focus on the underlying principles of success.",
        "You are Success Analyst (A⁺_pattern). Focus on identifying recurring success patterns.",
    ]

    # ── Analyst few-shot (COPIED from MOA_Evo lines 613-664, adapted for visual) ──
    ANALYST_FEWSHOT = """Few-shot examples:

Example 1
Task sketch: Visual question asking to count objects in an image. The model counted incorrectly due to overlapping objects.
Good analyst JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.15,
  "label_noise_risk": 0.1,
  "missed_step": "The model did not account for partial occlusion when counting objects.",
  "wrong_assumption": "All objects in the image are fully visible and non-overlapping.",
  "concrete_fix": "Account for occlusion by carefully scanning each region and using object boundaries to separate overlapping items before counting.",
  "verification_check": "Verify the count by re-examining each region and checking object boundaries.",
  "transfer_scope": ["object counting", "occlusion handling", "visual enumeration"],
  "confidence": 0.92,
  "skill_location": "Error Prevention"
}

Example 2
Task sketch: Visual question about spatial relationships (left/right, above/below). The model confused left and right.
Good analyst JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.1,
  "label_noise_risk": 0.05,
  "missed_step": "The model did not establish a consistent reference frame before judging spatial relationships.",
  "wrong_assumption": "Left and right can be determined without considering the viewer's perspective versus the image's orientation.",
  "concrete_fix": "First establish the reference frame (viewer perspective or image coordinates), then consistently apply it for all spatial judgments.",
  "verification_check": "Cross-check spatial claims by re-examining the relative positions from the established reference frame.",
  "transfer_scope": ["spatial reasoning", "relative positioning", "directional judgment"],
  "confidence": 0.90,
  "skill_location": "Best Practices"
}

Example 3
Task sketch: Visual question asking to read text in the image. The model misread characters due to low resolution.
Good analyst JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.2,
  "label_noise_risk": 0.1,
  "missed_step": "The model did not cross-verify the text reading against surrounding context or known word patterns.",
  "wrong_assumption": "A single pass reading of low-resolution text is sufficient for accuracy.",
  "concrete_fix": "Read text multiple times focusing on different character groups, then validate against context, known patterns, or adjacent characters.",
  "verification_check": "Re-read the text focusing on ambiguous characters and compare with the initial reading.",
  "transfer_scope": ["text recognition", "OCR verification", "low-resolution reading"],
  "confidence": 0.88,
  "skill_location": "Error Prevention"
}"""

    # ── Writer few-shot (COPIED from MOA_Evo lines 666-700, adapted for visual) ──
    WRITER_FEWSHOT = """Few-shot examples:

Example A
Analyst summary:
- missed_step: did not account for occlusion when counting objects
- wrong_assumption: all objects are fully visible and non-overlapping
- concrete_fix: scan each region carefully, use boundaries to separate overlapping items before counting
- verification_check: re-examine each region and check object boundaries
Good final skill JSON:
{
  "trigger": "When counting objects in an image where objects may overlap or partially occlude each other",
  "failure_pattern": "The model counts all visible object fragments as separate items without accounting for occlusion and overlapping boundaries.",
  "action_rule": "First identify distinct object boundaries, separate overlapping regions by analyzing edge continuity, then count each complete object only once.",
  "verification": "Re-examine each region and verify that no object was double-counted or missed due to partial occlusion.",
  "abstraction_level": "pattern-level",
  "transfer_scope": ["object counting", "occlusion handling", "visual enumeration"],
  "confidence": 0.92
}

Example B
Analyst summary:
- missed_step: no consistent reference frame for spatial judgments
- wrong_assumption: left/right can be determined without reference frame
- concrete_fix: establish reference frame first, then apply consistently
- verification_check: cross-check spatial claims from established reference frame
Good final skill JSON:
{
  "trigger": "When answering spatial relationship questions about objects in an image",
  "failure_pattern": "The model judges left/right or above/below without establishing a consistent reference frame, leading to reversed or inconsistent spatial claims.",
  "action_rule": "First establish the reference frame (viewer perspective or image coordinates), then consistently apply it for all spatial relationship judgments in the same question.",
  "verification": "Cross-check each spatial claim by re-examining relative positions from the established reference frame.",
  "abstraction_level": "pattern-level",
  "transfer_scope": ["spatial reasoning", "relative positioning", "directional judgment"],
  "confidence": 0.90
}

Example C
Analyst summary:
- missed_step: did not cross-verify OCR reading against surrounding context
- wrong_assumption: a single pass reading of low-resolution text is sufficient
- concrete_fix: read text multiple times focusing on different character groups, validate against context
- verification_check: re-read ambiguous characters and compare with initial reading
Good final skill JSON (weak_generalizable):
{
  "abstraction_tier": "weak_generalizable",
  "recommended_memory_type": "topic_specific_heuristic",
  "abstraction_survives_without_terms": false,
  "can_rewrite_with_abstract_operations": false,
  "cross_prompt_transfer_likely": false,
  "specificity_signals": ["depends on specific text content", "resolution-dependent"],
  "abstracted_rule": "Verify ambiguous character readings by cross-referencing with adjacent characters and contextual word patterns.",
  "reason": "The lesson is tied to low-resolution text reading and should not be promoted as a formal reusable skill.",
  "candidate_type": "failure_guard",
  "stage": "executor",
  "name": "Low-Resolution OCR Cross-Verification",
  "trigger_signature": {"task_family": "text_analysis", "operation_family": ["text_recognition", "ocr"]},
  "anti_pattern": "Reading low-resolution text in a single pass without cross-verifying ambiguous characters.",
  "constraint": "Always cross-verify ambiguous characters against adjacent characters and contextual word patterns.",
  "confidence": 0.70
}

Example D
Analyst summary:
- missed_step: specific animal breed identification failed due to unusual coloration
- wrong_assumption: breed can be determined from color alone without considering body shape
- concrete_fix: consider multiple attributes (body shape, ear shape, fur texture) not just color
- verification_check: compare against known breed characteristics beyond color
Good final skill JSON (episode_only):
{
  "abstraction_tier": "episode_only",
  "recommended_memory_type": "episode_only_lesson",
  "abstraction_survives_without_terms": false,
  "can_rewrite_with_abstract_operations": false,
  "cross_prompt_transfer_likely": false,
  "specificity_signals": ["specific animal breed", "unusual coloration of one individual"],
  "abstracted_rule": "",
  "reason": "Keep this as an episode-level lesson only; the failure depends on a specific animal with unusual coloration and does not generalize beyond this case.",
  "candidate_type": "failure_guard",
  "stage": "planner",
  "name": "Local One-Off Visual Lesson",
  "trigger_signature": {"task_family": "episode_only", "operation_family": ["local_case"]},
  "confidence": 0.50
}"""

    TASK_KEYWORD_STOPWORDS = {
        "that", "with", "from", "into", "this", "when", "then", "than",
        "what", "which", "where", "there", "about", "after", "before",
        "while", "their", "how", "does", "the", "image", "picture",
        "question", "answer", "shown", "given",
    }

    TASK_STEP_HINTS = {
        "SEARCH": {"search", "find", "locate", "identify", "detect", "scan"},
        "DERIVE": {"calculate", "compute", "count", "derive", "infer", "determine"},
        "CHECK": {"check", "verify", "validate", "confirm", "compare"},
        "PLAN": {"plan", "decompose", "break down", "steps", "analyze"},
        "WRITE": {"describe", "explain", "answer", "output", "respond"},
    }

    # ──────────────────────────────────────────────────────────────────────
    # Constructor
    # ──────────────────────────────────────────────────────────────────────

    def __init__(self, model: str = "qwen3-vl-flash", benchmark: str = None):
        self.model = model
        self.benchmark = benchmark
        self.verbose = True

        # Stage 1: Visual Proposers + Aggregator
        self.proposers = {
            "evidence": EvidenceProposer(model=model),
            "decompose": DecomposeProposer(model=model),
            "conservative": ConservativeProposer(model=model),
        }
        self.aggregator = VisualReasoningAggregator(model=model)
        self.verifier = FinalAnswerVerifier()

        # Memory system
        self.library = SkillLibrary()
        self.store = self.library.memory_store
        self.retriever = self.library.memory_retriever
        self.compiler = ContextCompiler(self.retriever)

        # Analyst / Gatekeeper / Merge / Repair clients
        self.analyst_client = QwenClient(model=model)
        self.gatekeeper_client = QwenClient(model=model)
        self.merge_client = QwenClient(model=model)
        self.repair_client = QwenClient(model=model)
        self.failure_classifier = QwenClient(model=model)

        # Skill graph (COPIED from MOA_Evo)
        self.skill_graph_nodes: Dict[str, SkillGraphNode] = {}
        self.skill_graph_edges: List[SkillGraphEdge] = []
        self.node_counter = 0

        # Config
        self.config = {
            "max_patches_per_trajectory": 3,
            "min_confidence": 0.5,
            "proposer_max_tokens": 768,
            "aggregator_max_tokens": 1024,
            "repair_max_tokens": 1024,
        }

        # Tool system (lazy-load)
        self._tool_registry = None
        self._tool_registry_lock = threading.Lock()

    @property
    def tool_registry(self):
        if self._tool_registry is None:
            with self._tool_registry_lock:
                if self._tool_registry is None:
                    from tools import setup_tools
                    self._tool_registry = setup_tools()
        return self._tool_registry

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def run(
        self,
        question: str,
        image_path: Optional[str] = None,
        ground_truth: Optional[str] = None,
        task_family: str = "general",
        task_id: Optional[str] = None,
        use_skills: bool = True,
        verbose: bool = True,
        skip_consolidation: bool = False,
    ) -> Dict[str, Any]:
        """
        Run the complete MoA + Evo three-stage pipeline.

        Overall flow:
        1. Stage 1 -- Retrieve skills -> 3 Proposers parallel -> Aggregator vote -> Verify
        2. Stage 1.5 -- If wrong and repair skills available, try Repair (NO ground_truth leaking)
        3. Stage 2 -- 6 Analysts (3 Error or 3 Success), Gatekeeper, Merge Agent -> typed Candidate
        4. Stage 3 -- Consolidation (domain grouping + typed candidate processing + decay)

        Args:
            skip_consolidation: If True, skip Stage 3 (consolidation). The caller should
                collect all patches and call consolidate_batch() once after all tasks.
        """
        self.verbose = verbose
        task_id = task_id or f"task_{hash(question) % 1000000}"

        if verbose:
            print(f"\n{'='*60}")
            print(f"[Stage 1] Trajectory Generation | task={task_id}")
            print(f"{'='*60}")

        # ===== Stage 1: Skill retrieval + 3 Proposers + Aggregator =====

        # Build query context for skill retrieval
        query_ctx = self._build_query_ctx(question, task_family, task_id)
        operation_family = query_ctx.get("operation_family", ["general_visual"])
        visual_features = query_ctx.get("visual_features", {})

        # Retrieve skills
        skills_context = ""
        proposer_skills: Dict[str, List] = {}
        if use_skills:
            proposer_skills = self.retriever.retrieve_for_proposers(query_ctx, top_k_per=2)
            if any(proposer_skills.values()):
                fragments = []
                for role_key, skills in proposer_skills.items():
                    compiled = self.compiler.compile_for_planner(skills)
                    if compiled:
                        fragments.append(compiled)
                skills_context = "\n".join(fragments)
                if verbose:
                    total = sum(len(s) for s in proposer_skills.values())
                    print(f"[Skill Retrieval] Matched {total} skills")

        # Run 3 Proposers (sequentially, as in MOA_Evo's approach)
        used_skill_ids: List[str] = []
        used_memory_by_role: Dict[str, List[str]] = {}

        proposals = []
        for role, proposer in self.proposers.items():
            tool_guidance = None
            if use_skills:
                for skills in proposer_skills.values():
                    for skill in skills:
                        tg = getattr(skill, 'tool_guidance', None)
                        if tg:
                            tool_guidance = tg
                            break
                    if tool_guidance:
                        break
            result = proposer.run(
                question, image_path, skills_context,
                tool_guidance=tool_guidance,
                tool_registry=self.tool_registry if use_skills else None,
            )
            result["role"] = role
            proposals.append(result)
            if verbose:
                ans = str(result.get('answer', ''))[:80]
                print(f"[{role.upper()}] answer: {ans}...")

            # Record used skills
            for skills in proposer_skills.values():
                for s in skills:
                    memory_ref = getattr(s, "memory_id", "") or getattr(s, "skill_id", "")
                    if memory_ref:
                        used_skill_ids.append(memory_ref)
                        used_memory_by_role.setdefault(role, []).append(memory_ref)

        # Aggregator
        aggregated = self.aggregator.aggregate(proposals, question, image_path)
        final_answer = aggregated.get("consensus_answer", "")
        if verbose:
            print(f"[AGGREGATOR] Consensus: {final_answer}")
            print(f"[AGGREGATOR] Confidence: {aggregated.get('confidence', 0):.2f}")

        # Verify
        is_correct = False
        if ground_truth:
            is_correct = self.verifier.verify(final_answer, ground_truth)

        # ===== Stage 1.5: Repair (COPIED from MOA_Evo _repair_answer_with_skills) =====

        used_repair = False
        repaired_answer = None
        repaired_from_failure = False

        if not is_correct and use_skills:
            if verbose:
                print(f"\n[REPAIR] Triggering repair...")
            failure_sig = self._infer_failure(
                proposals, aggregated, question, ground_truth, final_answer
            )

            # Retrieve repair skills (NO ground_truth leaking into repair prompt)
            repair_bundle = self.retriever.retrieve_repair_bundle(
                query_ctx, failure_sig, top_k=3,
            )
            repair_skills = (
                ([repair_bundle.get("primary_operator")] if repair_bundle.get("primary_operator") is not None else [])
                + repair_bundle.get("supporting_operators", [])
                + repair_bundle.get("repair_guards", [])
            )
            episode_cases = repair_bundle.get("episode_cases", [])

            if repair_skills or episode_cases:
                if verbose:
                    print(f"[REPAIR] Using {len(repair_skills)} skills, {len(episode_cases)} episodes")
                for s in repair_skills:
                    memory_ref = getattr(s, "memory_id", "") or getattr(s, "skill_id", "")
                    if memory_ref:
                        used_skill_ids.append(memory_ref)
                        used_memory_by_role.setdefault("repair", []).append(memory_ref)

                repaired = self._repair_answer_with_skills(
                    question=question,
                    image_path=image_path,
                    draft_answer=final_answer,
                    skills=repair_skills,
                    diagnoses=episode_cases,
                )
                if repaired != final_answer:
                    repaired_answer = repaired
                    repaired_from_failure = True
                    if ground_truth:
                        is_correct = self.verifier.verify(repaired_answer, ground_truth)
                        used_repair = is_correct
                    else:
                        used_repair = True

        outcome = "success" if is_correct else "failure"

        # Build trajectory object (like MOA_Evo)
        trajectory = Trajectory(
            task_id=task_id,
            domain="visual_reasoning",
            task_input=question,
            trajectory=[{"role": "assistant", "content": repaired_answer if used_repair else final_answer}],
            success=is_correct,
            error=None if is_correct else "Wrong answer",
            final_answer=repaired_answer if used_repair else final_answer,
            step_types=self._infer_step_types(str(proposals)),
            task_family=task_family,
            operation_family=operation_family if isinstance(operation_family, list) else [operation_family],
            state_signature=visual_features,
            used_memory_ids=list(dict.fromkeys(used_skill_ids)),
            used_memory_by_role=used_memory_by_role,
        )
        # Attach repair flag for downstream Gatekeeper logic
        trajectory.repaired_from_failure = repaired_from_failure  # type: ignore[attr-defined]

        # Promote used skills based on outcome
        if is_correct:
            for skill_id in trajectory.used_memory_ids:
                self.library.promote(skill_id, success=True)

        # ===== Stage 2: 6 Analysts + Gatekeeper + Merge Agent =====

        if verbose:
            print(f"\n[Stage 2] Analyst + Gatekeeper + Merge Agent")

        analyst_type = "success" if is_correct else "error"
        patches = self._extract_patches_from_trajectory_moa(
            trajectory, analyst_type, question, image_path,
            ground_truth=ground_truth, proposals=proposals,
            aggregated=aggregated, verbose=verbose,
        )

        # ===== Stage 3: Skill Consolidation =====

        if not skip_consolidation:
            if verbose:
                print(f"\n[Stage 3] Skill Consolidation")
            if patches:
                self._consolidate_patches(patches, verbose=verbose)
            # Periodic decay
            apply_decay(self.store)
            self.library.decay_all()

        # ===== Return result =====

        initial_correct = self.verifier.verify(final_answer, ground_truth) if ground_truth else False
        result = {
            "answer": repaired_answer if used_repair else final_answer,
            "outcome": outcome,
            "trace_id": task_id,
            "used_repair": used_repair,
            "repaired_answer": repaired_answer if used_repair else None,
            "is_correct": is_correct,
            "initial_correct": initial_correct,
            "initial_answer": final_answer,
            "trajectory": trajectory,
            "patches": patches,
        }

        if verbose:
            print(f"\n{'='*60}")
            print(f"Final answer: {result['answer']}")
            if ground_truth:
                print(f"Ground truth: {ground_truth}")
                print(f"Result: {'CORRECT' if is_correct else 'WRONG'}")
            if used_repair:
                print(f"Repair: yes (original: {final_answer})")
            print(f"Patches generated: {len(patches)}")
            print(f"{'='*60}\n")

        return result

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Query context builder
    # ──────────────────────────────────────────────────────────────────────

    def _build_query_ctx(self, question: str, task_family: str, task_id: str) -> Dict[str, Any]:
        """Build a query context dict for the memory retriever."""
        return {
            "task_id": task_id,
            "task_family": task_family,
            "operation_family": _infer_operation_family(question),
            "visual_features": _infer_visual_features(question),
            "stage": "planner",
        }

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Failure inference
    # ──────────────────────────────────────────────────────────────────────

    def _infer_failure(
        self, proposals, aggregator_output, question, ground_truth, final_answer
    ) -> str:
        """Infer failure signature from the trajectory."""
        return infer_failure_signature(
            proposals=proposals,
            aggregator_output=aggregator_output,
            question=question,
            ground_truth=ground_truth,
            final_answer=final_answer,
            llm_client=self.failure_classifier,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Step type inference (COPIED from MOA_Evo)
    # ──────────────────────────────────────────────────────────────────────

    def _infer_step_types(self, content: str) -> List[str]:
        """Infer step types from content text."""
        content_lower = content.lower()
        step_types = []
        if any(kw in content_lower for kw in ["search", "find", "lookup", "retrieve", "detect", "locate"]):
            step_types.append("SEARCH")
        if any(kw in content_lower for kw in ["calculate", "compute", "count", "derive", "infer", "determine"]):
            step_types.append("DERIVE")
        if any(kw in content_lower for kw in ["check", "verify", "validate", "confirm", "compare"]):
            step_types.append("CHECK")
        if any(kw in content_lower for kw in ["plan", "decompose", "break down", "analyze"]):
            step_types.append("PLAN")
        if any(kw in content_lower for kw in ["describe", "explain", "answer", "output", "respond"]):
            step_types.append("WRITE")
        return step_types if step_types else ["GENERAL"]

    def _extract_task_keywords(self, task_input: str) -> List[str]:
        """Extract task keywords (COPIED from MOA_Evo)."""
        keywords = set()
        words = re.findall(r"\b[a-zA-Z][\w-]{3,}\b", task_input.lower())
        for word in words:
            if word in self.TASK_KEYWORD_STOPWORDS:
                continue
            if word.isdigit():
                continue
            keywords.add(word)
            if len(keywords) >= 8:
                break
        return sorted(keywords)

    def _infer_task_step_types(self, task_input: str) -> List[str]:
        """Infer step types from task input (COPIED from MOA_Evo)."""
        task_lower = task_input.lower()
        matched = []
        for step_type, hints in self.TASK_STEP_HINTS.items():
            if any(hint in task_lower for hint in hints):
                matched.append(step_type)
        return matched or ["GENERAL"]

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Repair with skills (COPIED from MOA_Evo lines 1133-1165)
    # ──────────────────────────────────────────────────────────────────────

    def _repair_answer_with_skills(
        self,
        question: str,
        image_path: Optional[str],
        draft_answer: str,
        skills: List[object],
        diagnoses: Optional[List[EpisodeCase]] = None,
    ) -> str:
        """
        Repair the draft answer using retrieved repair skills + diagnoses.

        COPIED from MOA_Evo's _repair_answer_with_skills.
        Key principle: NO ground_truth leaking into the repair prompt.
        Only uses skill_fragment and diagnosis_fragment from the repair bundle.
        """
        skill_fragment = self._build_skill_fragment_for_repair(skills)
        diagnosis_fragment = self._build_diagnosis_fragment_for_repair(diagnoses or [])

        prompt = (
            skill_fragment
            + "\n\n"
            + diagnosis_fragment
            + ("\n\n" if diagnosis_fragment else "")
            + "# Repair Instructions\n"
            + "1. Respect repair templates as ordered structural constraints.\n"
            + "2. Respect self-checks as hard requirements.\n"
            + "3. Use diagnoses to avoid repeating known wrong assumptions.\n"
            + "4. Make the smallest change that satisfies the failure signal.\n\n"
            + "# Visual Question\n"
            + question
            + "\n\n# Current Draft Answer\n"
            + draft_answer
        )

        messages = [{"role": "system", "content": self.REPAIR_SYSTEM}]

        # Build user message with optional image
        if image_path:
            import base64
            from PIL import Image
            from io import BytesIO
            img = Image.open(image_path)
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            img_b64 = base64.b64encode(buf.getvalue()).decode()
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": prompt},
                ],
            })
        else:
            messages.append({"role": "user", "content": prompt})

        try:
            response = self.repair_client.chat(
                messages, temperature=0.2, max_tokens=self.config["repair_max_tokens"],
            )
            content = response.get("content", "").strip()
            if content:
                return content
        except Exception as e:
            if self.verbose:
                print(f"[REPAIR] Failed: {e}")
        return draft_answer

    def _build_skill_fragment_for_repair(self, skills: List[object]) -> str:
        """Build repair skill fragment for the repair prompt (adapted from MOA_Evo)."""
        if not skills:
            return ""
        fragments = []
        for skill in skills:
            name = getattr(skill, "name", "")
            if isinstance(skill, RepairOperator):
                steps = skill.repair_actions[:4]
                if steps:
                    fragments.append(f"Repair template [{name}]:\n" + "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps)))
                if skill.patch_rules:
                    fragments.append(f"Patch rules: {'; '.join(skill.patch_rules[:3])}")
                if skill.must_preserve:
                    fragments.append(f"Must preserve: {'; '.join(skill.must_preserve[:3])}")
                if skill.forbidden_patterns:
                    fragments.append(f"Forbidden: {'; '.join(skill.forbidden_patterns[:3])}")
            elif isinstance(skill, FailureGuard):
                if skill.anti_pattern:
                    fragments.append(f"Avoid pattern: {skill.anti_pattern}")
                if skill.constraint:
                    fragments.append(f"Constraint: {skill.constraint}")
            else:
                steps = getattr(skill, "procedure_steps", [])
                if steps:
                    fragments.append(f"Skill [{name}]:\n" + "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps[:4])))
        return "\n\n".join(fragments)

    def _build_diagnosis_fragment_for_repair(self, diagnoses: List[EpisodeCase]) -> str:
        """
        Build diagnosis fragment for the repair prompt (COPIED from MOA_Evo lines 1107-1124).
        """
        if not diagnoses:
            return ""

        lines = [
            "# Prior Failure Diagnoses",
            "Use these as cautionary constraints, not as direct solution templates.",
            "Avoid repeating the same wrong assumption unless the current evidence disproves it.",
            "",
        ]
        for idx, record in enumerate(diagnoses, start=1):
            lines.append(f"[Diagnosis {idx}] task={record.task_id}")
            if record.failure_signature:
                lines.append(f"- Failure signal: {record.failure_signature}")
            if record.postmortem:
                lines.append(f"- Notes: {record.postmortem}")
            lines.append("")
        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Analyst system (COPIED from MOA_Evo lines 1219-1273)
    # ──────────────────────────────────────────────────────────────────────

    def _extract_patches_from_trajectory_moa(
        self,
        trajectory: Trajectory,
        analyst_type: str,
        question: str,
        image_path: Optional[str],
        ground_truth: Optional[str] = None,
        proposals: Optional[List[Dict]] = None,
        aggregated: Optional[Dict] = None,
        verbose: bool = True,
    ) -> List[MemoryCandidateRecord]:
        """
        MoA-driven typed candidate extraction -- 6 analysts run sequentially,
        outputs collected, then passed to Gatekeeper + Merge Agent.

        COPIED from MOA_Evo's _extract_patches_from_trajectory_moa (lines 1237-1273).
        """
        patches: List[MemoryCandidateRecord] = []

        # Select analysts based on outcome
        analyst_systems = (
            self.ERROR_ANALYST_SYSTEMS if analyst_type == "error"
            else self.SUCCESS_ANALYST_SYSTEMS
        )
        if verbose:
            print(
                f"  [Patch] {trajectory.task_id} analyst_type={analyst_type} "
                f"analysts={len(analyst_systems)} success={trajectory.success}"
            )

        # Run analysts SEQUENTIALLY (as in MOA_Evo), collect outputs
        raw_analyses: List[str] = []
        for idx, system_prompt in enumerate(analyst_systems, start=1):
            prompt = self._build_analyst_prompt(
                system_prompt, trajectory, analyst_type,
                question, image_path, ground_truth, proposals, aggregated,
            )
            try:
                if verbose:
                    print(f"    [Patch:{trajectory.task_id}] analyst_{idx} start")
                response = self.analyst_client.chat(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3, max_tokens=4096,
                )
                content = response.get("content", "")
                raw_analyses.append(content)
                if verbose:
                    print(f"    [Patch:{trajectory.task_id}] analyst_{idx} done chars={len(content)}")
            except Exception as e:
                if verbose:
                    print(f"    [Patch:{trajectory.task_id}] analyst_{idx} error: {e}")

        # Merge analyses into typed candidate via Gatekeeper + Merge Agent
        if raw_analyses:
            if verbose:
                print(f"    [Patch:{trajectory.task_id}] merge start analyses={len(raw_analyses)}")
            merged = self._merge_analyses_to_skill(
                raw_analyses, trajectory, analyst_type, verbose=verbose,
            )
            patches.extend(merged)
            if verbose:
                print(f"    [Patch:{trajectory.task_id}] merge done patches={len(merged)}")
        else:
            if verbose:
                print(f"    [Patch:{trajectory.task_id}] no analyses collected")

        return patches[:self.config["max_patches_per_trajectory"]]

    def _build_analyst_prompt(
        self,
        system_prompt: str,
        trajectory: Trajectory,
        analyst_type: str,
        question: str,
        image_path: Optional[str],
        ground_truth: Optional[str] = None,
        proposals: Optional[List[Dict]] = None,
        aggregated: Optional[Dict] = None,
    ) -> str:
        """
        Build Analyst prompt (COPIED from MOA_Evo _build_analyst_prompt, lines 2141-2194).

        Each analyst gets the trajectory context and is asked to output structured JSON.
        """
        proposals_text = ""
        if proposals:
            proposals_text = "\n".join([
                f"[{p.get('role', '?')}] answer={p.get('answer', '')[:100]}"
                for p in proposals
            ])

        prompt = f"Task:\n{question}\n\n"
        prompt += f"Domain: {trajectory.domain}\n"
        prompt += f"Result: {'SUCCESS' if trajectory.success else 'FAILED'}\n\n"

        if trajectory.error:
            prompt += f"Error: {trajectory.error}\n\n"

        if proposals_text:
            prompt += f"Proposer outputs:\n{proposals_text}\n\n"

        if ground_truth and analyst_type == "error":
            prompt += f"Correct answer: {ground_truth}\n"
            prompt += f"Model answer: {trajectory.final_answer}\n\n"

        prompt += self.ANALYST_FEWSHOT + "\n\n"

        prompt += """Required JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.0,
  "label_noise_risk": 0.0,
  "missed_step": "...",
  "wrong_assumption": "...",
  "concrete_fix": "...",
  "verification_check": "...",
  "transfer_scope": ["..."],
  "confidence": 0.85,
  "skill_location": "Error Prevention|Tool Usage|Step-by-Step Guide|Best Practices"
}

Rules:
- Output JSON only. No prose. No markdown.
- First decide whether this is reusable at all.
- missed_step should name the concrete step that was missing or decisive.
- wrong_assumption should name the false belief or misleading move.
- concrete_fix must start with an imperative verb and describe a concrete action.
- verification_check must name a concrete check.
- Use generalized transfer_scope categories, not task names.
- Set is_reusable=false if this is mostly task-specific or label-noise.
- Keep fields short and specific.
- Do not output generic advice like be careful, look more closely, or analyze thoroughly."""

        return prompt

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Gatekeeper + Merge Agent (COPIED from MOA_Evo lines 1314-1651)
    # ──────────────────────────────────────────────────────────────────────

    def _merge_analyses_to_skill(
        self,
        analyses: List[str],
        trajectory: Trajectory,
        analyst_type: str,
        verbose: bool = True,
    ) -> List[MemoryCandidateRecord]:
        """
        Gatekeeper + Merge Agent: validate analyst outputs, then produce a typed candidate.

        MOST CRITICAL FUNCTION -- COPIED from MOA_Evo's _merge_analyses_to_skill (lines 1314-1651).
        Adapted: trajectory.domain -> task_family for visual reasoning.
        """
        patches: List[MemoryCandidateRecord] = []

        analyses_text = "\n\n".join([
            f"=== Analysis {i+1} ===\n{a}" for i, a in enumerate(analyses)
        ])
        diagnosis_context = ""

        # ── Gatekeeper prompt (COPIED from MOA_Evo lines 1328-1354) ──
        gate_prompt = f"""You are a skill gatekeeper. Decide whether the analyst outputs justify writing any reusable lesson artifact.

Task domain: {trajectory.domain}
Task result: {'SUCCESS' if trajectory.success else 'FAILED'}
Task summary: {trajectory.task_input[:220]}
Recovered after repair: {bool(getattr(trajectory, 'repaired_from_failure', False))}

Analyst outputs:
{analyses_text}
{diagnosis_context}

Return JSON only:
{{
  "decision": "accept|reject",
  "reason": "short reason",
  "is_label_noise": true,
  "task_specific_risk": 0.0,
  "generic_risk": 0.0,
  "reusability": 0.0,
  "should_enter_main_library": true
}}

Rules:
- Reject only if the lesson is generic, incoherent, or likely caused by noisy success/failure labels.
- If the task is still failed, do NOT approve a reusable repair skill. Failed attempts may support episode cases and promotion candidates, but they do not provide enough evidence for the correct fix.
- Accept if there is a concrete missed step, wrong assumption, operational fix, or useful weak abstraction worth storing as a proto-skill.
- Output JSON only."""

        # ── Writer / Merge Agent prompt (COPIED from MOA_Evo lines 1357-1505) ──
        candidate_type = "repair_operator" if bool(getattr(trajectory, "repaired_from_failure", False)) else (
            "procedural_skill" if analyst_type == "success" else "failure_guard"
        )

        writer_prompt = f"""You are an abstraction-first memory writer. Do not jump straight to a formal skill unless the lesson truly survives abstraction.

{self.WRITER_FEWSHOT}

Task domain: {trajectory.domain}
Task result: {'SUCCESS' if trajectory.success else 'FAILED'}
Task summary: {trajectory.task_input[:220]}
Recovered after repair: {bool(getattr(trajectory, 'repaired_from_failure', False))}
Required candidate_type: {candidate_type}

Analyst outputs:
{analyses_text}
{diagnosis_context}

Return compact JSON only:
{{
  "abstraction_tier": "formal_reusable|weak_generalizable|episode_only",
  "recommended_memory_type": "procedural_skill|failure_guard|repair_operator|topic_specific_heuristic|episode_only_lesson",
  "abstraction_survives_without_terms": true,
  "can_rewrite_with_abstract_operations": true,
  "cross_prompt_transfer_likely": true,
  "specificity_signals": ["..."],
  "abstracted_rule": "...",
  "reason": "...",
  "candidate_type": "procedural_skill|failure_guard|repair_operator",
  "stage": "planner|executor|repair",
  "name": "...",
  "trigger_signature": {{"task_family": "...", "operation_family": ["..."]}},
  "execution_mode": "guideline|template",
  "applicability_checks": ["..."],
  "anti_pattern": "...",
  "constraint": "...",
  "procedure_steps": ["..."],
  "required_lookup_order": ["..."],
  "required_variables": ["..."],
  "invariants": ["..."],
  "forbidden_patterns": ["..."],
  "postchecks": ["..."],
  "failure_signature": "...",
  "applicable_scope": "...",
  "trigger_conditions": ["..."],
  "repair_actions": ["..."],
  "patch_rules": ["..."],
  "must_preserve": ["..."],
  "verification_steps": ["..."],
  "confidence": 0.0
}}

Rules:
- First decide the abstraction tier.
- Use formal_reusable only if the rule still makes sense after removing topic-specific named entities, visual features, or one-off facts.
- Use weak_generalizable when there is some transferable structure but it is still too tied to a topic to be a formal skill. In that case still provide abstracted_rule, recommended_memory_type, and trigger_signature.
- Use episode_only when the lesson is mainly a local case lesson.
- topic_specific_heuristic and episode_only_lesson should not be rewritten as formal skills.
- For success trajectories without repair, strongly prefer procedural_skill when formal_reusable is justified.
- For success trajectories, use failure_guard only when the reusable lesson is explicitly avoidant and more natural as a negative constraint than as a positive procedure.
- For failed trajectories, prefer failure_guard when formal_reusable is justified. Do not emit procedural_skill for a failed trajectory unless the abstracted procedure clearly transfers across multiple problem phrasings and is not just a local fix.
- For repaired successes, strongly prefer repair_operator when formal_reusable is justified.
- If the trajectory succeeded and the reusable lesson is a sequence of positive steps, do not collapse it into failure_guard.
- Keep trigger_signature compact and generalized.
- For visual reasoning procedural_skill, fill applicability_checks and postchecks with concrete structural constraints.
- For visual reasoning repair_operator, failure_signature must be one of: {", ".join(FAILURE_SIGNATURES)}.
- Do not mention benchmark ids, exact image filenames, or exact task names.
- Output JSON only."""

        try:
            # ── Gatekeeper call ──
            if verbose:
                print(f"      [Gate:{trajectory.task_id}] gatekeeper start")

            gate_response = self.gatekeeper_client.chat(
                [
                    {"role": "system", "content": self.SKILL_MERGE_SYSTEM},
                    {"role": "user", "content": gate_prompt},
                ],
                temperature=0.2, max_tokens=2048,
            )
            gate_content = gate_response.get("content", "")
            if verbose:
                print(f"      [Gate:{trajectory.task_id}] gatekeeper done chars={len(gate_content)}")

            gate_match = re.search(r'\{[\s\S]*\}', gate_content)
            if not gate_match:
                if verbose:
                    print(f"      [Gate:{trajectory.task_id}] no JSON decision")
                return patches

            gate_data = self._parse_llm_json_block(gate_match.group())
            decision = str(gate_data.get("decision", "reject")).strip().lower()
            if verbose:
                print(
                    f"      [Gate:{trajectory.task_id}] decision={decision} "
                    f"reusability={gate_data.get('reusability', 0.0)} "
                    f"label_noise={gate_data.get('is_label_noise', False)}"
                )

            # ALWAYS record episode case for error trajectories (COPIED from MOA_Evo lines 1524-1526)
            if analyst_type == "error":
                episode = self._build_episode_case(trajectory, analyses, gate_data)
                self.store.save_object(episode)

            if decision != "accept":
                return patches

            # ── Merge Agent / Writer call ──
            if verbose:
                print(f"      [Writer:{trajectory.task_id}] skill_writer start")

            merge_response = self.merge_client.chat(
                [
                    {"role": "system", "content": self.SKILL_MERGE_SYSTEM},
                    {"role": "user", "content": writer_prompt},
                ],
                temperature=0.2, max_tokens=2048,
            )
            merge_content = merge_response.get("content", "")
            if verbose:
                print(f"      [Writer:{trajectory.task_id}] skill_writer done chars={len(merge_content)}")

            # Parse JSON
            json_match = re.search(r'\{[\s\S]*\}', merge_content)
            if not json_match:
                if verbose:
                    print(f"      [Writer:{trajectory.task_id}] no JSON in response")
                return patches

            data = self._parse_llm_json_block(json_match.group())
            abstraction_tier = str(data.get("abstraction_tier", "formal_reusable")).strip().lower()
            recommended_memory_type = str(data.get("recommended_memory_type", candidate_type)).strip()
            candidate_type_name = str(data.get("candidate_type", candidate_type)).strip() or candidate_type
            trigger_signature = dict(data.get("trigger_signature", {}) or {})

            # Backfill task_family from trajectory (COPIED from MOA_Evo lines 1542-1556)
            if trajectory.task_family:
                raw_family = str(trigger_signature.get("task_family", "")).strip().lower()
                if not raw_family or raw_family in {
                    "general",
                    "reasoning_qa",
                    "quantitative_reasoning",
                    "specialized_math",
                    "episode_only",
                }:
                    trigger_signature["task_family"] = trajectory.task_family
            if trajectory.operation_family and not trigger_signature.get("operation_family"):
                trigger_signature["operation_family"] = list(trajectory.operation_family)
            if trajectory.state_signature and not trigger_signature.get("sheet_signature"):
                trigger_signature["sheet_signature"] = dict(trajectory.state_signature)

            data["trigger_signature"] = trigger_signature
            data["recommended_memory_type"] = recommended_memory_type
            data["abstraction_tier"] = abstraction_tier

            # Coerce structured payload (COPIED from MOA_Evo)
            data = self._coerce_structured_candidate_payload(
                trajectory,
                data,
                candidate_type=candidate_type_name,
                analyst_type=analyst_type,
            )

            # episode_only tier: skip (COPIED from MOA_Evo lines 1567-1568)
            if abstraction_tier == "episode_only" or recommended_memory_type == "episode_only_lesson":
                return patches

            # weak_generalizable tier: save as ProtoMemoryCandidate (COPIED from MOA_Evo lines 1570-1588)
            if abstraction_tier == "weak_generalizable" or recommended_memory_type == "topic_specific_heuristic":
                proto = ProtoMemoryCandidate(
                    candidate_id=f"{trajectory.task_id}_{analyst_type}_proto",
                    candidate_type=str(data.get("candidate_type", candidate_type)).strip(),
                    stage=str(data.get("stage", "repair" if analyst_type == "error" else "planner")).strip(),
                    recommended_memory_type=recommended_memory_type,
                    abstraction_tier=abstraction_tier,
                    abstracted_rule=str(data.get("abstracted_rule", "")).strip(),
                    rationale=str(data.get("reason", "")).strip(),
                    trigger_signature=trigger_signature,
                    support_case_ids=[trajectory.task_id],
                    confidence=float(data.get("confidence", 0.7)),
                )
                self.store.save_object(proto)
                if verbose:
                    print(
                        f"      [Writer:{trajectory.task_id}] routed proto-memory "
                        f"type={proto.candidate_type} tier={proto.abstraction_tier} recommended={proto.recommended_memory_type}"
                    )
                return patches

            # formal_reusable tier: create MemoryCandidateRecord with content validation
            # (COPIED from MOA_Evo lines 1590-1641)
            patch = MemoryCandidateRecord(
                candidate_id=f"{trajectory.task_id}_{analyst_type}_merged",
                candidate_type=candidate_type_name,
                source_trajectory_id=trajectory.task_id,
                domain=trajectory.domain,
                stage=str(data.get("stage", "repair" if analyst_type == "error" else "planner")).strip(),
                content=data,
                confidence=float(data.get("confidence", 0.7)),
                rationale=str(data.get("constraint") or " ".join(data.get("procedure_steps", [])) or " ".join(data.get("repair_actions", []))).strip(),
                support_case_ids=[trajectory.task_id],
                step_types=trajectory.step_types,
            )

            # Content validation (COPIED from MOA_Evo lines 1602-1620)
            candidate_has_content = True
            if patch.candidate_type == "procedural_skill":
                candidate_has_content = any(str(step).strip() for step in data.get("procedure_steps", []) or [])
            elif patch.candidate_type == "failure_guard":
                candidate_has_content = bool(
                    str(data.get("anti_pattern", "")).strip() or str(data.get("constraint", "")).strip()
                )
            elif patch.candidate_type == "repair_operator":
                candidate_has_content = any(
                    str(step).strip() for step in data.get("repair_actions", []) or []
                ) or any(
                    str(step).strip() for step in data.get("verification_steps", []) or []
                )

            if candidate_has_content:
                candidate_has_content = self._structured_candidate_is_strong_enough(
                    trajectory=trajectory,
                    candidate_type=patch.candidate_type,
                    payload=data,
                )

            # Downgrade empty formal candidates to proto (COPIED from MOA_Evo lines 1622-1639)
            if not candidate_has_content:
                proto = ProtoMemoryCandidate(
                    candidate_id=f"{trajectory.task_id}_{analyst_type}_proto",
                    candidate_type=patch.candidate_type,
                    stage=patch.stage,
                    recommended_memory_type=str(data.get("recommended_memory_type", patch.candidate_type)).strip(),
                    abstraction_tier="weak_generalizable",
                    abstracted_rule=str(data.get("abstracted_rule", "")).strip(),
                    rationale=str(data.get("reason", "")).strip() or "Downgraded because formal candidate fields were empty.",
                    trigger_signature=trigger_signature,
                    support_case_ids=[trajectory.task_id],
                    confidence=patch.confidence,
                )
                self.store.save_object(proto)
                if verbose:
                    print(
                        f"      [Writer:{trajectory.task_id}] downgraded empty formal candidate "
                        f"to proto type={proto.candidate_type}"
                    )
                return patches

            patches.append(patch)
            if verbose:
                print(
                    f"      [Writer:{trajectory.task_id}] parsed candidate "
                    f"type={patch.candidate_type} stage={patch.stage} confidence={patch.confidence:.2f}"
                )

        except Exception as e:
            if verbose:
                print(f"      [Merge:{trajectory.task_id}] fallback due to error: {e}")
            # Fallback: parse analyst responses individually
            return self._aggregate_analyses(analyses, trajectory, analyst_type)

        return patches

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Build EpisodeCase (COPIED from MOA_Evo lines 1653-1687)
    # ──────────────────────────────────────────────────────────────────────

    def _build_episode_case(
        self, trajectory: Trajectory, analyses: List[str], gate_data: Dict
    ) -> EpisodeCase:
        """
        Build an EpisodeCase from a failed trajectory.
        COPIED from MOA_Evo lines 1653-1687.
        """
        failure_signal = trajectory.error or "Task execution failed"
        verifier_meta = getattr(trajectory, "verifier_meta", {}) or {}

        failure_trace = []
        if trajectory.trajectory:
            first = trajectory.trajectory[0]
            if isinstance(first, dict):
                failure_trace.append({
                    "error": failure_signal,
                    "script_excerpt": "\n".join(str(first.get("content", "")).splitlines()[:20]),
                })

        return EpisodeCase(
            memory_id=f"episode:{trajectory.task_id}",
            task_id=trajectory.task_id,
            split="unknown",
            task_family=trajectory.task_family or "general",
            operation_family=trajectory.operation_family or trajectory.step_types or ["GENERAL"],
            sheet_signature=dict(trajectory.state_signature),
            state_signature={"domain": trajectory.domain, **dict(trajectory.state_signature)},
            plan_text="",
            execution_trace=trajectory.trajectory[:3],
            failure_stage="repair",
            failure_signature=infer_failure_signature(
                failure_trace,
                verifier_meta or failure_signal,
                {},
                llm_client=self.failure_classifier,
            ),
            postmortem=" | ".join(
                [str(gate_data.get("reason", "")).strip()] + analyses[:1]
            ).strip(),
            outcome="failure",
            verifier_summary=failure_signal[:300],
            confidence=max(0.2, 1.0 - float(gate_data.get("task_specific_risk", 0.5))),
        )

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Aggregate analyses fallback (COPIED from MOA_Evo lines 1275-1312)
    # ──────────────────────────────────────────────────────────────────────

    def _aggregate_analyses(
        self,
        analyses: List[str],
        trajectory: Trajectory,
        analyst_type: str,
    ) -> List[MemoryCandidateRecord]:
        """
        MoA aggregate: parse each analyst response, extract patch, pick best by location.
        COPIED from MOA_Evo _aggregate_analyses.
        """
        all_items = []
        for analysis in analyses:
            items = self._parse_analyst_response(analysis, trajectory.task_id, analyst_type)
            all_items.extend(items)

        # Group by location, take highest confidence per group
        location_groups: Dict[str, List[Dict]] = defaultdict(list)
        for item in all_items:
            location_groups[item["location"]].append(item)

        patches: List[MemoryCandidateRecord] = []
        for location, items in location_groups.items():
            best = max(items, key=lambda x: x["confidence"])
            patch = MemoryCandidateRecord(
                candidate_id=f"{trajectory.task_id}_{analyst_type}_{len(patches)}",
                candidate_type="procedural_skill" if analyst_type == "success" else "failure_guard",
                source_trajectory_id=trajectory.task_id,
                domain=trajectory.domain,
                stage="planner" if analyst_type == "success" else "repair",
                content={"raw_content": best["content"], "location": location},
                confidence=best["confidence"],
                rationale=best.get("rationale", ""),
                support_case_ids=[trajectory.task_id],
                step_types=trajectory.step_types,
            )
            patches.append(patch)

        return patches

    def _parse_analyst_response(
        self,
        response: str,
        trajectory_id: str,
        analyst_type: str,
    ) -> List[Dict]:
        """
        Parse an individual analyst response (COPIED from MOA_Evo lines 1689-1736).
        """
        items: List[Dict] = []
        try:
            clean = re.sub(r'```json\s*', '', response)
            clean = re.sub(r'```\s*', '', clean)

            json_match = re.search(r'\{[\s\S]*\}|\[[\s\S]*\]', clean)
            if json_match:
                try:
                    data = self._parse_llm_json_block(json_match.group())
                except json.JSONDecodeError:
                    return items

                if analyst_type == "error":
                    for key in ["failure_cause_items", "failure_memory_items", "error_patterns"]:
                        if key in data:
                            for item in data[key]:
                                if isinstance(item, dict):
                                    items.append({
                                        "location": self._map_location(item.get("location", "Error Prevention")),
                                        "content": item.get("cause") or item.get("memory") or item.get("pattern", ""),
                                        "confidence": float(item.get("confidence", 0.7)),
                                        "rationale": item.get("cause", ""),
                                    })
                else:  # success
                    for key in ["effective_strategies", "success_patterns", "key_steps"]:
                        if key in data:
                            for item in data[key]:
                                if isinstance(item, dict):
                                    items.append({
                                        "location": self._map_location(item.get("location", "Step-by-Step Guide")),
                                        "content": item.get("strategy") or item.get("pattern", ""),
                                        "confidence": float(item.get("confidence", 0.7)),
                                        "rationale": item.get("strategy", ""),
                                    })
        except Exception:
            pass

        return items

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Parse LLM JSON (COPIED from MOA_Evo lines 1738-1766)
    # ──────────────────────────────────────────────────────────────────────

    def _parse_llm_json_block(self, text: str) -> Dict[str, Any] | List[Any]:
        """
        Robustly parse JSON from LLM output, handling common invalid patterns.

        COPIED from MOA_Evo lines 1738-1766.
        Handles:
        - Valid JSON (fast path)
        - Invalid backslash escapes like \\d, \\(, \\_ inside JSON strings
        - Python-style literals as last resort
        """
        stripped = text.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        # LLM outputs often contain invalid backslash escapes such as \d, \(, \_
        # inside otherwise valid JSON strings. Escape only unknown backslashes.
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", stripped)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

        # Last resort: try Python-style literal parsing.
        try:
            data = ast.literal_eval(stripped)
            if isinstance(data, (dict, list)):
                return data
        except Exception:  # noqa: BLE001
            pass

        data = ast.literal_eval(repaired)
        if isinstance(data, (dict, list)):
            return data
        raise json.JSONDecodeError("Unable to parse LLM JSON block", stripped, 0)

    @staticmethod
    def _normalize_string_list(value: Any) -> List[str]:
        """
        Normalize a value to a list of non-empty strings.
        COPIED from MOA_Evo lines 1768-1774.
        """
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        return []

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Coerce structured candidate payload (COPIED from MOA_Evo lines 1776-1834)
    # ──────────────────────────────────────────────────────────────────────

    def _coerce_structured_candidate_payload(
        self,
        trajectory: Trajectory,
        payload: Dict[str, Any],
        *,
        candidate_type: str,
        analyst_type: str,
    ) -> Dict[str, Any]:
        """
        Normalize all fields in the candidate payload.

        COPIED from MOA_Evo lines 1776-1834.
        Adapted: removed `trajectory.domain == "spreadsheet"` checks (always use "guideline" mode).
        """
        data = dict(payload or {})
        data["stage"] = str(data.get("stage", "repair" if analyst_type == "error" else "planner")).strip()
        trigger_signature = dict(data.get("trigger_signature", {}) or {})

        if trajectory.task_family:
            trigger_signature.setdefault("task_family", trajectory.task_family)
        if trajectory.operation_family:
            trigger_signature.setdefault("operation_family", list(trajectory.operation_family))
        if trajectory.state_signature:
            trigger_signature.setdefault("sheet_signature", dict(trajectory.state_signature))
        data["trigger_signature"] = trigger_signature

        if candidate_type == "procedural_skill":
            # Visual reasoning: always use "guideline" mode (no spreadsheet template mode)
            data["execution_mode"] = str(data.get("execution_mode", "")).strip().lower() or "guideline"
            if data["execution_mode"] not in {"template", "guideline"}:
                data["execution_mode"] = "guideline"
            data["preconditions"] = self._normalize_string_list(data.get("preconditions", []))
            data["applicability_checks"] = self._normalize_string_list(data.get("applicability_checks", []))
            data["procedure_steps"] = self._normalize_string_list(data.get("procedure_steps", []))
            data["required_lookup_order"] = self._normalize_string_list(data.get("required_lookup_order", []))
            data["required_variables"] = self._normalize_string_list(data.get("required_variables", []))
            data["invariants"] = self._normalize_string_list(data.get("invariants", []))
            data["forbidden_patterns"] = self._normalize_string_list(data.get("forbidden_patterns", []))
            data["postchecks"] = self._normalize_string_list(data.get("postchecks", []))

        elif candidate_type == "repair_operator":
            data["failure_signature"] = normalize_failure_signature(str(data.get("failure_signature", "UNKNOWN_FAILURE")))
            data["trigger_conditions"] = self._normalize_string_list(data.get("trigger_conditions", []))
            data["repair_actions"] = self._normalize_string_list(data.get("repair_actions", []))
            data["patch_rules"] = self._normalize_string_list(data.get("patch_rules", []))
            data["must_preserve"] = self._normalize_string_list(data.get("must_preserve", []))
            data["forbidden_patterns"] = self._normalize_string_list(data.get("forbidden_patterns", []))
            data["verification_steps"] = self._normalize_string_list(data.get("verification_steps", []))

        elif candidate_type == "failure_guard":
            data["anti_pattern"] = str(data.get("anti_pattern", "")).strip()
            data["constraint"] = str(data.get("constraint", "")).strip()

        return data

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Structured candidate strength check (COPIED from MOA_Evo lines 1836-1869)
    # ──────────────────────────────────────────────────────────────────────

    def _structured_candidate_is_strong_enough(
        self,
        *,
        trajectory: Trajectory,
        candidate_type: str,
        payload: Dict[str, Any],
    ) -> bool:
        """
        Check if a structured candidate has enough content to be promoted.

        COPIED from MOA_Evo lines 1836-1869.
        Adapted: removed `trajectory.domain != "spreadsheet"` shortcut (always return True for visual reasoning).
        """
        # For visual reasoning, we always accept if basic fields are filled
        # (MOA_Evo had `if trajectory.domain != "spreadsheet": return True` -- we always return True)
        return True

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Consolidation (COPIED from MOA_Evo lines 1871+)
    # ──────────────────────────────────────────────────────────────────────

    def _consolidate_patches(
        self,
        patches: List[MemoryCandidateRecord],
        verbose: bool = True,
    ) -> str:
        """
        Stage 3: Cross-domain typed candidate consolidation.

        COPIED from MOA_Evo _consolidate_patches (lines 1871-1891).
        """
        if not patches:
            return self._create_draft_skill_markdown()

        # Group by domain
        domain_groups: Dict[str, List[MemoryCandidateRecord]] = defaultdict(list)
        for p in patches:
            domain_groups[p.domain].append(p)

        if verbose:
            print(f"  Domain groups: {list(domain_groups.keys())}")

        # Intra-domain merge -> create Skill Graph nodes and promote typed memory
        for domain, domain_patches in domain_groups.items():
            self._intra_domain_merge(domain, domain_patches, verbose=verbose)

        # Cross-domain generalization
        self._cross_domain_generalization()

        # Generate skill document
        return self._generate_skill_markdown()

    def _intra_domain_merge(
        self,
        domain: str,
        patches: List[MemoryCandidateRecord],
        verbose: bool = True,
    ) -> None:
        """
        Intra-domain merge: merge same-domain typed candidates into memory store + graph.

        COPIED from MOA_Evo _intra_domain_merge (lines 1893-1932).
        """
        location_groups: Dict[str, List[MemoryCandidateRecord]] = defaultdict(list)
        for p in patches:
            location_groups[f"{p.candidate_type}:{p.stage}"].append(p)

        for location, loc_patches in location_groups.items():
            unique_contents: List[Dict[str, Any]] = []
            seen: Set[str] = set()

            for p in sorted(loc_patches, key=lambda x: -x.confidence):
                content_key = json.dumps(p.content, ensure_ascii=False, sort_keys=True)[:120].lower()
                if content_key not in seen and len(unique_contents) < 3:
                    seen.add(content_key)
                    unique_contents.append({
                        "content": p.content,
                        "confidence": p.confidence,
                        "patch_id": p.candidate_id,
                        "patch_type": p.candidate_type,
                        "stage": p.stage,
                        "support_case_ids": p.support_case_ids,
                    })

            if unique_contents:
                primary_patch = max(loc_patches, key=lambda x: x.confidence)
                avg_confidence = sum(u["confidence"] for u in unique_contents) / len(unique_contents)
                node_id = self._stable_skill_id(
                    domain, location,
                    json.dumps(primary_patch.content, ensure_ascii=False, sort_keys=True),
                )
                promoted = self._promote_candidate(
                    node_id, primary_patch, unique_contents, avg_confidence,
                )
                if promoted is None:
                    continue
                node = SkillGraphNode(
                    skill_id=node_id,
                    content=self._render_graph_content(promoted),
                    domains=[domain],
                    confidence=avg_confidence,
                    usage_count=len(loc_patches),
                    success_count=sum(1 for u in unique_contents if u["patch_type"] == "procedural_skill"),
                    patch_ids=[u["patch_id"] for u in unique_contents],
                )
                self.skill_graph_nodes[node_id] = node
                if verbose:
                    print(f"  [Merge] domain={domain} node={node_id} type={primary_patch.candidate_type}")

    def _stable_skill_id(self, domain: str, location: str, content: str) -> str:
        """Generate a stable skill ID (COPIED from MOA_Evo)."""
        identity_text = " | ".join([domain.strip().lower(), location.strip().lower(), str(content).strip().lower()])
        digest = hashlib.sha1(identity_text.encode("utf-8")).hexdigest()[:10]
        location_slug = re.sub(r"[^a-z0-9]+", "-", location.strip().lower()).strip("-") or "skill"
        return f"{domain}_{location_slug}_{digest}"

    def _promote_candidate(
        self,
        node_id: str,
        candidate: MemoryCandidateRecord,
        unique_contents: List[Dict[str, Any]],
        avg_confidence: float,
    ) -> object | None:
        """
        Promote a candidate to a typed memory object.
        COPIED from MOA_Evo _promote_candidate (lines 1940-2029).
        """
        support_case_ids = cluster_support_cases(
            case_id
            for item in unique_contents
            for case_id in item.get("support_case_ids", [])
        )
        min_support = 3
        holdout_gain = 0.03
        if candidate.candidate_type in {"procedural_skill", "repair_operator"}:
            min_support = 1
            holdout_gain = 0.0
        if not should_promote(
            support_count=max(len(support_case_ids), 1),
            holdout_gain=holdout_gain,
            harm_rate=0.0,
            min_support=min_support,
        ):
            return None

        payload = candidate.content

        if candidate.candidate_type == "procedural_skill":
            procedure_steps = list(payload.get("procedure_steps", []))
            if not any(str(step).strip() for step in procedure_steps):
                return None
            promoted = ProceduralSkill(
                memory_id=node_id,
                name=str(payload.get("name", node_id)),
                stage=str(payload.get("stage", candidate.stage or "planner")),
                trigger_signature=payload.get("trigger_signature", {}),
                execution_mode=str(payload.get("execution_mode", "guideline")),
                preconditions=list(payload.get("preconditions", [])),
                applicability_checks=list(payload.get("applicability_checks", [])),
                procedure_steps=procedure_steps,
                required_lookup_order=list(payload.get("required_lookup_order", [])),
                required_variables=list(payload.get("required_variables", [])),
                invariants=list(payload.get("invariants", [])),
                forbidden_patterns=list(payload.get("forbidden_patterns", [])),
                postchecks=list(payload.get("postchecks", [])),
                scope=str(payload.get("trigger_signature", {}).get("task_family", "general")),
                support_case_ids=support_case_ids,
                support_count=max(len(support_case_ids), 1),
                success_rate=1.0,
                confidence=avg_confidence,
            )
            self.store.save_object(promoted)
            return promoted

        if candidate.candidate_type == "failure_guard":
            anti_pattern = str(payload.get("anti_pattern", ""))
            constraint = str(payload.get("constraint", ""))
            if not (anti_pattern.strip() or constraint.strip()):
                return None
            promoted = FailureGuard(
                memory_id=node_id,
                name=str(payload.get("name", node_id)),
                stage=str(payload.get("stage", candidate.stage or "repair")),
                trigger_signature=payload.get("trigger_signature", {}),
                anti_pattern=anti_pattern,
                constraint=constraint,
                rationale=candidate.rationale,
                scope=str(payload.get("trigger_signature", {}).get("task_family", "general")),
                support_case_ids=support_case_ids,
                support_count=max(len(support_case_ids), 1),
                confidence=avg_confidence,
            )
            self.store.save_object(promoted)
            return promoted

        if candidate.candidate_type == "repair_operator":
            repair_actions = list(payload.get("repair_actions", []))
            verification_steps = list(payload.get("verification_steps", []))
            if not any(str(step).strip() for step in repair_actions) and not any(
                str(step).strip() for step in verification_steps
            ):
                return None
            promoted = RepairOperator(
                memory_id=node_id,
                name=str(payload.get("name", node_id)),
                failure_signature=normalize_failure_signature(str(payload.get("failure_signature", "UNKNOWN_FAILURE"))),
                applicable_scope=str(payload.get("applicable_scope", "general")),
                trigger_conditions=list(payload.get("trigger_conditions", [])),
                repair_actions=repair_actions,
                patch_rules=list(payload.get("patch_rules", [])),
                must_preserve=list(payload.get("must_preserve", [])),
                forbidden_patterns=list(payload.get("forbidden_patterns", [])),
                verification_steps=verification_steps,
                support_case_ids=support_case_ids,
                success_rate=1.0,
                confidence=avg_confidence,
            )
            self.store.save_object(promoted)
            return promoted

        return None

    def _render_graph_content(self, obj: object) -> str:
        """Render a memory object to a short string for the skill graph (COPIED from MOA_Evo)."""
        if isinstance(obj, ProceduralSkill):
            structured = obj.required_lookup_order or obj.postchecks or obj.forbidden_patterns
            tail = structured[:2] if structured else obj.procedure_steps[:4]
            return f"{obj.name}: {' | '.join(tail)}"
        if isinstance(obj, FailureGuard):
            return f"{obj.name}: avoid {obj.anti_pattern}; enforce {obj.constraint}"
        if isinstance(obj, RepairOperator):
            structured = obj.patch_rules or obj.must_preserve or obj.repair_actions
            return f"{obj.name}: {' | '.join(structured[:4])}"
        return str(obj)

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Cross-domain generalization (COPIED from MOA_Evo lines 2073-2103)
    # ──────────────────────────────────────────────────────────────────────

    def _cross_domain_generalization(self) -> None:
        """
        Identify cross-domain patterns and build edges.
        COPIED from MOA_Evo _cross_domain_generalization (lines 2073-2103).
        Adapted for visual reasoning domains.
        """
        cross_domain_patterns = [
            ("color_analysis", "attribute_analysis", ["classify", "identify", "recognize", "classify"]),
            ("counting", "spatial_reasoning", ["count", "locate", "enumerate", "position"]),
            ("text_analysis", "attribute_analysis", ["read", "recognize", "identify", "label"]),
            ("shape_analysis", "spatial_reasoning", ["compare", "relative", "geometry", "position"]),
            ("color_analysis", "counting", ["identify", "distinguish", "count", "enumerate"]),
        ]

        for domain_a, domain_b, keywords in cross_domain_patterns:
            nodes_a = [n for n in self.skill_graph_nodes.values() if domain_a in n.domains]
            nodes_b = [n for n in self.skill_graph_nodes.values() if domain_b in n.domains]

            for node_a in nodes_a:
                for node_b in nodes_b:
                    combined_content = (node_a.content + " " + node_b.content).lower()
                    for kw in keywords:
                        if kw.lower() in combined_content:
                            edge = SkillGraphEdge(
                                from_node=node_a.skill_id,
                                to_node=node_b.skill_id,
                                relation="cross_domain_pattern",
                                domains=[domain_a, domain_b],
                            )
                            self.skill_graph_edges.append(edge)
                            break

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Skill markdown generation (COPIED from MOA_Evo lines 2105-2132)
    # ──────────────────────────────────────────────────────────────────────

    def _generate_skill_markdown(self) -> str:
        """Generate skill documentation (COPIED from MOA_Evo)."""
        lines = ["# Skill Draft (Visual MoA-Evo)\n"]

        domains_in_graph: Set[str] = set()
        for node in self.skill_graph_nodes.values():
            for d in node.domains:
                domains_in_graph.add(d)

        lines.append("## Domain-Specific Skills\n")
        for domain in sorted(domains_in_graph):
            domain_nodes = [n for n in self.skill_graph_nodes.values() if domain in n.domains]
            if not domain_nodes:
                continue
            lines.append(f"### {domain}\n")
            for node in domain_nodes:
                lines.append(f"**{node.skill_id}** (confidence: {node.confidence:.2f})")
                lines.append(f"{node.content}\n")

        if self.skill_graph_edges:
            lines.append("\n## Cross-Domain Patterns\n")
            for edge in self.skill_graph_edges[:5]:
                lines.append(
                    f"- {edge.from_node} <-> {edge.to_node}: {edge.relation} "
                    f"(domains: {', '.join(edge.domains)})"
                )

        return "\n".join(lines)

    def _create_draft_skill_markdown(self) -> str:
        return """# Skill Draft (Visual MoA-Evo)

## Overview
[To be filled based on trajectory analysis]

## Domain-Specific Skills
[Skills organized by domain]

## Cross-Domain Patterns
[Patterns that apply across multiple domains]
"""

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Location mapping (COPIED from MOA_Evo lines 2196-2209)
    # ──────────────────────────────────────────────────────────────────────

    def _map_location(self, location: str) -> str:
        """Map location to a predefined section (COPIED from MOA_Evo)."""
        location_lower = location.lower()
        if any(kw in location_lower for kw in ['error', 'failure', 'wrong', 'mistake', 'avoid', 'prevent', 'issue', 'problem', 'fail']):
            return "Error Prevention"
        if any(kw in location_lower for kw in ['step', 'guide', 'instruction', 'process', 'workflow', 'procedure']):
            return "Step-by-Step Guide"
        if any(kw in location_lower for kw in ['best', 'practice', 'recommend', 'suggest', 'good']):
            return "Best Practices"
        if any(kw in location_lower for kw in ['tool', 'function', 'method', 'detect', 'crop', 'ocr']):
            return "Tool Usage"
        return "Error Prevention"

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Helper for debug ID
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _memory_debug_id(item: object) -> str:
        """Get a short debug identifier for a memory object."""
        for attr in ("memory_id", "skill_id", "candidate_id", "task_id", "name"):
            value = getattr(item, attr, "")
            if value:
                return str(value)
        return type(item).__name__

    # ──────────────────────────────────────────────────────────────────────
    # Stats API
    # ──────────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """Get combined stats from library and skill graph."""
        lib_stats = self.library.get_stats()
        return {
            **lib_stats,
            "skill_graph_nodes": len(self.skill_graph_nodes),
            "skill_graph_edges": len(self.skill_graph_edges),
        }

    def consolidate_batch(self, all_patches: List[MemoryCandidateRecord], verbose: bool = True) -> str:
        """
        Batch consolidation: consolidate all patches from a full round at once.
        Matches MOA_Evo's architecture where Stage 3 runs once after all trajectories.

        Args:
            all_patches: Patches collected from all tasks in the round.
        """
        if verbose:
            print(f"\n[Batch Consolidation] Total patches: {len(all_patches)}")
        if all_patches:
            result = self._consolidate_patches(all_patches, verbose=verbose)
        else:
            result = self._create_draft_skill_markdown()
        apply_decay(self.store)
        self.library.decay_all()
        return result
