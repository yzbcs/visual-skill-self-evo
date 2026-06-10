"""
Reasoning Skill Card Schema for Step23.

Skill cards are abstract reasoning procedures — no code, no answers, no QIDs.
Format:
  skill_id: unique identifier
  when_to_use: description of when this skill applies
  core_idea: one-line summary of the reasoning strategy
  steps: ordered list of reasoning steps
  avoid: common mistakes to watch for
  self_check: verification questions to ask before finalizing answer
  output_format: how to present the answer
"""

from __future__ import annotations

# ── Skill Card Definitions ──────────────────────────────────────────────

SKILL_CARDS = [
    {
        "skill_id": "stacking_order",
        "when_to_use": (
            "Objects (cards, sticks, sheets, pieces) are stacked or layered "
            "on top of each other. Question asks about the order (top-to-bottom, "
            "first-to-last, which is in the middle, which was placed first/second)."
        ),
        "core_idea": (
            "Identify overlap/coverage relationships: which object covers parts of which. "
            "The object that covers others is higher (placed later). "
            "Build a partial order from pairwise overlaps."
        ),
        "steps": [
            "List all objects in the image.",
            "For each pair of objects, determine: does one cover/overlap the other?",
            "Build a directed graph: A covers B → A is above B.",
            "Trace from topmost (covers others but not covered) to bottommost.",
            "Read the ordering according to what the question asks.",
        ],
        "avoid": [
            "Don't confuse 'placed first on table' with 'topmost'. The first piece placed is at the BOTTOM.",
            "Don't assume left-to-right or top-to-bottom visual position equals stacking order.",
            "Don't ignore partial overlaps — even small overlaps reveal order.",
        ],
        "self_check": [
            "Does every pair of adjacent objects in my ordering have a visible overlap?",
            "If I reverse the order, would the overlaps look different?",
            "Am I confusing 'collected from top' with 'placed on table'?",
        ],
        "output_format": "Ordered list from top to bottom, then map to the question's specific ask.",
    },
    {
        "skill_id": "grid_path_count",
        "when_to_use": (
            "A grid or graph with arrows showing allowed movement directions. "
            "Question asks: how many distinct paths from start to end?"
        ),
        "core_idea": (
            "Dynamic programming: for each cell, the number of ways to reach it "
            "equals the sum of ways to reach its predecessor cells (based on allowed directions)."
        ),
        "steps": [
            "Identify the grid dimensions and allowed move directions (arrows).",
            "Label start (S) and end (E) positions.",
            "Initialize: S cell has 1 way to reach it.",
            "Fill each cell: sum the path counts from all predecessor cells that can reach it.",
            "The value at E is the total number of distinct paths.",
        ],
        "avoid": [
            "Don't count paths by enumeration for grids larger than 2x2 — use DP.",
            "Don't forget that arrow directions matter: if arrows only go right/down, you can't go left/up.",
            "Don't double-count: each path is a unique sequence of moves.",
        ],
        "self_check": [
            "Does my grid dimension match what I see in the image?",
            "Am I respecting ALL arrow constraints?",
            "Does the DP table make sense? (values should be non-decreasing from S to E along allowed paths)",
        ],
        "output_format": "Single number: total distinct paths.",
    },
    {
        "skill_id": "paper_fold_symmetry",
        "when_to_use": (
            "Paper is folded (once or multiple times), then holes are stamped or cuts are made. "
            "Question asks: what does the paper look like when unfolded? "
            "Or: a strip is folded and an angle is given, find the resulting angle."
        ),
        "core_idea": (
            "Folding creates mirror symmetry across the fold line. "
            "Each hole/cut is reflected to the opposite side of the fold. "
            "Multiple folds compound: each fold adds another layer of reflection."
        ),
        "steps": [
            "Identify the fold line(s): horizontal, vertical, or diagonal.",
            "For each hole/cut on the folded paper, it will be mirrored across the fold line.",
            "If folded multiple times: apply reflections in reverse order of folding.",
            "For angle problems: each fold doubles the angle or creates symmetric angles.",
            "Count layers: n folds create 2^n layers (if folding in half each time).",
        ],
        "avoid": [
            "Don't forget that the original holes are ALSO present in the unfolded version.",
            "Don't mirror across the wrong axis — use the actual fold line in the image.",
            "Don't assume holes stay in place — they replicate across each fold.",
            "For cuts through folded material: each cut goes through ALL layers at that position.",
        ],
        "self_check": [
            "Does the total number of holes = (original holes) × (number of reflections)?",
            "Are the mirrored positions actually symmetric across the fold line?",
            "For cuts: did I account for ALL layers the cut passes through?",
        ],
        "output_format": "For hole problems: the option showing correct mirror positions. For cut problems: count how many layers the cut passes through, then determine total pieces. For angles: the computed angle value.",
    },
    {
        "skill_id": "counting_in_figure",
        "when_to_use": (
            "A figure is made of geometric shapes (triangles, squares, etc.) "
            "or physical objects (cubes, sticks, digits). "
            "Question asks: how many of shape X are there? How many objects?"
        ),
        "core_idea": (
            "Systematic counting by region or by layer. "
            "Watch for overlapping/compound shapes that are easy to miss."
        ),
        "steps": [
            "Define what counts: what makes a valid instance of the target shape/object?",
            "Divide the figure into regions and count in each region systematically.",
            "Check for compound/overlapping instances: two small shapes may form a larger valid shape.",
            "Check for hidden instances: behind other objects, in negative space, formed by edges of other shapes.",
            "Sum all valid instances.",
        ],
        "avoid": [
            "Don't only count the obvious instances — look for ones formed by combinations.",
            "Don't double-count: if two regions overlap, make sure shared instances are counted once.",
            "Don't forget to check if the question asks for distinct shapes vs. total occurrences.",
        ],
        "self_check": [
            "Did I check all regions of the figure?",
            "Did I look for compound shapes formed by combining smaller ones?",
            "Is my count consistent if I count in a different order?",
        ],
        "output_format": "Single number: total count of target objects/shapes.",
    },
    {
        "skill_id": "geometric_area",
        "when_to_use": (
            "A geometric figure (square, circle, triangle) with labeled points, "
            "lines, or shaded regions. Question asks for area, ratio, or fraction."
        ),
        "core_idea": (
            "Decompose the shaded/target region into simple shapes, "
            "or subtract from the total area."
        ),
        "steps": [
            "Identify the overall shape and its dimensions.",
            "Identify the target (shaded) region and its boundary lines.",
            "Method A: decompose target into triangles/rectangles, compute each area.",
            "Method B: compute total area minus unshaded area.",
            "Assign coordinates if needed to make computation precise.",
        ],
        "avoid": [
            "Don't eyeball proportions — use given lengths and angles.",
            "Don't assume points are at obvious positions (midpoint, center) unless stated.",
            "Don't forget that area ratios can be computed without knowing absolute dimensions.",
        ],
        "self_check": [
            "Does my answer make sense as a fraction of the total area?",
            "Did I use the correct formula for each sub-shape?",
            "Are all boundary lines accounted for?",
        ],
        "output_format": "Fraction of total area, or absolute area if dimensions are given.",
    },
]


# ── Keyword-based Retrieval ─────────────────────────────────────────────

# Map skill_id to trigger keywords in question text
SKILL_KEYWORDS = {
    "stacking_order": [
        "stack", "layer", "on top of", "on top of each other",
        "placed on", "overlap", "cover", "collected",
        "middle", "bottom", "first piece", "second piece",
        "order", "which stick", "which card",
    ],
    "grid_path_count": [
        "path", "grid", "how many distinct paths",
        "how many ways", "mouse", "cheese", "route",
        "shortest", "king", "move",
    ],
    "paper_fold_symmetry": [
        "fold", "mirror", "unfold", "stamp", "hole",
        "ribbon", "cut", "piece of paper",
        "reflect", "symmetr",
    ],
    "counting_in_figure": [
        "how many triangle", "how many square", "how many cube",
        "how many pieces", "how many digit", "count",
        "find in the picture",
    ],
    "geometric_area": [
        "area", "shaded", "region", "fraction",
        "square ABCD", "circle", "tangent", "secant",
        "midpoint", "angle",
    ],
}


def retrieve_skills(question_text: str, top_k: int = 1) -> list[dict]:
    """
    Retrieve the most relevant skill cards for a question.

    Returns top_k skill cards sorted by keyword match score.
    """
    q_lower = question_text.lower()
    scores = []
    for skill in SKILL_CARDS:
        sid = skill["skill_id"]
        keywords = SKILL_KEYWORDS.get(sid, [])
        score = sum(1 for kw in keywords if kw in q_lower)
        scores.append((score, skill))

    scores.sort(key=lambda x: -x[0])
    return [s for score, s in scores[:top_k] if score > 0]


def format_skill_card(skill: dict) -> str:
    """Format a skill card into text for injecting into VLM prompt."""
    lines = [f"=== SKILL: {skill['core_idea']} ==="]
    lines.append(f"WHEN TO USE: {skill['when_to_use']}")
    lines.append("STEPS:")
    for i, step in enumerate(skill["steps"], 1):
        lines.append(f"  {i}. {step}")
    lines.append("COMMON MISTAKES TO AVOID:")
    for item in skill["avoid"]:
        lines.append(f"  - {item}")
    lines.append("SELF-CHECK before answering:")
    for item in skill["self_check"]:
        lines.append(f"  - {item}")
    lines.append(f"OUTPUT: {skill['output_format']}")
    return "\n".join(lines)
