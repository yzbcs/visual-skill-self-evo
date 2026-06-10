"""
Step19: Visual State Pilot — Minimal, hard-constraint, pass/fail experiment.

Core question: Does rendering a visual intermediate image help the VLM
answer better than text-only structured extraction?

Three groups:
  A. Direct baseline (already have results)
  B. Text-only: VLM generates JSON spec → verifier sees text spec → answers
  C. Rendered: VLM generates JSON spec → program renders image → verifier sees original + rendered → answers

If C <= B: stop, rendered visual state has no value.
If C rescues only 1-2 isolated cases: stop.
If C rescues multiple questions with little hurt: continue.
"""

from __future__ import annotations

import base64
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from datasets import load_from_disk

ROOT = Path(__file__).parent
PROJECT = ROOT.parent
DATA_DIR = PROJECT / "data" / "benchmarks" / "mathvision-mini"
BASELINE_FILE = ROOT / "results" / "mathvision_mini_full" / "full_pilot.jsonl"
RESULT_DIR = ROOT / "results" / "visual_state_pilot"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))

from tools.visual_state_renderer import validate_spec, render_spec
from utils.qwen_client import QwenClient

# ── Fixed 20 questions ──────────────────────────────────────────────────

PILOT_QIDS = [
    "35", "90", "157", "231",       # layer, layer, folding, folding
    "92", "1301",                    # path/grid
    "52", "126",                     # graph, topology
    "23", "213",                     # area
    "4", "41",                       # counting
    "11", "59",                      # solid/3D
    "286",                           # angle
    "66",                            # rotation
    "357",                           # string/rope
    "107",                           # logic/streets
    "210",                           # combinatorics
    "415",                           # arithmetic
]

# ── DSL prompt for VLM ──────────────────────────────────────────────────

DSL_SCHEMA = """\
Available primitives (use ONLY these):

1. point:    {"type":"point",    "id":"...", "x":num, "y":num, "label":"..."}
2. line:     {"type":"line",     "id":"...", "points":[{"x":num,"y":num},...], "style":"solid|dashed"}
3. box:      {"type":"box",      "id":"...", "x":num, "y":num, "w":num, "h":num, "label":"...", "fill":"..."}
4. polygon:  {"type":"polygon",  "id":"...", "points":[{"x":num,"y":num},...], "label":"...", "fill":"..."}
5. label:    {"type":"label",    "id":"...", "text":"...", "x":num, "y":num}
6. arrow:    {"type":"arrow",    "id":"...", "from_id":"...", "to_id":"...", "label":"..."}
7. relation: {"type":"relation", "id":"...", "subject":"...", "relation":"...", "object":"..."}
8. ordered_list: {"type":"ordered_list", "id":"...", "label":"...", "items":["...",...]}
9. graph:    {"type":"graph",    "id":"...", "nodes":[{"id":"...","label":"..."},...], "edges":[{"from":"...","to":"...","label":"..."},...]}
10. transform:  {"type":"transform", "id":"...", "source":"...", "operation":"...", "params":{...}}

Rules:
- Every primitive MUST have "type" and "id"
- All "id" values must be unique strings
- Coordinates are in pixel space (0-800 range recommended)
- "arrow" from_id/to_id must reference other primitives' ids
- "label" is optional on most primitives
- "fill" is optional color hex (e.g. "#FF0000")"""

SPEC_GENERATOR_SYSTEM = (
    "You are a visual structure extractor. You analyze math problem images "
    "and describe the visual structure using a fixed JSON DSL. "
    "Output ONLY the JSON spec, no explanation."
)

SPEC_GENERATOR_PROMPT = """\
Analyze this math problem image and extract its visual structure.

{dsl}

Instructions:
1. Identify the key visual elements in the diagram (shapes, points, labels, relationships)
2. Express them using the primitives above
3. Use FEW primitives — at most 6-8 total. Focus on the most important structure.
4. Add relations, ordered lists, or graphs to capture the structure relevant to solving the problem
5. Give the spec a descriptive title
6. Do NOT include <image> tags or any markup in label text — use plain text only
7. Output ONLY the JSON. No text before or after. No markdown fences.

Question: {question}

Output the complete JSON spec in this exact format:
{{"title": "...", "primitives": [...]}}

Do NOT include any text before or after the JSON.
Do NOT include markdown code fences."""

# ── Verifier prompts ────────────────────────────────────────────────────

VERIFIER_SYSTEM = (
    "You are a precise answer bot. "
    "You output EXACTLY one line: ANSWER: X "
    "where X is the answer (option letter or number). "
    "No explanation. No reasoning. Just ANSWER: X."
)

VERIFIER_TEXT_PROMPT = """\
Question: {question}
Options: {options}

Structured data extracted from the diagram:
{spec_text}

Based on the question and structured data above, what is the answer?
Output ONLY: ANSWER: X"""

VERIFIER_VISUAL_PROMPT = """\
TOP image: structural diagram extracted from the problem.
BOTTOM image: original problem.

Question: {question}
Options: {options}

Based on both images, what is the answer?
Output ONLY: ANSWER: X"""

# ── Helpers ─────────────────────────────────────────────────────────────


def load_baseline(path: Path) -> dict[str, dict]:
    results = {}
    if not path.exists():
        return results
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            results[str(row["question_id"])] = row
    return results


def load_question(qid: str) -> dict | None:
    ds = load_from_disk(str(DATA_DIR))
    for row in ds:
        if str(row["id"]) == qid:
            return row
    return None


def save_image(row: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = row.get("decoded_image") or row.get("image")
    if img is None:
        raise ValueError(f"No image data for Q{row['id']}")
    if hasattr(img, "save"):
        img.save(str(path))
    elif isinstance(img, bytes):
        path.write_bytes(img)
    elif isinstance(img, str):
        img_path = DATA_DIR / img
        if img_path.exists():
            import shutil
            shutil.copy2(str(img_path), str(path))
        else:
            raise ValueError(f"Image file not found: {img_path}")
    else:
        raise ValueError(f"Unexpected image type: {type(img)}")
    return path


def encode_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def parse_answer(text: str) -> str | None:
    """Parse 'ANSWER: X' from VLM response. Checks start and end of text."""
    # Look for ANSWER: X pattern anywhere
    matches = re.findall(r"ANSWER:\s*([A-Ea-e]|\d+(?:\.\d+)?)", text, re.I)
    if matches:
        return matches[0].upper() if matches[0].isalpha() else matches[0]

    # Fallback: look for standalone option letter at the very start
    m = re.match(r"\s*([A-E])\s*[\.\):]?\s", text, re.I)
    if m:
        return m.group(1).upper()

    return None


def extract_json(text: str) -> dict | None:
    """Extract JSON object from VLM response with repair logic for common VLM errors."""
    # Strip markdown code fences
    cleaned = re.sub(r"```\w*\n?", "", text).strip()
    # Strip trailing semicolons
    cleaned = cleaned.rstrip("; \t\n")

    # Common VLM typos (applied before parsing):
    # 1. "y="value → "y": value  (equals instead of colon-quote)
    cleaned = re.sub(r'"(x|y|w|h|r|cx|cy|radius)="(\d)', r'"\1": \2', cleaned)
    # 2. "y=", "y":342 → remove the broken duplicate key
    cleaned = re.sub(r',\s*"[a-z]+="\s*,', ',', cleaned)
    # 3. Number followed by extra quote AFTER a colon (value position):
    #    "y":520" → "y":520  (only match when preceded by colon-space)
    cleaned = re.sub(r':\s*(\d+)\s*"\s*([,}\]])', r': \1\2', cleaned)

    # Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Find balanced { ... }
    start = cleaned.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(cleaned)):
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start:i + 1]
                    # Fix trailing commas
                    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

    # Try to fix truncated JSON
    if start >= 0:
        candidate = cleaned[start:]
        # Try progressive truncation + bracket closure
        for cut_pos in [len(candidate), candidate.rfind(","),
                        candidate.rfind("["), candidate.rfind("{")]:
            if cut_pos <= 0:
                continue
            sub = candidate[:cut_pos]
            # Close any unclosed strings
            if sub.count('"') % 2 == 1:
                last_q = sub.rfind('"')
                if last_q > 0:
                    sub = sub[:last_q]
            # Remove trailing incomplete token
            sub = re.sub(r',?\s*"[a-z_]*$', '', sub.strip().rstrip(','))
            # Count unclosed brackets
            opens = sub.count("[") - sub.count("]")
            closes = sub.count("{") - sub.count("}")
            tail = "]" * max(0, opens) + "}" * max(0, closes)
            attempt = sub + tail
            attempt = re.sub(r",\s*([}\]])", r"\1", attempt)
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue

    return None

    return None


def concatenate_images_vertical(top_path: Path, bottom_path: Path, output_path: Path) -> Path:
    """Concatenate two images vertically with a separator line."""
    from PIL import Image

    top = Image.open(top_path)
    bottom = Image.open(bottom_path)

    # Resize to same width
    w = max(top.width, bottom.width)
    if top.width != w:
        top = top.resize((w, int(top.height * w / top.width)))
    if bottom.width != w:
        bottom = bottom.resize((w, int(bottom.height * w / bottom.width)))

    gap = 4
    total_h = top.height + gap + bottom.height
    canvas = Image.new("RGB", (w, total_h), "white")
    canvas.paste(top, (0, 0))
    # Separator
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    draw.line([(0, top.height + gap // 2), (w, top.height + gap // 2)], fill="red", width=2)
    canvas.paste(bottom, (0, top.height + gap))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_path))
    return output_path


# ── Main pipeline ───────────────────────────────────────────────────────


def run_pilot(qids: list[str], client: QwenClient, round_num: int = 1) -> None:
    baseline = load_baseline(BASELINE_FILE)
    results = []

    for qid in qids:
        print(f"\n{'='*60}")
        print(f"Processing Q{qid}")
        print(f"{'='*60}")

        row = load_question(qid)
        if row is None:
            print(f"  ERROR: Q{qid} not found in dataset")
            continue

        question = row.get("question", "")
        options = row.get("options", [])
        answer = str(row.get("answer", ""))
        subject = row.get("subject", "")

        q_clean = re.sub(r"<image\d+>", "", question).strip()
        options_str = " ".join(
            f"{chr(65+i)}={o}" for i, o in enumerate(options)
        ) if options else "N/A"

        bl = baseline.get(qid, {})
        bl_pred = bl.get("prediction", "?")
        bl_correct = bl.get("correct", None)

        print(f"  Question: {q_clean[:120]}...")
        print(f"  Options: {options_str[:120]}")
        print(f"  GT: {answer} | Baseline: pred={bl_pred}, correct={bl_correct}")

        # Save original image
        q_dir = RESULT_DIR / qid
        original_path = save_image(row, q_dir / "original.jpg")

        # ── Step 1: VLM generates JSON spec ──
        print(f"\n  Step 1: VLM generates spec...")
        spec_prompt = SPEC_GENERATOR_PROMPT.format(
            dsl=DSL_SCHEMA,
            question=q_clean[:500],
        )
        spec_messages = [
            {"role": "system", "content": SPEC_GENERATOR_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{encode_file(original_path)}"}},
                    {"type": "text", "text": spec_prompt},
                ],
            },
        ]
        spec_resp = client.chat(spec_messages, temperature=0.0, max_tokens=4096)
        spec_text = spec_resp.get("content", "").strip()
        print(f"  VLM spec response length: {len(spec_text)} chars")
        print(f"  VLM spec response: {spec_text[:200]}...")

        # Extract and validate JSON (with retry on failure)
        spec = extract_json(spec_text)
        if spec is None:
            print(f"  JSON parse failed, retrying with stricter prompt...")
            retry_prompt = spec_prompt + (
                "\n\nIMPORTANT: Your previous output was not valid JSON. "
                "Make sure all brackets match. "
                "Output ONLY the JSON, nothing else. "
                "Keep it short — at most 8 primitives."
            )
            retry_messages = [
                {"role": "system", "content": SPEC_GENERATOR_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{encode_file(original_path)}"}},
                        {"type": "text", "text": retry_prompt},
                    ],
                },
            ]
            retry_resp = client.chat(retry_messages, temperature=0.0, max_tokens=2048)
            retry_text = retry_resp.get("content", "").strip()
            spec = extract_json(retry_text)
            if spec is not None:
                print(f"  Retry succeeded: {len(spec.get('primitives',[]))} primitives")
            else:
                print(f"  Retry also failed")
        if spec is None:
            results.append({
                "qid": qid, "phase": "1_spec_parse",
                "error": "JSON parse failed (2 attempts)",
                "spec_raw": spec_text[:3000],
                "baseline_correct": bl_correct,
            })
            continue

        # Strip unknown primitive types (e.g. "circle")
        known_types = {"point", "line", "box", "polygon", "label",
                       "arrow", "relation", "ordered_list", "graph", "transform"}
        before = len(spec.get("primitives", []))
        spec["primitives"] = [
            p for p in spec.get("primitives", [])
            if p.get("type") in known_types
        ]
        removed = before - len(spec["primitives"])
        if removed > 0:
            print(f"  Removed {removed} primitives with unknown types")

        valid, err = validate_spec(spec)
        if not valid:
            # Try to fix common issues: remove invalid arrows
            if "not found" in err:
                print(f"  Warning: spec has broken references, attempting auto-fix...")
                bad_ids = set()
                for p in spec.get("primitives", []):
                    if p.get("type") == "arrow":
                        fid = p.get("from_id", "")
                        tid = p.get("to_id", "")
                        all_ids = {pp["id"] for pp in spec["primitives"] if "id" in pp}
                        if fid not in all_ids or tid not in all_ids:
                            bad_ids.add(p["id"])
                if bad_ids:
                    spec["primitives"] = [
                        p for p in spec["primitives"] if p["id"] not in bad_ids
                    ]
                    valid, err = validate_spec(spec)
                    print(f"  Removed {len(bad_ids)} broken arrows, re-valid: {valid}")
            if not valid:
                print(f"  FAIL: spec validation: {err}")
                results.append({
                    "qid": qid, "phase": "1_spec_validate",
                    "error": err,
                    "spec_raw": json.dumps(spec)[:1000],
                    "baseline_correct": bl_correct,
                })
                continue

        print(f"  Spec valid: title='{spec.get('title','')}', "
              f"{len(spec.get('primitives',[]))} primitives")

        # Save spec
        spec_path = q_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False))

        # ── Step 2: Render spec to image ──
        print(f"\n  Step 2: Render spec...")
        render_result = render_spec(spec, str(q_dir / "rendered.png"))
        if not render_result.success:
            print(f"  FAIL: render: {render_result.error}")
            results.append({
                "qid": qid, "phase": "2_render",
                "error": render_result.error,
                "spec": spec,
                "baseline_correct": bl_correct,
            })
            continue

        print(f"  Rendered: {render_result.image_path}")

        # Concatenate original + rendered for group C
        combo_path = concatenate_images_vertical(
            Path(render_result.image_path), original_path,
            q_dir / "combo_original_rendered.png",
        )

        # ── Step 3a: Group B — text-only verifier ──
        print(f"\n  Step 3a: Group B (text-only verifier)...")

        # Build concise spec summary instead of raw JSON dump
        spec_lines = []
        for p in spec.get("primitives", []):
            ptype = p.get("type", "")
            pid = p.get("id", "")
            label = p.get("label", "")
            if ptype == "ordered_list":
                items = p.get("items", [])
                lbl = p.get("label", pid)
                spec_lines.append(f"  {lbl}: {' > '.join(items)}")
            elif ptype == "relation":
                spec_lines.append(f"  {p.get('subject','')} {p.get('relation','')} {p.get('object','')}")
            elif ptype == "graph":
                nodes = [n.get("label", n.get("id","")) for n in p.get("nodes",[])]
                edges = [f"{e.get('from','')}->{e.get('to','')}" for e in p.get("edges",[])]
                spec_lines.append(f"  Graph nodes: {', '.join(nodes)}")
                spec_lines.append(f"  Graph edges: {', '.join(edges)}")
            elif ptype == "arrow":
                spec_lines.append(f"  {p.get('from_id','')} -> {p.get('to_id','')} ({label})")
            elif label:
                if ptype == "box":
                    spec_lines.append(f"  Box '{label}' at ({p.get('x','?')},{p.get('y','?')}) {p.get('w','')}x{p.get('h','')}")
                elif ptype == "point":
                    spec_lines.append(f"  Point '{label}' at ({p.get('x','?')},{p.get('y','?')})")
                else:
                    spec_lines.append(f"  {ptype} '{label}'")
        spec_summary = "\n".join(spec_lines[:30])  # Cap at 30 lines

        text_prompt = VERIFIER_TEXT_PROMPT.format(
            question=q_clean[:500],
            options=options_str[:300],
            spec_text=spec_summary,
        )
        b_messages = [
            {"role": "system", "content": VERIFIER_SYSTEM},
            {"role": "user", "content": text_prompt},
        ]
        b_resp = client.chat(b_messages, temperature=0.0, max_tokens=64)
        b_text = b_resp.get("content", "").strip()
        b_answer = parse_answer(b_text)
        print(f"  B answer: {b_answer} (raw: {b_text[:150]}...)")

        # ── Step 3b: Group C — visual verifier ──
        print(f"\n  Step 3b: Group C (visual verifier)...")
        visual_prompt = VERIFIER_VISUAL_PROMPT.format(
            question=q_clean[:500],
            options=options_str[:300],
        )
        c_messages = [
            {"role": "system", "content": VERIFIER_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{encode_file(combo_path)}"}},
                    {"type": "text", "text": visual_prompt},
                ],
            },
        ]
        c_resp = client.chat(c_messages, temperature=0.0, max_tokens=64)
        c_text = c_resp.get("content", "").strip()
        c_answer = parse_answer(c_text)
        print(f"  C answer: {c_answer} (raw: {c_text[:150]}...)")

        # ── Evaluate ──
        def answer_matches(pred: str | None, gt: str) -> bool:
            if pred is None:
                return False
            # Normalize: strip, handle letter options
            pred = pred.strip().upper()
            gt = gt.strip().upper()
            if pred == gt:
                return True
            # For numeric answers, compare as numbers
            try:
                return abs(float(pred) - float(gt)) < 0.01
            except (ValueError, TypeError):
                return False

        b_correct = answer_matches(b_answer, answer)
        c_correct = answer_matches(c_answer, answer)

        # Delta: did C help over baseline? Did C help over B?
        c_helped_baseline = c_correct and not bl_correct
        c_helped_over_b = c_correct and not b_correct
        b_helped_baseline = b_correct and not bl_correct

        print(f"\n  Results:")
        print(f"    Baseline (A): {'CORRECT' if bl_correct else 'WRONG'} (pred={bl_pred})")
        print(f"    Text (B):     {'CORRECT' if b_correct else 'WRONG'} (pred={b_answer}, helped={b_helped_baseline})")
        print(f"    Visual (C):   {'CORRECT' if c_correct else 'WRONG'} (pred={c_answer}, helped={c_helped_baseline})")
        print(f"    C > B: {c_helped_over_b}")

        results.append({
            "qid": qid,
            "subject": subject,
            "question": q_clean[:300],
            "gt": answer,
            "baseline_pred": bl_pred,
            "baseline_correct": bl_correct,
            "spec_title": spec.get("title", ""),
            "n_primitives": len(spec.get("primitives", [])),
            "b_pred": b_answer,
            "b_correct": b_correct,
            "b_helped_baseline": b_helped_baseline,
            "c_pred": c_answer,
            "c_correct": c_correct,
            "c_helped_baseline": c_helped_baseline,
            "c_helped_over_b": c_helped_over_b,
            "b_raw": b_text[:1000],
            "c_raw": c_text[:1000],
            "spec_raw": json.dumps(spec, ensure_ascii=False)[:500],
        })

    # ── Save results ──
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / f"step19_r{round_num}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── Summary ──
    n_total = len(results)
    n_valid = sum(1 for r in results if "b_correct" in r)

    a_correct = sum(1 for r in results if r.get("baseline_correct"))
    b_correct = sum(1 for r in results if r.get("b_correct"))
    c_correct = sum(1 for r in results if r.get("c_correct"))
    b_helped = sum(1 for r in results if r.get("b_helped_baseline"))
    c_helped = sum(1 for r in results if r.get("c_helped_baseline"))
    c_over_b = sum(1 for r in results if r.get("c_helped_over_b"))

    summary = {
        "round": round_num,
        "n_total": n_total,
        "n_valid": n_valid,
        "a_correct": a_correct,
        "b_correct": b_correct,
        "c_correct": c_correct,
        "b_helped_over_baseline": b_helped,
        "c_helped_over_baseline": c_helped,
        "c_helped_over_b": c_over_b,
        "verdict": "",
        "per_question": results,
    }

    # Apply stop conditions
    if n_valid < 5:
        summary["verdict"] = "INSUFFICIENT: too few valid specs"
    elif c_correct <= b_correct:
        summary["verdict"] = "STOP: C <= B, rendered visual state has no value"
    elif c_helped <= 2:
        summary["verdict"] = "STOP: C only rescues isolated cases"
    else:
        summary["verdict"] = "CONTINUE: C rescues multiple questions"

    print(f"\n{'='*60}")
    print(f"STEP19 SUMMARY")
    print(f"{'='*60}")
    print(f"  Total questions:    {n_total}")
    print(f"  Valid specs:        {n_valid}/{n_total}")
    print(f"  A (baseline):       {a_correct}/{n_valid}")
    print(f"  B (text-only):      {b_correct}/{n_valid}  (helped: {b_helped})")
    print(f"  C (rendered):       {c_correct}/{n_valid}  (helped: {c_helped}, over B: {c_over_b})")
    print(f"  Verdict:            {summary['verdict']}")

    print(f"\n  Per-question:")
    for r in results:
        if "b_correct" in r:
            a_s = "Y" if r.get("baseline_correct") else "N"
            b_s = "Y" if r.get("b_correct") else "N"
            c_s = "Y" if r.get("c_correct") else "N"
            print(f"    Q{r['qid']:>5} [{r.get('subject','')[:20]:20}] "
                  f"A={a_s} B={b_s} C={c_s} "
                  f"(gt={r.get('gt','')}, bp={r.get('baseline_pred','')}, "
                  f"b={r.get('b_pred','')}, c={r.get('c_pred','')})")
        else:
            print(f"    Q{r['qid']:>5} FAILED at {r.get('phase','?')}: {r.get('error','')[:60]}")

    summary_path = RESULT_DIR / f"step19_r{round_num}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {out_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("qids", nargs="*", default=PILOT_QIDS)
    parser.add_argument("--round", type=int, default=1, help="Round number for output naming")
    args = parser.parse_args()
    client = QwenClient(model="qwen3-vl-flash")
    run_pilot(args.qids, client, round_num=args.round)
