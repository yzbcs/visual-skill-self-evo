#!/usr/bin/env python3
"""
run_phase3_agent.py — Phase 3: Agentic tool-use runner on Phase 2 V3's 11 questions.

Group D: skill + model actively calls code interpreter (vs Phase 2 V3's passive injection).
Reuses Phase 2 V3 skill content, only changes execution mode.

Multi-turn loop:
  Turn 1: model sees image + question + skill + "you can write Python code"
  Turn N: if model outputs ```python blocks, execute and feed result back
  Max 3 turns, then extract final answer.
"""
import os, json, re, sys, subprocess, tempfile, time, argparse, base64, io, hashlib
from datetime import datetime
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

# Clear SOCKS proxy before importing openai
for k in ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy"]:
    os.environ.pop(k, None)

EXP_DIR = Path(__file__).parent
SKILLS_DIR = EXP_DIR / "skills"
DATASET_PATH = "/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/"
IMAGE_DIR = EXP_DIR / "phase3_images"

ALL_QIDS = ["1301", "195", "417", "27", "29", "526", "1781", "819", "1813", "418", "1709"]

# Skill mapping (from phase2_build_v3.py CANDIDATES)
SKILL_MAP = {
    "1301": "grid_square_shortest_path",
    "195": "die_orientation_path",
    "417": "grid_occupancy_optimization",
    "27": "arrow_path",
    "29": "grid_dimensions",
    "526": "grid_dimensions",
    "1781": "graph_connectivity",
    "819": "arrow_path",
    # No skill for negative controls and stress
    "1813": "",
    "418": "",
    "1709": "",
}

MAX_TURNS = 3
CODE_TIMEOUT = 15  # seconds


def load_skills():
    """Load all skill markdown files."""
    skills = {}
    for sf in SKILLS_DIR.glob("*.md"):
        skills[sf.stem.replace("_v1", "")] = sf.read_text()
    # Arrow path skill (inline from phase2_build_v3.py)
    skills["arrow_path"] = """# Skill: Arrow-Directed Path Following

## When to Use
Questions where a path is defined by arrows showing movement directions.

## Workflow
1. Identify the starting position and target position.
2. Follow the arrows sequentially, accumulating values if required.
3. Track position at each step; verify reaching the target.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""
    # Graph connectivity skill (new)
    skills["graph_connectivity"] = """# Skill: Graph Connectivity Analysis

## When to Use
Questions about graphs with nodes (cities, points) connected by edges (roads, lines).
Tasks include counting edges, finding missing connections, or connectivity properties.

## Workflow
1. Identify all nodes/vertices from the image.
2. Identify all edges/connections between nodes.
3. For complete graph: expected edges = C(n, 2) = n*(n-1)/2.
4. Compare actual edges with expected to find missing or extra ones.
5. Apply the specific question constraint.

## What to Avoid
- Miscounting nodes or edges from the image
- Forgetting that edges are undirected (A-B counts once, not twice)
- Assuming the graph is complete without verifying

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""
    return skills


def save_images(data):
    """Save all 11 question images to disk for code interpreter access."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for qid in ALL_QIDS:
        img = data[qid]["decoded_image"]
        path = IMAGE_DIR / f"q{qid}.jpg"
        img.save(str(path), format="JPEG")
        paths[qid] = str(path)
    return paths


def build_agent_prompt(question, options, skill_md, image_path):
    """Build the initial prompt for the agentic model."""
    q = question.replace("<image1>", "").strip()
    options_block = ""
    if options:
        opt_lines = "\n".join(f"  ({chr(65+i)}) {o}" for i, o in enumerate(options))
        options_block = f"\n{opt_lines}\n"

    skill_section = f"\n---\n{skill_md}\n" if skill_md else ""

    tool_instruction = f"""
## Available Tools
You have access to a Python code interpreter with OpenCV (cv2), PIL, numpy, and matplotlib.

The image for this problem is saved at: {image_path}

When you want to analyze the image programmatically, write Python code in a ```python block.
Your code will be executed and the output (stdout) will be shown to you.
You can write multiple code blocks across turns.

## Strategy
1. First analyze the image and the question.
2. If visual extraction is needed (counting grid lines, detecting shapes, etc.), write code to process the image.
3. Use the code results to solve the problem.
4. Give your final answer on its own line as ANSWER: <answer>.
"""

    return f"""{q}{options_block}
{skill_section}
{tool_instruction}
Please solve this step by step. You can use code to analyze the image.
ANSWER: <your answer here>"""


def extract_python_blocks(text):
    """Extract all ```python ... ``` blocks from model output."""
    blocks = re.findall(r'```python\s*\n(.*?)```', text, re.DOTALL)
    return blocks


def execute_python(code, image_path, work_dir):
    """Execute Python code in subprocess, return stdout+stderr."""
    # Replace IMAGE_PATH placeholder if present
    code = code.replace("IMAGE_PATH", image_path)

    script_path = work_dir / "_exec.py"
    script_path.write_text(code)

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True, text=True,
            timeout=CODE_TIMEOUT,
            cwd=str(work_dir),
            env={**os.environ, "PYTHONPATH": str(work_dir)},
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += f"\n[STDERR]\n{result.stderr}"
        # Truncate if too long
        if len(output) > 3000:
            output = output[:3000] + "\n... (truncated)"
        return output.strip() if output.strip() else "(no output)"
    except subprocess.TimeoutExpired:
        return f"ERROR: Code execution timed out after {CODE_TIMEOUT}s"
    except Exception as e:
        return f"ERROR: {e}"


def normalize_answer(raw):
    """Extract final answer from model output."""
    if not raw:
        return ""
    # Try ANSWER: X pattern (last occurrence)
    matches = re.findall(r"ANSWER:\s*\(?([A-Z0-9]+)\)?", raw, re.IGNORECASE)
    if matches:
        return matches[-1].strip().upper()
    # Try <answer>...</answer>
    m = re.search(r"<answer>\s*([A-Z0-9]+)\s*</answer>", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().upper()
    # Last standalone number or letter
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*$", raw.strip())
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-E])\b", raw)
    if m:
        return m.group(1).upper()
    return raw.strip().strip("().,，").upper()


def run_agent(qid, row, skill_md, image_path, client, work_dir):
    """Run multi-turn agentic loop for one question. Returns dict with results."""
    question = row["question"]
    options = row["options"] if row["options"] else []
    ans_gt = str(row["answer"])

    prompt = build_agent_prompt(question, options, skill_md, image_path)

    # Read image for API call
    img = row["decoded_image"]
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    messages = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": prompt},
        ]}
    ]

    all_turns = []
    total_tokens = 0

    for turn_idx in range(MAX_TURNS):
        print(f"    Turn {turn_idx+1}/{MAX_TURNS} ... ", end="", flush=True)
        try:
            resp = client.chat.completions.create(
                model="qwen3.5-35b-a3b",
                messages=messages,
                max_tokens=1024,
                temperature=0.7,
                top_p=0.8,
            )
            content = resp.choices[0].message.content
            usage = resp.usage.total_tokens if resp.usage else 0
            total_tokens += usage
        except Exception as e:
            print(f"API ERROR: {e}")
            all_turns.append({"turn": turn_idx+1, "role": "api_error", "error": str(e)})
            break

        # Check for code blocks
        code_blocks = extract_python_blocks(content)

        turn_info = {
            "turn": turn_idx + 1,
            "content": content,
            "has_code": len(code_blocks) > 0,
            "n_code_blocks": len(code_blocks),
            "tokens": usage,
        }

        if code_blocks:
            # Execute the last code block
            code = code_blocks[-1]
            exec_output = execute_python(code, image_path, work_dir)
            turn_info["code"] = code
            turn_info["exec_output"] = exec_output

            print(f"code executed ({len(code)} chars) -> {exec_output[:80]}...")

            # Feed result back
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": f"Code execution result:\n```\n{exec_output}\n```\n\nBased on this result, continue your analysis. Give your final answer as ANSWER: <answer> when ready."})
            all_turns.append(turn_info)
        else:
            print(f"no code, done. tokens={usage}")
            all_turns.append(turn_info)
            break

    # Extract final answer from last turn
    last_content = all_turns[-1]["content"] if all_turns else ""
    normalized = normalize_answer(last_content)
    correct = (normalized == ans_gt.strip().upper()) if normalized else False

    return {
        "qid": qid,
        "group": "D",
        "answer_gt": ans_gt,
        "D_answer": normalized,
        "D_correct": correct,
        "D_tokens": total_tokens,
        "D_turns": len(all_turns),
        "D_used_code": any(t.get("has_code", False) for t in all_turns),
        "D_code_count": sum(t.get("n_code_blocks", 0) for t in all_turns),
        "turns_detail": all_turns,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Agentic tool-use on 11 MathVision questions.")
    parser.add_argument("--run", action="store_true", help="Actually call the model API.")
    parser.add_argument("--qids", nargs="+", default=None, help="Specific QIDs to run (default: all 11)")
    args = parser.parse_args()

    qids = args.qids or ALL_QIDS

    # Load data
    print("Loading data...")
    ds = load_from_disk(DATASET_PATH)
    data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

    # Load skills
    skills = load_skills()

    # Save images
    print("Saving images...")
    img_paths = save_images(data)

    if not args.run:
        print("\n[dry-run mode — no API calls]")
        print(f"Would run {len(qids)} questions with agentic tool-use (Group D)")
        print(f"Max {MAX_TURNS} turns per question")
        print(f"Image dir: {IMAGE_DIR}")
        print("\nSkill assignments:")
        for qid in qids:
            sname = SKILL_MAP.get(qid, "")
            smd = skills.get(sname, "")
            has_skill = "YES" if smd else "NO"
            print(f"  Q{qid}: skill={sname or '(none)'} [{has_skill}]")
        return

    # Setup API client
    import openai
    client = openai.OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    # Work directory for code execution
    work_dir = EXP_DIR / "phase3_workdir"
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Running {len(qids)} questions with agentic tool-use]")
    print(f"Max turns: {MAX_TURNS}, code timeout: {CODE_TIMEOUT}s")
    print()

    results = []
    for i, qid in enumerate(qids):
        sname = SKILL_MAP.get(qid, "")
        skill_md = skills.get(sname, "")
        row = data[qid]
        img_path = img_paths[qid]

        print(f"  [{i+1}/{len(qids)}] Q{qid} (skill={sname or 'none'})")
        result = run_agent(qid, row, skill_md, img_path, client, work_dir)
        results.append(result)
        print(f"    -> answer={result['D_answer']}, correct={result['D_correct']}, turns={result['D_turns']}, tokens={result['D_tokens']}")
        print()

    # Save raw results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = EXP_DIR / f"results_phase3_agent_{timestamp}.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved results to {results_path}")

    # Load Phase 2 V3 summary for comparison
    p2_summary_files = sorted(EXP_DIR.glob("summary_phase2_v3_*.json"))
    p2_summary = None
    if p2_summary_files:
        p2_summary = json.loads(p2_summary_files[-1].read_text())

    # Build comparison summary
    per_question = []
    for r in results:
        qid = r["qid"]
        # Find Phase 2 V3 data
        p2_q = None
        if p2_summary:
            p2_q = next((q for q in p2_summary["per_question"] if q["qid"] == qid), None)

        entry = {
            "qid": qid,
            "role": p2_q["role"] if p2_q else "unknown",
            "task_type": p2_q["task_type"] if p2_q else "",
            "skill_name": p2_q["skill_name"] if p2_q else "",
            "answer_gt": r["answer_gt"],
            "A_correct": p2_q["A_correct"] if p2_q else None,
            "A_answer": p2_q["A_answer"] if p2_q else "",
            "B_correct": p2_q["B_correct"] if p2_q else None,
            "B_answer": p2_q["B_answer"] if p2_q else "",
            "C_correct": p2_q["C_correct"] if p2_q else None,
            "C_answer": p2_q["C_answer"] if p2_q else "",
            "D_correct": r["D_correct"],
            "D_answer": r["D_answer"],
            "D_tokens": r["D_tokens"],
            "D_turns": r["D_turns"],
            "D_used_code": r["D_used_code"],
            "D_code_count": r["D_code_count"],
            "D_minus_A": (1 if r["D_correct"] else 0) - (1 if p2_q["A_correct"] else 0) if p2_q else None,
            "D_minus_C": (1 if r["D_correct"] else 0) - (1 if p2_q["C_correct"] else 0) if p2_q and p2_q.get("C_correct") is not None else None,
        }
        per_question.append(entry)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": "qwen3.5-35b-a3b",
        "experiment": "phase3_agent_tool_use",
        "max_turns": MAX_TURNS,
        "code_timeout": CODE_TIMEOUT,
        "per_question": per_question,
        "aggregate": {
            "total": len(results),
            "D_correct": sum(1 for r in results if r["D_correct"]),
            "A_correct": sum(1 for q in per_question if q["A_correct"]),
            "B_correct": sum(1 for q in per_question if q["B_correct"]),
            "C_correct": sum(1 for q in per_question if q["C_correct"]),
            "D_used_code_total": sum(1 for r in results if r["D_used_code"]),
            "D_avg_turns": sum(r["D_turns"] for r in results) / len(results) if results else 0,
            "D_avg_tokens": sum(r["D_tokens"] for r in results) / len(results) if results else 0,
        },
    }

    summary_path = EXP_DIR / f"summary_phase3_agent_{timestamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved summary to {summary_path}")

    # Print comparison table
    print("\n" + "="*80)
    print("COMPARISON: A (baseline) vs B (skill) vs C (skill+passive tool) vs D (skill+agentic tool)")
    print("="*80)
    print(f"{'QID':<6} {'Role':<20} {'GT':<6} {'A':<6} {'B':<6} {'C':<6} {'D':<6} {'D-A':<5} {'D-C':<5} {'Code':<5} {'Turns'}")
    print("-"*80)
    for q in per_question:
        a_mark = "✓" if q["A_correct"] else "✗"
        b_mark = "✓" if q["B_correct"] else "✗"
        c_mark = "✓" if q["C_correct"] else "✗"
        d_mark = "✓" if q["D_correct"] else "✗"
        da = f"+{q['D_minus_A']}" if q["D_minus_A"] is not None and q["D_minus_A"] >= 0 else str(q["D_minus_A"]) if q["D_minus_A"] is not None else ""
        dc = f"+{q['D_minus_C']}" if q["D_minus_C"] is not None and q["D_minus_C"] >= 0 else str(q["D_minus_C"]) if q["D_minus_C"] is not None else ""
        code = "Y" if q["D_used_code"] else "N"
        print(f"{q['qid']:<6} {q['role']:<20} {q['answer_gt']:<6} {a_mark:<6} {b_mark:<6} {c_mark:<6} {d_mark:<6} {da:<5} {dc:<5} {code:<5} {q.get('D_turns', '?')}")
    print("-"*80)
    agg = summary["aggregate"]
    print(f"{'TOTAL':<6} {'':<20} {'':<6} {agg['A_correct']}/{agg['total']:<4} {agg['B_correct']}/{agg['total']:<4} {agg['C_correct']}/{agg['total']:<4} {agg['D_correct']}/{agg['total']:<4}")
    print(f"\nD used code: {agg['D_used_code_total']}/{agg['total']}")
    print(f"D avg turns: {agg['D_avg_turns']:.1f}")
    print(f"D avg tokens: {agg['D_avg_tokens']:.0f}")


if __name__ == "__main__":
    main()
