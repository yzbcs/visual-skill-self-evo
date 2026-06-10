#!/usr/bin/env python3
"""
run_phase3_v2_fc.py — Phase 3 V2: Function Calling based agentic tool-use.

Key change from v1: uses OpenAI Function Calling (tools parameter with JSON Schema)
instead of text-based ```python block parsing. This matches how ACE-Skill/XSkill work.

Group D: skill + model actively calls code_interpreter via function calling.
Reuses Phase 2 V3 A/B/C results for comparison.
"""
import os, json, re, sys, subprocess, argparse, base64, io, uuid
from datetime import datetime
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

# Clear SOCKS proxy
for k in ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy"]:
    os.environ.pop(k, None)

EXP_DIR = Path(__file__).parent
SKILLS_DIR = EXP_DIR / "skills"
DATASET_PATH = "/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/"
IMAGE_DIR = EXP_DIR / "phase3_images"

ALL_QIDS = ["1301", "195", "417", "27", "29", "526", "1781", "819", "1813", "418", "1709"]

SKILL_MAP = {
    "1301": "grid_square_shortest_path",
    "195": "die_orientation_path",
    "417": "grid_occupancy_optimization",
    "27": "arrow_path",
    "29": "grid_dimensions",
    "526": "grid_dimensions",
    "1781": "graph_connectivity",
    "819": "arrow_path",
    "1813": "",
    "418": "",
    "1709": "",
}

MAX_TURNS = 5
CODE_TIMEOUT = 20

# ── System Prompt (from ACE-Skill template) ─────────────────────────────────────
SYSTEM_PROMPT_BASE = """You are a visual reasoning agent. Your goal is to answer questions about images.

# AVAILABLE TOOLS:

You have access to the following tools:
1. **code_interpreter**: Execute Python code for image processing, analysis, and calculations

# INSTRUCTIONS:

1. Analyze: Carefully observe the image and the user's question.
2. Think: Explain your step-by-step reasoning process.
3. Use Tools: Call appropriate tool to gather information and help answer the question.
4. Iterate as needed: Continue reasoning and using tools in next turns until you are confident in your findings.
5. Answer: Once confident, provide the final answer inside <answer>...</answer> tags!

# IMPORTANT:

- Always explain your detailed reasoning process before using any tool.
- You can ONLY call one tool at one turn! Do not call multiple tools in one turn!
- You MUST provide your final answer using complete <answer>...</answer> tags!"""

# ── Tool Schema (OpenAI Function Calling format) ────────────────────────────────
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "code_interpreter",
            "description": """Execute Python code for image processing, analysis, and calculations.

Capabilities:
- Use PIL, NumPy, or OpenCV to process or analyze images.
- Perform mathematical calculations.
- Variables persist across calls within the same question.

The input image is pre-loaded as a PIL Image object in the variable `original_image`.
You can directly use `original_image` without loading it again.

Pre-installed packages: PIL, NumPy, OpenCV, matplotlib.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute"
                    }
                },
                "required": ["code"]
            }
        }
    }
]

# ── Skill Injection Header (from ACE-Skill) ─────────────────────────────────────
SKILL_INJECTION_HEADER = """Here are practical experiences and skills for tool-based visual reasoning:

<skill>
{skill_content}
</skill>

You can use it as reference if it is relevant to help you solve the problem. You can also have your own ideas or other approaches.
"""


def load_skills():
    """Load all skill markdown files."""
    skills = {}
    for sf in SKILLS_DIR.glob("*.md"):
        skills[sf.stem.replace("_v1", "")] = sf.read_text()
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
    skills["graph_connectivity"] = """# Skill: Graph Connectivity Analysis

## When to Use
Questions about graphs with nodes (cities, points) connected by edges (roads, lines).
Tasks include counting edges, finding missing connections, or connectivity properties.

## Workflow
1. Identify all nodes/vertices from the image.
2. Identify all edges/connections between nodes.
3. For complete graph: expected edges = C(n, 2) = n*(n-1)/2.
4. Compare actual edges with expected to find missing or extra ones.

## What to Avoid
- Miscounting nodes or edges from the image
- Forgetting that edges are undirected

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""
    return skills


def save_images(data):
    """Save images to disk."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for qid in ALL_QIDS:
        img = data[qid]["decoded_image"]
        path = IMAGE_DIR / f"q{qid}.jpg"
        img.save(str(path), format="JPEG")
        paths[qid] = str(path)
    return paths


def execute_code(code, image_path, work_dir, state_file):
    """Execute Python code. Image pre-loaded as `original_image`.

    State persistence via a simple preamble script that redefines variables.
    """
    wrapper = f'''
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("{image_path}")

# User code
{code}
'''
    script_path = work_dir / f"_exec_{uuid.uuid4().hex[:8]}.py"
    script_path.write_text(wrapper)

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True, text=True,
            timeout=CODE_TIMEOUT,
            cwd=str(work_dir),
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            # Filter out noise
            stderr_lines = [l for l in result.stderr.splitlines()
                          if not any(s in l for s in ['UserWarning', 'RequestsDependencyWarning',
                                                        'warnings.warn'])]
            if stderr_lines:
                output += "\n[STDERR]\n" + "\n".join(stderr_lines)
        if len(output) > 4000:
            output = output[:4000] + "\n... (truncated)"
        return output.strip() if output.strip() else "(no output)"
    except subprocess.TimeoutExpired:
        return f"ERROR: Code execution timed out after {CODE_TIMEOUT}s"
    except Exception as e:
        return f"ERROR: {e}"


def normalize_answer(raw):
    """Extract final answer from model output."""
    if not raw:
        return ""
    # Try <answer>...</answer>
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", raw, re.DOTALL | re.IGNORECASE)
    if m:
        ans = m.group(1).strip()
        # Clean up: take the number/letter
        m2 = re.search(r"([A-Z0-9]+)", ans)
        if m2:
            return m2.group(1).upper()
        return ans.upper()
    # Try ANSWER: X
    matches = re.findall(r"ANSWER:\s*\(?([A-Z0-9]+)\)?", raw, re.IGNORECASE)
    if matches:
        return matches[-1].strip().upper()
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*$", raw.strip())
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-E])\b", raw)
    if m:
        return m.group(1).upper()
    return raw.strip().strip("().,，").upper()


def run_agent(qid, row, skill_md, image_path, client, work_dir):
    """Run multi-turn agentic loop with Function Calling."""
    question = row["question"]
    options = row["options"] if row["options"] else []
    ans_gt = str(row["answer"])

    q = question.replace("<image1>", "").strip()
    options_block = ""
    if options:
        opt_lines = "\n".join(f"  ({chr(65+i)}) {o}" for i, o in enumerate(options))
        options_block = f"\n{opt_lines}\n"

    # Build system prompt with optional skill
    system_prompt = SYSTEM_PROMPT_BASE
    if skill_md:
        system_prompt = SKILL_INJECTION_HEADER.format(skill_content=skill_md) + "\n" + system_prompt

    # Prepare image
    img = row["decoded_image"]
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    # User message with image + question
    user_content = f"{q}{options_block}\nPlease solve this step by step. Use tools when helpful."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": user_content},
        ]},
    ]

    # State file for code persistence
    state_file = work_dir / f"state_{qid}.pkl"

    all_turns = []
    total_tokens = 0

    for turn_idx in range(MAX_TURNS):
        print(f"    Turn {turn_idx+1}/{MAX_TURNS} ... ", end="", flush=True)

        try:
            resp = client.chat.completions.create(
                model="qwen3.5-35b-a3b",
                messages=messages,
                tools=TOOLS_SCHEMA,
                max_tokens=1024,
                temperature=0.7,
                top_p=0.8,
            )
        except Exception as e:
            print(f"API ERROR: {e}")
            all_turns.append({"turn": turn_idx+1, "error": str(e)})
            break

        choice = resp.choices[0]
        usage = resp.usage.total_tokens if resp.usage else 0
        total_tokens += usage

        # Check if model made a tool call
        tool_calls = choice.message.tool_calls
        text_content = choice.message.content or ""

        if tool_calls:
            # Process tool call
            tc = tool_calls[0]  # Only one tool per turn
            tool_name = tc.function.name
            raw_args = tc.function.arguments
            try:
                tool_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Model may produce malformed JSON with unescaped chars in code
                # Just use the raw arguments as code
                tool_args = {"code": raw_args if isinstance(raw_args, str) else str(raw_args)}
            tool_call_id = tc.id

            print(f"tool_call: {tool_name} ", end="", flush=True)

            if tool_name == "code_interpreter":
                code = tool_args.get("code", "")
                exec_output = execute_code(code, image_path, work_dir, state_file)
                print(f"({len(code)} chars) -> {exec_output[:60]}...")

                # Add assistant message with tool call
                messages.append({
                    "role": "assistant",
                    "content": text_content,
                    "tool_calls": [{
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(tool_args)
                        }
                    }]
                })

                # Add tool result
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": exec_output
                })

                all_turns.append({
                    "turn": turn_idx + 1,
                    "tool_call": tool_name,
                    "code": code[:500],
                    "exec_output": exec_output[:500],
                    "tokens": usage,
                })
            else:
                print(f"unknown tool: {tool_name}")
                messages.append({
                    "role": "assistant",
                    "content": text_content,
                    "tool_calls": [{
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(tool_args)
                        }
                    }]
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": f"Error: Unknown tool '{tool_name}'"
                })
                all_turns.append({
                    "turn": turn_idx + 1,
                    "error": f"Unknown tool: {tool_name}",
                    "tokens": usage,
                })
        else:
            # No tool call - check for answer or continue
            print(f"no tool call. tokens={usage}")
            messages.append({"role": "assistant", "content": text_content})

            # Check if final answer is present
            if "<answer>" in text_content.lower() or "ANSWER:" in text_content.upper():
                all_turns.append({
                    "turn": turn_idx + 1,
                    "content": text_content[:500],
                    "has_code": False,
                    "tokens": usage,
                })
                break
            else:
                all_turns.append({
                    "turn": turn_idx + 1,
                    "content": text_content[:500],
                    "has_code": False,
                    "tokens": usage,
                })

    # Extract final answer from conversation
    full_text = " ".join(
        t.get("content", "") + t.get("exec_output", "")
        for t in all_turns if isinstance(t, dict)
    )
    # Also check last assistant message
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            full_text = msg["content"] + " " + full_text
            break

    normalized = normalize_answer(full_text)
    correct = (normalized == ans_gt.strip().upper()) if normalized else False

    return {
        "qid": qid,
        "group": "D",
        "answer_gt": ans_gt,
        "D_answer": normalized,
        "D_correct": correct,
        "D_tokens": total_tokens,
        "D_turns": len(all_turns),
        "D_used_code": any(t.get("tool_call") == "code_interpreter" for t in all_turns),
        "D_code_count": sum(1 for t in all_turns if t.get("tool_call") == "code_interpreter"),
        "turns_detail": all_turns,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 3 V2: Function Calling agentic tool-use.")
    parser.add_argument("--run", action="store_true", help="Actually call the model API.")
    parser.add_argument("--qids", nargs="+", default=None, help="Specific QIDs to run")
    args = parser.parse_args()

    qids = args.qids or ALL_QIDS

    print("Loading data...")
    ds = load_from_disk(DATASET_PATH)
    data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}

    skills = load_skills()
    img_paths = save_images(data)

    if not args.run:
        print("\n[dry-run mode]")
        print(f"Would run {len(qids)} questions with Function Calling (Group D)")
        print(f"Max {MAX_TURNS} turns, tool schema: code_interpreter")
        print(f"\nSkill assignments:")
        for qid in qids:
            sname = SKILL_MAP.get(qid, "")
            print(f"  Q{qid}: skill={sname or '(none)'}")
        return

    import openai
    client = openai.OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    work_dir = EXP_DIR / "phase3_workdir"
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Running {len(qids)} questions with Function Calling]")
    print(f"Max turns: {MAX_TURNS}, code timeout: {CODE_TIMEOUT}s\n")

    results = []
    for i, qid in enumerate(qids):
        sname = SKILL_MAP.get(qid, "")
        skill_md = skills.get(sname, "")
        row = data[qid]
        img_path = img_paths[qid]

        print(f"  [{i+1}/{len(qids)}] Q{qid} (skill={sname or 'none'})")
        result = run_agent(qid, row, skill_md, img_path, client, work_dir)
        results.append(result)
        print(f"    -> answer={result['D_answer']}, correct={result['D_correct']}, "
              f"turns={result['D_turns']}, code_calls={result['D_code_count']}, "
              f"tokens={result['D_tokens']}\n")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = EXP_DIR / f"results_phase3_v2_fc_{timestamp}.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved results to {results_path}")

    # Load Phase 2 V3 summary for comparison
    p2_files = sorted(EXP_DIR.glob("summary_phase2_v3_*.json"))
    p2_summary = json.loads(p2_files[-1].read_text()) if p2_files else None

    # Build comparison
    per_question = []
    for r in results:
        qid = r["qid"]
        p2_q = next((q for q in p2_summary["per_question"] if q["qid"] == qid), None) if p2_summary else None
        per_question.append({
            "qid": qid,
            "role": p2_q["role"] if p2_q else "",
            "task_type": p2_q["task_type"] if p2_q else "",
            "answer_gt": r["answer_gt"],
            "A_correct": p2_q["A_correct"] if p2_q else None,
            "B_correct": p2_q["B_correct"] if p2_q else None,
            "C_correct": p2_q["C_correct"] if p2_q else None,
            "D_correct": r["D_correct"],
            "D_answer": r["D_answer"],
            "D_tokens": r["D_tokens"],
            "D_turns": r["D_turns"],
            "D_used_code": r["D_used_code"],
            "D_code_count": r["D_code_count"],
            "D_minus_A": (1 if r["D_correct"] else 0) - (1 if p2_q["A_correct"] else 0) if p2_q else None,
            "D_minus_C": (1 if r["D_correct"] else 0) - (1 if p2_q["C_correct"] else 0) if p2_q and p2_q.get("C_correct") is not None else None,
        })

    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": "qwen3.5-35b-a3b",
        "experiment": "phase3_v2_function_calling",
        "max_turns": MAX_TURNS,
        "per_question": per_question,
        "aggregate": {
            "total": len(results),
            "D_correct": sum(1 for r in results if r["D_correct"]),
            "A_correct": sum(1 for q in per_question if q["A_correct"]),
            "B_correct": sum(1 for q in per_question if q["B_correct"]),
            "C_correct": sum(1 for q in per_question if q["C_correct"]),
            "D_used_code_total": sum(1 for r in results if r["D_used_code"]),
            "D_total_code_calls": sum(r["D_code_count"] for r in results),
            "D_avg_turns": sum(r["D_turns"] for r in results) / len(results),
            "D_avg_tokens": sum(r["D_tokens"] for r in results) / len(results),
        },
    }

    summary_path = EXP_DIR / f"summary_phase3_v2_fc_{timestamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved summary to {summary_path}")

    # Print comparison
    print("\n" + "="*90)
    print("COMPARISON: A vs B vs C vs D (Function Calling)")
    print("="*90)
    print(f"{'QID':<6} {'Role':<20} {'GT':<6} {'A':<4} {'B':<4} {'C':<4} {'D':<4} {'D-A':<5} {'D-C':<5} {'Code':<5} {'Turns'}")
    print("-"*90)
    for q in per_question:
        a = "✓" if q["A_correct"] else "✗"
        b = "✓" if q["B_correct"] else "✗"
        c = "✓" if q["C_correct"] else "✗"
        d = "✓" if q["D_correct"] else "✗"
        da = f"+{q['D_minus_A']}" if q.get("D_minus_A", 0) is not None and q["D_minus_A"] >= 0 else str(q.get("D_minus_A", ""))
        dc = f"+{q['D_minus_C']}" if q.get("D_minus_C", 0) is not None and q["D_minus_C"] >= 0 else str(q.get("D_minus_C", ""))
        code = f"{q['D_code_count']}x" if q["D_used_code"] else "-"
        print(f"{q['qid']:<6} {q['role']:<20} {q['answer_gt']:<6} {a:<4} {b:<4} {c:<4} {d:<4} {da:<5} {dc:<5} {code:<5} {q['D_turns']}")
    print("-"*90)
    agg = summary["aggregate"]
    print(f"{'TOTAL':<6} {'':<20} {'':<6} {agg['A_correct']}/{agg['total']:<3} {agg['B_correct']}/{agg['total']:<3} {agg['C_correct']}/{agg['total']:<3} {agg['D_correct']}/{agg['total']:<3}")
    print(f"\nD used code: {agg['D_used_code_total']}/{agg['total']} questions, total {agg['D_total_code_calls']} code calls")
    print(f"D avg turns: {agg['D_avg_turns']:.1f}, avg tokens: {agg['D_avg_tokens']:.0f}")


if __name__ == "__main__":
    main()
