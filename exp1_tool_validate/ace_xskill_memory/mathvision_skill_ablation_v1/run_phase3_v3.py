#!/usr/bin/env python3
"""
run_phase3_v3.py — Phase 3 V3: Jupyter kernel + code template skills + Function Calling.

Fixes from V2:
1. Jupyter kernel with state persistence (not subprocess)
2. Skills now contain runnable code templates (model copies, not writes from scratch)
3. Image auto-injected as original_image variable
"""
import os, json, re, sys, argparse, base64, io, uuid
from datetime import datetime
from pathlib import Path
from datasets import load_from_disk
from PIL import Image

for k in ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy"]:
    os.environ.pop(k, None)

EXP_DIR = Path(__file__).parent
SKILLS_DIR = EXP_DIR / "skills"
DATASET_PATH = "/home/sun/image_skill_thinker/data/benchmarks/mathvision-mini/"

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
- You MUST provide your final answer using complete <answer>...</answer> tags!
- The input image is pre-loaded as `original_image` (PIL Image). You can also use `original_image_array` (numpy array).
- Use the code templates from the skill if provided. Adapt them to the current problem."""

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "code_interpreter",
            "description": "Execute Python code. Image is pre-loaded as `original_image` (PIL) and `original_image_array` (numpy). Variables persist across calls. Packages: PIL, NumPy, OpenCV, matplotlib.",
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

SKILL_INJECTION_HEADER = """Here are practical experiences and skills for tool-based visual reasoning:

<skill>
{skill_content}
</skill>

You can use it as reference if it is relevant to help you solve the problem. You can also have your own ideas or other approaches.
"""


def load_skills():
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

## Workflow
1. Identify all nodes/vertices from the image.
2. Identify all edges/connections between nodes.
3. For complete graph: expected edges = C(n, 2) = n*(n-1)/2.
4. Compare actual edges with expected to find missing ones.

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
"""
    return skills


def normalize_answer(raw):
    if not raw:
        return ""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", raw, re.DOTALL | re.IGNORECASE)
    if m:
        ans = m.group(1).strip()
        m2 = re.search(r"([A-Z0-9]+)", ans)
        return m2.group(1).upper() if m2 else ans.upper()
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


def run_agent(qid, row, skill_md, client, kernel_interp):
    question = row["question"]
    options = row["options"] if row["options"] else []
    ans_gt = str(row["answer"])

    q = question.replace("<image1>", "").strip()
    options_block = ""
    if options:
        opt_lines = "\n".join(f"  ({chr(65+i)}) {o}" for i, o in enumerate(options))
        options_block = f"\n{opt_lines}\n"

    system_prompt = SYSTEM_PROMPT_BASE
    if skill_md:
        system_prompt = SKILL_INJECTION_HEADER.format(skill_content=skill_md) + "\n" + system_prompt

    # Prepare image
    img = row["decoded_image"]
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    user_content = f"{q}{options_block}\nPlease solve this step by step. Use tools when helpful."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": user_content},
        ]},
    ]

    # Load image into kernel
    kernel_interp.load_image(img, "original_image")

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

        tool_calls = choice.message.tool_calls
        text_content = choice.message.content or ""

        if tool_calls:
            tc = tool_calls[0]
            tool_name = tc.function.name
            tool_call_id = tc.id

            # Parse arguments robustly
            raw_args = tc.function.arguments
            try:
                tool_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                tool_args = {"code": raw_args if isinstance(raw_args, str) else str(raw_args)}

            print(f"tool_call: {tool_name} ", end="", flush=True)

            if tool_name == "code_interpreter":
                code = tool_args.get("code", "")
                exec_output = kernel_interp.execute(code)
                print(f"({len(code)} chars) -> {exec_output[:80]}...")

                messages.append({
                    "role": "assistant",
                    "content": text_content,
                    "tool_calls": [{
                        "id": tool_call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps({"code": code[:500]})}
                    }]
                })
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
                    "exec_success": "ERROR" not in exec_output[:20],
                    "tokens": usage,
                })
            else:
                messages.append({
                    "role": "assistant",
                    "content": text_content,
                    "tool_calls": [{
                        "id": tool_call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps(tool_args)}
                    }]
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": f"Error: Unknown tool '{tool_name}'"
                })
                all_turns.append({"turn": turn_idx+1, "error": f"Unknown: {tool_name}"})
        else:
            print(f"no tool. tokens={usage}")
            messages.append({"role": "assistant", "content": text_content})
            all_turns.append({"turn": turn_idx+1, "content": text_content[:500], "tokens": usage})

            if "<answer>" in text_content.lower() or "ANSWER:" in text_content.upper():
                break

    # Extract final answer
    full_text = ""
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            full_text = msg["content"] + " " + full_text
            break
    for t in all_turns:
        if t.get("exec_output"):
            full_text += " " + t["exec_output"]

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
        "D_code_success": sum(1 for t in all_turns if t.get("exec_success")),
        "turns_detail": all_turns,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 3 V3: Jupyter kernel + code template skills.")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--qids", nargs="+", default=None)
    args = parser.parse_args()

    qids = args.qids or ALL_QIDS

    print("Loading data...")
    ds = load_from_disk(DATASET_PATH)
    data = {str(ds[i]["id"]): ds[i] for i in range(ds.num_rows)}
    skills = load_skills()

    if not args.run:
        print("\n[dry-run]")
        print(f"Would run {len(qids)} questions (Jupyter kernel + FC + code templates)")
        for qid in qids:
            sname = SKILL_MAP.get(qid, "")
            has_template = "```python" in skills.get(sname, "")
            print(f"  Q{qid}: skill={sname or 'none'} code_template={has_template}")
        return

    import openai
    client = openai.OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    from kernel_code_interp import KernelCodeInterpreter

    print(f"\n[Running {len(qids)} questions — Jupyter kernel + FC + code templates]\n")

    results = []
    for i, qid in enumerate(qids):
        sname = SKILL_MAP.get(qid, "")
        skill_md = skills.get(sname, "")
        row = data[qid]

        print(f"  [{i+1}/{len(qids)}] Q{qid} (skill={sname or 'none'})")

        # Fresh kernel for each question
        ki = KernelCodeInterpreter(timeout=30)
        ki.start()

        result = run_agent(qid, row, skill_md, client, ki)
        results.append(result)

        ki.shutdown()

        code_ok = result.get("D_code_success", 0)
        code_total = result.get("D_code_count", 0)
        print(f"    -> answer={result['D_answer']}, correct={result['D_correct']}, "
              f"turns={result['D_turns']}, code={code_ok}/{code_total} ok, "
              f"tokens={result['D_tokens']}\n")

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = EXP_DIR / f"results_phase3_v3_{timestamp}.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Comparison
    p2_files = sorted(EXP_DIR.glob("summary_phase2_v3_*.json"))
    p2_summary = json.loads(p2_files[-1].read_text()) if p2_files else None

    per_question = []
    for r in results:
        qid = r["qid"]
        p2_q = next((q for q in p2_summary["per_question"] if q["qid"] == qid), None) if p2_summary else None
        per_question.append({
            "qid": qid,
            "role": p2_q["role"] if p2_q else "",
            "answer_gt": r["answer_gt"],
            "A_correct": p2_q["A_correct"] if p2_q else None,
            "B_correct": p2_q["B_correct"] if p2_q else None,
            "C_correct": p2_q["C_correct"] if p2_q else None,
            "D_correct": r["D_correct"],
            "D_answer": r["D_answer"],
            "D_turns": r["D_turns"],
            "D_used_code": r["D_used_code"],
            "D_code_count": r["D_code_count"],
            "D_code_success": r.get("D_code_success", 0),
            "D_minus_A": (1 if r["D_correct"] else 0) - (1 if p2_q["A_correct"] else 0) if p2_q else None,
            "D_minus_C": (1 if r["D_correct"] else 0) - (1 if p2_q["C_correct"] else 0) if p2_q and p2_q.get("C_correct") is not None else None,
        })

    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": "qwen3.5-35b-a3b",
        "experiment": "phase3_v3_jupyter_code_templates",
        "per_question": per_question,
        "aggregate": {
            "total": len(results),
            "D_correct": sum(1 for r in results if r["D_correct"]),
            "A_correct": sum(1 for q in per_question if q["A_correct"]),
            "B_correct": sum(1 for q in per_question if q["B_correct"]),
            "C_correct": sum(1 for q in per_question if q["C_correct"]),
            "D_used_code": sum(1 for r in results if r["D_used_code"]),
            "D_total_code_calls": sum(r["D_code_count"] for r in results),
            "D_total_code_success": sum(r.get("D_code_success", 0) for r in results),
            "D_avg_turns": sum(r["D_turns"] for r in results) / len(results),
        },
    }

    summary_path = EXP_DIR / f"summary_phase3_v3_{timestamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved to {results_path} and {summary_path}")

    # Print table
    print("\n" + "="*95)
    print("COMPARISON: A vs B vs C vs D (Jupyter + Code Templates)")
    print("="*95)
    print(f"{'QID':<6} {'Role':<20} {'GT':<5} {'A':<4} {'B':<4} {'C':<4} {'D':<4} {'D-A':<5} {'D-C':<5} {'Code':<8} {'Turns'}")
    print("-"*95)
    for q in per_question:
        a = "✓" if q["A_correct"] else "✗"
        b = "✓" if q["B_correct"] else "✗"
        c = "✓" if q["C_correct"] else "✗"
        d = "✓" if q["D_correct"] else "✗"
        da = f"+{q['D_minus_A']}" if q.get('D_minus_A',0) is not None and q["D_minus_A"] >= 0 else str(q.get("D_minus_A",""))
        dc = f"+{q['D_minus_C']}" if q.get('D_minus_C',0) is not None and q["D_minus_C"] >= 0 else str(q.get("D_minus_C",""))
        code = f"{q['D_code_success']}/{q['D_code_count']}" if q["D_used_code"] else "-"
        print(f"{q['qid']:<6} {q['role']:<20} {q['answer_gt']:<5} {a:<4} {b:<4} {c:<4} {d:<4} {da:<5} {dc:<5} {code:<8} {q['D_turns']}")
    print("-"*95)
    agg = summary["aggregate"]
    print(f"{'TOTAL':<6} {'':<20} {'':<5} {agg['A_correct']}/{agg['total']:<3} {agg['B_correct']}/{agg['total']:<3} {agg['C_correct']}/{agg['total']:<3} {agg['D_correct']}/{agg['total']:<3}")
    print(f"\nCode: {agg['D_total_code_success']}/{agg['D_total_code_calls']} successful ({100*agg['D_total_code_success']//max(agg['D_total_code_calls'],1)}%)")


if __name__ == "__main__":
    main()
