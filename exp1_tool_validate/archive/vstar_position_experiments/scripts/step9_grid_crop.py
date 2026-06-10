"""
Exp1 Step9: Grid Crop 技能实验

核心思路：不用 detect_objects，用 grid_crop 把图切成网格放大，
让 VLM 自己在裁剪图中找目标物体并判断属性。
"""

import json
import base64
import re
import time
import sys
import gc
from pathlib import Path
from io import BytesIO

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_from_disk
from tools import setup_tools
from utils.qwen_client import QwenClient

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/../../../data/wrong_answers/vstarbench.jsonl")
SKILLS_DIR = Path(__file__).parent / "skills"
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen3-vl-flash"
MAX_TURNS = 6

# 工具定义 — 只暴露 grid_crop + crop（zoom in 用）
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "grid_crop",
            "description": "Divide the image into a grid and return each cell as a cropped, enlarged image. Use this to see small objects more clearly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rows": {"type": "integer", "description": "Number of rows (vertical splits)", "default": 2},
                    "cols": {"type": "integer", "description": "Number of columns (horizontal splits)", "default": 2},
                    "overlap": {"type": "number", "description": "Overlap ratio between cells (0.0-0.3)", "default": 0.1}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "crop",
            "description": "Crop a specific region of the image and enlarge it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Region to crop [x1, y1, x2, y2]"
                    },
                    "padding_ratio": {"type": "number", "default": 0.1}
                },
                "required": ["region"]
            }
        }
    },
]


def img_to_b64(pil_img):
    buf = BytesIO()
    pil_img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_letter(text):
    match = re.search(r'\b([A-E])\b', text.strip().upper())
    return match.group(1) if match else text.strip()[:1].upper()


def parse_question(text):
    m = re.match(r'Is\s+(.+?)\s+on\s+the\s+left\s+or\s+right\s+side\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "position"
    m = re.match(r'What\s+is\s+the\s+color\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "color"
    m = re.match(r'What\s+is\s+the\s+material\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "material"
    m = re.match(r'What\s+is\s+the\s+pose\s+of\s+(.+?)\s*[\?|]', text)
    if m: return "pose"
    m = re.match(r'How\s+many\s+(.+?)\s*[\?|]', text)
    if m: return "count"
    return "unknown"


def load_skill(qtype):
    """根据题型加载技能文档"""
    skill_map = {
        "position": "grid_crop_position.md",
        "color": "no_tool_trust_self.md",
        "material": "no_tool_trust_self.md",
        "pose": "no_tool_trust_self.md",
        "count": "no_tool_trust_self.md",
    }
    skill_file = skill_map.get(qtype)
    if not skill_file:
        return ""
    return (SKILLS_DIR / skill_file).read_text()


def execute_tool(registry, image_b64, name, args):
    """执行工具，返回 (结果文本, 裁剪图列表)"""
    crops = []
    try:
        if name == "grid_crop":
            r = registry.call("grid_crop", image=image_b64,
                              rows=args.get("rows", 2),
                              cols=args.get("cols", 2),
                              overlap=args.get("overlap", 0.1))
            if r.success:
                cells = r.result.get("cells", [])
                for cell in cells:
                    crops.append({
                        "b64": cell["image"],
                        "label": f"row {cell['row']}, col {cell['col']} — bbox {cell['bbox']}"
                    })
                grid_info = r.result.get("grid_size", (0, 0))
                return (f"Grid {grid_info[0]}x{grid_info[1]}, {len(cells)} cells generated.", crops)

        elif name == "crop":
            r = registry.call("crop", image=image_b64,
                              region=args.get("region", []),
                              padding_ratio=args.get("padding_ratio", 0.1))
            if r.success:
                return (json.dumps(r.result, ensure_ascii=False), crops)

        else:
            return (f"Unknown tool: {name}", crops)

        return (json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}", crops)
    except Exception as e:
        return (f"Execution error: {e}", crops)


def main():
    print("=" * 60)
    print("Exp1 Step9: Grid Crop 技能实验")
    print("=" * 60)

    wrong_ids = []
    with open(WRONG_ANSWERS) as f:
        for line in f:
            wrong_ids.append(str(json.loads(line)["question_id"]))
    wrong_ids.sort(key=lambda x: int(x))
    wrong_id_set = set(wrong_ids)
    print(f"Total: {len(wrong_ids)} questions")

    ds = load_from_disk(str(VS_DATASET))
    ds_map = {}
    for r in ds:
        qid = str(r["question_id"])
        if qid in wrong_id_set:
            ds_map[qid] = {
                "text": r["text"],
                "label": r["label"],
                "category": r["category"],
                "image": r["image"].convert("RGB"),
            }
    del ds
    gc.collect()
    print(f"Extracted {len(ds_map)} records, dataset freed")

    registry = setup_tools(device="cpu")
    client = QwenClient(model=MODEL)
    print(f"Model: {MODEL}, Max turns: {MAX_TURNS}\n")

    import os, psutil
    proc = psutil.Process(os.getpid())

    all_results = []

    # 支持 --ids 4,15,23 只跑指定题
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=str, default=None, help="Comma-separated question IDs to run (default: all)")
    ap.add_argument("--debug", action="store_true", help="Print full VLM responses")
    args_cli = ap.parse_args()

    if args_cli.ids:
        run_ids = [x.strip() for x in args_cli.ids.split(",")]
        wrong_ids = [x for x in wrong_ids if x in run_ids]
        print(f"Filtered to {len(wrong_ids)} questions: {wrong_ids}")

    for qi, qid in enumerate(wrong_ids):
        record = ds_map[qid]
        question_text = record["text"]
        ground_truth = record["label"]
        cat = record["category"]
        qtype = parse_question(question_text)
        pil_img = record["image"]
        image_b64 = img_to_b64(pil_img)
        del pil_img

        # ── Baseline ──
        msgs_base = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": question_text},
        ]}]
        resp_base = client.chat(msgs_base, temperature=0.0, max_tokens=128)
        baseline_pred = extract_letter(resp_base.get("content", ""))
        baseline_correct = baseline_pred == ground_truth
        del msgs_base

        # ── Grid Crop ReAct ──
        t0 = time.time()
        skill_text = load_skill(qtype)

        system_prompt = (
            f"You are a visual reasoning assistant.\n\n"
            f"问题：{question_text}\n\n"
            f"## 技能指导\n\n{skill_text}\n\n"
            f"- 最终答案只输出选项字母 (A, B, C, D, or E)。\n"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": "请分析这张图像并回答问题。"},
            ]},
        ]

        tool_calls_log = []
        final_pred = ""

        for turn in range(MAX_TURNS):
            resp = client.chat(messages, tools=TOOL_DEFINITIONS, temperature=0.0, max_tokens=2048)

            if "tool_calls" not in resp or not resp.get("tool_calls"):
                final_pred = extract_letter(resp.get("content", ""))
                if args_cli.debug:
                    print(f"  [turn {turn}] VLM final: {resp.get('content', '')[:200]}")
                break

            if args_cli.debug:
                print(f"  [turn {turn}] VLM reasoning: {resp.get('content', '')[:300]}")

            messages.append(resp)

            for tc in resp["tool_calls"]:
                func = tc["function"]
                name = func["name"]
                try:
                    args = json.loads(func["arguments"]) if isinstance(func["arguments"], str) else func["arguments"]
                except json.JSONDecodeError:
                    args = {}

                tool_calls_log.append({"turn": turn + 1, "tool": name, "args": args})
                result_str, crops = execute_tool(registry, image_b64, name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{turn}"),
                    "content": result_str,
                })

                # 裁剪图回传给 VLM
                if crops:
                    content = []
                    for i, c in enumerate(crops):
                        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{c['b64']}"}})
                    labels = "\n".join(f"  图{i+1}: {c['label']}" for i, c in enumerate(crops))
                    content.append({"type": "text", "text": f"以下是网格裁剪图:\n{labels}"})
                    messages.append({"role": "user", "content": content})

        skill_time = time.time() - t0

        if not final_pred:
            last = messages[-1].get("content", "") if messages else ""
            if isinstance(last, list):
                last = " ".join(p.get("text", "") for p in last if isinstance(p, dict))
            final_pred = extract_letter(last)

        skill_correct = final_pred == ground_truth

        if not baseline_correct and skill_correct: status = "HELPED"
        elif baseline_correct and not skill_correct: status = "HURT"
        elif baseline_correct and skill_correct: status = "BOTH_OK"
        else: status = "BOTH_WRONG"

        sb = "O" if baseline_correct else "X"
        se = "O" if skill_correct else "X"
        print(f"ID={qid:>3} [{qtype:<8}] [{cat:<20}] GT={ground_truth} base={baseline_pred}({sb}) "
              f"grid={final_pred}({se}) {status}  calls={len(tool_calls_log)}  {skill_time:.1f}s")

        all_results.append({
            "question_id": qid, "category": cat, "ground_truth": ground_truth,
            "qtype": qtype,
            "baseline_pred": baseline_pred, "baseline_correct": baseline_correct,
            "skill_pred": final_pred, "skill_correct": skill_correct,
            "status": status, "tool_calls": tool_calls_log,
            "num_calls": len(tool_calls_log),
            "elapsed": round(skill_time, 1),
        })

        del messages, image_b64, tool_calls_log
        gc.collect()

    # Summary
    total = len(all_results)
    b_ok = sum(1 for r in all_results if r["baseline_correct"])
    s_ok = sum(1 for r in all_results if r["skill_correct"])
    helped = sum(1 for r in all_results if r["status"] == "HELPED")
    hurt = sum(1 for r in all_results if r["status"] == "HURT")
    total_calls = sum(r["num_calls"] for r in all_results)

    print(f"\n{'=' * 60}")
    print(f"COMPARISON")
    print(f"{'=' * 60}")
    print(f"Baseline (no tools):          {b_ok}/{total} = {b_ok/total*100:.1f}%")
    print(f"Step9 Grid Crop:              {s_ok}/{total} = {s_ok/total*100:.1f}%  ({total_calls} tool calls)")
    print(f"Helped: {helped}  Hurt: {hurt}  Net: {helped-hurt}")

    for qtype in ["color", "position", "material", "pose", "count"]:
        cr = [r for r in all_results if r["qtype"] == qtype]
        if not cr: continue
        cb = sum(1 for r in cr if r["baseline_correct"])
        cs = sum(1 for r in cr if r["skill_correct"])
        calls = sum(r["num_calls"] for r in cr)
        print(f"[{qtype}] {len(cr)}q: baseline={cb}/{len(cr)} grid={cs}/{len(cr)} calls={calls}")

    with open(OUTPUT_DIR / "full_39_step9_grid_crop.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {OUTPUT_DIR / 'full_39_step9_grid_crop.json'}")


if __name__ == "__main__":
    main()
