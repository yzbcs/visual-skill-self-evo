"""
Exp1 v5: 模型 + 裸工具（无策略）

给模型工具定义，通过 function calling 让模型自己决定：
  - 调什么工具
  - 参数怎么传
  - 调几次
  - 什么时候停止

不加任何策略指导、不加 "the" 提示、不固定工具组合。
目的：对比 v2（有策略）vs v5（无策略），量化技能的增量。
"""

import json
import base64
import re
import time
import sys
from pathlib import Path
from io import BytesIO

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_from_disk
from utils.qwen_client import QwenClient
from tools import setup_tools

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/wrong_answers/vstarbench.jsonl")
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen3-vl-flash"
MAX_TURNS = 8  # 最多 8 轮工具调用

# 工具定义（OpenAI function calling 格式）
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "detect_objects",
            "description": "Detect objects in the image using GroundingDINO. Returns bounding boxes [x1,y1,x2,y2] and confidence scores.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Text description of objects to detect. E.g. 'cat', 'red car', 'person with hat'"
                    },
                    "box_threshold": {
                        "type": "number",
                        "description": "Confidence threshold for detection boxes (0.0-1.0)",
                        "default": 0.35
                    },
                    "text_threshold": {
                        "type": "number",
                        "description": "Text matching threshold (0.0-1.0)",
                        "default": 0.25
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_color_dominant",
            "description": "Find the dominant color in a region of the image. Returns color name, RGB, HSV, hex.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Region [x1, y1, x2, y2] to analyze"
                    }
                },
                "required": ["region"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_positions",
            "description": "Compare horizontal/vertical positions of two objects by their bounding boxes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_a": {
                        "type": "object",
                        "description": "Object A: {bbox: [x1,y1,x2,y2], name: 'label'}"
                    },
                    "object_b": {
                        "type": "object",
                        "description": "Object B: {bbox: [x1,y1,x2,y2], name: 'label'}"
                    },
                    "dimension": {
                        "type": "string",
                        "enum": ["horizontal", "vertical", "both"],
                        "default": "horizontal"
                    }
                },
                "required": ["object_a", "object_b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "crop",
            "description": "Crop a region of the image and return the cropped image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Region [x1, y1, x2, y2] to crop"
                    },
                    "padding_ratio": {
                        "type": "number",
                        "description": "Padding ratio (0.0-0.5)",
                        "default": 0.1
                    }
                },
                "required": ["region"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "count_objects",
            "description": "Count objects of a given type in the image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Object description to count"
                    }
                },
                "required": ["query"]
            }
        }
    },
]


def img_to_b64(pil_img):
    from PIL import Image
    buf = BytesIO()
    pil_img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_letter(text):
    match = re.search(r'\b([A-E])\b', text.strip().upper())
    return match.group(1) if match else text.strip()[:1].upper()


def main():
    print("=" * 60)
    print("Exp1 v5: Model + Raw Tools (No Strategy)")
    print("=" * 60)

    ds = load_from_disk(str(VS_DATASET))
    ds_map = {str(r["question_id"]): r for r in ds}

    wrong_ids = []
    with open(WRONG_ANSWERS) as f:
        for line in f:
            wrong_ids.append(str(json.loads(line)["question_id"]))
    wrong_ids.sort(key=lambda x: int(x))
    print(f"Total: {len(wrong_ids)} questions")

    # 初始化工具注册表（用于执行工具调用）
    registry = setup_tools(device="cuda")
    client = QwenClient(model=MODEL)
    print(f"Model: {MODEL}, Max tool turns: {MAX_TURNS}\n")

    all_results = []

    for qid in wrong_ids:
        record = ds_map[qid]
        question_text = record["text"]
        ground_truth = record["label"]
        cat = record["category"]
        pil_img = record["image"].convert("RGB")
        image_b64 = img_to_b64(pil_img)

        # ── Baseline ──
        t0 = time.time()
        msgs_base = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": question_text},
        ]}]
        resp_base = client.chat(msgs_base, temperature=0.0, max_tokens=128)
        baseline_pred = extract_letter(resp_base.get("content", ""))
        baseline_correct = baseline_pred == ground_truth
        bl_time = time.time() - t0

        # ── ReAct: 模型自己调工具 ──
        t0 = time.time()
        system_prompt = (
            "You are a visual reasoning assistant with access to tools for analyzing images. "
            "Use the tools to help answer the question. You can call tools multiple times. "
            "When you have enough information, provide your final answer as a single letter (A, B, C, D, or E)."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": question_text},
            ]},
        ]

        tool_calls_log = []
        final_pred = ""
        enhanced_correct = False

        for turn in range(MAX_TURNS):
            resp = client.chat(messages, tools=TOOL_DEFINITIONS, temperature=0.0, max_tokens=2048)

            # 如果没有 tool_calls，模型给出了最终答案
            if "tool_calls" not in resp or not resp.get("tool_calls"):
                final_pred = extract_letter(resp.get("content", ""))
                break

            # 追加 assistant 消息
            messages.append(resp)

            # 执行每个 tool call
            for tc in resp["tool_calls"]:
                func = tc["function"]
                name = func["name"]
                args = json.loads(func["arguments"]) if isinstance(func["arguments"], str) else func["arguments"]

                tool_calls_log.append({"turn": turn + 1, "tool": name, "args": args})

                # 执行工具
                try:
                    if name == "detect_objects":
                        r = registry.call("detect_objects", image=image_b64,
                                          query=args.get("query", ""),
                                          box_threshold=args.get("box_threshold", 0.35),
                                          text_threshold=args.get("text_threshold", 0.25))
                        result_str = json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}"
                    elif name == "find_color_dominant":
                        r = registry.call("find_color_dominant", image=image_b64, region=args.get("region", []))
                        result_str = json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}"
                    elif name == "compare_positions":
                        r = registry.call("compare_positions", image=image_b64,
                                          object_a=args.get("object_a", {}),
                                          object_b=args.get("object_b", {}),
                                          dimension=args.get("dimension", "horizontal"))
                        result_str = json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}"
                    elif name == "crop":
                        r = registry.call("crop", image=image_b64,
                                          region=args.get("region", []),
                                          padding_ratio=args.get("padding_ratio", 0.1))
                        result_str = f"Cropped region {args.get('region')}, size={r.result.get('original_size')}" if r.success else f"Error: {r.error}"
                    elif name == "count_objects":
                        r = registry.call("count_objects", image=image_b64, query=args.get("query", ""))
                        result_str = json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}"
                    else:
                        result_str = f"Unknown tool: {name}"
                except Exception as e:
                    result_str = f"Execution error: {e}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{turn}"),
                    "content": result_str,
                })

        react_time = time.time() - t0

        if not final_pred:
            # 如果循环结束还没答案，从最后一条消息提取
            last_content = messages[-1].get("content", "") if messages else ""
            final_pred = extract_letter(last_content)

        enhanced_correct = final_pred == ground_truth

        if not baseline_correct and enhanced_correct: status = "HELPED"
        elif baseline_correct and not enhanced_correct: status = "HURT"
        elif baseline_correct and enhanced_correct: status = "BOTH_OK"
        else: status = "BOTH_WRONG"

        sb = "O" if baseline_correct else "X"
        se = "O" if enhanced_correct else "X"
        print(f"ID={qid:>3} [{cat:<20}] GT={ground_truth} base={baseline_pred}({sb}) "
              f"react={final_pred}({se}) {status}  turns={len(tool_calls_log)}  time={react_time:.1f}s")

        all_results.append({
            "question_id": qid, "category": cat, "ground_truth": ground_truth,
            "baseline_pred": baseline_pred, "baseline_correct": baseline_correct,
            "enhanced_pred": final_pred, "enhanced_correct": enhanced_correct,
            "status": status, "tool_calls": tool_calls_log,
            "react_elapsed": round(react_time, 1), "num_tool_calls": len(tool_calls_log),
        })

    # Summary
    total = len(all_results)
    b_ok = sum(1 for r in all_results if r["baseline_correct"])
    e_ok = sum(1 for r in all_results if r["enhanced_correct"])
    helped = sum(1 for r in all_results if r["status"] == "HELPED")
    hurt = sum(1 for r in all_results if r["status"] == "HURT")

    print(f"\n{'=' * 60}")
    print(f"COMPARISON")
    print(f"{'=' * 60}")
    print(f"Baseline (no tools):       {b_ok}/{total} = {b_ok/total*100:.1f}%")
    print(f"ReAct (raw tools, no skill): {e_ok}/{total} = {e_ok/total*100:.1f}%")
    print(f"v2 (tools + skill):         16/39 = 41.0%")
    print(f"Helped: {helped}  Hurt: {hurt}  Net: {helped-hurt}")

    for cat in ["direct_attributes", "relative_position"]:
        cr = [r for r in all_results if r["category"] == cat]
        cb = sum(1 for r in cr if r["baseline_correct"])
        ce = sum(1 for r in cr if r["enhanced_correct"])
        print(f"[{cat}] {len(cr)}q: baseline={cb}/{len(cr)} react={ce}/{len(cr)}")

    with open(OUTPUT_DIR / "full_39_v5_react.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {OUTPUT_DIR / 'full_39_v5_react.json'}")


if __name__ == "__main__":
    main()
