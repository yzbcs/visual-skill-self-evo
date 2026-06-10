"""
Exp1 v6: 技能引导的工具调用

和 step5 一样的 ReAct 循环，唯一区别是 system prompt 注入技能文档。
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
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/wrong_answers/vstarbench.jsonl")
SKILLS_DIR = Path(__file__).parent / "skills"
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen3-vl-flash"
MAX_TURNS = 8

# 工具定义（和 step5 一致）
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "detect_objects",
            "description": "Detect objects in the image using GroundingDINO. Returns bounding boxes [x1,y1,x2,y2] and confidence scores.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text description of objects to detect."},
                    "box_threshold": {"type": "number", "description": "Confidence threshold (0.0-1.0)", "default": 0.35},
                    "text_threshold": {"type": "number", "description": "Text matching threshold (0.0-1.0)", "default": 0.25}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_color_dominant",
            "description": "Find the dominant color in a region. Returns color name, RGB, HSV, hex.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {"type": "array", "items": {"type": "number"}, "description": "Region [x1,y1,x2,y2]"}
                },
                "required": ["region"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_positions",
            "description": "Compare positions of two objects by bounding boxes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_a": {"type": "object", "description": "{bbox: [x1,y1,x2,y2], name: 'label'}"},
                    "object_b": {"type": "object", "description": "{bbox: [x1,y1,x2,y2], name: 'label'}"},
                    "dimension": {"type": "string", "enum": ["horizontal", "vertical", "both"], "default": "horizontal"}
                },
                "required": ["object_a", "object_b"]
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
                    "query": {"type": "string", "description": "Object description to count"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "crop",
            "description": "Crop a region of the image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {"type": "array", "items": {"type": "number"}, "description": "[x1,y1,x2,y2]"},
                    "padding_ratio": {"type": "number", "default": 0.1}
                },
                "required": ["region"]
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
    """根据题型加载技能文档。属性题（color/material/pose）不注入技能，让模型自己判断。"""
    skill_map = {
        "position": "position_left_right.md",
        "color": "no_tool_trust_self.md",
        "material": "no_tool_trust_self.md",
        "pose": "no_tool_trust_self.md",
        "count": "count_objects.md",
    }
    skill_file = skill_map.get(qtype)
    if not skill_file:
        return ""
    guide = (SKILLS_DIR / "tool_query_guide.md").read_text()
    skill = (SKILLS_DIR / skill_file).read_text()
    if skill_file == "no_tool_trust_self.md":
        return skill
    return f"{guide}\n\n---\n\n{skill}"


def execute_tool(registry, image_b64, name, args):
    """执行工具，返回 (结果文本, 裁剪图列表)

    裁剪图列表: [{"b64": ..., "label": "..."}, ...]
    """
    crops = []
    try:
        if name == "detect_objects":
            r = registry.call("detect_objects", image=image_b64,
                              query=args.get("query", ""),
                              box_threshold=args.get("box_threshold", 0.35),
                              text_threshold=args.get("text_threshold", 0.25))
            if r.success:
                # 为每个检测到的物体生成裁剪图
                from tools.utils import decode_image, crop_image, clamp_bbox, encode_image
                img_np = decode_image(image_b64)
                h, w = img_np.shape[:2]
                for obj in r.result.get("objects", []):
                    bbox = obj.get("bbox", [])
                    if len(bbox) == 4:
                        bbox = clamp_bbox(bbox, w, h)
                        region_img = crop_image(img_np, bbox, padding_ratio=0.1)
                        crop_b64 = encode_image(region_img)
                        rw, rh = int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
                        crops.append({"b64": crop_b64, "label": f"{obj.get('label','?')} ({rw}×{rh}px, conf={obj.get('confidence',0)})"})
                del img_np
            return (json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}", crops)

        elif name == "find_color_dominant":
            r = registry.call("find_color_dominant", image=image_b64, region=args.get("region", []))
            if r.success:
                region = args.get("region", [])
                if len(region) == 4:
                    from tools.utils import decode_image, crop_image, clamp_bbox, encode_image
                    img_np = decode_image(image_b64)
                    h, w = img_np.shape[:2]
                    region = clamp_bbox(region, w, h)
                    region_img = crop_image(img_np, region, padding_ratio=0.15)
                    crop_b64 = encode_image(region_img)
                    rw, rh = int(region[2] - region[0]), int(region[3] - region[1])
                    vlm_color = r.result.get("vlm_color", "?")
                    crops.append({"b64": crop_b64, "label": f"颜色分析区域 ({rw}×{rh}px) → VLM判断: {vlm_color}"})
                    del img_np
            return (json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}", crops)

        elif name == "compare_positions":
            r = registry.call("compare_positions", image=image_b64,
                              object_a=args.get("object_a", {}),
                              object_b=args.get("object_b", {}),
                              dimension=args.get("dimension", "horizontal"))
            if r.success:
                from tools.utils import decode_image, crop_image, clamp_bbox, encode_image
                img_np = decode_image(image_b64)
                h, w = img_np.shape[:2]
                for key in ["object_a", "object_b"]:
                    obj = args.get(key, {})
                    bbox = obj.get("bbox", []) if isinstance(obj, dict) else []
                    if len(bbox) == 4:
                        bbox = clamp_bbox(bbox, w, h)
                        region_img = crop_image(img_np, bbox, padding_ratio=0.1)
                        crop_b64 = encode_image(region_img)
                        label = obj.get("name", obj.get("label", key))
                        crops.append({"b64": crop_b64, "label": f"{label} ({key})"})
                del img_np
            return (json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}", crops)

        elif name == "count_objects":
            r = registry.call("count_objects", image=image_b64, query=args.get("query", ""))
            if r.success:
                from tools.utils import decode_image, crop_image, clamp_bbox, encode_image
                img_np = decode_image(image_b64)
                h, w = img_np.shape[:2]
                for obj in r.result.get("objects", [])[:5]:  # 最多展示 5 个
                    bbox = obj.get("bbox", [])
                    if len(bbox) == 4:
                        bbox = clamp_bbox(bbox, w, h)
                        region_img = crop_image(img_np, bbox, padding_ratio=0.1)
                        crop_b64 = encode_image(region_img)
                        crops.append({"b64": crop_b64, "label": f"{obj.get('label','?')} #{len(crops)+1}"})
                del img_np
            return (json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}", crops)

        elif name == "crop":
            r = registry.call("crop", image=image_b64,
                              region=args.get("region", []),
                              padding_ratio=args.get("padding_ratio", 0.1))
            return (json.dumps(r.result, ensure_ascii=False) if r.success else f"Error: {r.error}", crops)

        else:
            return (f"Unknown tool: {name}", crops)
    except Exception as e:
        return (f"Execution error: {e}", crops)


def main():
    print("=" * 60)
    print("Exp1 v6: Skill-Guided Tool Calling")
    print("=" * 60)

    # 先读 wrong_ids，再只从数据集中提取需要的 39 条，避免全量加载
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
    base_rss = proc.memory_info().rss / 1024 / 1024
    print(f"[MEM] 基础 RSS: {base_rss:.0f} MB\n")

    all_results = []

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
        t0 = time.time()
        msgs_base = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": question_text},
        ]}]
        resp_base = client.chat(msgs_base, temperature=0.0, max_tokens=128)
        baseline_pred = extract_letter(resp_base.get("content", ""))
        baseline_correct = baseline_pred == ground_truth
        del msgs_base

        # ── Skill-guided ReAct（和 step5 一样的循环，只多了技能文档） ──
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
                break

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

                # 如果工具产生了裁剪图，追加到消息让模型看到
                if crops:
                    content = []
                    for i, c in enumerate(crops):
                        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{c['b64']}"}})
                    labels = "\n".join(f"  图{i+1}: {c['label']}" for i, c in enumerate(crops))
                    content.append({"type": "text", "text": f"以下是工具处理的区域裁剪图:\n{labels}"})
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
        print(f"ID={qid:>3} [{cat:<20}] GT={ground_truth} base={baseline_pred}({sb}) "
              f"skill={final_pred}({se}) {status}  calls={len(tool_calls_log)}  {skill_time:.1f}s")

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

        cur_rss = proc.memory_info().rss / 1024 / 1024
        print(f"  [MEM] RSS: {cur_rss:.0f} MB (Δ={cur_rss-base_rss:+.0f} MB)")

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
    print(f"v6 Skill-guided:              {s_ok}/{total} = {s_ok/total*100:.1f}%  ({total_calls} tool calls)")
    print(f"Helped: {helped}  Hurt: {hurt}  Net: {helped-hurt}")

    for cat in ["direct_attributes", "relative_position"]:
        cr = [r for r in all_results if r["category"] == cat]
        cb = sum(1 for r in cr if r["baseline_correct"])
        cs = sum(1 for r in cr if r["skill_correct"])
        calls = sum(r["num_calls"] for r in cr)
        print(f"[{cat}] {len(cr)}q: baseline={cb}/{len(cr)} skill={cs}/{len(cr)} calls={calls}")

    print(f"\nTool call stats:")
    calls_per_tool = {}
    for r in all_results:
        for tc in r["tool_calls"]:
            calls_per_tool[tc["tool"]] = calls_per_tool.get(tc["tool"], 0) + 1
    for tool, cnt in sorted(calls_per_tool.items(), key=lambda x: -x[1]):
        print(f"  {tool}: {cnt}")

    with open(OUTPUT_DIR / "full_39_v6_skill.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {OUTPUT_DIR / 'full_39_v6_skill.json'}")


if __name__ == "__main__":
    main()
