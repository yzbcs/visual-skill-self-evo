"""
Exp1 v2 扩展到 39 道错题

策略（v2）：
  - detect: query="the {X}"，box_threshold=0.20
  - 颜色/属性题：detect → color_dominant → 文本注入
  - 位置题：分开 detect A/B → compare_positions → 文本注入
  - 特殊题（pose/material/count）：detect → 文本注入 detect 结果
"""

import json
import base64
import re
import time
import sys
from pathlib import Path
from io import BytesIO

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_from_disk
from tools import setup_tools
from utils.qwen_client import QwenClient

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
WRONG_ANSWERS = Path("/home/sun/image_skill_thinker/data/wrong_answers/vstarbench.jsonl")
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen3-vl-flash"
DETECT_THRESHOLDS = {"box_threshold": 0.20, "text_threshold": 0.15}


def img_to_b64(pil_img):
    from PIL import Image
    buf = BytesIO()
    pil_img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_letter(text):
    match = re.search(r'\b([A-E])\b', text.strip().upper())
    return match.group(1) if match else text.strip()[:1].upper()


def pick_best_bbox(objects, img_w, img_h):
    if not objects:
        return None
    img_area = img_w * img_h
    filtered = [o for o in objects
                if (o["bbox"][2]-o["bbox"][0])*(o["bbox"][3]-o["bbox"][1]) < img_area * 0.3]
    if not filtered:
        filtered = objects
    return max(filtered, key=lambda o: o["confidence"] * (1 + np.log1p(
        (o["bbox"][2]-o["bbox"][0])*(o["bbox"][3]-o["bbox"][1]))))


def parse_question(text):
    """从题目文本中提取检测目标"""
    # 位置题: "Is the X on the left or right side of the Y?"
    m = re.match(r'Is\s+(.+?)\s+on\s+the\s+left\s+or\s+right\s+side\s+of\s+(.+?)\s*\?', text)
    if not m:
        m = re.match(r'Is\s+(.+?)\s+on\s+the\s+left\s+or\s+right\s+side\s+of\s+(.+?)\s*\|', text)
    if m:
        return {"type": "position", "target_a": m.group(1).strip(), "target_b": m.group(2).strip()}

    # 颜色题: "What is the color of the X?"
    m = re.match(r'What\s+is\s+the\s+color\s+of\s+(.+?)\s*\?', text)
    if not m:
        m = re.match(r'What\s+is\s+the\s+color\s+of\s+(.+?)\s*\|', text)
    if m:
        return {"type": "color", "target": m.group(1).strip()}

    # 材质题: "What is the material of the X?"
    m = re.match(r'What\s+is\s+the\s+material\s+of\s+(.+?)\s*\?', text)
    if not m:
        m = re.match(r'What\s+is\s+the\s+material\s+of\s+(.+?)\s*\|', text)
    if m:
        return {"type": "material", "target": m.group(1).strip()}

    # 姿势题: "What is the pose of the X?"
    m = re.match(r'What\s+is\s+the\s+pose\s+of\s+(.+?)\s*\?', text)
    if not m:
        m = re.match(r'What\s+is\s+the\s+pose\s+of\s+(.+?)\s*\|', text)
    if m:
        return {"type": "pose", "target": m.group(1).strip()}

    # 计数题
    m = re.match(r'How\s+many\s+(.+?)\s*\?', text)
    if not m:
        m = re.match(r'How\s+many\s+(.+?)\s*\|', text)
    if m:
        return {"type": "count", "target": m.group(1).strip()}

    return {"type": "unknown", "target": text[:50]}


def run_tool_enhanced(registry, image_b64, pil_img, question_text, parsed):
    """执行 v2 策略，返回工具结果文本"""
    w, h = pil_img.size
    lines = []

    if parsed["type"] == "position":
        # 分开 detect 两个物体
        qa = f"the {parsed['target_a']}"
        qb = f"the {parsed['target_b']}"
        ra = registry.call("detect_objects", image=image_b64, query=qa, **DETECT_THRESHOLDS)
        rb = registry.call("detect_objects", image=image_b64, query=qb, **DETECT_THRESHOLDS)

        lines.append(f"Detected {ra.result.get('count', 0)} object(s) for \"{parsed['target_a']}\"")
        if ra.success:
            for o in ra.result.get("objects", [])[:3]:
                lines.append(f"  * {o['label']} bbox={o['bbox']} conf={o['confidence']:.2f}")

        lines.append(f"Detected {rb.result.get('count', 0)} object(s) for \"{parsed['target_b']}\"")
        if rb.success:
            for o in rb.result.get("objects", [])[:3]:
                lines.append(f"  * {o['label']} bbox={o['bbox']} conf={o['confidence']:.2f}")

        best_a = pick_best_bbox(ra.result.get("objects", []), w, h) if ra.success else None
        best_b = pick_best_bbox(rb.result.get("objects", []), w, h) if rb.success else None

        if best_a and best_b:
            obj_a = {"bbox": best_a["bbox"], "name": parsed["target_a"]}
            obj_b = {"bbox": best_b["bbox"], "name": parsed["target_b"]}
            cr = registry.call("compare_positions", image=image_b64,
                               object_a=obj_a, object_b=obj_b, dimension="horizontal")
            if cr.success:
                lr = cr.result["result"].get("left_right", "")
                lines.append(f"Position: {lr}")
            else:
                lines.append(f"Position comparison failed: {cr.error}")
        else:
            missing = []
            if not best_a: missing.append(parsed["target_a"])
            if not best_b: missing.append(parsed["target_b"])
            lines.append(f"Could not locate: {', '.join(missing)}")

    elif parsed["type"] in ("color", "material", "pose"):
        target = parsed["target"]
        q = f"the {target}"
        r = registry.call("detect_objects", image=image_b64, query=q, **DETECT_THRESHOLDS)
        objs = r.result.get("objects", []) if r.success else []
        lines.append(f"Detected {len(objs)} object(s) for \"{target}\"")
        for o in objs[:3]:
            lines.append(f"  * {o['label']} bbox={o['bbox']} conf={o['confidence']:.2f}")

        best = pick_best_bbox(objs, w, h)
        if best:
            bbox = best["bbox"]
            if parsed["type"] == "color":
                cr = registry.call("find_color_dominant", image=image_b64, region=bbox)
                if cr.success:
                    dc = cr.result.get("dominant_color", {})
                    lines.append(f"Dominant color in detected region: {dc.get('name', 'unknown')} "
                                 f"(RGB: {dc.get('rgb')}, Hex: {dc.get('hex')})")
                else:
                    lines.append(f"Color analysis failed: {cr.error}")
            else:
                lines.append(f"Best detection at bbox {bbox} (confidence: {best['confidence']:.2f})")
        else:
            lines.append(f"No objects detected for \"{target}\"")

    elif parsed["type"] == "count":
        target = parsed["target"]
        q = f"the {target}"
        r = registry.call("count_objects", image=image_b64, query=q, **DETECT_THRESHOLDS)
        if r.success:
            lines.append(f"Count result: {r.result.get('count', 0)} (total detected: {r.result.get('total_detected', 0)})")
        else:
            lines.append(f"Count failed: {r.error}")

    else:
        lines.append("No specific tool strategy for this question type.")

    return "\n".join(lines)


def main():
    print("=" * 60)
    print("Exp1 v2 Full: 39 Wrong Questions")
    print("=" * 60)

    ds = load_from_disk(str(VS_DATASET))
    ds_map = {str(r["question_id"]): r for r in ds}

    wrong_ids = []
    with open(WRONG_ANSWERS) as f:
        for line in f:
            wrong_ids.append(str(json.loads(line)["question_id"]))
    wrong_ids.sort(key=lambda x: int(x))
    print(f"Total wrong questions: {len(wrong_ids)}")

    print("Initializing tools (GPU)...")
    registry = setup_tools(device="cuda")
    client = QwenClient(model=MODEL)
    print(f"Model: {MODEL}\n")

    all_results = []

    for qid in wrong_ids:
        record = ds_map[qid]
        question_text = record["text"]
        ground_truth = record["label"]
        cat = record["category"]
        pil_img = record["image"].convert("RGB")
        image_b64 = img_to_b64(pil_img)

        parsed = parse_question(question_text)

        # ── Baseline ──
        t0 = time.time()
        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": question_text},
        ]}]
        resp = client.chat(msgs, temperature=0.0, max_tokens=128)
        baseline_pred = extract_letter(resp.get("content", ""))
        baseline_elapsed = time.time() - t0
        baseline_correct = baseline_pred == ground_truth

        # ── Enhanced (v2: tool text) ──
        t0 = time.time()
        try:
            tool_summary = run_tool_enhanced(registry, image_b64, pil_img, question_text, parsed)
            tool_ok = True
        except Exception as e:
            tool_summary = f"Tool error: {e}"
            tool_ok = False
        tool_elapsed = time.time() - t0

        enhanced_prompt = (
            f"{question_text}\n\n"
            f"The following tool analysis results are provided to help you answer:\n"
            f"{tool_summary}\n\n"
            f"Based on the image and the tool analysis results above, answer the question. "
            f"Output only the option letter."
        )
        t0 = time.time()
        msgs_enh = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": enhanced_prompt},
        ]}]
        resp_enh = client.chat(msgs_enh, temperature=0.0, max_tokens=128)
        enhanced_pred = extract_letter(resp_enh.get("content", ""))
        enhanced_elapsed = time.time() - t0
        enhanced_correct = enhanced_pred == ground_truth

        if not baseline_correct and enhanced_correct:
            status = "HELPED"
        elif baseline_correct and not enhanced_correct:
            status = "HURT"
        elif baseline_correct and enhanced_correct:
            status = "BOTH_OK"
        else:
            status = "BOTH_WRONG"

        sym_b = "O" if baseline_correct else "X"
        sym_e = "O" if enhanced_correct else "X"
        print(f"ID={qid:>3} [{cat:<20}] GT={ground_truth} base={baseline_pred}({sym_b}) enh={enhanced_pred}({sym_e}) {status}  "
              f"tool={tool_elapsed:.1f}s  type={parsed['type']}")

        all_results.append({
            "question_id": qid,
            "category": cat,
            "question": question_text[:120],
            "ground_truth": ground_truth,
            "parsed": parsed,
            "baseline_pred": baseline_pred,
            "baseline_correct": baseline_correct,
            "enhanced_pred": enhanced_pred,
            "enhanced_correct": enhanced_correct,
            "status": status,
            "tool_summary": tool_summary,
            "tool_elapsed": round(tool_elapsed, 1),
        })

    # ── 汇总 ──
    total = len(all_results)
    b_ok = sum(1 for r in all_results if r["baseline_correct"])
    e_ok = sum(1 for r in all_results if r["enhanced_correct"])
    helped = sum(1 for r in all_results if r["status"] == "HELPED")
    hurt = sum(1 for r in all_results if r["status"] == "HURT")

    print(f"\n{'=' * 60}")
    print(f"SUMMARY: {total} questions")
    print(f"{'=' * 60}")
    print(f"Baseline:  {b_ok}/{total} = {b_ok/total*100:.1f}%")
    print(f"Enhanced:  {e_ok}/{total} = {e_ok/total*100:.1f}%")
    print(f"Helped: {helped}  Hurt: {hurt}  Net: {helped - hurt}")

    # 按类别统计
    for cat in ["direct_attributes", "relative_position"]:
        cat_results = [r for r in all_results if r["category"] == cat]
        cb = sum(1 for r in cat_results if r["baseline_correct"])
        ce = sum(1 for r in cat_results if r["enhanced_correct"])
        ch = sum(1 for r in cat_results if r["status"] == "HELPED")
        print(f"\n[{cat}] {len(cat_results)} questions:")
        print(f"  Baseline: {cb}/{len(cat_results)}  Enhanced: {ce}/{len(cat_results)}  Helped: {ch}")

    # 详细列表
    print(f"\nDetailed results:")
    for r in all_results:
        sym_b = "O" if r["baseline_correct"] else "X"
        sym_e = "O" if r["enhanced_correct"] else "X"
        print(f"  {r['question_id']:>3}  GT={r['ground_truth']}  base={r['baseline_pred']}({sym_b})  "
              f"enh={r['enhanced_pred']}({sym_e})  {r['status']}")

    with open(OUTPUT_DIR / "full_39_v2.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {OUTPUT_DIR / 'full_39_v2.json'}")


if __name__ == "__main__":
    main()
