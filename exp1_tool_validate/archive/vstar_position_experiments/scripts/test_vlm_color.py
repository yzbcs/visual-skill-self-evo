"""
测试 VLM 裁剪判断颜色（轻量版）

不加载 GroundingDINO，直接用 step6 保存的 region 裁剪 + VLM 判断。
测试范围：HURT 颜色题(6) + HELPED(1) + BOTH_OK(1)
"""

import json
import base64
import re
from pathlib import Path
from io import BytesIO
from PIL import Image

STEP6_RESULTS = Path(__file__).parent / "results" / "full_39_v6_skill.json"
VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")

# 直接用 httpx 调 API，不加载任何 torch/模型
import os
import httpx

API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL = "qwen3-vl-flash"

TEST_IDS = ["51", "57", "58", "81", "82", "110", "34", "80"]


def img_to_b64(pil_img):
    buf = BytesIO()
    pil_img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_letter(text):
    match = re.search(r'\b([A-E])\b', text.strip().upper())
    return match.group(1) if match else text.strip()[:1].upper()


def call_vlm(messages, max_tokens=128):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    resp = httpx.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]


def main():
    from datasets import load_from_disk

    step6 = json.load(open(STEP6_RESULTS))
    step6_map = {str(r["question_id"]): r for r in step6}

    ds = load_from_disk(str(VS_DATASET))
    test_id_set = set(TEST_IDS)
    ds_map = {}
    for r in ds:
        qid = str(r["question_id"])
        if qid in test_id_set:
            ds_map[qid] = {
                "text": r["text"],
                "label": r["label"],
                "image": r["image"].convert("RGB"),
            }
    del ds
    import gc; gc.collect()

    print("=" * 70)
    print("VLM Color Test (lightweight, no GroundingDINO)")
    print("=" * 70)

    results = []

    for qid in TEST_IDS:
        if qid not in ds_map:
            continue

        record = ds_map[qid]
        s6 = step6_map.get(qid, {})
        question_text = record["text"]
        ground_truth = record["label"]
        baseline_pred = s6.get("baseline_pred", "?")
        baseline_correct = s6.get("baseline_correct", False)
        skill_pred = s6.get("skill_pred", "?")
        skill_correct = s6.get("skill_correct", False)
        status = s6.get("status", "?")

        pil_img = record["image"]
        image_b64 = img_to_b64(pil_img)

        # 从 step6 结果提取 color_dominant 用过的 region
        tool_calls = s6.get("tool_calls", [])
        color_regions = []
        for tc in tool_calls:
            if tc["tool"] == "find_color_dominant":
                color_regions.append(tc["args"].get("region", []))

        print(f"\n{'─' * 70}")
        print(f"ID={qid}  Q: {question_text[:100]}")
        print(f"  GT={ground_truth}  baseline={baseline_pred}({'O' if baseline_correct else 'X'})  "
              f"skill(old)={skill_pred}({'O' if skill_correct else 'X'})  status={status}")

        for i, region in enumerate(color_regions):
            if len(region) != 4:
                continue

            x1, y1, x2, y2 = [int(v) for v in region]
            rw, rh = x2 - x1, y2 - y1

            # 裁剪（加 15% padding）
            w, h = pil_img.size
            pad_w = int(rw * 0.15)
            pad_h = int(rh * 0.15)
            cx1 = max(0, x1 - pad_w)
            cy1 = max(0, y1 - pad_h)
            cx2 = min(w, x2 + pad_w)
            cy2 = min(h, y2 + pad_h)
            cropped = pil_img.crop((cx1, cy1, cx2, cy2))
            crop_b64 = img_to_b64(cropped)

            print(f"  region[{i}]: [{x1},{y1},{x2},{y2}] size={rw}×{rh}px")

            # Step 1: VLM 看裁剪图判断颜色
            vlm_prompt = (
                "Look at this cropped region. "
                "What is the dominant/main color of the object visible here? "
                "Reply with ONE color word only."
            )
            vlm_msgs = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
                {"type": "text", "text": vlm_prompt},
            ]}]
            resp = call_vlm(vlm_msgs, max_tokens=32)
            vlm_color = resp.get("content", "").strip()
            print(f"  → VLM crop color: {vlm_color}")

            # Step 2: 结合颜色 + 原图选答案
            answer_prompt = (
                f"Question: {question_text}\n\n"
                f"Analysis of the target object shows its color is: {vlm_color}\n\n"
                f"Based on this, choose the correct answer. Reply with ONLY the letter (A-E)."
            )
            answer_msgs = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": answer_prompt},
            ]}]
            resp2 = call_vlm(answer_msgs, max_tokens=32)
            vlm_pred = extract_letter(resp2.get("content", ""))
            vlm_correct = vlm_pred == ground_truth
            mark = "✓ CORRECT" if vlm_correct else "✗ WRONG"
            print(f"  → VLM answer: {vlm_pred} {mark}")

            results.append({
                "qid": qid, "status": status,
                "gt": ground_truth,
                "baseline": baseline_pred, "baseline_ok": baseline_correct,
                "skill_old": skill_pred, "skill_old_ok": skill_correct,
                "vlm_color": vlm_color, "vlm_pred": vlm_pred, "vlm_ok": vlm_correct,
            })

        del image_b64
        import gc; gc.collect()

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'ID':>4} {'Status':>10} {'GT':>3} {'Base':>5} {'Old':>5} {'VLM':>5} {'Color':>10}")
    print("-" * 50)
    for r in results:
        bm = "O" if r["baseline_ok"] else "X"
        sm = "O" if r["skill_old_ok"] else "X"
        vm = "O" if r["vlm_ok"] else "X"
        print(f"{r['qid']:>4} {r['status']:>10} {r['gt']:>3} {r['baseline']}({bm}) {r['skill_old']}({sm}) {r['vlm_pred']}({vm}) {r['vlm_color']:>10}")

    hurt = [r for r in results if r["status"] == "HURT"]
    fixed = [r for r in hurt if r["vlm_ok"]]
    print(f"\nHURT cases: {len(hurt)}  Fixed by VLM: {len(fixed)}  Still wrong: {len(hurt)-len(fixed)}")
    print(f"Overall VLM: {sum(1 for r in results if r['vlm_ok'])}/{len(results)} correct")


if __name__ == "__main__":
    main()
