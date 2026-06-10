"""
Exp1 Step0: VStarBench 191 题 Baseline

纯模型推理，无工具无技能。用 qwen3-vl-flash 跑全部 191 题。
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
from utils.qwen_client import QwenClient

VS_DATASET = Path("/home/sun/image_skill_thinker/data/benchmarks/vstar-bench/test")
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen3-vl-flash"


def img_to_b64(pil_img):
    buf = BytesIO()
    pil_img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_letter(text):
    match = re.search(r'\b([A-E])\b', text.strip().upper())
    return match.group(1) if match else text.strip()[:1].upper()


def main():
    print("=" * 60)
    print(f"VStarBench 191 题 Baseline (model={MODEL})")
    print("=" * 60)

    ds = load_from_disk(str(VS_DATASET))
    print(f"Total: {len(ds)} questions")

    client = QwenClient(model=MODEL)
    print(f"Model: {MODEL}\n")

    all_results = []
    correct = 0

    for i, record in enumerate(ds):
        qid = str(record["question_id"])
        question_text = record["text"]
        ground_truth = record["label"]
        category = record["category"]
        pil_img = record["image"].convert("RGB")
        image_b64 = img_to_b64(pil_img)
        del pil_img

        t0 = time.time()

        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": question_text},
        ]}]

        resp = client.chat(messages, temperature=0.0, max_tokens=128)
        pred = extract_letter(resp.get("content", ""))
        is_correct = pred == ground_truth
        elapsed = time.time() - t0

        if is_correct:
            correct += 1

        mark = "O" if is_correct else "X"
        print(f"[{i+1:>3}/191] ID={qid:>3} [{category:<20}] GT={ground_truth} pred={pred}({mark})  {elapsed:.1f}s")

        all_results.append({
            "question_id": qid,
            "category": category,
            "ground_truth": ground_truth,
            "prediction": pred,
            "correct": is_correct,
            "elapsed": round(elapsed, 1),
            "raw_response": resp.get("content", "")[:200],
        })

        del messages, image_b64
        gc.collect()

    # Summary
    total = len(all_results)
    print(f"\n{'=' * 60}")
    print(f"BASELINE RESULT: {correct}/{total} = {correct/total*100:.1f}%")
    print(f"{'=' * 60}")

    for cat in ["direct_attributes", "relative_position"]:
        cr = [r for r in all_results if r["category"] == cat]
        cc = sum(1 for r in cr if r["correct"])
        print(f"  [{cat}] {cc}/{len(cr)} = {cc/len(cr)*100:.1f}%")

    out_file = OUTPUT_DIR / "baseline_191.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
