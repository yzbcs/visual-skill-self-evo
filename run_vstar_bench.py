"""
run_vstar_bench.py - 用 qwen3-vl-flash 跑 V*Bench，收集错题编号

输出：
  data/wrong_answers/vstarbench.jsonl          - 错题完整记录
  data/wrong_answers/vstarbench_wrong_ids.txt - 错题 question_id 列表
"""
import base64
import json
import re
import sys
import time
from io import BytesIO
from pathlib import Path

from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).parent / "utils"))
from qwen_client import QwenClient

DATA_DIR = Path(__file__).parent / "data" / "benchmarks" / "vstar-bench"
OUT_DIR = Path(__file__).parent / "data" / "wrong_answers"
OUT_JSONL = OUT_DIR / "vstarbench.jsonl"
OUT_IDS = OUT_DIR / "vstarbench_wrong_ids.txt"

SYSTEM_PROMPT = """你是一个视觉问答助手。用户会给你一张图片和问题，请从选项中选出正确答案。
直接输出选项字母（如 A、B、C、D），不要输出其他内容。"""


def pil_to_base64(img) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def normalize_answer(text: str) -> str:
    """从模型回复中提取选项字母。"""
    m = re.search(r'\b([A-D])\b', text.upper())
    return m.group(1) if m else "?"


def run():
    client = QwenClient()
    ds = load_from_disk(str(DATA_DIR))
    test = ds["test"]
    total = len(test)
    wrong = []
    wrong_ids = []

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(test):
        img_b64 = pil_to_base64(item["image"])
        question = item["text"]
        label = item["label"].upper()
        qid = str(item["question_id"])
        category = item["category"]

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": question},
                ],
            },
        ]

        try:
            resp = client.chat(messages, temperature=0)
            content = resp.get("content", "").strip()
        except Exception as e:
            content = f"[Error] {e}"

        pred = normalize_answer(content)
        correct = (pred == label)

        record = {
            "benchmark": "vstar-bench",
            "question_id": qid,
            "category": category,
            "question": question,
            "answer": label,
            "prediction": pred,
            "response": content,
            "correct": correct,
            "model": "qwen3-vl-flash",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        if not correct:
            wrong.append(record)
            wrong_ids.append(qid)
            print(f"[{i+1}/{total}] ❌  qid={qid}  pred={pred}  label={label}  [{category}]")
        else:
            print(f"[{i+1}/{total}] ✅  qid={qid}")

        # 每 20 条 checkpoint 一次
        if (i + 1) % 20 == 0:
            _save(wrong, wrong_ids)

    _save(wrong, wrong_ids)
    acc = (total - len(wrong)) / total * 100
    print(f"\n完成！准确率: {acc:.1f}% ({total-len(wrong)}/{total})  错题数: {len(wrong)}")
    print(f"错题编号: {wrong_ids}")


def _save(wrong: list, wrong_ids: list):
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in wrong:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_IDS, "w", encoding="utf-8") as f:
        for qid in wrong_ids:
            f.write(qid + "\n")


if __name__ == "__main__":
    run()
