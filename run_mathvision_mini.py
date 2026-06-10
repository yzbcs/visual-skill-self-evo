"""
run_mathvision_mini.py - 用 qwen3-vl-flash 跑 MathVision-Mini，收集错题编号

改进点：
- CoT 推理（think step by step）
- majority voting（选择题 k=3 取众数）
- 更强 prompt + 稳定答案解析
- 支持选择题和数值题
"""
import base64
import json
import re
import sys
import time
from collections import Counter
from io import BytesIO
from pathlib import Path

from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).parent / "utils"))
from qwen_client import QwenClient

DATA_DIR = Path(__file__).parent / "data" / "benchmarks" / "mathvision-mini"
OUT_DIR = Path(__file__).parent / "data" / "wrong_answers"
OUT_JSONL = OUT_DIR / "mathvision_mini.jsonl"
OUT_IDS = OUT_DIR / "mathvision_mini_wrong_ids.txt"


# ========= 工具函数 =========

def pil_to_base64(img) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def normalize_answer(text: str, has_options: bool) -> str:
    """从模型回复中提取答案。"""
    text = text.strip()

    if has_options:
        # 选择题：优先找 ANSWER: X 格式，取最后一个选项字母
        text_upper = text.upper()
        m = re.search(r'ANSWER\s*[:：]\s*([A-E])\b', text_upper)
        if m:
            return m.group(1)
        matches = re.findall(r'\b([A-E])\b', text_upper)
        return matches[-1] if matches else "?"
    else:
        # 数值题：取最后一个数字（模型可能有推理过程）
        nums = re.findall(r'-?\d+(?:\.\d+)?', text)
        return nums[-1] if nums else "?"


def majority_vote(preds: list[str]) -> str:
    counter = Counter(preds)
    return counter.most_common(1)[0][0]


# ========= Prompt =========

SYSTEM_PROMPT_CHOICE = """你是一个数学视觉推理专家。

请严格按照以下步骤：
1. 仔细观察图像，提取所有相关信息
2. 将视觉信息转化为数学问题
3. 逐步推理求解
4. 选择最合理的选项

最后一行必须输出：
Answer: X
（X 为 A/B/C/D/E）"""

SYSTEM_PROMPT_NUMERIC = """你是一个数学视觉推理专家。

请严格按照以下步骤：
1. 仔细观察图像，提取所有相关信息
2. 将视觉信息转化为数学问题
3. 逐步推理求解
4. 给出最终答案

最后一行必须输出：
Answer: <数字>
只输出数字，不要输出其他内容。"""


def build_question(item: dict) -> tuple[str, str]:
    """返回 (system_prompt, question_text)"""
    q = item["question"]
    options = item["options"]

    if options:
        opts = "\n".join(f"({chr(65+i)}) {opt}" for i, opt in enumerate(options))
        q = f"{q}\n{opts}\n\n请一步一步思考，然后给出最终答案。"
        system = SYSTEM_PROMPT_CHOICE
    else:
        q = q + "\n\n请一步一步思考，然后给出最终答案数字。"
        system = SYSTEM_PROMPT_NUMERIC

    return system, q


# ========= 主逻辑 =========

def ask_with_vote(client, messages, has_options: bool, k: int = 3) -> tuple[str, list[str]]:
    """投票：同一道题问 k 次，取众数答案。数值题 k=1。"""
    if not has_options or k == 1:
        resp = client.chat(messages, temperature=0)
        content = resp.get("content", "").strip()
        return normalize_answer(content, has_options), [content]

    preds = []
    responses = []
    for _ in range(k):
        resp = client.chat(messages, temperature=0.5)
        content = resp.get("content", "").strip()
        pred = normalize_answer(content, has_options)
        preds.append(pred)
        responses.append(content)

    final_pred = majority_vote(preds)
    return final_pred, responses


def run():
    client = QwenClient()
    ds = load_from_disk(str(DATA_DIR))
    total = len(ds)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 启动时读取已有结果，跳过已跑过的题目
    done_ids = set()
    if OUT_JSONL.exists():
        with open(OUT_JSONL, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                done_ids.add(d["question_id"])
        print(f"已有结果: {len(done_ids)} 条，跳过")

    correct_cnt = 0
    wrong_records = []
    wrong_ids = []

    for i, item in enumerate(ds):
        qid = str(item["id"])
        if qid in done_ids:
            print(f"[{i+1}/{total}] ⏭  id={qid} 已跳过")
            continue

        img = item["decoded_image"]
        img_b64 = pil_to_base64(img)
        answer = str(item["answer"]).strip().upper()
        subject = item["subject"]
        level = item["level"]
        options = item["options"] or []
        has_options = bool(options)

        system_prompt, question = build_question(item)

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": question},
                ],
            },
        ]

        try:
            # k=1，无投票
            pred, responses = ask_with_vote(client, messages, has_options, k=1)
        except Exception as e:
            pred = "?"
            responses = [f"[Error] {e}"]

        correct = (pred == answer)

        record = {
            "benchmark": "mathvision-mini",
            "question_id": qid,
            "subject": subject,
            "level": level,
            "question": question,
            "options": options,
            "answer": answer,
            "prediction": pred,
            "responses": responses,
            "correct": correct,
            "model": "qwen3-vl-flash",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        if correct:
            correct_cnt += 1
            print(f"[{i+1}/{total}] ✅  id={qid}")
        else:
            wrong_records.append(record)
            wrong_ids.append(qid)
            print(f"[{i+1}/{total}] ❌  id={qid}  pred={pred}  label={answer}  [{subject}]")

        if (i + 1) % 20 == 0:
            _save(wrong_records, wrong_ids)

    _save(wrong_records, wrong_ids)
    acc = correct_cnt / total * 100
    print(f"\n完成！准确率: {acc:.1f}% ({correct_cnt}/{total})  错题数: {len(wrong_ids)}")
    print(f"错题编号: {wrong_ids}")


def _save(wrong_records: list, wrong_ids: list):
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in wrong_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_IDS, "w", encoding="utf-8") as f:
        for qid in wrong_ids:
            f.write(qid + "\n")


if __name__ == "__main__":
    run()
