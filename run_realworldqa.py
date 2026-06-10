"""
run_realworldqa.py - 用 qwen3-vl-flash 跑 RealWorldQA，收集错题编号

输出：
  data/wrong_answers/realworldqa.jsonl          - 错题完整记录
  data/wrong_answers/realworldqa_wrong_ids.txt - 错题 question_id 列表
"""
import base64
import json
import re
import sys
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "utils"))
from qwen_client import QwenClient

DATA_DIR = Path(__file__).parent / "data" / "benchmarks" / "realworldqa" / "data"
OUT_DIR = Path(__file__).parent / "data" / "wrong_answers"
OUT_JSONL = OUT_DIR / "realworldqa.jsonl"
OUT_IDS = OUT_DIR / "realworldqa_wrong_ids.txt"

SYSTEM_PROMPT = """你是一个视觉问答助手。用户会给你一张图片和问题，请根据问题作答。
题目要求输出单个字母时请输出字母（如 A、B、C、D），要求输出单词或数字时请输出单词或数字。
只输出答案，不要输出其他内容。"""


def bytes_to_base64(img_bytes: bytes) -> str:
    """将图片字节流转为 base64。"""
    return base64.b64encode(img_bytes).decode("utf-8")


def extract_letter(text: str) -> str:
    """从模型回复中提取选项字母 A/B/C/D。"""
    m = re.search(r'\b([A-D])\b', text.upper())
    return m.group(1) if m else None


def is_correct_free(response: str, answer: str) -> bool:
    """判断自由问答是否正确：回复中包含答案（不区分大小写，去空格）。"""
    answer_clean = answer.strip().lower()
    response_clean = response.strip().lower()
    return answer_clean in response_clean


def load_data():
    """加载两个 parquet 文件并合并。"""
    df1 = pd.read_parquet(DATA_DIR / "test-00000-of-00002.parquet")
    df2 = pd.read_parquet(DATA_DIR / "test-00001-of-00002.parquet")
    df = pd.concat([df1, df2], ignore_index=True)
    return df


def run():
    client = QwenClient()
    df = load_data()
    total = len(df)
    wrong = []
    wrong_ids = []

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, row in df.iterrows():
        # 图片：parquet 里是 dict {'bytes': ...} 或 PIL Image
        img_obj = row["image"]
        if isinstance(img_obj, dict) and "bytes" in img_obj:
            img_bytes = img_obj["bytes"]
            img = Image.open(BytesIO(img_bytes))
        elif isinstance(img_obj, Image.Image):
            img = img_obj
        else:
            img = None

        if img is not None:
            buf = BytesIO()
            img.convert("RGB").save(buf, format="JPEG")
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        else:
            img_b64 = None

        question = row["question"]
        answer = row["answer"]
        qid = str(i)

        # 判断题型：有 A. B. C. 格式为选择题
        has_options = bool(re.search(r'[A-Z]\.\s', question))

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
            response = resp.get("content", "").strip()
        except Exception as e:
            response = f"[Error] {e}"

        # 评估
        if has_options:
            pred = extract_letter(response)
            if pred is None:
                # 没有提取到字母，按错误处理
                correct = False
                pred_str = f"[no_letter] {response[:50]}"
            else:
                correct = (pred == answer.strip().upper())
                pred_str = pred
        else:
            # 自由问答
            correct = is_correct_free(response, answer)
            pred_str = response[:80]

        record = {
            "benchmark": "realworldqa",
            "question_id": qid,
            "question": question,
            "answer": answer,
            "prediction": pred_str,
            "response": response,
            "correct": correct,
            "type": "multiple_choice" if has_options else "free_form",
            "model": "qwen3-vl-flash",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        if not correct:
            wrong.append(record)
            wrong_ids.append(qid)
            tag = "MC" if has_options else "FF"
            print(f"[{i+1}/{total}] ❌  id={qid}  pred={pred_str}  label={answer}  [{tag}]")
        else:
            print(f"[{i+1}/{total}] ✅  id={qid}")

        # 每 50 条 checkpoint 一次
        if (i + 1) % 50 == 0:
            _save(wrong, wrong_ids)

    _save(wrong, wrong_ids)
    acc = (total - len(wrong)) / total * 100
    mc_wrong = sum(1 for r in wrong if r["type"] == "multiple_choice")
    ff_wrong = sum(1 for r in wrong if r["type"] == "free_form")
    print(f"\n完成！准确率: {acc:.1f}% ({total-len(wrong)}/{total})  错题数: {len(wrong)} (选择题错{mc_wrong}, 自由问答错{ff_wrong})")


def _save(wrong: list, wrong_ids: list):
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in wrong:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_IDS, "w", encoding="utf-8") as f:
        for qid in wrong_ids:
            f.write(qid + "\n")


if __name__ == "__main__":
    run()
