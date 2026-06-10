"""
parse_mathvista_results.py - 从 MathVista output.json 解析错题，输出 JSONL 和 ID 列表

用法：
    python parse_mathvista_results.py
"""
import json
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).parent / "data" / "wrong_answers"
OUT_JSONL = OUT_DIR / "mathvista.jsonl"
OUT_IDS = OUT_DIR / "mathvista_wrong_ids.txt"

RESULTS_FILE = Path("/home/sun/MathVista") / "results" / "skillthinker_mathvista" / "output.json"


def run():
    print(f"读取结果: {RESULTS_FILE}")
    results = json.load(open(RESULTS_FILE, encoding="utf-8"))

    wrong = []
    wrong_ids = []
    total = len(results)
    correct_count = 0

    for pid, problem in results.items():
        if problem.get("true_false") is True:
            correct_count += 1
            continue

        record = {
            "benchmark": "mathvista",
            "question_id": pid,
            "question_type": problem.get("question_type"),
            "answer_type": problem.get("answer_type"),
            "question": problem.get("question", "")[:500],
            "choices": problem.get("choices"),
            "answer": problem.get("answer"),
            "prediction": problem.get("prediction"),
            "response": (problem.get("response") or "")[:1000],
            "extraction": problem.get("extraction"),
            "correct": problem.get("true_false") is True,
            "metadata": problem.get("metadata", {}),
            "model": "qwen3-vl-flash",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        wrong.append(record)
        wrong_ids.append(pid)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in wrong:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_IDS, "w", encoding="utf-8") as f:
        for pid in wrong_ids:
            f.write(str(pid) + "\n")

    acc = correct_count / total * 100
    print(f"\n完成！准确率: {acc:.1f}% ({correct_count}/{total})  错题数: {len(wrong)}")
    print(f"错题JSONL: {OUT_JSONL}")
    print(f"错题ID列表: {OUT_IDS}")


if __name__ == "__main__":
    run()
